//! DirectML runs the Whisper audio encoder. whisper.cpp owns the log-mel
//! features, cross-attention, decoder, prompt tokens and DTW timestamps.
use ort::{execution_providers::DirectMLExecutionProvider, session::Session, value::TensorRef};
use std::{ffi::c_void, path::Path};

thread_local! {
    static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn active() -> bool {
    ACTIVE.get()
}

type Callback = unsafe extern "C" fn(*mut c_void, *const f32, usize, *mut f32, usize) -> i32;

unsafe extern "C" {
    fn yamusic_set_encoder(callback: Option<Callback>, user: *mut c_void);
}

pub(super) struct Encoder {
    session: Session,
    error: Option<String>,
    calls: usize,
}

impl Encoder {
    pub(super) fn open(path: &Path) -> Result<Self, String> {
        let builder = Session::builder()
            .and_then(|b| b.with_intra_threads(2))
            .and_then(|b| b.with_parallel_execution(false))
            .and_then(|b| b.with_memory_pattern(false))
            .and_then(|b| b.with_dimension_override("batch_size", 1))
            .and_then(|b| b.with_dimension_override("encoder_sequence_length", 3000))
            .and_then(|b| {
                b.with_execution_providers([DirectMLExecutionProvider::default()
                    .build()
                    .error_on_failure()])
            })
            .map_err(|e| e.to_string())?;
        #[cfg(test)]
        let builder = if let Some(prefix) = std::env::var_os("AI_TEST_PROFILE") {
            builder
                .with_profiling(Path::new(&prefix))
                .map_err(|e| e.to_string())?
        } else {
            builder
        };
        let session = builder.commit_from_file(path).map_err(|e| e.to_string())?;
        Ok(Self {
            session,
            error: None,
            calls: 0,
        })
    }

    fn encode(&mut self, mel: &[f32], output: &mut [f32]) -> Result<(), String> {
        let input = TensorRef::from_array_view(([1, mel.len() / 3000, 3000], mel))
            .map_err(|e| e.to_string())?;
        let values = self
            .session
            .run(ort::inputs![input])
            .map_err(|e| e.to_string())?;
        let (shape, data) = values[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        if shape.len() != 3
            || shape[0] != 1
            || shape[1] != 1500
            || data.len() != output.len()
            || !data.iter().all(|v| v.is_finite())
        {
            return Err(format!("Некорректный выход энкодера Whisper {shape:?}"));
        }
        output.copy_from_slice(data);
        self.calls += 1;
        Ok(())
    }

    pub(super) fn run<T>(&mut self, work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                // SAFETY: unregister on the thread that made the synchronous call.
                unsafe { yamusic_set_encoder(None, std::ptr::null_mut()) };
                ACTIVE.set(false);
            }
        }
        if ACTIVE.replace(true) {
            return Err("Повторный вызов Whisper DirectML".into());
        }
        let before = self.calls;
        self.error = None;
        // SAFETY: the hook lives in thread-local storage in the private
        // whisper.cpp build. It runs on this thread during full(), never on
        // ggml worker threads; the guard detaches it before this borrow ends.
        unsafe { yamusic_set_encoder(Some(callback), std::ptr::from_mut(self).cast()) };
        let guard = Reset;
        let result = work();
        drop(guard);
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        if result.is_ok() && self.calls == before {
            return Err("Whisper не вызвал энкодер DirectML".into());
        }
        result
    }
}

unsafe extern "C" fn callback(
    user: *mut c_void,
    mel: *const f32,
    n: usize,
    out: *mut f32,
    m: usize,
) -> i32 {
    if user.is_null()
        || mel.is_null()
        || out.is_null()
        || !matches!(
            (n, m),
            (240000, 768000) | (240000, 1152000) | (384000, 1920000)
        )
    {
        return 0;
    }
    // SAFETY: the bridge supplies non-overlapping, contiguous float buffers
    // valid until return. The encoder is exclusively borrowed by run().
    let encoder = unsafe { &mut *user.cast::<Encoder>() };
    if encoder.error.is_some() {
        return 0;
    }
    let input = unsafe { std::slice::from_raw_parts(mel, n) };
    let output = unsafe { std::slice::from_raw_parts_mut(out, m) };
    match encoder.encode(input, output) {
        Ok(()) => 1,
        Err(error) => {
            encoder.error = Some(error);
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lyrics::{samples, whisper, Job, SETTINGS};
    #[test]
    #[ignore = "requires a Windows GPU, matching ONNX/GGML models and local audio"]
    fn local_directml() {
        let job = Job {
            id: "dml",
            settings: SETTINGS.load(std::sync::atomic::Ordering::SeqCst),
            track: None,
        };
        let src = crate::audio::decode::Decoded::open(
            std::fs::File::open(std::env::var_os("AI_TEST_AUDIO").unwrap()).unwrap(),
        )
        .unwrap();
        let pcm = samples(src, &job, None, false).unwrap();
        let start = std::time::Instant::now();
        let mut encoder =
            Encoder::open(Path::new(&std::env::var_os("AI_TEST_ENCODER").unwrap())).unwrap();
        let model = std::env::var_os("AI_TEST_WHISPER").unwrap();
        let result = encoder
            .run(|| whisper::run(Path::new(&model), &pcm, false, &job, None))
            .unwrap();
        eprintln!(
            "DirectML calls={} elapsed={:?} text={:?}",
            encoder.calls,
            start.elapsed(),
            result.text
        );
        assert!(encoder.calls > 0);
        assert!(!active());
        assert!(result.synced.iter().any(|l| !l.words.is_empty()));
        if std::env::var_os("AI_TEST_PROFILE").is_some() {
            let path = encoder.session.end_profiling().unwrap();
            let report = std::fs::read_to_string(path).unwrap();
            let nodes = report.matches("DmlExecutionProvider").count();
            eprintln!("DirectML profile: {nodes} GPU events");
            assert!(nodes > 0);
        }
    }
}
