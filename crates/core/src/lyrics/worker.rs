//! Изоляция нативного CUDA-распознавания от процесса плеера.

use super::{whisper, Job};
use crate::api::Lyrics;
use serde::{Deserialize, Serialize};
use std::{
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

pub(super) const ARGUMENT: &str = "--lyrics-cuda-worker";
const MAX_SAMPLES: usize = 20 * 60 * 16000;
const MAX_JSON: usize = 4 * 1024 * 1024;
static ACTIVE: AtomicBool = AtomicBool::new(false);

#[derive(Serialize, Deserialize)]
enum Message {
    Progress(String),
    Result(Result<Lyrics, String>),
}

fn emit(message: Message) -> io::Result<()> {
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &message)?;
    out.write_all(b"\n")?;
    out.flush()
}

pub(super) fn report(message: &str) {
    if ACTIVE.load(Ordering::Relaxed) {
        let _ = emit(Message::Progress(format!("Whisper CUDA · {message}")));
    }
}

fn read_request(mut input: impl Read) -> io::Result<(Option<Lyrics>, Vec<f32>)> {
    let mut header = [0; 8];
    input.read_exact(&mut header)?;
    let json_len = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
    let sample_count = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
    if json_len > MAX_JSON || sample_count > MAX_SAMPLES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Размер запроса Whisper",
        ));
    }
    let mut json = vec![0; json_len];
    input.read_exact(&mut json)?;
    let reference = serde_json::from_slice(&json)?;
    let mut pcm = vec![0.; sample_count];
    let mut bytes = [0; 16384];
    for samples in pcm.chunks_mut(bytes.len() / 4) {
        let bytes = &mut bytes[..samples.len() * 4];
        input.read_exact(bytes)?;
        for (sample, bytes) in samples.iter_mut().zip(bytes.chunks_exact(4)) {
            *sample = f32::from_le_bytes(bytes.try_into().unwrap());
        }
    }
    Ok((reference, pcm))
}

fn write_request(output: impl Write, json: &[u8], pcm: &[f32]) -> io::Result<()> {
    let mut output = BufWriter::new(output);
    output.write_all(&(json.len() as u32).to_le_bytes())?;
    output.write_all(&(pcm.len() as u32).to_le_bytes())?;
    output.write_all(json)?;
    let mut bytes = [0; 16384];
    for samples in pcm.chunks(bytes.len() / 4) {
        for (sample, bytes) in samples.iter().zip(bytes.chunks_exact_mut(4)) {
            bytes.copy_from_slice(&sample.to_le_bytes());
        }
        output.write_all(&bytes[..samples.len() * 4])?;
    }
    output.flush()
}

pub(super) fn entry(model: Option<PathBuf>) {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn SetErrorMode(mode: u32) -> u32;
        }
        // Не ждать закрытия системного окна ошибки после нативного abort().
        unsafe { SetErrorMode(0x0002) };
    }
    let result = model
        .ok_or_else(|| "Не указан файл модели Whisper".into())
        .and_then(|model| {
            let (reference, pcm) = read_request(io::stdin().lock()).map_err(|e| e.to_string())?;
            ACTIVE.store(true, Ordering::Relaxed);
            let job = Job {
                id: "",
                settings: 0,
                track: None,
            };
            whisper::run(&model, &pcm, true, &job, reference.as_ref())
        });
    let _ = emit(Message::Result(result));
}

// Drop covers every early return, including cancellation while the pipes are busy.
struct Worker(Child);

impl Drop for Worker {
    fn drop(&mut self) {
        if matches!(self.0.try_wait(), Ok(Some(_))) {
            return;
        }
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

pub(super) fn run(
    model: &Path,
    pcm: &[f32],
    job: &Job,
    reference: Option<&Lyrics>,
) -> Result<Lyrics, String> {
    job.check()?;
    let json = serde_json::to_vec(&reference).map_err(|e| e.to_string())?;
    if json.len() > MAX_JSON || pcm.len() > MAX_SAMPLES {
        return Err("Размер запроса CUDA Whisper превышает лимит".into());
    }
    #[cfg(not(test))]
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    #[cfg(test)]
    let exe = std::env::var_os("AI_TEST_WORKER").ok_or("Укажите AI_TEST_WORKER")?;
    let mut command = Command::new(exe);
    command
        .arg(ARGUMENT)
        .arg(model)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let mut worker = Worker(command.spawn().map_err(|e| e.to_string())?);
    let input = worker.0.stdin.take().unwrap();
    let output = worker.0.stdout.take().unwrap();
    let (send, receive) = mpsc::channel();
    thread::scope(|scope| {
        // Own the child within the scope so it is reaped before joining pipe threads.
        let mut worker = worker;
        let writer = scope.spawn(move || write_request(input, &json, pcm));
        let reader = scope.spawn(move || {
            let mut output = BufReader::new(output);
            loop {
                let mut line = Vec::new();
                let len = (&mut output)
                    .take((MAX_JSON + 1) as u64)
                    .read_until(b'\n', &mut line)?;
                if len == 0 {
                    return Ok::<_, io::Error>(());
                }
                if len > MAX_JSON {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Размер ответа Whisper",
                    ));
                }
                let message = serde_json::from_slice(&line)?;
                if send.send(message).is_err() {
                    return Ok(());
                }
            }
        });
        let mut result = None;
        let status = loop {
            job.check()?;
            let disconnected = match receive.recv_timeout(Duration::from_millis(75)) {
                Ok(Message::Progress(message)) => {
                    job.report(message);
                    false
                }
                Ok(Message::Result(message)) => {
                    result = Some(message);
                    false
                }
                Err(mpsc::RecvTimeoutError::Timeout) => false,
                Err(mpsc::RecvTimeoutError::Disconnected) => true,
            };
            if let Some(status) = worker.0.try_wait().map_err(|e| e.to_string())? {
                break status;
            }
            if disconnected {
                thread::sleep(Duration::from_millis(75));
            }
        };
        if !status.success() {
            return Err(format!("CUDA Whisper завершился с ошибкой ({status})"));
        }
        reader
            .join()
            .map_err(|_| "Сбой чтения ответа CUDA Whisper")?
            .map_err(|e| e.to_string())?;
        writer
            .join()
            .map_err(|_| "Сбой записи запроса CUDA Whisper")?
            .map_err(|e| e.to_string())?;
        for message in receive.try_iter() {
            if let Message::Result(message) = message {
                result = Some(message);
            }
        }
        result.ok_or("CUDA Whisper не вернул результат")?
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_audio_and_hint() {
        let reference = Lyrics {
            text: vec!["балет".into()],
            ..Default::default()
        };
        let json = serde_json::to_vec(&reference).unwrap();
        let audio = vec![-0.375; 16385];
        let mut bytes = Vec::new();
        write_request(&mut bytes, &json, &audio).unwrap();
        let (hint, pcm) = read_request(bytes.as_slice()).unwrap();
        assert_eq!(hint.unwrap().text, reference.text);
        assert_eq!(pcm, audio);
        assert!(read_request(&bytes[..bytes.len() - 1]).is_err());
        assert!(read_request(&[255u8; 8][..]).is_err());
    }

    #[test]
    #[ignore = "requires AI_TEST_WORKER pointing at a failing process and AI_TEST_WHISPER"]
    fn recovers_from_worker_exit() {
        let job = Job {
            id: "fallback",
            settings: super::super::SETTINGS.load(Ordering::SeqCst),
            track: None,
        };
        let model = PathBuf::from(std::env::var_os("AI_TEST_WHISPER").unwrap());
        let file = std::fs::File::open(std::env::var_os("AI_TEST_AUDIO").unwrap()).unwrap();
        let src = crate::audio::decode::Decoded::open(file).unwrap();
        let pcm = super::super::samples(src, &job, None, false).unwrap();
        assert!(run(&model, &pcm, &job, None).is_err());
        let result = super::super::transcribe(&model, &pcm, true, &job, None).unwrap();
        assert!(!result.synced.is_empty());
    }

    #[test]
    #[ignore = "requires AI_TEST_WORKER, AI_TEST_AUDIO and AI_TEST_WHISPER"]
    fn release_worker() {
        let job = Job {
            id: "integration",
            settings: super::super::SETTINGS.load(Ordering::SeqCst),
            track: None,
        };
        let model = PathBuf::from(std::env::var_os("AI_TEST_WHISPER").unwrap());
        let file = std::fs::File::open(std::env::var_os("AI_TEST_AUDIO").unwrap()).unwrap();
        let src = crate::audio::decode::Decoded::open(file).unwrap();
        let vocals = std::env::var_os("AI_TEST_VOCALS");
        let pcm = super::super::samples(src, &job, vocals.as_deref().map(Path::new), true).unwrap();
        let reference = std::env::var("AI_TEST_REFERENCE").ok().map(|s| Lyrics {
            text: vec![s],
            ..Default::default()
        });
        let result = run(&model, &pcm, &job, reference.as_ref()).unwrap();
        assert!(!result.synced.is_empty());
        assert!(result.synced.iter().any(|l| !l.words.is_empty()));
    }
}
