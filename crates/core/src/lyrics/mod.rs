//! Локальные тексты для настольного плеера. Тяжёлые операции вызываются в фоне.
mod ctc;
#[cfg(all(windows, not(feature = "cuda")))]
mod directml;
mod intro;
mod matching;
mod models;
mod pauses;
mod pcm;
mod phrases;
mod reference;
mod vocals;
mod wav2vec;
mod whisper;
#[cfg(feature = "cuda")]
mod worker;
pub use models::{download_models, model_status, remove_models};

use crate::{
    api::{Api, Lyrics},
    audio::{decode::Decoded, stream::Buf},
    config::{self, Config},
};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex, Weak,
    },
};

static STREAM: Mutex<Option<(String, Weak<Buf>)>> = Mutex::new(None);
static JOB: Mutex<()> = Mutex::new(());
static STATUS: Mutex<(String, String)> = Mutex::new((String::new(), String::new()));
static CURRENT: Mutex<String> = Mutex::new(String::new());
static SETTINGS: AtomicU64 = AtomicU64::new(0);
static TRACK: AtomicU64 = AtomicU64::new(0);

pub(crate) fn attach(id: &str, buf: &Arc<Buf>) {
    *STREAM.lock().unwrap() = Some((id.to_owned(), Arc::downgrade(buf)));
}
pub fn configure(_: &Config) {
    SETTINGS.fetch_add(1, Ordering::SeqCst);
}
pub fn current_track(id: &str) {
    let mut current = CURRENT.lock().unwrap();
    if current.as_str() != id {
        *current = id.into();
        TRACK.fetch_add(1, Ordering::SeqCst);
    }
}
pub fn gpu_supported() -> bool {
    cfg!(any(windows, feature = "cuda"))
}

/// Программа вызывает это перед инициализацией окна и проверкой единственного экземпляра.
pub fn run_cuda_worker_if_requested() -> bool {
    #[cfg(feature = "cuda")]
    {
        let mut args = std::env::args_os().skip(1);
        if args.next().is_some_and(|arg| arg == worker::ARGUMENT) {
            worker::entry(args.next().map(PathBuf::from));
            return true;
        }
    }
    false
}
pub fn status(id: &str) -> String {
    let s = STATUS.lock().unwrap();
    if s.0 == id {
        s.1.clone()
    } else {
        "В очереди".into()
    }
}
struct Job<'a> {
    id: &'a str,
    settings: u64,
    track: Option<u64>,
}
impl Job<'_> {
    fn cancelled(&self) -> bool {
        SETTINGS.load(Ordering::SeqCst) != self.settings
            || self
                .track
                .is_some_and(|t| TRACK.load(Ordering::SeqCst) != t)
    }
    fn check(&self) -> Result<(), String> {
        if self.cancelled() {
            Err("Распознавание отменено".into())
        } else {
            Ok(())
        }
    }
    fn report(&self, msg: String) {
        #[cfg(feature = "cuda")]
        worker::report(&msg);
        *STATUS.lock().unwrap() = (self.id.into(), msg);
    }
}
fn cache() -> PathBuf {
    config::cache_dir().join("ai-lyrics")
}
fn path(id: &str, cfg: &Config) -> PathBuf {
    versioned_path(id, cfg, "v7")
}

fn versioned_path(id: &str, cfg: &Config, version: &str) -> PathBuf {
    let backend = if cfg!(all(windows, not(feature = "cuda"))) && cfg.ai_lyrics_device != "cpu" {
        "directml"
    } else {
        "ggml"
    };
    let key = format!(
        "{version}/{backend}/{id}/{}/{}",
        cfg.ai_lyrics_quality, cfg.ai_lyrics_vocals
    );
    cache().join(format!("{:x}.json", Sha256::digest(key.as_bytes())))
}
pub fn cached(id: &str, cfg: &Config) -> bool {
    path(id, cfg).is_file()
        || ["v6", "v5"]
            .iter()
            .any(|v| versioned_path(id, cfg, v).is_file())
}
pub fn clear_cache() -> Result<(), String> {
    SETTINGS.fetch_add(1, Ordering::SeqCst);
    let _guard = JOB.lock().unwrap_or_else(|e| e.into_inner());
    match fs::remove_dir_all(cache()) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
        _ => Ok(()),
    }
}

fn audio(api: &Api, job: &Job) -> Result<Decoded, String> {
    let buf = STREAM
        .lock()
        .unwrap()
        .as_ref()
        .filter(|(id, _)| id == job.id)
        .and_then(|(_, b)| b.upgrade());
    let buf = if let Some(buf) = buf {
        buf
    } else {
        let link = api.mp3_url(job.id, 1)?;
        let response = api.open_from(&link.url, 0)?;
        let api = api.clone();
        Buf::download(response, move |from| api.open_from(&link.url, from))?
    };
    while !buf.done() {
        job.check()?;
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if let Some(e) = buf.error() {
        return Err(e);
    }
    Decoded::open(buf.reader())
}

fn samples(
    src: Decoded,
    job: &Job,
    vocal_model: Option<&std::path::Path>,
    gpu: bool,
) -> Result<Vec<f32>, String> {
    let (channels, rate) = if vocal_model.is_some() {
        (2, 44100)
    } else {
        (1, 16000)
    };
    let mut pcm = pcm::convert(src, channels, rate, || job.check())?;
    if let Some(model) = vocal_model {
        let mono = vocals::separate_vocals(
            &pcm,
            model,
            gpu,
            &mut |p, accelerated| {
                let device = if accelerated { "GPU" } else { "CPU" };
                job.report(format!("Выделение вокала · {device} · {:.0}%", 100. * p));
            },
            &|| job.cancelled(),
        )?;
        drop(pcm);
        let src = rodio::buffer::SamplesBuffer::new(1, 44100, mono);
        pcm = pcm::convert(src, 1, 16000, || job.check())?;
    }
    Ok(pcm)
}

pub fn recognize(api: &Api, id: &str, cfg: &Config, retry: bool) -> Result<Lyrics, String> {
    if !cfg.ai_lyrics_enabled {
        return Err("Распознавание выключено".into());
    }
    let job = Job {
        id,
        settings: SETTINGS.load(Ordering::SeqCst),
        track: (CURRENT.lock().unwrap().as_str() == id).then(|| TRACK.load(Ordering::SeqCst)),
    };
    let _guard = JOB.lock().unwrap_or_else(|e| e.into_inner());
    job.check()?;
    let file = path(id, cfg);
    let read = |path: &std::path::Path| {
        if retry {
            return None;
        }
        fs::read(path)
            .ok()
            .and_then(|b| serde_json::from_slice::<Lyrics>(&b).ok())
    };
    let save = |lyrics: &Lyrics| -> Result<(), String> {
        let bytes = serde_json::to_vec(lyrics).map_err(|e| e.to_string())?;
        let tmp = file.with_extension("part");
        fs::create_dir_all(cache())
            .and_then(|_| fs::write(&tmp, bytes))
            .and_then(|_| fs::rename(tmp, &file))
            .map_err(|e| e.to_string())
    };
    let mut result = if let Some(result) = read(&file) {
        result
    } else if let Some(mut old) = ["v6", "v5"]
        .iter()
        .find_map(|v| read(&versioned_path(id, cfg, v)))
    {
        // Reuse old audio alignment. Offline, keep the original cache usable.
        job.report("Сверка с текстом Яндекс Музыки".into());
        let known = api.lyrics(id);
        job.check()?;
        if let Ok(known) = known {
            if phrases::has_lines(&known) {
                reference::restore_layout(&mut old, &known);
            } else {
                phrases::arrange(&mut old, &[]);
            }
            let _ = save(&old);
        }
        old
    } else {
        job.report("Подготовка моделей".into());
        models::ensure(cfg, &|| job.cancelled())?;
        job.check()?;
        job.report("Подготовка аудио".into());
        let (tx, rx) = std::sync::mpsc::channel();
        let client = api.clone();
        let track_id = id.to_owned();
        std::thread::spawn(move || {
            let _ = tx.send(client.lyrics(&track_id).ok());
        });
        let src = audio(api, &job)?;
        let gpu = cfg.ai_lyrics_device != "cpu" && gpu_supported();
        let pcm = samples(
            src,
            &job,
            cfg.ai_lyrics_vocals.then(models::vocals_path).as_deref(),
            gpu,
        )?;
        job.check()?;
        #[cfg(all(windows, not(feature = "cuda")))]
        let mut encoder = if gpu {
            job.report("Подготовка Whisper · DirectML".into());
            match models::ensure_encoder(cfg, &|| job.cancelled())
                .and_then(|path| directml::Encoder::open(&path))
            {
                Ok(session) => Some(session),
                Err(error) => {
                    job.check()?;
                    config::log(format!(
                        "Whisper DirectML недоступен, используется CPU: {error}"
                    ));
                    None
                }
            }
        } else {
            None
        };
        job.check()?;
        let model = models::whisper_path(cfg);
        #[allow(unused_mut)]
        let mut decode = |audio: &[f32], hint: Option<&Lyrics>| {
            #[cfg(all(windows, not(feature = "cuda")))]
            if let Some(session) = encoder.as_mut() {
                job.report("Распознавание · Whisper DirectML".into());
                match session.run(|| whisper::run(&model, audio, false, &job, hint)) {
                    Ok(mut lyrics) => {
                        lyrics.source = lyrics.source.replacen("Whisper", "Whisper DirectML", 1);
                        return Ok(lyrics);
                    }
                    Err(error) => {
                        job.check()?;
                        config::log(format!("Whisper DirectML: {error}. Повтор на CPU"));
                        encoder = None;
                    }
                }
            }
            transcribe(&model, audio, gpu, &job, hint)
        };
        let mut reference = None;
        for _ in 0..100 {
            job.check()?;
            match rx.recv_timeout(std::time::Duration::from_millis(100)) {
                Ok(lyrics) => {
                    reference = lyrics;
                    break;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
        job.check()?;
        job.report("Распознавание".into());
        let mut result = with_intro(&pcm, cfg.ai_lyrics_vocals, |audio| {
            let skipped = (pcm.len() - audio.len()) as f32 / 16_000.;
            let mut hint = reference.clone();
            if let Some(lyrics) = &mut hint {
                for line in &mut lyrics.synced {
                    line.from = (line.from - skipped).max(0.);
                    line.to = line.to.map(|t| (t - skipped).max(0.));
                    for word in &mut line.words {
                        word.from = (word.from - skipped).max(0.);
                        word.to = word.to.map(|t| (t - skipped).max(0.));
                    }
                }
            }
            decode(audio, hint.as_ref())
        })?;
        job.check()?;
        if reference.is_none() {
            reference = rx.try_recv().ok().flatten();
        }
        if let Some(known) = &reference {
            job.report("Сверка с текстом Яндекс Музыки".into());
            if cfg.ai_lyrics_quality == "precise" {
                let gaps = reference::gaps(&result, known);
                for gap in gaps.into_iter().rev() {
                    job.check()?;
                    let range = (gap.from * 16000.) as usize..(gap.to * 16000.) as usize;
                    let Some(clip) = pcm.get(range) else { continue };
                    if clip
                        .chunks(320)
                        .filter(|frame| frame.iter().map(|s| s * s).sum::<f32>() > 0.003)
                        .take(10)
                        .count()
                        < 10
                    {
                        continue;
                    }
                    job.report("Повторное распознавание пропущенной строки".into());
                    let hint = Lyrics {
                        text: vec![gap.hint.clone()],
                        ..Default::default()
                    };
                    if let Ok(candidate) = decode(clip, Some(&hint)) {
                        reference::recover(&mut result, gap, candidate);
                    }
                    job.check()?;
                }
            }
            reference::refine(&mut result, known);
        }
        #[cfg(all(windows, not(feature = "cuda")))]
        drop(encoder);
        let mut cacheable = true;
        if cfg.ai_lyrics_quality == "precise" {
            if let Err(error) = wav2vec::refine(&mut result, &pcm, gpu, &job) {
                job.check()?;
                config::log(format!("Wav2Vec2: {error}"));
                // Retry transient download or device failures on the next request.
                cacheable = false;
            }
            job.check()?;
            if let Some(known) = &reference {
                reference::timing(&mut result, known);
            }
        }
        if !reference.as_ref().is_some_and(phrases::has_lines) {
            phrases::arrange(&mut result, &pcm);
        }
        if cacheable {
            save(&result)?;
        }
        result
    };
    if !cfg.ai_lyrics_word_sync {
        for line in &mut result.synced {
            line.words.clear();
        }
    }
    Ok(result)
}

// Whisper runs on a suffix. Reference timestamps, CTC and playback all use
// the original track clock, including after a CUDA fallback.
fn with_intro(
    pcm: &[f32],
    separated: bool,
    run: impl FnOnce(&[f32]) -> Result<Lyrics, String>,
) -> Result<Lyrics, String> {
    let skip = intro::trim_samples(pcm, separated);
    let offset = skip as f32 / 16_000.;
    let mut lyrics = run(&pcm[skip..])?;
    for line in &mut lyrics.synced {
        line.from += offset;
        line.to = line.to.map(|t| t + offset);
        for word in &mut line.words {
            word.from += offset;
            word.to = word.to.map(|t| t + offset);
        }
    }
    if let Some(line) = lyrics.synced.first_mut() {
        if let Some(word) = line.words.first() {
            line.from = line.from.max(word.from);
        }
    }
    Ok(lyrics)
}

fn transcribe(
    model: &std::path::Path,
    pcm: &[f32],
    _gpu: bool,
    job: &Job,
    reference: Option<&Lyrics>,
) -> Result<Lyrics, String> {
    #[cfg(feature = "cuda")]
    if _gpu {
        job.report("Загрузка Whisper · CUDA".into());
        match worker::run(model, pcm, job, reference) {
            Ok(mut result) => {
                result.source = result.source.replacen("Whisper", "Whisper CUDA", 1);
                return Ok(result);
            }
            Err(error) => {
                job.check()?;
                config::log(format!(
                    "Сбой CUDA Whisper, повторяем распознавание на CPU: {error}"
                ));
                job.report("Повторное распознавание на CPU".into());
            }
        }
    }
    whisper::run(model, pcm, false, job, reference)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intro_restores_absolute_word_and_line_times_once() {
        use crate::api::{SyncLine, SyncWord};
        let mut pcm = vec![0.; 9 * 16000];
        pcm.extend(vec![0.2; 16000]);
        let result = with_intro(&pcm, true, |audio| {
            assert_eq!(audio.len(), 16000 + 2880);
            let word = SyncWord {
                from: 0.18,
                to: Some(0.68),
                text: "Hi".into(),
            };
            let line = SyncLine {
                from: 0.,
                to: Some(1.),
                text: word.text.clone(),
                words: vec![word],
            };
            Ok(Lyrics {
                synced: vec![line],
                ..Default::default()
            })
        })
        .unwrap();
        let line = &result.synced[0];
        assert!((line.from - 9.).abs() < 0.001);
        assert_eq!(line.from, line.words[0].from);
        assert!((line.words[0].to.unwrap() - 9.5).abs() < 0.001);
        assert!((line.to.unwrap() - 9.82).abs() < 0.001);
    }

    #[test]
    fn cache_depends_on_audio_processing_not_display() {
        let mut cfg = Config::default();
        let base = path("42", &cfg);
        assert_ne!(base, versioned_path("42", &cfg, "v5"));
        cfg.ai_lyrics_word_sync = false;
        assert_eq!(base, path("42", &cfg));
        assert_ne!(base, path("43", &cfg));
        cfg.ai_lyrics_vocals = false;
        assert_ne!(base, path("42", &cfg));
        cfg.ai_lyrics_vocals = true;
        cfg.ai_lyrics_quality = "fast".into();
        assert_ne!(base, path("42", &cfg));
        assert_eq!(path("../track", &cfg).parent(), Some(cache().as_path()));
    }

    #[test]
    fn cancelled_jobs_stop_before_loading_models() {
        let job = Job {
            id: "old",
            settings: SETTINGS.load(Ordering::SeqCst).wrapping_sub(1),
            track: None,
        };
        assert!(job.check().is_err());
    }
}
