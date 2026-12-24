use super::{ctc, models, vocals, Job};
use crate::api::Lyrics;
use ort::{session::Session, value::Tensor};
use std::path::Path;

// IDs from the vocab.json files at the pinned ONNX revisions in models.rs.
fn vocabulary(ru: bool) -> Vec<String> {
    let symbols = if ru {
        "|-ёабвгдежзийклмнопрстуфхцчшщъыьэюя"
    } else {
        "|ETAONIHSRDLUMWCFGYPBVK'XJQZ"
    };
    let mut vocab = vec![String::new(); 4];
    vocab.extend(symbols.chars().map(|c| c.to_string()));
    vocab
}

fn infer(session: &mut Session, pcm: &[f32], width: usize) -> Result<Vec<f32>, String> {
    let n = pcm.len();
    let mean = pcm.iter().sum::<f32>() / n as f32;
    let variance = pcm.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n as f32;
    let scale = (variance + 1e-7).sqrt().recip();
    let values = pcm.iter().map(|x| (x - mean) * scale).collect::<Vec<_>>();
    let input = Tensor::from_array(([1, n], values)).map_err(|e| e.to_string())?;
    let out = if session
        .inputs
        .iter()
        .any(|input| input.name == "attention_mask")
    {
        let mask = Tensor::from_array(([1, n], vec![1i64; n])).map_err(|e| e.to_string())?;
        session.run(ort::inputs!["input_values"=>input,"attention_mask"=>mask])
    } else {
        session.run(ort::inputs![input])
    }
    .map_err(|e| e.to_string())?;
    let (shape, data) = out[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| e.to_string())?;
    if shape.len() != 3
        || shape[0] != 1
        || shape[2] != width as i64
        || !data.iter().all(|x| x.is_finite())
    {
        return Err(format!("Wav2Vec2: неверный выход {shape:?}"));
    }
    Ok(data.to_vec())
}

fn emissions(
    session: &mut Session,
    pcm: &[f32],
    width: usize,
    job: &Job,
) -> Result<Vec<f32>, String> {
    // 400-sample receptive field, 320-sample stride. Trim overlapping
    // context on the frame grid so chunk boundaries never accumulate drift.
    const STEP: usize = 320;
    const CHUNK: usize = 600;
    const CONTEXT: usize = 50;
    let frames = pcm.len().saturating_sub(80) / STEP;
    let mut result = Vec::with_capacity(frames * width);
    for start in (0..frames).step_by(CHUNK) {
        job.check()?;
        let end = (start + CHUNK).min(frames);
        let left = start.saturating_sub(CONTEXT);
        let right = (end + CONTEXT).min(frames);
        let data = infer(session, &pcm[left * STEP..right * STEP + 80], width)?;
        if data.len() != (right - left) * width {
            return Err("Wav2Vec2: неверная частота кадров".into());
        }
        result.extend_from_slice(&data[(start - left) * width..(end - left) * width]);
    }
    Ok(result)
}

pub(super) fn align_track(
    lyrics: &mut Lyrics,
    pcm: &[f32],
    gpu: bool,
    job: &Job,
    lang: &str,
    path: &Path,
) -> Result<usize, String> {
    let vocab = match lang {
        "ru" => vocabulary(true),
        "en" => vocabulary(false),
        _ => return Ok(0),
    };
    let mut session = vocals::create_session(path, gpu)?;
    let mut count = 0;
    let mut start = 0;
    while start < lyrics.synced.len() {
        job.check()?;
        let device = if gpu { "DirectML" } else { "CPU" };
        job.report(format!(
            "Уточнение таймкодов · {device} · {}%",
            100 * start / lyrics.synced.len()
        ));
        // Bound memory and allow cancellation during long tracks.
        let first = &lyrics.synced[start];
        let limit = first.from + 60.;
        let end = start
            + 1
            + lyrics.synced[start + 1..]
                .iter()
                .take_while(|l| l.to.unwrap_or(l.from) <= limit)
                .count();
        let last = &lyrics.synced[end - 1];
        let left = if start == 0 {
            0.
        } else {
            lyrics.synced[start - 1].to.unwrap_or(0.)
        };
        let right = lyrics
            .synced
            .get(end)
            .map_or(pcm.len() as f32 / 16000., |l| l.from);
        let from = ((first.from - 1.).max(left) * 16000.).ceil() as usize;
        let to = ((last.to.unwrap_or(last.from) + 1.).min(right) * 16000.) as usize;
        if let Some(samples) = pcm
            .get(from..to.min(pcm.len()))
            .filter(|s| s.len() >= 1600 && s.len() <= 16000 * 65)
        {
            let logits = emissions(&mut session, samples, vocab.len(), job)?;
            let duration = (logits.len() / vocab.len()) as f32 * 0.02;
            count += ctc::align(
                &mut lyrics.synced[start..end],
                &logits,
                &vocab,
                0,
                from as f32 / 16000.,
                duration,
            );
        }
        start = end;
    }
    Ok(count)
}

pub(super) fn refine(lyrics: &mut Lyrics, pcm: &[f32], gpu: bool, job: &Job) -> Result<(), String> {
    let lang = match lyrics.source.split_whitespace().last() {
        Some("ru") => "ru",
        Some("en") => "en",
        _ => return Ok(()),
    };
    job.report(format!("Подготовка Wav2Vec2 · {lang}"));
    let path = models::ensure_alignment(lang, &|| job.cancelled())?;
    let mut candidate = lyrics.clone();
    let aligned = align_track(&mut candidate, pcm, gpu, job, lang, &path).or_else(|error| {
        job.check()?;
        if !gpu {
            return Err(error);
        }
        crate::config::log(format!("Wav2Vec2 продолжит на CPU: {error}"));
        candidate = lyrics.clone();
        align_track(&mut candidate, pcm, false, job, lang, &path)
    })?;
    job.check()?;
    if aligned > 0 {
        candidate.source.push_str(" · Wav2Vec2");
        *lyrics = candidate;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_alphabet_indices() {
        let en = vocabulary(false);
        let ru = vocabulary(true);
        assert_eq!((en.len(), ru.len()), (32, 39));
        assert_eq!((&*en[7], &*en[27], &*en[31]), ("A", "'", "Z"));
        assert_eq!((&*ru[6], &*ru[12], &*ru[38]), ("ё", "е", "я"));
    }

    #[test]
    fn unsupported_language_keeps_whisper_timing() {
        let job = Job {
            id: "unsupported",
            settings: 0,
            track: None,
        };
        for lang in ["fr", "zh"] {
            let mut lyrics = Lyrics {
                source: format!("Whisper · {lang}"),
                ..Default::default()
            };
            refine(&mut lyrics, &[], false, &job).unwrap();
            assert_eq!(lyrics.source, format!("Whisper · {lang}"));
        }
    }
}
