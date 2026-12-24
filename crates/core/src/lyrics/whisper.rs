use super::Job;
use crate::api::{Lyrics, SyncLine, SyncWord};
use std::{ffi::c_void, path::Path};
use whisper_rs::{
    DtwMode, DtwModelPreset, DtwParameters, FullParams, SamplingStrategy, WhisperContext,
    WhisperContextParameters, WhisperState, WhisperSysContext, WhisperSysState,
};

const SAMPLE_RATE: usize = 16_000;
const CHUNK: usize = 24 * SAMPLE_RATE;
const OVERLAP: usize = 3 * SAMPLE_RATE;

struct Progress<'a, 'b> {
    job: &'a Job<'b>,
    start: usize,
    len: usize,
    total: usize,
}

// Both callbacks borrow the progress only during the synchronous full() call.
unsafe extern "C" fn abort(data: *mut c_void) -> bool {
    unsafe { &*data.cast::<Progress>() }.job.cancelled()
}
unsafe extern "C" fn progress(
    _: *mut WhisperSysContext,
    _: *mut WhisperSysState,
    p: i32,
    data: *mut c_void,
) {
    let state = unsafe { &*data.cast::<Progress>() };
    let p = (state.start + state.len * p.clamp(0, 100) as usize / 100) * 100 / state.total.max(1);
    #[cfg(all(windows, not(feature = "cuda")))]
    if super::directml::active() {
        state.job.report(format!("Whisper · DirectML + CPU · {p}%"));
        return;
    }
    state.job.report(format!("Распознавание · {p}%"));
}

pub(super) fn run(
    model: &Path,
    pcm: &[f32],
    gpu: bool,
    job: &Job,
    reference: Option<&Lyrics>,
) -> Result<Lyrics, String> {
    if pcm.len() < 1600 || !pcm.iter().any(|s| s.abs() > 0.001) {
        return Err("Вокал не найден".into());
    }
    let mut options = WhisperContextParameters::default();
    let name = model.file_name().unwrap_or_default().to_string_lossy();
    let model_preset = if name.contains("base") {
        DtwModelPreset::Base
    } else if name.contains("small") {
        DtwModelPreset::Small
    } else {
        DtwModelPreset::LargeV3Turbo
    };
    options
        .use_gpu(gpu)
        .flash_attn(false)
        .dtw_parameters(DtwParameters {
            mode: DtwMode::ModelPreset { model_preset },
            dtw_mem_size: 256 * 1024 * 1024,
        });
    let ctx =
        WhisperContext::new_with_params(model, options).map_err(|e| format!("Whisper: {e}"))?;
    let prompt = reference.map(super::reference::prompt).unwrap_or_default();
    if let Some(reference) = reference {
        if pcm.len() > CHUNK + 2 * OVERLAP && !prompt.is_empty() {
            match run_chunks(&ctx, pcm, job, reference) {
                Ok(result) if !result.synced.is_empty() => return Ok(result),
                _ => job.check()?,
            }
        }
    }
    let mut state = ctx.create_state().map_err(|e| e.to_string())?;
    let result = run_window(&ctx, &mut state, pcm, job, &prompt, 0, pcm.len())?;
    if result.synced.is_empty() {
        return Err("Не удалось распознать вокал".into());
    }
    Ok(result)
}

fn run_window(
    ctx: &WhisperContext,
    state: &mut WhisperState,
    pcm: &[f32],
    job: &Job,
    prompt: &str,
    start: usize,
    total: usize,
) -> Result<Lyrics, String> {
    let prefix: String = prompt.chars().take(2048).collect();
    let mut hints = if prefix.is_empty() {
        Vec::new()
    } else {
        ctx.tokenize(&prefix, prefix.len() + 1).unwrap_or_default()
    };
    // Оставляем место для распознаваемой фразы в контексте декодера.
    hints.truncate(160);
    while !hints.is_empty()
        && std::str::from_utf8(
            &hints
                .iter()
                .filter_map(|id| ctx.token_to_bytes(*id).ok())
                .flatten()
                .copied()
                .collect::<Vec<_>>(),
        )
        .is_err()
    {
        hints.pop();
    }
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    if !hints.is_empty() {
        params.set_tokens(&hints);
    }
    params.set_n_threads(std::thread::available_parallelism().map_or(2, |n| n.get().min(6) as i32));
    params.set_language(None);
    // The default one-second initial timestamp cap is too short for music.
    params.set_max_initial_ts(0.);
    // Не повторять декодирование инструментальных пауз со случайными вариантами текста.
    params.set_temperature_inc(0.);
    params.set_no_context(true);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    params.set_token_timestamps(true);
    params.set_max_len(65);
    params.set_split_on_word(true);
    params.set_suppress_nst(true);
    let progress_state = Progress {
        job,
        start,
        len: pcm.len(),
        total,
    };
    let data = std::ptr::from_ref(&progress_state).cast_mut().cast();
    // SAFETY: Progress is read-only and lives until full returns, including worker joins.
    unsafe {
        params.set_abort_callback(Some(abort));
        params.set_abort_callback_user_data(data);
        params.set_progress_callback(Some(progress));
        params.set_progress_callback_user_data(data);
    }
    let inference = state.full(params, pcm);
    job.check()?;
    inference.map_err(|e| format!("Whisper: {e}"))?;
    let lang = whisper_rs::get_lang_str(state.full_lang_id_from_state()).unwrap_or("?");
    let mut result = Lyrics {
        source: format!("Whisper · {lang}"),
        ..Default::default()
    };
    let duration = pcm.len() as f32 / 16000.;
    for segment in state.as_iter() {
        let from = (segment.start_timestamp() as f32 / 100.).max(0.);
        let end = (segment.end_timestamp() as f32 / 100.).min(duration);
        let text = segment
            .to_str_lossy()
            .map_err(|e| e.to_string())?
            .trim()
            .to_owned();
        if text.is_empty() || from >= end || segment.no_speech_probability() > 0.8 {
            continue;
        }
        let tokens = (0..segment.n_tokens()).filter_map(|i| {
            let token = segment.get_token(i)?;
            if token.token_id() >= ctx.token_eot() {
                return None;
            }
            let data = token.token_data();
            Some((
                token.to_bytes().ok()?.to_vec(),
                data.t0 as f32 / 100.,
                data.t1 as f32 / 100.,
                data.t_dtw as f32 / 100.,
            ))
        });
        let mut words = aligned_words(tokens.collect(), from, end);
        if words.iter().map(|w| w.text.as_str()).collect::<String>() != text {
            words.clear();
        }
        result.text.push(text.clone());
        result.synced.push(SyncLine {
            from,
            to: Some(end),
            text,
            words,
        });
    }
    Ok(result)
}

struct PromptWord<'a> {
    text: &'a str,
    key: String,
    time: f32,
}

struct PromptSchedule<'a> {
    words: Vec<PromptWord<'a>>,
    timed: bool,
    offset: f32,
}

impl<'a> PromptSchedule<'a> {
    fn new(reference: &'a Lyrics, duration: f32) -> Self {
        let timed = reference
            .synced
            .iter()
            .any(|line| !line.text.trim().is_empty());
        let mut words = Vec::new();
        if timed {
            for (index, line) in reference.synced.iter().enumerate() {
                if !line.from.is_finite() {
                    continue;
                }
                let from = line.from.clamp(0., duration);
                let to = line
                    .to
                    .or_else(|| reference.synced.get(index + 1).map(|l| l.from))
                    .unwrap_or(duration)
                    .clamp(from, duration);
                let pieces: Vec<_> = line.text.split_whitespace().collect();
                for (i, text) in pieces.iter().enumerate() {
                    let interpolated = from
                        + (to - from).min(pieces.len() as f32 * 1.5) * (i as f32 + 0.5)
                            / pieces.len() as f32;
                    let time = line
                        .words
                        .get(i)
                        .filter(|w| super::matching::key(&w.text) == super::matching::key(text))
                        .map(|w| w.from.clamp(0., duration))
                        .filter(|t| t.is_finite())
                        .unwrap_or(interpolated);
                    words.push(PromptWord {
                        text,
                        key: super::matching::key(text),
                        time,
                    });
                }
            }
            // Keep a stable temporal order, including duplicate timestamps.
            words.sort_by(|a, b| a.time.total_cmp(&b.time));
        } else {
            let pieces: Vec<_> = reference
                .text
                .iter()
                .flat_map(|line| line.split_whitespace())
                .collect();
            for (i, text) in pieces.iter().enumerate() {
                let time = duration * (i as f32 + 0.5) / pieces.len() as f32;
                words.push(PromptWord {
                    text,
                    key: super::matching::key(text),
                    time,
                });
            }
        }
        Self {
            words,
            timed,
            offset: 0.,
        }
    }

    fn prompt(&self, from: f32, to: f32) -> String {
        // Explicit LRC timestamps or an estimate from the full lyric text
        // determine the local prompt. The extra context covers nearby words.
        let padding = if self.timed { 1. } else { 4. };
        let start = self
            .words
            .partition_point(|w| w.time < (from + self.offset - padding));
        let end = self
            .words
            .partition_point(|w| w.time <= (to + self.offset + padding));
        self.words[start..end]
            .iter()
            .map(|w| w.text)
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn observe(&mut self, lines: &[SyncLine], duration: f32) {
        if self.timed {
            return;
        }
        // Four or more consecutive exact words are a useful anchor only
        // when the phrase occurs once in the complete reference.
        let heard: Vec<_> = lines
            .iter()
            .rev()
            .take(4)
            .rev()
            .flat_map(|line| line.words.iter())
            .flat_map(|word| {
                word.text
                    .split_whitespace()
                    .map(move |text| (super::matching::key(text), word.from))
            })
            .filter(|(key, _)| !key.is_empty())
            .collect();
        let count = heard.len().min(6);
        if count < 4 || self.words.len() < count {
            return;
        }
        let phrase = &heard[heard.len() - count..];
        let mut candidates = self.words.windows(count).filter(|window| {
            window
                .iter()
                .zip(phrase)
                .all(|(known, (actual, _))| known.key == *actual)
        });
        let Some(window) = candidates.next() else {
            return;
        };
        if candidates.next().is_some() {
            return;
        }
        let observed = window[count - 1].time - phrase[count - 1].1;
        if observed.is_finite() && observed.abs() <= duration / 3. {
            self.offset = observed;
        }
    }
}

fn run_chunks(
    ctx: &WhisperContext,
    pcm: &[f32],
    job: &Job,
    reference: &Lyrics,
) -> Result<Lyrics, String> {
    let duration = pcm.len() as f32 / SAMPLE_RATE as f32;
    let mut schedule = PromptSchedule::new(reference, duration);
    let mut result = Lyrics::default();
    let mut source_counts = std::collections::HashMap::<String, usize>::new();
    // full() resets results, timestamps, prompts (no_context), and KV cache.
    // Reuse the model's GPU/CPU compute buffers across successful windows.
    let mut state = ctx.create_state().map_err(|e| e.to_string())?;
    for start in (0..pcm.len()).step_by(CHUNK) {
        job.check()?;
        let end = (start + CHUNK).min(pcm.len());
        let left = start.saturating_sub(OVERLAP);
        let right = (end + OVERLAP).min(pcm.len());
        let audio = &pcm[left..right];
        if audio.len() < 1600 || !audio.iter().any(|s| s.abs() > 0.001) {
            continue;
        }
        let seconds = |s: usize| s as f32 / SAMPLE_RATE as f32;
        let prompt = schedule.prompt(seconds(left), seconds(right));
        let chunk = run_window(ctx, &mut state, audio, job, &prompt, left, pcm.len())?;
        let before = result.synced.len();
        for line in chunk.synced {
            if let Some(line) = take_owned(line, seconds(left), seconds(start), seconds(end)) {
                append_line(&mut result.synced, line);
            }
        }
        let accepted = &result.synced[before..];
        *source_counts.entry(chunk.source).or_default() += accepted
            .iter()
            .map(|line| line.text.split_whitespace().count())
            .sum::<usize>();
        schedule.observe(accepted, duration);
    }
    job.check()?;
    result.source = source_counts
        .into_iter()
        .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        .map(|(source, _)| source)
        .unwrap_or_default();
    result.text = result.synced.iter().map(|line| line.text.clone()).collect();
    Ok(result)
}

// Each window owns words whose temporal midpoint is in its central region.
// The left and right context are decoded solely to avoid clipped words.
fn take_owned(mut line: SyncLine, offset: f32, start: f32, end: f32) -> Option<SyncLine> {
    line.from += offset;
    let line_end = line.to? + offset;
    line.to = Some(line_end);
    if line.words.is_empty() {
        let midpoint = (line.from + line_end) * 0.5;
        if midpoint < start || midpoint >= end {
            return None;
        }
        line.from = line.from.max(start);
        line.to = Some(line_end.min(end));
        return Some(line);
    }
    for word in &mut line.words {
        word.from += offset;
        word.to = word.to.map(|t| t + offset);
    }
    line.words.retain(|word| {
        let midpoint = (word.from + word.to.unwrap_or(word.from)) * 0.5;
        midpoint >= start && midpoint < end
    });
    rebuild_line(&mut line).then_some(line)
}

fn rebuild_line(line: &mut SyncLine) -> bool {
    let Some(first) = line.words.first_mut() else {
        return false;
    };
    line.from = first.from;
    first.text = first.text.trim_start().to_string();
    line.to = line.words.last().and_then(|word| word.to);
    line.text = line.words.iter().map(|word| word.text.as_str()).collect();
    !line.text.is_empty()
}

fn append_line(out: &mut Vec<SyncLine>, mut line: SyncLine) {
    if let Some(previous) = out.last_mut() {
        // A word near a window boundary can move just across the midpoint
        // between the two independent decodes. Deduplicate close onsets
        // only if their text agrees and their intervals actually overlap.
        if let (Some(last), Some(first)) = (previous.words.last(), line.words.first()) {
            if last.to.is_some_and(|to| to > first.from)
                && (last.from - first.from).abs() < 0.25
                && super::matching::key(&last.text) == super::matching::key(&first.text)
            {
                line.words.remove(0);
                if !rebuild_line(&mut line) {
                    return;
                }
            }
        }
        if previous.to.is_some_and(|to| to > line.from) {
            // Keep the intervals disjoint. If overlap is small, divide
            // it between the neighboring words so neither is lost.
            if let (Some(last), Some(first)) = (previous.words.last_mut(), line.words.first_mut()) {
                if let (Some(last_end), Some(first_end)) = (last.to, first.to) {
                    let boundary = (last_end + first.from) * 0.5;
                    if boundary > last.from && boundary < first_end {
                        last.to = Some(boundary);
                        previous.to = Some(boundary);
                        first.from = boundary;
                        line.from = boundary;
                    } else {
                        return;
                    }
                }
            } else {
                let boundary = line.from.max(previous.from);
                if boundary <= previous.from {
                    return;
                }
                if let Some(last) = previous.words.last_mut() {
                    if boundary > last.from {
                        last.to = Some(boundary);
                    } else {
                        return;
                    }
                }
                previous.to = Some(boundary);
            }
        }
    }
    out.push(line);
}

// DTW даёт начало токена в секундах от начала записи. Если выравнивание
// вышло за строку или потеряло порядок, сохраняем штатные метки Whisper.
fn aligned_words(tokens: Vec<(Vec<u8>, f32, f32, f32)>, from: f32, end: f32) -> Vec<SyncWord> {
    let valid = tokens.iter().all(|t| t.3 >= from - 0.3 && t.3 <= end + 0.3)
        && tokens.windows(2).all(|t| t[0].3 <= t[1].3)
        && tokens.windows(2).any(|t| t[0].3 < t[1].3);
    if valid {
        let aligned = words(
            tokens.iter().enumerate().map(|(i, t)| {
                (
                    t.0.clone(),
                    t.3,
                    tokens.get(i + 1).map_or(end, |next| next.3),
                )
            }),
            from,
            end,
        );
        if !aligned.is_empty() {
            return aligned;
        }
    }
    words(
        tokens
            .into_iter()
            .map(|(bytes, start, stop, _)| (bytes, start, stop)),
        from,
        end,
    )
}

// Byte-level BPE can split a single UTF-8 character between two tokens.
fn words(tokens: impl Iterator<Item = (Vec<u8>, f32, f32)>, from: f32, end: f32) -> Vec<SyncWord> {
    let mut groups: Vec<(Vec<u8>, f32, f32)> = Vec::new();
    for (bytes, t0, t1) in tokens {
        // В китайском и японском тексте между словами часто нет пробелов.
        // Сохраняем границы токенов, не разрывая многобайтный символ.
        let cjk = bytes
            .first()
            .is_some_and(|b| matches!(b, 0xe3..=0xe9 | 0xf0))
            && groups
                .last()
                .is_some_and(|g| std::str::from_utf8(&g.0).is_ok());
        if groups.is_empty() || cjk || bytes.first().is_some_and(u8::is_ascii_whitespace) {
            groups.push((bytes, t0, t1));
        } else if let Some(last) = groups.last_mut() {
            last.0.extend(bytes);
            last.2 = t1;
        }
    }
    let mut out: Vec<SyncWord> = Vec::new();
    let mut start = from;
    let mut prefix = String::new();
    for (bytes, t0, t1) in groups {
        let Ok(text) = String::from_utf8(bytes) else {
            return vec![];
        };
        let text = if out.is_empty() && prefix.is_empty() {
            text.trim_start().to_owned()
        } else {
            text
        };
        if text.is_empty() {
            continue;
        }
        let at = t0.clamp(start, end);
        let to = t1.clamp(at, end);
        if to <= at {
            if let Some(last) = out.last_mut() {
                last.text.push_str(&text);
            } else {
                prefix.push_str(&text);
            }
            continue;
        }
        let (at, text) = if prefix.is_empty() {
            (at, text)
        } else {
            prefix.push_str(&text);
            (from, std::mem::take(&mut prefix))
        };
        out.push(SyncWord {
            from: at,
            to: Some(to),
            text,
        });
        start = to;
    }
    if let Some(last) = out.last_mut() {
        last.text.truncate(last.text.trim_end().len());
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    fn timed_line(start: f32, words: &[&str]) -> SyncLine {
        let words: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(i, text)| SyncWord {
                from: start + i as f32,
                to: Some(start + i as f32 + 1.),
                text: if i == 0 {
                    text.to_string()
                } else {
                    format!(" {text}")
                },
            })
            .collect();
        SyncLine {
            from: start,
            to: words.last().and_then(|word| word.to),
            text: words.iter().map(|word| word.text.as_str()).collect(),
            words,
        }
    }

    #[test]
    fn lrc_prompt_uses_local_words_with_their_dates() {
        let reference = Lyrics {
            synced: vec![
                timed_line(2., &["beginning", "verse"]),
                timed_line(40., &["later", "chorus"]),
                timed_line(80., &["final", "phrase"]),
            ],
            ..Default::default()
        };
        let schedule = PromptSchedule::new(&reference, 90.);
        assert_eq!(schedule.prompt(30., 60.), "later chorus");
        assert_eq!(schedule.prompt(75., 85.), "final phrase");
    }

    #[test]
    fn plain_prompt_reanchors_to_unique_observed_words() {
        let reference = Lyrics {
            text: vec!["one two three four five six seven eight nine ten eleven twelve".into()],
            ..Default::default()
        };
        let mut schedule = PromptSchedule::new(&reference, 120.);
        schedule.observe(&[timed_line(30., &["three", "four", "five", "six"])], 120.);
        assert!(schedule.offset > 20.);
        let prompt = schedule.prompt(40., 60.);
        assert!(!prompt.contains("one"));
        assert!(prompt.contains("seven"));
    }

    #[test]
    fn overlap_ownership_keeps_words_once_with_absolute_times() {
        let first = timed_line(22., &["a", "b", "c", "d"]);
        let second = timed_line(1., &["a", "b", "c", "d"]);
        let left = take_owned(first, 0., 0., 24.).unwrap();
        let right = take_owned(second, 21., 24., 48.).unwrap();
        let mut out = Vec::new();
        append_line(&mut out, left);
        append_line(&mut out, right);
        assert_eq!(
            out.iter()
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>(),
            ["a b", "c d"]
        );
        assert_eq!(out[0].to, Some(24.));
        assert_eq!(out[1].words[0].from, 24.);
    }

    #[test]
    fn boundary_deduplicates_a_shifted_word_but_keeps_following_word() {
        let first = timed_line(22.9, &["a", "b"]);
        let second = timed_line(2.99, &["b", "c"]);
        let mut out = Vec::new();
        append_line(&mut out, first);
        append_line(&mut out, take_owned(second, 21., 24., 48.).unwrap());
        assert_eq!(
            out.iter()
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>(),
            ["a b", "c"]
        );
        assert!(out[0].to.unwrap() <= out[1].from);
    }

    #[test]
    fn dtw_tracks_onsets_and_falls_back_for_inverted_times() {
        let tokens = |a, b| {
            vec![
                (b" One".to_vec(), 1., 1.5, a),
                (b" two".to_vec(), 1.5, 2., b),
            ]
        };
        let w = aligned_words(tokens(1.1, 1.7), 1., 2.);
        assert_eq!(w[0].to, Some(1.7));
        assert_eq!(w[1].from, 1.7);
        assert_eq!(aligned_words(tokens(1.7, 1.1), 1., 2.)[1].from, 1.5);
    }
    #[test]
    fn merges_untimed_prefix_without_losing_the_line() {
        let input = [
            (" И".as_bytes().to_vec(), 0., 0.),
            (" снова".as_bytes().to_vec(), 0.1, 0.5),
            (" здесь ".as_bytes().to_vec(), 0.5, 1.),
        ];
        let parts = words(input.into_iter(), 0., 1.);
        assert_eq!(parts[0].text, "И снова");
        assert_eq!(parts[1].text, " здесь");
        assert_eq!(parts[0].from, 0.);
    }
    #[test]
    fn keeps_timed_cjk_tokens_without_spaces() {
        let input = [
            ("你好".as_bytes().to_vec(), 0., 0.4),
            (vec![0xe4, 0xb8], 0.4, 0.5),
            (vec![0x96], 0.5, 0.6),
            ("界".as_bytes().to_vec(), 0.6, 0.8),
        ];
        let parts = words(input.into_iter(), 0., 0.8);
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[1].text, "世");
        assert_eq!(parts[1].from, 0.4);
    }
    #[test]
    fn joins_multibyte_tokens() {
        let input = [
            (vec![32, 208], 0., 0.1),
            (vec![175], 0.1, 0.2),
            (" здесь".as_bytes().to_vec(), 0.2, 0.5),
        ];
        let w = words(input.into_iter(), 0., 0.5);
        assert_eq!(w[0].text, "Я");
        assert_eq!(w[1].text, " здесь");
        assert_eq!(w[0].to, Some(w[1].from));
    }
    #[test]
    #[ignore = "requires a recording of an identical phrase repeated AI_TEST_REPEATS times"]
    fn repeated_reference_audio() {
        use super::super::reference;
        let job = Job {
            id: "repeats",
            settings: super::super::SETTINGS.load(std::sync::atomic::Ordering::SeqCst),
            track: None,
        };
        let audio = std::env::var_os("AI_TEST_AUDIO").unwrap();
        let model = std::env::var_os("AI_TEST_WHISPER").unwrap();
        let phrase = std::env::var("AI_TEST_REFERENCE").unwrap();
        let n: usize = std::env::var("AI_TEST_REPEATS").unwrap().parse().unwrap();
        let src = crate::audio::decode::Decoded::open(std::fs::File::open(audio).unwrap()).unwrap();
        let pcm = super::super::samples(src, &job, None, false).unwrap();
        let period = pcm.len() as f32 / SAMPLE_RATE as f32 / n as f32;
        let known = Lyrics {
            synced: (0..n)
                .map(|i| SyncLine {
                    from: i as f32 * period,
                    to: Some((i + 1) as f32 * period),
                    text: phrase.clone(),
                    words: Vec::new(),
                })
                .collect(),
            ..Default::default()
        };
        #[cfg(all(windows, not(feature = "cuda")))]
        let mut encoder = std::env::var_os("AI_TEST_ENCODER")
            .map(|path| super::super::directml::Encoder::open(Path::new(&path)).unwrap());
        #[allow(unused_mut)]
        let mut decode = |audio: &[f32], hint: &Lyrics| {
            let infer = || run(Path::new(&model), audio, false, &job, Some(hint));
            #[cfg(all(windows, not(feature = "cuda")))]
            if let Some(session) = encoder.as_mut() {
                return session.run(infer);
            }
            infer()
        };
        let mut result = decode(&pcm, &known).unwrap();
        let count = |lyrics: &Lyrics| {
            lyrics
                .synced
                .iter()
                .flat_map(|l| l.text.split_whitespace())
                .filter(|w| {
                    super::super::matching::key(w)
                        == super::super::matching::key(phrase.split_whitespace().last().unwrap())
                })
                .count()
        };
        let before = count(&result);
        let gaps = reference::gaps(&result, &known);
        eprintln!("initial repeats={before}, retry windows={}", gaps.len());
        for gap in gaps.into_iter().rev() {
            let start = (gap.from * SAMPLE_RATE as f32) as usize;
            let end = ((gap.to * SAMPLE_RATE as f32) as usize).min(pcm.len());
            let hint = Lyrics {
                text: vec![gap.hint.clone()],
                ..Default::default()
            };
            if let Ok(candidate) = decode(&pcm[start..end], &hint) {
                reference::recover(&mut result, gap, candidate);
            }
        }
        reference::refine(&mut result, &known);
        eprintln!("final repeats={} expected={n}", count(&result));
        assert!(count(&result) >= before && count(&result) > 0);
        assert!(result
            .synced
            .windows(2)
            .all(|p| p[0].to.unwrap() <= p[1].from));
    }

    #[test]
    #[ignore = "requires local models and audio supplied via environment"]
    fn local_audio() {
        let job = Job {
            id: "test",
            settings: super::super::SETTINGS.load(std::sync::atomic::Ordering::SeqCst),
            track: None,
        };
        let path = std::env::var_os("AI_TEST_AUDIO").unwrap();
        let model = std::env::var_os("AI_TEST_WHISPER").unwrap();
        let vocal = std::env::var_os("AI_TEST_VOCALS");
        let src = crate::audio::decode::Decoded::open(std::fs::File::open(path).unwrap()).unwrap();
        let start = std::time::Instant::now();
        let gpu = std::env::var_os("AI_TEST_CPU").is_none();
        let pcm = super::super::samples(src, &job, vocal.as_deref().map(Path::new), gpu).unwrap();
        eprintln!("separator: {}", super::super::status("test"));
        let split = start.elapsed();
        let reference = std::env::var("AI_TEST_REFERENCE").ok().map(|text| Lyrics {
            text: vec![text],
            ..Default::default()
        });
        let mut lyrics = super::super::with_intro(&pcm, vocal.is_some(), |audio| {
            run(
                Path::new(&model),
                audio,
                gpu && cfg!(feature = "cuda"),
                &job,
                reference.as_ref(),
            )
        })
        .unwrap();
        eprintln!(
            "first line={} first word={:?}",
            lyrics.synced[0].from,
            lyrics.synced[0].words.first().map(|w| w.from)
        );
        if let Some(reference) = reference {
            super::super::reference::refine(&mut lyrics, &reference);
            let expected = reference.text[0].to_lowercase();
            let heard = lyrics.text.join(" ").to_lowercase();
            assert!(
                heard.contains(&expected),
                "Распознанная фраза отличается от ожидаемой"
            );
        }
        if let Some(path) = std::env::var_os("AI_TEST_ALIGNMENT") {
            let lang = lyrics.source.split_whitespace().last().unwrap().to_owned();
            let count = super::super::wav2vec::align_track(
                &mut lyrics,
                &pcm,
                gpu,
                &job,
                &lang,
                Path::new(&path),
            )
            .unwrap();
            eprintln!("CTC aligned {count}/{}", lyrics.synced.len());
            if std::env::var_os("AI_TEST_FIRST_WORD").is_none() {
                assert!(count > 0);
            }
        }
        // Intro regression also covers the fallback when CTC rejects a line.
        if let Ok(expected) = std::env::var("AI_TEST_FIRST_WORD") {
            let expected: f32 = expected.parse().unwrap();
            let first = &lyrics.synced[0];
            eprintln!("final line={} word={}", first.from, first.words[0].from);
            assert!((first.from - expected).abs() < 0.2);
            assert!((first.words[0].from - expected).abs() < 0.2);
        }
        for line in &lyrics.synced {
            assert!(line
                .words
                .windows(2)
                .all(|pair| pair[0].to.unwrap() <= pair[1].from));
            assert!(line
                .words
                .iter()
                .all(|w| w.from >= line.from && w.from < w.to.unwrap() && w.to <= line.to));
        }
        eprintln!(
            "audio={}s prep={split:?} total={:?} lines={} timed={} lang={}",
            pcm.len() / 16000,
            start.elapsed(),
            lyrics.synced.len(),
            lyrics.synced.iter().filter(|l| !l.words.is_empty()).count(),
            lyrics.source
        );
        assert!(lyrics.synced.iter().all(|l| l.from < l.to.unwrap()));
        assert!(lyrics.synced.iter().any(|l| !l.words.is_empty()));
    }
}
