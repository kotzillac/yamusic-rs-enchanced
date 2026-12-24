//! Forced alignment of existing lyrics against frame-level CTC emissions.

use crate::api::{SyncLine, SyncWord};
use std::collections::HashMap;
use std::ops::Range;

const SEARCH_MARGIN: f32 = 0.8;
const MAX_TRACE_CELLS: usize = 4_000_000;

pub(super) fn align(
    lines: &mut [SyncLine],
    logits: &[f32],
    vocab: &[String],
    blank: usize,
    offset: f32,
    duration: f32,
) -> usize {
    if blank >= vocab.len()
        || !duration.is_finite()
        || duration <= 0.0
        || !offset.is_finite()
        || logits.is_empty()
        || !logits.len().is_multiple_of(vocab.len())
    {
        return 0;
    }
    let alphabet: HashMap<_, _> = vocab
        .iter()
        .enumerate()
        .filter(|(id, _)| *id != blank)
        .filter_map(|(id, token)| {
            let mut chars = token.chars();
            let character = chars.next()?;
            chars.next().is_none().then_some((character, id))
        })
        .collect();
    let emissions: Vec<_> = logits.chunks_exact(vocab.len()).collect();
    let frame_seconds = duration / emissions.len() as f32;
    let mut aligned = 0;
    let mut preceding_end = offset;

    for index in 0..lines.len() {
        let original_end = lines[index].to.unwrap_or(lines[index].from);
        let next_start = lines
            .get(index + 1)
            .map_or(offset + duration, |line| line.from);
        let line = &mut lines[index];
        if !line.from.is_finite() || !original_end.is_finite() || original_end <= line.from {
            continue;
        }
        // Give neighboring lines disjoint search windows, including when one
        // of them has to keep its original timing.
        let left = (line.from - SEARCH_MARGIN).max(preceding_end).max(offset);
        let right = (original_end + SEARCH_MARGIN)
            .min(next_start)
            .min(offset + duration);
        preceding_end = original_end.max(preceding_end);
        if line.text.trim().is_empty() || right <= left {
            continue;
        }
        let first = (((left - offset) / frame_seconds).ceil() as usize).min(emissions.len());
        let last = (((right - offset) / frame_seconds).floor() as usize).min(emissions.len());
        if first >= last {
            continue;
        }
        let Some((mut words, labels, word_labels)) = transcript(line, &alphabet) else {
            continue;
        };
        let Some(spans) = best_path(&emissions[first..last], &labels, blank) else {
            continue;
        };
        let confident: Vec<_> = word_labels
            .iter()
            .map(|range| {
                let supported = range.clone().filter(|&label| spans[label].evidence).count();
                supported * 4 >= range.len() * 3
            })
            .collect();
        // A mismatch must not discard reliable runs elsewhere in the line.
        // Never move an anchor across an unchanged neighboring word.
        let mut changed = false;
        let mut i = 0;
        while i < words.len() {
            if !confident[i] {
                i += 1;
                continue;
            }
            let start = i;
            while i < words.len() && confident[i] {
                i += 1;
            }
            let partial = start > 0 || i < words.len();
            if partial
                && (line.words.is_empty() || word_labels[i - 1].end - word_labels[start].start < 2)
            {
                continue;
            }
            let low = if start == 0 {
                left
            } else {
                words[start - 1].to.unwrap_or(right)
            };
            let high = if i == words.len() {
                right
            } else {
                words[i].from
            };
            let time = |frame| offset + (first + frame) as f32 * frame_seconds;
            if time(spans[word_labels[start].start].first) < low
                || time(spans[word_labels[i - 1].end - 1].end) > high
            {
                continue;
            }
            for (word, range) in words[start..i].iter_mut().zip(&word_labels[start..i]) {
                word.from = time(spans[range.start].first);
                word.to = Some(time(spans[range.end - 1].end));
            }
            // A single CTC peak can be only 20 ms long. Keep short syllables
            // visible without extending the highlight into the next word.
            for index in start..i {
                let limit = if index + 1 < i {
                    words[index + 1].from
                } else {
                    high.min(original_end)
                };
                let word = &mut words[index];
                if let Some(to) = &mut word.to {
                    *to = to.max((word.from + 0.12).min(limit));
                }
            }
            changed = true;
        }
        if !changed {
            continue;
        }
        line.from = words[0].from;
        line.to = words.last().and_then(|word| word.to);
        line.words = words;
        preceding_end = preceding_end.max(line.to.unwrap_or(original_end));
        aligned += 1;
    }
    aligned
}

type Transcript = (Vec<SyncWord>, Vec<usize>, Vec<Range<usize>>);

fn transcript(line: &SyncLine, alphabet: &HashMap<char, usize>) -> Option<Transcript> {
    let words = if line.words.is_empty() {
        // Keep whitespace attached to the following word, as whisper.rs does.
        let mut start = 0;
        let mut inside_word = false;
        let mut fragments = Vec::new();
        for (index, ch) in line.text.char_indices() {
            if ch.is_whitespace() && inside_word {
                fragments.push(&line.text[start..index]);
                start = index;
            }
            inside_word = !ch.is_whitespace();
        }
        if inside_word {
            fragments.push(&line.text[start..]);
        } else if let Some(fragment) = fragments.last_mut() {
            let from = start - fragment.len();
            *fragment = &line.text[from..];
        }
        fragments
            .into_iter()
            .map(|text| SyncWord {
                from: line.from,
                to: None,
                text: text.to_owned(),
            })
            .collect()
    } else {
        line.words.clone()
    };
    let delimiter = alphabet.get(&'|').or_else(|| alphabet.get(&' '));
    let mut labels = Vec::new();
    let mut word_labels = Vec::new();
    for word in &words {
        if !labels.is_empty() {
            labels.extend(delimiter.copied());
        }
        let start = labels.len();
        for ch in word.text.chars() {
            if let Some(id) = alphabet
                .get(&ch)
                .or_else(|| ch.to_lowercase().find_map(|c| alphabet.get(&c)))
                .or_else(|| ch.to_uppercase().find_map(|c| alphabet.get(&c)))
                .or_else(|| match ch {
                    'ё' | 'Ё' => alphabet.get(&'е').or_else(|| alphabet.get(&'Е')),
                    '’' => alphabet.get(&'\''),
                    _ => None,
                })
                .filter(|id| !ch.is_whitespace() && Some(*id) != delimiter)
            {
                labels.push(*id);
            } else if ch.is_alphanumeric() {
                // Dropping letters from an unsupported alphabet can produce
                // convincing timestamps for a completely unrelated sound.
                return None;
            }
        }
        if start == labels.len() {
            return None;
        }
        word_labels.push(start..labels.len());
    }
    (!labels.is_empty()).then_some((words, labels, word_labels))
}

#[derive(Clone, Default)]
struct LabelSpan {
    first: usize,
    end: usize,
    evidence: bool,
}

fn best_path(emissions: &[&[f32]], labels: &[usize], blank: usize) -> Option<Vec<LabelSpan>> {
    let states = labels.len().checked_mul(2)?.checked_add(1)?;
    let cells = states.checked_mul(emissions.len())?;
    if labels.is_empty() || labels.len() > emissions.len() || cells > MAX_TRACE_CELLS {
        return None;
    }
    let mut trace = vec![0_u8; cells];
    let mut previous = vec![f32::NEG_INFINITY; states];
    let mut current = previous.clone();
    previous[0] = 0.0;
    for (frame, row) in emissions.iter().enumerate() {
        for state in 0..states {
            let label = if state % 2 == 0 {
                blank
            } else {
                labels[state / 2]
            };
            let mut score = previous[state];
            let mut step = 0;
            if state > 0 && previous[state - 1] > score {
                score = previous[state - 1];
                step = 1;
            }
            if state >= 3
                && state % 2 == 1
                && label != labels[state / 2 - 1]
                && previous[state - 2] > score
            {
                score = previous[state - 2];
                step = 2;
            }
            current[state] = score + row[label];
            trace[frame * states + state] = step;
        }
        std::mem::swap(&mut previous, &mut current);
    }
    let mut state = if previous[states - 1] >= previous[states - 2] {
        states - 1
    } else {
        states - 2
    };
    if !previous[state].is_finite() {
        return None;
    }
    let mut spans = vec![LabelSpan::default(); labels.len()];
    for frame in (0..emissions.len()).rev() {
        if state % 2 == 1 {
            let span = &mut spans[state / 2];
            let row = emissions[frame];
            let logit = row[labels[state / 2]];
            if span.end == 0 {
                span.end = frame + 1;
            }
            span.first = frame;
            if !span.evidence && logit > row[blank] {
                let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = row.iter().map(|score| (*score - peak).exp()).sum();
                span.evidence = (logit - peak).exp() >= 0.15 * sum;
            }
        }
        state -= usize::from(trace[frame * states + state]);
    }
    (state == 0).then_some(spans)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str) -> SyncLine {
        SyncLine {
            from: 0.0,
            to: Some(1.0),
            text: text.to_owned(),
            words: Vec::new(),
        }
    }

    fn vocab(tokens: &[&str]) -> Vec<String> {
        tokens.iter().map(|token| (*token).to_owned()).collect()
    }

    fn logits(tokens: &[usize], size: usize) -> Vec<f32> {
        tokens
            .iter()
            .flat_map(|token| (0..size).map(move |id| if id == *token { 5.0 } else { -5.0 }))
            .collect()
    }

    #[test]
    fn aligns_repeated_letters_across_a_blank_and_preserves_written_text() {
        let mut lines = [line("Аа, Б! ")];
        let alphabet = vocab(&["<pad>", "а", "б", "|"]);
        let scores = logits(&[0, 1, 0, 1, 3, 2, 0, 0], alphabet.len());
        assert_eq!(align(&mut lines, &scores, &alphabet, 0, 0.0, 1.0), 1);
        assert_eq!(lines[0].from, 0.125);
        assert_eq!(lines[0].to, Some(0.75));
        assert_eq!(lines[0].words[0].text, "Аа,");
        assert_eq!(lines[0].words[0].to, Some(0.5));
        assert_eq!(lines[0].words[1].text, " Б! ");
        assert_eq!(lines[0].words[1].from, 0.625);
    }

    #[test]
    fn preserves_an_uncertain_neighbor_while_refining_matching_words() {
        let mut lines = [line("I a b")];
        for (text, from, end) in [("I", 0., 0.3), (" a", 0.3, 0.6), (" b", 0.6, 1.)] {
            lines[0].words.push(SyncWord {
                text: text.into(),
                from,
                to: Some(end),
            });
        }
        let last = lines[0].words[2].clone();
        let alphabet = vocab(&["<pad>", "I", "A", "B"]);
        let scores = logits(&[0, 1, 0, 2, 0, 0, 0, 0, 0, 0], alphabet.len());
        assert_eq!(align(&mut lines, &scores, &alphabet, 0, 0., 1.), 1);
        assert_eq!(lines[0].words[2], last);
        assert_eq!(lines[0].from, 0.1);
        assert!((lines[0].words[1].to.unwrap() - 0.42).abs() < 1e-6);
    }

    #[test]
    fn keeps_existing_timing_for_unsupported_text_or_unrelated_audio() {
        let alphabet = vocab(&["<pad>", "H", "E", "L", "O"]);
        let scores = logits(&[0; 16], alphabet.len());
        for text in ["Hello", "Привет"] {
            let original = [line(text)];
            let mut lines = original.clone();
            assert_eq!(align(&mut lines, &scores, &alphabet, 0, 0.0, 1.0), 0);
            assert_eq!(lines, original);
        }
    }
}
