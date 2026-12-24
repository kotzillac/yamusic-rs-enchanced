//! Сверка распознанного текста с известной версией песни.

use super::matching;
use crate::api::{Lyrics, SyncLine, SyncWord};
use std::ops::Range;

fn lines(reference: &Lyrics) -> impl Iterator<Item = &str> {
    reference
        .synced
        .iter()
        .map(|line| line.text.as_str())
        .chain(reference.text.iter().map(String::as_str))
        .map(str::trim)
        .filter(|line| !line.is_empty())
}

pub(super) fn prompt(reference: &Lyrics) -> String {
    lines(reference).collect::<Vec<_>>().join("\n")
}

struct Word<'a> {
    text: &'a str,
    key: String,
    range: Range<usize>,
}

fn words(text: &str) -> Vec<Word<'_>> {
    text.split_whitespace()
        .filter_map(|part| {
            let word = part.trim_matches(|c: char| !c.is_alphanumeric());
            if word.is_empty() {
                return None;
            }
            let from = word.as_ptr() as usize - text.as_ptr() as usize;
            Some(Word {
                text: word,
                key: word.to_lowercase().replace('ё', "е"),
                range: from..from + word.len(),
            })
        })
        .collect()
}

fn preserve_case(heard: &str, known: &str) -> String {
    if heard
        .chars()
        .filter(|c| c.is_alphabetic())
        .all(|c| c.is_uppercase())
    {
        known.to_uppercase()
    } else if heard.starts_with(char::is_uppercase) {
        let mut chars = known.chars();
        chars
            .next()
            .into_iter()
            .flat_map(char::to_uppercase)
            .chain(chars)
            .collect()
    } else {
        known.to_lowercase()
    }
}

fn apply_correction(line: &mut SyncLine, range: Range<usize>, known: &str) {
    let heard = &line.text[range.clone()];
    let replacement = preserve_case(heard, known);
    if !line.words.is_empty() {
        let mut offset = 0;
        let fragment = line.words.iter_mut().find_map(|word| {
            let start = offset;
            offset += word.text.len();
            (start <= range.start && range.end <= offset).then_some((start, word))
        });
        let Some((offset, fragment)) = fragment else {
            return;
        };
        if fragment.text.get(range.start - offset..range.end - offset) != Some(heard) {
            return;
        }
        fragment
            .text
            .replace_range(range.start - offset..range.end - offset, &replacement);
    }
    line.text.replace_range(range, &replacement);
}

fn refine_timing(line: &mut SyncLine, reference: &[SyncLine]) {
    let spoken = words(&line.text);
    let Some(end) = line.to else { return };
    if spoken.len() < 2 || line.words.len() != spoken.len() {
        return;
    }
    let mut candidates = reference.iter().filter(|known| {
        (known.from - line.from).abs() <= 0.6
            && known.words.len() == line.words.len()
            && words(&known.text)
                .iter()
                .map(|word| &word.key)
                .eq(spoken.iter().map(|word| &word.key))
    });
    let Some(known) = candidates.next() else {
        return;
    };
    if candidates.next().is_some() {
        return;
    }
    let mut prior_end = line.from;
    for (old, new) in line.words.iter().zip(&known.words) {
        let old_words = words(&old.text);
        let new_words = words(&new.text);
        let Some(to) = new.to else { return };
        if old_words.len() != 1
            || new_words.len() != 1
            || old_words[0].key != new_words[0].key
            || !new.from.is_finite()
            || !to.is_finite()
            || (old.from - new.from).abs() > 0.6
            || to <= new.from
            || new.from < prior_end
            || to > end
        {
            return;
        }
        prior_end = to;
    }
    for (old, new) in line.words.iter_mut().zip(&known.words) {
        old.from = new.from;
        old.to = new.to;
    }
}

/// Global matching uses lexical words, not Whisper tokens. Byte ranges are
/// retained so edits preserve punctuation and the GUI's exact UTF-8 slices.
struct Anchor {
    heard: usize,
    row: usize,
    index: usize,
    known: usize,
    exact: bool,
}

fn anchors(result: &Lyrics, known: &[Word<'_>]) -> Vec<Anchor> {
    let mut positions = Vec::new();
    let mut heard = Vec::new();
    for (row, line) in result.synced.iter().enumerate() {
        for (index, word) in words(&line.text).into_iter().enumerate() {
            positions.push((row, index));
            heard.push(word.text);
        }
    }
    let reference: Vec<_> = known.iter().map(|w| w.text).collect();
    matching::align(&heard, &reference)
        .into_iter()
        .enumerate()
        .filter_map(|(i, j)| {
            let j = j?;
            let (row, index) = positions[i];
            Some(Anchor {
                heard: i,
                row,
                index,
                known: j,
                exact: matching::key(heard[i]) == matching::key(reference[j]),
            })
        })
        .collect()
}

pub(super) struct Gap {
    // None means that an LRC interval can cut across Whisper row boundaries.
    rows: Option<Range<usize>>,
    pub from: f32,
    pub to: f32,
    pub hint: String,
}

// A long Whisper segment may span several LRC lines, including a skipped
// refrain. Inspect word onsets rather than treating the segment as covered.
fn timed_gaps(result: &Lyrics, reference: &Lyrics) -> Vec<Gap> {
    let mut candidates = Vec::new();
    for (i, line) in reference.synced.iter().enumerate() {
        let from = line.from;
        let Some(to) = line
            .to
            .or_else(|| reference.synced.get(i + 1).map(|l| l.from))
        else {
            continue;
        };
        if from < 0. || !(0.65..=24.).contains(&(to - from)) {
            continue;
        }
        let known = words(&line.text);
        if !(2..=44).contains(&known.len()) {
            continue;
        }
        let mut heard = Vec::new();
        let mut ambiguous = false;
        for row in &result.synced {
            if row.from >= to || row.to.is_some_and(|t| t <= from) {
                continue;
            }
            if row.words.is_empty() {
                ambiguous = true;
                break;
            }
            for word in row.words.iter().filter(|w| w.from >= from && w.from < to) {
                heard.extend(word.text.split_whitespace());
            }
        }
        if ambiguous || heard.len() * 2 > known.len() {
            continue;
        }
        // A shifted edition should never replace unrelated audible words.
        if !heard.is_empty()
            && !heard.iter().all(|h| {
                known
                    .iter()
                    .any(|k| matching::key(h) == matching::key(k.text))
            })
        {
            continue;
        }
        candidates.push((
            heard.len(),
            Gap {
                rows: None,
                from,
                to,
                hint: line.text.clone(),
            },
        ));
    }
    candidates.sort_by_key(|c| c.0);
    let mut chosen: Vec<Gap> = Vec::new();
    for (_, gap) in candidates {
        if !chosen
            .iter()
            .any(|other| other.from < gap.to && gap.from < other.to)
        {
            chosen.push(gap);
        }
        if chosen.len() == 4 {
            break;
        }
    }
    chosen.sort_by(|a, b| a.from.total_cmp(&b.from));
    chosen
}

fn outside(row: &SyncLine, from: f32, to: f32) -> Option<SyncLine> {
    let mut words: Vec<_> = row
        .words
        .iter()
        .filter(|w| w.from >= from && w.from < to)
        .cloned()
        .collect();
    let first = words.first_mut()?;
    first.text = first.text.trim_start().to_owned();
    let start = first.from;
    let last = words.last_mut()?;
    last.to = Some(last.to.unwrap_or(to).min(to));
    last.text.truncate(last.text.trim_end().len());
    Some(SyncLine {
        from: start,
        to: last.to,
        text: words.iter().map(|w| w.text.as_str()).collect(),
        words,
    })
}

/// Only revisit a short interval bracketed by two matching phrases.
/// No proportional guesses about unverified verses or instrumental breaks.
pub(super) fn gaps(result: &Lyrics, reference: &Lyrics) -> Vec<Gap> {
    let timed = timed_gaps(result, reference);
    if !timed.is_empty() {
        return timed;
    }
    let text = prompt(reference);
    let known = words(&text);
    let pairs = anchors(result, &known);
    let mut gaps = Vec::new();
    for window in pairs.windows(4) {
        let [a, b, c, d] = window else { continue };
        if !window.iter().all(|p| p.exact)
            || a.known + 1 != b.known
            || c.known + 1 != d.known
            || a.heard + 1 != b.heard
            || c.heard + 1 != d.heard
            || b.row >= c.row
            || b.index + 1 != words(&result.synced[b.row].text).len()
            || c.index != 0
            || !(3..=45).contains(&(c.known - b.known))
        {
            continue;
        }
        let before = &result.synced[b.row];
        let after = &result.synced[c.row];
        let from = before
            .words
            .last()
            .and_then(|w| w.to)
            .or(before.to)
            .unwrap_or(before.from);
        let to = after.words.first().map_or(after.from, |w| w.from);
        if !(0.65..=24.).contains(&(to - from)) || (to - from) * 9. < (c.known - b.known - 1) as f32
        {
            continue;
        }
        let hint = text[known[b.known + 1].range.start..known[c.known - 1].range.end].to_owned();
        gaps.push(Gap {
            rows: Some(b.row + 1..c.row),
            from,
            to,
            hint,
        });
        if gaps.len() == 4 {
            break;
        }
    }
    gaps
}

pub(super) fn recover(result: &mut Lyrics, gap: Gap, mut candidate: Lyrics) {
    let known = words(&gap.hint);
    let aligned = anchors(&candidate, &known);
    let heard = candidate
        .synced
        .iter()
        .map(|l| words(&l.text).len())
        .sum::<usize>();
    let exact = aligned.iter().filter(|a| a.exact).count();
    if exact < 2
        || aligned.len() * 4 < 3 * known.len().max(heard)
        || candidate.synced.iter().any(|l| {
            l.words.is_empty()
                || l.from < 0.
                || l.to
                    .is_none_or(|t| t <= l.from || t > gap.to - gap.from + 0.001)
        })
    {
        return;
    }
    for line in &mut candidate.synced {
        line.from += gap.from;
        line.to = line.to.map(|t| (t + gap.from).min(gap.to));
        for word in &mut line.words {
            word.from += gap.from;
            word.to = word.to.map(|t| (t + gap.from).min(gap.to));
        }
    }
    let Some(rows) = gap.rows else {
        // Split only after a successful retry. Failed attempts leave the
        // original line grouping, spelling and timestamps untouched.
        let mut merged = Vec::new();
        for row in &result.synced {
            if row.from >= gap.to || row.to.is_some_and(|t| t <= gap.from) {
                merged.push(row.clone());
            } else {
                if let Some(left) = outside(row, 0., gap.from) {
                    merged.push(left);
                }
                if let Some(right) = outside(row, gap.to, row.to.unwrap_or(gap.to)) {
                    merged.push(right);
                }
            }
        }
        merged.extend(candidate.synced);
        merged.sort_by(|a, b| a.from.total_cmp(&b.from));
        result.synced = merged;
        return;
    };
    if let Some(prev) = result.synced[..rows.start].last_mut() {
        prev.to = Some(gap.from);
    }
    if let Some(next) = result.synced.get_mut(rows.end) {
        next.from = gap.to;
    }
    result.synced.splice(rows, candidate.synced);
}

pub(super) fn restore_layout(result: &mut Lyrics, reference: &Lyrics) {
    let text = prompt(reference);
    if text.contains('\n') {
        let known = words(&text);
        apply_breaks(result, &text, &known, &anchors(result, &known));
    }
    result.text = result.synced.iter().map(|l| l.text.clone()).collect();
}

// The alignment counts lexical words, while a timed fragment can contain
// several words or just punctuation. Only use unambiguous fragment indices.
pub(super) fn can_split(line: &SyncLine) -> bool {
    let mut offset = 0;
    let mut tokens = words(&line.text).into_iter();
    for fragment in &line.words {
        let end = offset + fragment.text.len();
        if line.text.get(offset..end) != Some(&fragment.text)
            || !tokens
                .next()
                .is_some_and(|token| token.range.start >= offset && token.range.end <= end)
        {
            return false;
        }
        offset = end;
    }
    offset == line.text.len() && tokens.next().is_none()
}

fn apply_breaks(result: &mut Lyrics, text: &str, known: &[Word<'_>], pairs: &[Anchor]) {
    let mut breaks: Vec<_> = result
        .synced
        .iter()
        .map(|line| {
            if !can_split(line) {
                return Vec::new();
            }
            (0..line.words.len()).map(|i| i == 0).collect::<Vec<_>>()
        })
        .collect();
    let mut changed = false;
    for (a, b) in pairs.iter().zip(pairs.iter().skip(1)) {
        if !a.exact
            || !b.exact
            || a.heard + 1 != b.heard
            || a.known + 1 != b.known
            || b.row > a.row + 1
            || breaks[a.row].is_empty()
            || breaks[b.row].is_empty()
        {
            continue;
        }
        let boundary = text[known[a.known].range.end..known[b.known].range.start].contains('\n');
        if boundary == breaks[b.row][b.index] {
            continue;
        }
        let left = &result.synced[a.row].words[a.index];
        let right = &result.synced[b.row].words[b.index];
        if left
            .to
            .is_some_and(|end| end <= right.from && (boundary || right.from - end <= 0.8))
        {
            breaks[b.row][b.index] = boundary;
            changed = true;
        }
    }
    if !changed {
        return;
    }
    rebuild(result, breaks);
}

pub(super) fn rebuild(result: &mut Lyrics, breaks: Vec<Vec<bool>>) {
    for (line, starts) in std::mem::take(&mut result.synced).into_iter().zip(breaks) {
        if starts.is_empty() {
            result.synced.push(line);
            continue;
        }
        let count = line.words.len();
        for (i, (mut word, start)) in line.words.into_iter().zip(starts).enumerate() {
            if start {
                word.text = word.text.trim_start().to_owned();
                result.synced.push(SyncLine {
                    from: if i == 0 { line.from } else { word.from },
                    to: None,
                    text: String::new(),
                    words: Vec::new(),
                });
            } else if i == 0 && !word.text.starts_with(char::is_whitespace) {
                word.text.insert(0, ' ');
            }
            let row = result.synced.last_mut().unwrap();
            row.to = if i + 1 == count { line.to } else { word.to };
            row.text.push_str(&word.text);
            row.words.push(word);
        }
    }
}

pub(super) fn refine(result: &mut Lyrics, reference: &Lyrics) {
    let text = prompt(reference);
    let known = words(&text);
    if known.is_empty() || result.synced.is_empty() {
        return;
    }
    let pairs = anchors(result, &known);
    let mut inserts = Vec::new();
    let mut edits = Vec::new();
    for (i, p) in pairs.iter().enumerate() {
        let left = i.checked_sub(1).map(|n| &pairs[n]);
        let right = pairs.get(i + 1);
        let before =
            left.is_some_and(|a| a.exact && a.heard + 1 == p.heard && a.known + 1 == p.known);
        let after =
            right.is_some_and(|a| a.exact && a.heard == p.heard + 1 && a.known == p.known + 1);
        let supported = before || after;
        if !supported {
            continue;
        }
        let line = &result.synced[p.row];
        let tokens = words(&line.text);
        let word = &tokens[p.index];
        if word.text != known[p.known].text && (p.exact || (before && after)) {
            edits.push((p.row, word.range.clone(), known[p.known].text));
        }
        let Some(next) = right else { continue };
        if !p.exact
            || !next.exact
            || p.row != next.row
            || p.index + 1 != next.index
            || next.known != p.known + 2
            || tokens.len() != line.words.len()
            || !before
            || !pairs
                .get(i + 2)
                .is_some_and(|a| a.exact && a.heard == next.heard + 1 && a.known == next.known + 1)
        {
            continue;
        }
        let missing = &known[p.known + 1];
        let between = &text[known[p.known].range.end..known[next.known].range.start];
        if between.contains('\n') {
            continue;
        }
        let start = line.words[p.index].from;
        let end = line.words[next.index].from;
        if !(0.22..=1.5).contains(&(end - start))
            || !line.words[next.index].text.starts_with(char::is_whitespace)
        {
            continue;
        }
        let available = line.words[p.index].to.unwrap_or(end);
        let from = if end - available >= 0.12 && available > start {
            available
        } else if missing.text.chars().count() <= 4 {
            (start + end) * 0.5
        } else {
            continue;
        };
        inserts.push((
            p.row,
            next.index,
            SyncWord {
                from,
                to: Some(end),
                text: format!(" {}", missing.text),
            },
        ));
    }
    for (row, range, word) in edits.into_iter().rev() {
        apply_correction(&mut result.synced[row], range, word);
    }
    for (row, index, word) in inserts.into_iter().rev() {
        let line = &mut result.synced[row];
        let prev = &mut line.words[index - 1];
        prev.to = Some(prev.to.unwrap_or(word.from).min(word.from));
        line.words.insert(index, word);
        line.text = line.words.iter().map(|w| w.text.as_str()).collect();
    }
    restore_layout(result, reference);
    timing(result, reference);
}

pub(super) fn timing(result: &mut Lyrics, reference: &Lyrics) {
    if reference.synced.is_empty() {
        return;
    }
    let mut lower = 0.;
    for i in 0..result.synced.len() {
        let upper = result.synced.get(i + 1).map_or(f32::INFINITY, |l| l.from);
        let line = &mut result.synced[i];
        refine_timing(line, &reference.synced);
        // Prefer a nearby verified LRC onset, never cross the prior line
        // or extend the display into a following instrumental gap.
        let mut nearby = reference.synced.iter().filter(|r| {
            r.from >= lower
                && r.from < upper
                && (r.from - line.from).abs() <= 0.6
                && r.from < line.to.unwrap_or(upper)
                && matching::key(&r.text) == matching::key(&line.text)
        });
        if let Some(r) = nearby.next() {
            if nearby.next().is_none()
                && line
                    .words
                    .first()
                    .is_none_or(|w| r.from < w.to.unwrap_or(w.from))
            {
                line.from = r.from;
                if let Some(first) = line.words.first_mut() {
                    if r.words.is_empty() {
                        first.from = r.from;
                    } else {
                        line.from = line.from.min(first.from);
                    }
                }
            }
        }
        lower = line.to.unwrap_or(line.from);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::SyncWord;

    fn line(text: &str, from: f32) -> SyncLine {
        let mut offset = 0;
        let words = text
            .split_whitespace()
            .enumerate()
            .map(|(index, word)| {
                let start = from + index as f32 * 0.25;
                let end = word.as_ptr() as usize - text.as_ptr() as usize + word.len();
                let text = text[offset..end].to_owned();
                offset = end;
                SyncWord {
                    from: start,
                    to: Some(start + 0.25),
                    text,
                }
            })
            .collect();
        SyncLine {
            from,
            to: Some(from + 3.),
            text: text.into(),
            words,
        }
    }

    #[test]
    fn acoustic_breaks_override_two_displaced_segment_ends() {
        let mut result = Lyrics {
            synced: vec![
                line("сегодня над городом туман снова", 0.),
                line("откроются окна в домах тихо летят", 1.25),
                line("облака над рекой", 2.75),
            ],
            ..Default::default()
        };
        let mut audio = vec![0.1; 64000];
        for onset in [16000, 36000] {
            audio[onset - 3200..onset].fill(0.);
        }
        let times = |l: &Lyrics| {
            l.synced
                .iter()
                .flat_map(|row| &row.words)
                .map(|w| (w.from, w.to))
                .collect::<Vec<_>>()
        };
        let original = times(&result);
        super::super::phrases::arrange(&mut result, &audio);
        assert_eq!(
            result.text,
            [
                "сегодня над городом туман",
                "снова откроются окна в домах",
                "тихо летят облака над рекой"
            ]
        );
        assert_eq!(times(&result), original);
    }

    #[test]
    fn cached_phrases_respect_a_long_rest_and_untimed_text() {
        let mut result = Lyrics {
            synced: vec![
                line("первый куплет.", 0.),
                line("звук", 5.),
                line("припев", 10.),
            ],
            ..Default::default()
        };
        result.synced[2].words.clear();
        let original = result.synced.clone();
        super::super::phrases::arrange(&mut result, &[]);
        assert_eq!(result.synced, original);
    }

    #[test]
    fn follows_reference_breaks_across_consecutive_segments() {
        let mut result = Lyrics {
            synced: vec![
                line("один два три", 0.),
                line("четыре, пять шесть семь", 0.75),
                line("восемь девять", 1.75),
            ],
            ..Default::default()
        };
        let times = |lyrics: &Lyrics| {
            lyrics
                .synced
                .iter()
                .flat_map(|row| &row.words)
                .map(|w| (w.from, w.to))
                .collect::<Vec<_>>()
        };
        let original = times(&result);
        let reference = Lyrics {
            text: vec![
                "один два".into(),
                "три четыре, пять".into(),
                "шесть семь восемь девять".into(),
            ],
            ..Default::default()
        };
        refine(&mut result, &reference);
        assert_eq!(result.text, reference.text);
        assert_eq!(times(&result), original);
        assert_eq!(result.synced[0].to, Some(0.5));
        assert_eq!(result.synced[1].from, 0.5);
        assert_eq!(result.synced[2].from, 1.25);
        for row in &result.synced {
            assert_eq!(
                row.words
                    .iter()
                    .map(|w| w.text.as_str())
                    .collect::<String>(),
                row.text
            );
        }
    }

    #[test]
    fn joins_only_continuous_fragments_of_one_reference_line() {
        let mut result = Lyrics {
            synced: vec![
                line("one", 0.),
                line("two", 0.25),
                line("three", 4.),
                line("four", 5.),
            ],
            ..Default::default()
        };
        let reference = Lyrics {
            text: vec!["one two three".into(), "four".into()],
            ..Default::default()
        };
        restore_layout(&mut result, &reference);
        assert_eq!(result.text, ["one two", "three", "four"]);
    }

    #[test]
    fn keeps_uncertain_boundaries_and_untimed_rows() {
        let mut result = Lyrics {
            synced: vec![
                line("first pair unexpected", 0.),
                line("second pair", 1.),
                line("third pair", 2.),
            ],
            ..Default::default()
        };
        result.synced[2].words.clear();
        let original = result.synced.clone();
        let reference = Lyrics {
            text: vec!["first pair".into(), "second pair third pair".into()],
            ..Default::default()
        };
        restore_layout(&mut result, &reference);
        assert_eq!(result.synced, original);
    }

    #[test]
    fn restores_a_short_missing_word_between_matching_pairs() {
        let mut result = Lyrics {
            synced: vec![line("Я снова смотрю ночное небо", 2.)],
            ..Default::default()
        };
        let reference = Lyrics {
            text: vec!["Я снова смотрю на ночное небо".into()],
            ..Default::default()
        };
        refine(&mut result, &reference);
        assert_eq!(result.text, reference.text);
        let row = &result.synced[0];
        assert_eq!(
            row.words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<String>(),
            row.text
        );
        assert!(row.words.windows(2).all(|p| p[0].to.unwrap() <= p[1].from));
    }

    #[test]
    fn retry_uses_the_missing_phrase_and_restores_absolute_times() {
        let mut result = Lyrics {
            synced: vec![line("first words", 1.), line("last words", 7.)],
            ..Default::default()
        };
        let reference = Lyrics {
            text: vec![
                "first words".into(),
                "two missing words".into(),
                "last words".into(),
            ],
            ..Default::default()
        };
        let gap = gaps(&result, &reference).pop().unwrap();
        assert_eq!(gap.hint, "two missing words");
        recover(
            &mut result,
            gap,
            Lyrics {
                synced: vec![line("an unrelated phrase", 0.)],
                ..Default::default()
            },
        );
        assert_eq!(result.synced.len(), 2);
        let gap = gaps(&result, &reference).pop().unwrap();
        recover(
            &mut result,
            gap,
            Lyrics {
                synced: vec![line("two missing words", 0.2)],
                ..Default::default()
            },
        );
        refine(&mut result, &reference);
        assert_eq!(result.text, reference.text);
        assert_eq!(result.synced[1].from, 1.7);
        assert_eq!(result.synced[1].words[0].from, 1.7);
    }

    #[test]
    fn recovers_a_timed_refrain_inside_one_whisper_segment() {
        let mut row = line("first words last words", 0.);
        row.to = Some(10.);
        row.words[1].to = Some(8.);
        for w in &mut row.words[2..] {
            w.from += 7.5;
            w.to = w.to.map(|t| t + 7.5);
        }
        let mut result = Lyrics {
            synced: vec![row],
            ..Default::default()
        };
        let mut missing = line("sing it again", 4.);
        missing.to = Some(8.);
        let reference = Lyrics {
            synced: vec![missing],
            ..Default::default()
        };
        let gap = gaps(&result, &reference).pop().unwrap();
        recover(
            &mut result,
            gap,
            Lyrics {
                synced: vec![line("sing it again", 0.2)],
                ..Default::default()
            },
        );
        refine(&mut result, &reference);
        assert_eq!(result.text, ["first words", "sing it again", "last words"]);
        assert!(result
            .synced
            .windows(2)
            .all(|w| w[0].to.unwrap() <= w[1].from));
    }

    #[test]
    fn nearby_line_only_lrc_can_adjust_the_first_word() {
        let mut result = Lyrics {
            synced: vec![line("hello world", 2.)],
            ..Default::default()
        };
        let mut timed = line("hello world", 2.1);
        timed.words.clear();
        refine(
            &mut result,
            &Lyrics {
                synced: vec![timed],
                ..Default::default()
            },
        );
        assert_eq!(result.synced[0].from, 2.1);
        assert_eq!(result.synced[0].words[0].from, 2.1);
    }

    #[test]
    fn corrects_across_whisper_segments() {
        let mut result = Lyrics {
            synced: vec![
                line("А мне нравится по телику", 1.),
                line("болеть смотреть", 4.),
            ],
            ..Default::default()
        };
        let reference = Lyrics {
            text: vec!["А мне нравится по телику балет смотреть".into()],
            ..Default::default()
        };
        refine(&mut result, &reference);
        assert_eq!(result.synced[1].words[0].text, "балет");
    }

    #[test]
    fn corrects_a_word_when_context_agrees_and_preserves_punctuation() {
        let mut result = Lyrics {
            synced: vec![line("А мне нравится по телику болеть, смотреть!", 1.)],
            ..Default::default()
        };
        let reference = Lyrics {
            text: vec!["А мне нравится по телику балет смотреть".into()],
            ..Default::default()
        };
        let when = result.synced[0].words[5].from;
        refine(&mut result, &reference);
        assert_eq!(result.text, ["А мне нравится по телику балет, смотреть!"]);
        assert_eq!(result.synced[0].words[5].text, " балет,");
        assert_eq!(result.synced[0].words[5].from, when);
    }

    #[test]
    fn uses_nearby_word_times_but_rejects_a_shifted_reference() {
        let text = "А мне нравится по телику балет смотреть";
        let mut result = Lyrics {
            synced: vec![line(text, 1.)],
            ..Default::default()
        };
        let mut reference = Lyrics {
            synced: vec![line(text, 10.)],
            ..Default::default()
        };
        refine(&mut result, &reference);
        assert_eq!(result.synced[0].words[5].from, 2.25);
        reference.synced[0] = line(text, 1.25);
        refine(&mut result, &reference);
        assert_eq!(result.synced[0].words[5].from, 2.5);
    }

    #[test]
    fn keeps_a_spoken_word_when_the_lyrics_contain_both_versions() {
        let text = "А мне нравится по телику болеть смотреть";
        let reference = Lyrics {
            text: vec![
                "А мне нравится по телику балет смотреть".into(),
                text.into(),
            ],
            ..Default::default()
        };
        let mut result = Lyrics {
            synced: vec![line(text, 1.)],
            ..Default::default()
        };
        refine(&mut result, &reference);
        assert_eq!(result.text, [text]);
    }
}
