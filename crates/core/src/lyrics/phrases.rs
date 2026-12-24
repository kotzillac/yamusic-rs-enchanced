//! Choose whole phrases across decoder segments when no line layout is supplied.
use super::{pauses, reference};
use crate::api::{Lyrics, SyncWord};

pub(super) fn has_lines(lyrics: &Lyrics) -> bool {
    reference::prompt(lyrics).lines().count() > 1
}

struct Beat<'a> {
    row: usize,
    index: usize,
    word: &'a SyncWord,
    width: usize,
    cue: f32,
}

// Minimise the total cost of a verse, so a locally attractive cut cannot
// leave a single short fragment at the end of the next line.
fn partition(span: &[Beat<'_>], starts: &mut [Vec<bool>]) {
    let n = span.len();
    let mut best = vec![(f32::INFINITY, 0); n + 1];
    best[0].0 = 0.;
    for end in 1..=n {
        let mut width = 0;
        for i in (0..end).rev() {
            width += span[i].width + usize::from(i + 1 < end);
            let duration = span[end - 1].word.from - span[i].word.from;
            if i + 1 < end && (width > 60 || duration > 7.) {
                break;
            }
            let length_cost = ((width as f32 - 32.) / 15.).powi(2);
            let short = if end - i == 1 && width < 12 { 4. } else { 0. };
            let cost = best[i].0 + 2. + length_cost + short - span[i].cue;
            if cost < best[end].0 {
                best[end] = (cost, i);
            }
        }
    }
    let mut end = n;
    while end != 0 {
        end = best[end].1;
        let first = &span[end];
        starts[first.row][first.index] = true;
    }
}

pub(super) fn arrange(result: &mut Lyrics, pcm: &[f32]) {
    let mut starts = vec![Vec::new(); result.synced.len()];
    let mut span: Vec<Beat<'_>> = Vec::new();
    for (row, line) in result.synced.iter().enumerate() {
        if line.words.is_empty()
            || !reference::can_split(line)
            || line.words.iter().any(|w| w.to.is_none_or(|t| t < w.from))
            || line
                .words
                .iter()
                .skip(1)
                .any(|w| !w.text.starts_with(char::is_whitespace))
        {
            partition(&span, &mut starts);
            span.clear();
            continue;
        }
        starts[row] = vec![false; line.words.len()];
        for (index, word) in line.words.iter().enumerate() {
            let mut cue = 0.;
            if let Some(prev) = span.last() {
                let gap = word.from - prev.word.to.unwrap();
                let tail = prev.word.text.trim_end();
                if !(0.0..0.8).contains(&gap) || tail.ends_with(['.', '?', '!', '…']) {
                    partition(&span, &mut starts);
                    span.clear();
                } else {
                    // DTW often assigns silence to the preceding word.
                    if gap >= 0.24 || pauses::quiet_before(pcm, word.from) {
                        cue = 4.5;
                    } else if tail.ends_with([',', ':', ';', '—']) {
                        cue = 1.5;
                    } else if index == 0 {
                        cue = 1.;
                    }
                }
            }
            span.push(Beat {
                row,
                index,
                word,
                width: word.text.trim().chars().count(),
                cue,
            });
        }
    }
    partition(&span, &mut starts);
    reference::rebuild(result, starts);
    result.text = result.synced.iter().map(|l| l.text.clone()).collect();
}
