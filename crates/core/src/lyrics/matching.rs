//! Monotone global alignment of recognized and reference words.

const MAX_CELLS: usize = 2_000_000;
const MAX_WORDS: usize = 20_000;
const MAX_BAND_RADIUS: usize = 256;
const MAX_FUZZY_CHARS: usize = 32;
const GAP: i32 = -3;
const UNREACHABLE: i32 = i32::MIN / 4;

pub(super) fn key(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .map(|c| if c == 'ё' { 'е' } else { c })
        .collect()
}

struct Word {
    key: String,
    chars: Vec<char>,
    elongated: bool,
}

impl Word {
    fn new(text: &str) -> Self {
        let key = key(text);
        let chars: Vec<_> = key.chars().collect();
        let elongated = chars
            .windows(3)
            .any(|run| run[0] == run[1] && run[1] == run[2]);
        Self {
            key,
            chars,
            elongated,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Match {
    Exact,
    Close,
    Different,
}

fn classify(a: &Word, b: &Word) -> Match {
    if a.key.is_empty() || b.key.is_empty() {
        return Match::Different;
    }
    if a.key == b.key {
        return Match::Exact;
    }
    if a.chars.len().max(b.chars.len()) > MAX_FUZZY_CHARS {
        return Match::Different;
    }
    // Singing often stretches a single vowel. Use the spelling with repeated
    // letters collapsed only when there is evidence of an elongated sound.
    if (a.elongated || b.elongated)
        && a.chars
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (i == 0 || a.chars[i - 1] != *c).then_some(c))
            .eq(b
                .chars
                .iter()
                .enumerate()
                .filter_map(|(i, c)| (i == 0 || b.chars[i - 1] != *c).then_some(c)))
    {
        return Match::Close;
    }
    let shorter = a.chars.len().min(b.chars.len());
    if shorter < 4 || a.chars.len().abs_diff(b.chars.len()) > 1 {
        return Match::Different;
    }
    let limit = if shorter >= 5 { 2 } else { 1 };
    if distance_within(&a.chars, &b.chars, limit) {
        Match::Close
    } else {
        Match::Different
    }
}

/// Banded Levenshtein distance, with all distances outside the band treated
/// as larger than the allowed edit count.
fn distance_within(a: &[char], b: &[char], limit: usize) -> bool {
    let overflow = limit + 1;
    let mut previous = [overflow; MAX_FUZZY_CHARS + 1];
    let mut current = previous;
    for (j, value) in previous.iter_mut().enumerate().take(b.len().min(limit) + 1) {
        *value = j;
    }
    for (i, x) in a.iter().enumerate() {
        let i = i + 1;
        let left = i.saturating_sub(limit).max(1);
        let right = (i + limit).min(b.len());
        current[left - 1] = if left == 1 && i <= limit { i } else { overflow };
        if right < b.len() {
            current[right + 1] = overflow;
        }
        for j in left..=right {
            current[j] = (previous[j] + 1)
                .min(current[j - 1] + 1)
                .min(previous[j - 1] + usize::from(*x != b[j - 1]));
        }
        std::mem::swap(&mut previous, &mut current);
    }
    previous[b.len()] <= limit
}

#[cfg(test)]
pub(super) fn similar(a: &str, b: &str) -> bool {
    classify(&Word::new(a), &Word::new(b)) != Match::Different
}

fn advance(score: i32, delta: i32) -> i32 {
    if score == UNREACHABLE {
        UNREACHABLE
    } else {
        score + delta
    }
}

/// Compute a global Needleman–Wunsch alignment. Exact words outrank fuzzy
/// matches and gaps. Unrelated words may be consumed by the path but never
/// produce a mapping. A reference occurrence can be used at most once, so
/// shared words in repeated refrains stay in playback order.
/// Long inputs restrict the search to a band around proportional progress,
/// limiting memory and computation while allowing substantial word drift.
pub(super) fn align(heard: &[&str], known: &[&str]) -> Vec<Option<usize>> {
    let mut result = vec![None; heard.len()];
    if heard.is_empty() || known.is_empty() || heard.len().max(known.len()) > MAX_WORDS {
        return result;
    }
    let rows = heard.len() + 1;
    let width = known.len() + 1;
    let radius = if rows * width <= MAX_CELLS {
        known.len()
    } else {
        ((MAX_CELLS / rows - 1) / 2).min(MAX_BAND_RADIUS)
    };
    let stride = (2 * radius + 1).min(width);
    let bounds = |i: usize| {
        let center = i * known.len() / heard.len();
        (
            center.saturating_sub(radius),
            (center + radius).min(known.len()),
        )
    };
    let heard: Vec<_> = heard.iter().map(|s| Word::new(s)).collect();
    let known: Vec<_> = known.iter().map(|s| Word::new(s)).collect();
    // Two scoring rows plus a single direction byte per cell.
    const DIAGONAL_MATCH: u8 = 0;
    const DIAGONAL_DIFFERENT: u8 = 1;
    const UP: u8 = 2;
    const LEFT: u8 = 3;
    let mut trace = vec![LEFT; rows * stride];
    let mut previous = vec![UNREACHABLE; width];
    let mut current = previous.clone();
    let (mut prev_start, mut prev_end) = bounds(0);
    for (j, score) in previous.iter_mut().enumerate().take(prev_end + 1) {
        *score = j as i32 * GAP;
    }
    for (i, a) in heard.iter().enumerate() {
        let i = i + 1;
        let (start, end) = bounds(i);
        if start == 0 {
            current[0] = i as i32 * GAP;
            trace[i * stride] = UP;
        }
        for j in start.max(1)..=end {
            let previous_score = |column: usize| {
                if (prev_start..=prev_end).contains(&column) {
                    previous[column]
                } else {
                    UNREACHABLE
                }
            };
            let relation = classify(a, &known[j - 1]);
            let follows_match = i > 1
                && j > 1
                && (prev_start..=prev_end).contains(&(j - 1))
                && trace[(i - 1) * stride + j - 1 - prev_start] == DIAGONAL_MATCH;
            let diagonal = advance(
                previous_score(j - 1),
                match relation {
                    Match::Exact => 6 + i32::from(follows_match),
                    Match::Close => 3,
                    Match::Different => -5,
                },
            );
            let up = advance(previous_score(j), GAP);
            let left = if j > start {
                advance(current[j - 1], GAP)
            } else {
                UNREACHABLE
            };
            let (score, direction) = if diagonal >= up && diagonal >= left {
                (
                    diagonal,
                    if relation == Match::Different {
                        DIAGONAL_DIFFERENT
                    } else {
                        DIAGONAL_MATCH
                    },
                )
            } else if up >= left {
                (up, UP)
            } else {
                (left, LEFT)
            };
            current[j] = score;
            trace[i * stride + j - start] = direction;
        }
        std::mem::swap(&mut previous, &mut current);
        (prev_start, prev_end) = (start, end);
    }
    let (mut i, mut j) = (heard.len(), known.len());
    if previous[j] == UNREACHABLE {
        return result;
    }
    while i > 0 && j > 0 {
        match trace[i * stride + j - bounds(i).0] {
            DIAGONAL_MATCH => {
                result[i - 1] = Some(j - 1);
                i -= 1;
                j -= 1;
            }
            DIAGONAL_DIFFERENT => {
                i -= 1;
                j -= 1;
            }
            UP => i -= 1,
            LEFT => j -= 1,
            _ => unreachable!(),
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_russian_english_and_elongation() {
        assert_eq!(key(" «ЁЛКА!» "), "елка");
        assert_eq!(key("Can’t"), "cant");
        assert!(similar("Болеть", "балет"));
        assert!(similar("looooove", "love"));
        assert!(similar("coooool", "cool"));
        assert!(similar("неееет", "нет"));
        assert!(!similar("кот", "рот"));
        assert!(!similar("hello", "привет"));
        assert!(!similar("...", ""));
    }

    #[test]
    fn aligns_insertions_deletions_and_misspellings() {
        assert_eq!(
            align(
                &["Я", "люблю", "лишнее", "балет", "смотреть"],
                &["я", "люблу", "сегодня", "балет", "смотреть"]
            ),
            [Some(0), Some(1), None, Some(3), Some(4)]
        );
        assert_eq!(
            align(&["I", "love", "you"], &["I", "really", "love", "you"]),
            [Some(0), Some(2), Some(3)]
        );
        assert_eq!(
            align(
                &["first", "words", "last", "words"],
                &["first", "words", "two", "missing", "words", "last", "words"]
            ),
            [Some(0), Some(1), Some(5), Some(6)]
        );
    }

    #[test]
    fn matches_repeated_refrains_in_order_and_prefers_exact_spelling() {
        assert_eq!(
            align(&["go", "home", "go", "home"], &["go", "home", "go", "home"]),
            [Some(0), Some(1), Some(2), Some(3)]
        );
        assert_eq!(
            align(
                &["А", "болеть", "дальше"],
                &["А", "балет", "дальше", "А", "болеть", "дальше"]
            ),
            [Some(3), Some(4), Some(5)]
        );
    }

    #[test]
    fn unrelated_or_oversized_inputs_produce_no_mapping() {
        assert_eq!(align(&["cat"], &["dog"]), [None]);
        assert_eq!(align(&["cat"], &[]), [None]);
        assert!(align(&vec!["a"; MAX_WORDS + 1], &["a"])
            .iter()
            .all(Option::is_none));
    }

    #[test]
    fn aligns_long_repeated_phrases_with_missing_and_added_words() {
        let mut known = ["I", "love", "you", "again"].repeat(450);
        known[699] = "yesterday";
        known[700] = "always";
        known[701] = "tomorrow";
        known[1000] = "forever";
        let mut heard = known.clone();
        heard.remove(700);
        heard.insert(1000, "unrelated");
        let aligned = align(&heard, &known);
        assert_eq!(aligned[0], Some(0));
        assert_eq!(aligned[699], Some(699));
        assert_eq!(aligned[700], Some(701));
        assert_eq!(aligned[999], Some(1000));
        assert_eq!(aligned[1000], None);
        assert_eq!(aligned[1799], Some(1799));
        assert_eq!(aligned.iter().filter(|index| index.is_some()).count(), 1799);
        assert!(aligned
            .iter()
            .flatten()
            .zip(aligned.iter().flatten().skip(1))
            .all(|(a, b)| a < b));
    }
}
