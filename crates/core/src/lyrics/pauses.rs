//! Detect a pause before a word when alignment stretches the previous word
//! all the way to the next onset. Input is mono PCM at 16 kHz.

pub(super) fn quiet_before(pcm: &[f32], onset: f32) -> bool {
    const FRAME: usize = 320; // 20 ms
    const BEFORE: usize = 12;
    const AFTER: usize = 12;
    const PAUSE: usize = 7; // 140 ms
    const SLACK: usize = 3; // 60 ms of alignment uncertainty
    if !onset.is_finite() || onset < 0. || onset >= pcm.len() as f32 / 16_000. {
        return false;
    }
    let at = (onset * 16_000.).round() as usize;
    let Some(start) = at.checked_sub(BEFORE * FRAME) else {
        return false;
    };
    let Some(window) = pcm.get(start..at + AFTER * FRAME) else {
        return false;
    };
    let mut energy = [0.; BEFORE + AFTER];
    for (level, frame) in energy.iter_mut().zip(window.as_chunks::<FRAME>().0) {
        *level = frame.iter().map(|sample| sample * sample).sum::<f32>() / FRAME as f32;
        if !level.is_finite() {
            return false;
        }
    }
    // Use the median after the onset so a single transient cannot mimic speech.
    let tail = &mut energy[BEFORE + SLACK..];
    let (_, median, _) = tail.select_nth_unstable_by(tail.len() / 2, f32::total_cmp);
    let active = *median;
    active > 1e-7
        && energy[BEFORE - PAUSE - SLACK..BEFORE + SLACK]
            .windows(PAUSE)
            .any(|gap| gap.iter().all(|&level| level < active * 0.04))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_sustained_dip_at_different_gains_and_onset_offsets() {
        for gain in [0.01, 0.5] {
            let mut samples = vec![gain; 16_000];
            samples[4800..8000].fill(gain * 0.1);
            for onset in [0.46, 0.5, 0.54] {
                assert!(quiet_before(&samples, onset));
            }
            assert!(!quiet_before(&samples, 0.7));
        }
    }

    #[test]
    fn ignores_brief_dips_isolated_peaks_and_invalid_windows() {
        let mut samples = vec![0.1; 16_000];
        samples[6720..8000].fill(0.);
        assert!(!quiet_before(&samples, 0.5));
        samples.fill(0.);
        samples[9600] = 1.;
        assert!(!quiet_before(&samples, 0.5));
        assert!(!quiet_before(&[], 0.5));
        for onset in [0., 0.99, -1., f32::NAN, f32::INFINITY] {
            assert!(!quiet_before(&samples, onset));
        }
    }
}
