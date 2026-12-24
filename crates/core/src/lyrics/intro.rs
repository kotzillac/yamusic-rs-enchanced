//! Conservative detection of a leading gap before audio recognition.

const SAMPLE_RATE: usize = 16_000;
const FRAME: usize = SAMPLE_RATE / 50;
const PRE_ROLL: usize = SAMPLE_RATE * 180 / 1000;
const WINDOW: usize = 12; // 240 ms
const ACTIVE_FRAMES: usize = 9;

/// Return the number of leading samples safe to omit from 16 kHz mono audio.
/// Only isolated vocals permit skipping low-level background or short spikes.
/// Uncertain audio, including a stem without sustained activity, is left intact.
pub(super) fn trim_samples(pcm: &[f32], separated: bool) -> usize {
    let mut levels = Vec::with_capacity(pcm.len().div_ceil(FRAME));
    for frame in pcm.chunks(FRAME) {
        let mut energy = 0.0;
        let mut peak = 0.0_f32;
        for &sample in frame {
            if !sample.is_finite() {
                return 0;
            }
            energy += sample * sample;
            peak = peak.max(sample.abs());
        }
        levels.push(((energy / frame.len() as f32).sqrt(), peak));
    }
    if levels.len() < WINDOW {
        return 0;
    }
    if !separated {
        // A mixed track may start with a quiet instrument or vocal. Stop at
        // the first frame containing anything more than near-silence.
        let first = levels
            .iter()
            .position(|&(rms, peak)| rms > 0.00035 || peak > 0.002);
        return first.map_or(0, |frame| (frame * FRAME).saturating_sub(PRE_ROLL));
    }

    // Estimate a reference vocal level from a robust upper quantile instead
    // of the loudest sample. Cap the threshold to retain quieter syllables.
    let mut sorted: Vec<_> = levels.iter().map(|&(rms, _)| rms).collect();
    let quantile = (sorted.len() - 1) * 95 / 100;
    let reference = *sorted.select_nth_unstable_by(quantile, f32::total_cmp).1;
    let floor = (reference * 0.06).clamp(0.001, 0.006);

    for first in 0..=levels.len() - WINDOW {
        if levels[first].0 < floor {
            continue;
        }
        // Estimate the local residual noise from the preceding second. A few
        // loud frames have little effect on the median.
        let preceding = &levels[first.saturating_sub(50)..first];
        let background = if preceding.len() >= WINDOW {
            let mut local = [0.0; 50];
            for (slot, &(rms, _)) in local.iter_mut().zip(preceding) {
                *slot = rms;
            }
            let local = &mut local[..preceding.len()];
            *local
                .select_nth_unstable_by(local.len() / 2, f32::total_cmp)
                .1
        } else {
            0.0
        };
        let threshold = floor.max(background * 2.5);
        if levels[first].0 < threshold {
            continue;
        }
        let active = levels[first..first + WINDOW]
            .iter()
            .filter(|&&(rms, _)| rms >= threshold)
            .count();
        if active >= ACTIVE_FRAMES {
            return (first * FRAME).saturating_sub(PRE_ROLL);
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_and_unsupported_audio_are_not_trimmed() {
        for separated in [false, true] {
            assert_eq!(trim_samples(&vec![0.0; 4 * SAMPLE_RATE], separated), 0);
            assert_eq!(trim_samples(&[0.0, f32::NAN], separated), 0);
            assert_eq!(trim_samples(&[], separated), 0);
        }
    }

    #[test]
    fn separated_audio_ignores_short_spike_and_quiet_background() {
        let mut pcm = vec![0.002; 10 * SAMPLE_RATE];
        pcm[SAMPLE_RATE..SAMPLE_RATE + FRAME].fill(0.5);
        pcm.extend(vec![0.1; SAMPLE_RATE]);
        assert_eq!(trim_samples(&pcm, true), 10 * SAMPLE_RATE - PRE_ROLL);
        assert_eq!(trim_samples(&pcm, false), 0);
    }

    #[test]
    fn mixed_audio_trims_only_leading_near_silence() {
        let mut pcm = vec![0.0001; 3 * SAMPLE_RATE];
        pcm.extend(vec![0.004; SAMPLE_RATE]);
        assert_eq!(trim_samples(&pcm, false), 3 * SAMPLE_RATE - PRE_ROLL);
        pcm[FRAME * 2] = 0.01;
        assert_eq!(trim_samples(&pcm, false), 0);
    }

    #[test]
    fn immediate_vocals_and_isolated_spikes_are_conservative() {
        let mut pcm = vec![0.0; 5 * SAMPLE_RATE];
        pcm[..SAMPLE_RATE].fill(0.04);
        assert_eq!(trim_samples(&pcm, true), 0);
        pcm[..SAMPLE_RATE].fill(0.0);
        pcm[2 * SAMPLE_RATE..2 * SAMPLE_RATE + FRAME].fill(0.5);
        assert_eq!(trim_samples(&pcm, true), 0);
    }
}
