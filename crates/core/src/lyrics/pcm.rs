//! Преобразование полного аудиопотока к формату моделей распознавания.

use crate::audio::ahead::Resampler;
use rodio::Source;
use std::time::Duration;

const MAX_SECONDS: usize = 20 * 60;

/// Читаем целые кадры независимо от границ пакетов декодера. Это особенно
/// важно при пересчёте частоты: фаза фильтра не должна сбрасываться между
/// пакетами, а левый и правый каналы не должны терять соответствие.
pub(super) fn convert(
    source: impl Source<Item = f32>,
    channels: u16,
    rate: u32,
    check: impl Fn() -> Result<(), String>,
) -> Result<Vec<f32>, String> {
    let input_channels = source.channels();
    if input_channels == 0 || source.sample_rate() == 0 || rate == 0 || !matches!(channels, 1 | 2) {
        return Err("Некорректный формат аудио для распознавания".into());
    }
    let input = Frames {
        source,
        input_channels,
        channels,
        pending: None,
    };
    let mut pcm = Vec::new();
    let limit = rate as usize * channels as usize * MAX_SECONDS;
    for sample in Resampler::new(input, rate) {
        if pcm.len().is_multiple_of(65536) {
            check()?;
        }
        if pcm.len() >= limit {
            return Err("Для распознавания выберите трек до 20 минут".into());
        }
        pcm.push(sample);
    }
    check()?;
    if pcm.is_empty() {
        return Err("В треке нет звука для распознавания".into());
    }
    Ok(pcm)
}

/// Неполный последний кадр отбрасывается целиком. Моно дублируется для
/// выделения вокала, при распознавании напрямую усредняются все каналы.
struct Frames<S> {
    source: S,
    input_channels: u16,
    channels: u16,
    pending: Option<f32>,
}

impl<S: Source<Item = f32>> Iterator for Frames<S> {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if let Some(right) = self.pending.take() {
            return Some(right);
        }
        let left = self.source.next()?;
        let right = if self.input_channels > 1 {
            self.source.next()?
        } else {
            left
        };
        let mut sum = if self.input_channels > 1 {
            left + right
        } else {
            left
        };
        for _ in 2..self.input_channels {
            sum += self.source.next()?;
        }
        if self.channels == 1 {
            Some(sum / f32::from(self.input_channels))
        } else {
            self.pending = Some(right);
            Some(left)
        }
    }
}

impl<S: Source<Item = f32>> Source for Frames<S> {
    fn current_frame_len(&self) -> Option<usize> {
        None
    }

    fn channels(&self) -> u16 {
        self.channels
    }

    fn sample_rate(&self) -> u32 {
        self.source.sample_rate()
    }

    fn total_duration(&self) -> Option<Duration> {
        self.source.total_duration()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    struct Fragmented {
        inner: std::vec::IntoIter<f32>,
        channels: u16,
        rate: u32,
        packet: usize,
    }

    impl Iterator for Fragmented {
        type Item = f32;
        fn next(&mut self) -> Option<f32> {
            self.packet = (self.packet + 1) % 11;
            self.inner.next()
        }
    }

    impl Source for Fragmented {
        fn current_frame_len(&self) -> Option<usize> {
            Some((11 - self.packet).min(self.inner.len()).max(1))
        }
        fn channels(&self) -> u16 {
            self.channels
        }
        fn sample_rate(&self) -> u32 {
            self.rate
        }
        fn total_duration(&self) -> Option<Duration> {
            None
        }
    }

    fn source(samples: Vec<f32>, channels: u16, rate: u32) -> Fragmented {
        Fragmented {
            inner: samples.into_iter(),
            channels,
            rate,
            packet: 0,
        }
    }

    #[test]
    fn fragmented_stereo_is_aligned_and_preserves_duration() {
        let frames = 4801;
        let audio: Vec<_> = (0..frames)
            .flat_map(|i| {
                let value = (i as f32 * 0.01).sin();
                [value, -value]
            })
            .collect();
        let stereo = convert(source(audio.clone(), 2, 48000), 2, 44100, || Ok(())).unwrap();
        assert_eq!(stereo.len(), (frames * 44100usize).div_ceil(48000) * 2);
        assert!(stereo
            .as_chunks::<2>()
            .0
            .iter()
            .all(|pair| (pair[0] + pair[1]).abs() < 1e-6));
        let mono = convert(source(audio, 2, 48000), 1, 16000, || Ok(())).unwrap();
        assert_eq!(mono.len(), (frames * 16000usize).div_ceil(48000));
        assert!(mono.iter().all(|&sample| sample == 0.0));
    }

    #[test]
    fn mono_is_duplicated_for_vocal_model() {
        let audio = vec![0.25; 32001];
        let stereo = convert(source(audio, 1, 32000), 2, 44100, || Ok(())).unwrap();
        assert_eq!(stereo.len(), 88204);
        assert!(stereo
            .as_chunks::<2>()
            .0
            .iter()
            .all(|pair| pair[0] == pair[1]));
    }

    #[test]
    fn empty_or_incomplete_frame_has_clear_error() {
        assert!(convert(source(vec![], 2, 44100), 2, 44100, || Ok(())).is_err());
        assert!(convert(source(vec![0.25], 2, 44100), 2, 44100, || Ok(())).is_err());
        let stereo = convert(source(vec![0.25, 0.5, 0.9], 2, 44100), 2, 44100, || Ok(())).unwrap();
        assert_eq!(stereo, vec![0.25, 0.5]);
        let resampled =
            convert(source(vec![0.25, 0.5, 0.9], 2, 48000), 2, 44100, || Ok(())).unwrap();
        assert_eq!(resampled.len(), 2);
    }
}
