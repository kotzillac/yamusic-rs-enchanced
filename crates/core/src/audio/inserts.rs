//! Подстановка сэмплов на шкале времени оригинального трека.

use std::sync::Arc;
use std::time::Duration;

use rodio::{source::SeekError, Source};

pub(crate) struct Clip {
    /// Позиция в чередующихся сэмплах всех каналов исходника.
    pub start: u64,
    pub samples: Vec<f32>,
}

impl Clip {
    fn end(&self) -> u64 {
        self.start.saturating_add(self.samples.len() as u64)
    }
}

pub(crate) struct Inserts<S> {
    source: S,
    clips: Arc<[Clip]>,
    position: u64,
    next_clip: usize,
}

impl<S> Inserts<S> {
    /// Вставки упорядочены по времени, не пересекаются и выровнены по границам кадров.
    pub(crate) fn new(source: S, clips: impl Into<Arc<[Clip]>>) -> Self {
        Self {
            source,
            clips: clips.into(),
            position: 0,
            next_clip: 0,
        }
    }
}

impl<S: Source<Item = f32>> Iterator for Inserts<S> {
    type Item = f32;

    fn next(&mut self) -> Option<Self::Item> {
        let original = self.source.next()?;
        let Some(clip) = self.clips.get(self.next_clip) else {
            return Some(original);
        };
        let position = self.position;
        self.position += 1;
        if position < clip.start {
            return Some(original);
        }
        if self.position >= clip.end() {
            self.next_clip += 1;
        }
        Some(clip.samples[(position - clip.start) as usize])
    }
}

impl<S: Source<Item = f32>> Source for Inserts<S> {
    fn current_frame_len(&self) -> Option<usize> {
        self.source.current_frame_len()
    }

    fn channels(&self) -> u16 {
        self.source.channels()
    }

    fn sample_rate(&self) -> u32 {
        self.source.sample_rate()
    }

    fn total_duration(&self) -> Option<Duration> {
        self.source.total_duration()
    }

    fn try_seek(&mut self, pos: Duration) -> Result<(), SeekError> {
        self.source.try_seek(pos)?;
        if !self.clips.is_empty() {
            let frames = pos.as_nanos() * u128::from(self.sample_rate()) / 1_000_000_000;
            let samples = frames * u128::from(self.channels());
            self.position = u64::try_from(samples).unwrap_or(u64::MAX);
            self.next_clip = self
                .clips
                .partition_point(|clip| clip.end() <= self.position);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // По два сэмпла на миллисекунду, чтобы проверить и каналы, и границы.
    struct Stereo(usize);

    impl Iterator for Stereo {
        type Item = f32;

        fn next(&mut self) -> Option<f32> {
            if self.0 >= 16 {
                return None;
            }
            let sample = self.0 as f32;
            self.0 += 1;
            Some(sample)
        }
    }

    impl Source for Stereo {
        fn current_frame_len(&self) -> Option<usize> {
            None
        }

        fn channels(&self) -> u16 {
            2
        }

        fn sample_rate(&self) -> u32 {
            1000
        }

        fn total_duration(&self) -> Option<Duration> {
            Some(Duration::from_millis(8))
        }

        fn try_seek(&mut self, pos: Duration) -> Result<(), SeekError> {
            self.0 = pos.as_millis().min(8) as usize * 2;
            Ok(())
        }
    }

    fn with_clips() -> Inserts<Stereo> {
        Inserts::new(
            Stereo(0),
            vec![
                Clip {
                    start: 2,
                    samples: vec![20., 21., 22., 23.],
                },
                Clip {
                    start: 6,
                    samples: vec![30., 31.],
                },
                Clip {
                    start: 12,
                    samples: vec![40., 41., 42., 43., 44., 45.],
                },
            ],
        )
    }

    #[test]
    fn replaces_intervals_and_keeps_track_length() {
        let source = with_clips();
        assert_eq!(source.total_duration(), Some(Duration::from_millis(8)));
        assert_eq!(
            source.collect::<Vec<_>>(),
            [0., 1., 20., 21., 22., 23., 30., 31., 8., 9., 10., 11., 40., 41., 42., 43.]
        );
    }

    #[test]
    fn seeks_inside_and_across_inserts() {
        let mut source = with_clips();
        source.try_seek(Duration::from_millis(2)).unwrap();
        assert_eq!(
            source.by_ref().take(6).collect::<Vec<_>>(),
            [22., 23., 30., 31., 8., 9.]
        );
        source.try_seek(Duration::from_millis(4)).unwrap();
        assert_eq!(source.next(), Some(8.));
        source.try_seek(Duration::from_millis(1)).unwrap();
        assert_eq!(source.next(), Some(20.));
    }

    #[test]
    fn empty_inserts_pass_the_original_source_through() {
        let mut source = Inserts::new(Stereo(0), Vec::new());
        assert_eq!(
            source.by_ref().collect::<Vec<_>>(),
            Stereo(0).collect::<Vec<_>>()
        );
        source.try_seek(Duration::from_millis(3)).unwrap();
        assert_eq!(source.collect::<Vec<_>>(), Stereo(6).collect::<Vec<_>>());
    }
}
