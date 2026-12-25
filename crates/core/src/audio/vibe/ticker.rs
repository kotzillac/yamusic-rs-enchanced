//! Тикер vibeAnimationNew.js. Кадры привязаны к общей сетке, а шаг анимации
//! равен промежутку между двумя фактическими отрисовками.

use std::time::Duration;

pub struct Ticker {
    interval_ms: f64,
    next_ms: f64,
    last_ms: f64,
}

impl Default for Ticker {
    fn default() -> Self {
        Self::new(25.0)
    }
}

impl Ticker {
    pub fn new(fps: f64) -> Self {
        let interval_ms = 1000.0 / fps;
        Self { interval_ms, next_ms: interval_ms, last_ms: 0.0 }
    }

    fn deadline(&self) -> f64 {
        self.next_ms - (self.interval_ms * 0.05).min(1.0)
    }

    /// Время с запуска тикера в миллисекундах, как отметка requestAnimationFrame.
    pub fn tick(&mut self, now_ms: f64) -> Option<f64> {
        if now_ms < self.deadline() {
            return None;
        }
        let elapsed = now_ms - self.last_ms;
        self.last_ms = now_ms;
        let skipped = ((now_ms - self.next_ms).max(0.0) / self.interval_ms).floor();
        self.next_ms += (skipped + 1.0) * self.interval_ms;
        Some(elapsed)
    }

    /// На десктопе поток рисует независимо от окна. Будим его на ближайшем
    /// подходящем кадре монитора, пропуская промежуточные пробуждения.
    pub fn next_frame(&self, refresh: Duration) -> Duration {
        let period = refresh.as_secs_f64() * 1000.0;
        refresh.mul_f64((self.deadline() / period).ceil())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn early_frame_consumes_the_deadline_once() {
        let mut ticker = Ticker::default();
        assert_eq!(ticker.tick(38.99), None);
        assert_eq!(ticker.tick(39.0), Some(39.0));
        assert_eq!(ticker.tick(40.0), None);
        assert_eq!(ticker.next_frame(Duration::from_millis(1)), Duration::from_millis(79));
        assert_eq!(ticker.tick(80.0), Some(41.0));
    }

    #[test]
    fn high_fps_scales_tolerance() {
        let mut ticker = Ticker::new(100.0);
        assert_eq!(ticker.tick(9.49), None);
        assert_eq!(ticker.tick(9.5), Some(9.5));
        assert_eq!(ticker.tick(20.0), Some(10.5));
    }

    #[test]
    fn display_frames_use_actual_delta() {
        let mut ticker = Ticker::default();
        let refresh = Duration::from_secs_f64(1.0 / 60.0);
        for (frame, step) in [(3, 50.0), (5, 33.333333), (8, 50.0), (10, 33.333333), (12, 33.333333)] {
            let next = ticker.next_frame(refresh);
            assert_eq!(next, refresh * frame);
            let dt = ticker.tick(next.as_secs_f64() * 1000.0).unwrap();
            assert!((dt - step).abs() < 0.001);
        }
    }

    #[test]
    fn skipped_frames_advance_once() {
        let mut ticker = Ticker::default();
        assert_eq!(ticker.tick(20.0), None);
        assert_eq!(ticker.tick(135.0), Some(135.0));
        assert_eq!(ticker.tick(150.0), None);
        assert_eq!(ticker.tick(160.0), Some(25.0));
    }
}
