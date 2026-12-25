//! Параметры шейдера «Моей волны» и анализ звука для анимации.

pub mod ticker;

use super::output::TAP;
use std::time::{Duration, Instant};

/// Непрерывные фильтры для трёх полос. На звуковом потоке остаётся только запись в кольцо.
struct Analyzer {
    rate: u32,
    bass_alpha: f32,
    mid_alpha: f32,
    bass: [f32; 3],
    mid: f32,
    power: [f32; 3],
    frames: u32,
    levels: [f64; 3],
}

impl Analyzer {
    fn new(rate: u32) -> Self {
        let alpha = |hz: f32| 1.0 - (-std::f32::consts::TAU * hz / rate as f32).exp();
        Self {
            rate,
            bass_alpha: alpha(180.0),
            mid_alpha: alpha(2000.0),
            bass: [0.0; 3],
            mid: 0.0,
            power: [0.0; 3],
            frames: 0,
            levels: [0.0; 3],
        }
    }

    fn push(&mut self, sample: f32) {
        // Три каскада выделяют нижнюю полосу для первого круга.
        let mut low = sample;
        for pole in &mut self.bass {
            *pole += self.bass_alpha * (low - *pole);
            low = *pole;
        }
        self.mid += self.mid_alpha * (sample - self.mid);
        for (sum, value) in self.power.iter_mut().zip([low, self.mid - low, sample - self.mid]) {
            *sum += value * value;
        }
        self.frames += 1;
        if self.frames >= self.rate / 100 {
            let rms = self.power.map(|p| (p / self.frames as f32).sqrt());
            self.power = [0.0; 3];
            self.frames = 0;
            self.levels = rms.map(|v| ((1.0 + 100.0 * f64::from(v)).ln() / 3.5).min(1.0));
        }
    }
}

pub struct Listener {
    cursor: usize,
    changed: Instant,
    analyzer: Analyzer,
}

impl Listener {
    pub fn new(now: Instant) -> Self {
        Self { cursor: TAP.position(), changed: now, analyzer: Analyzer::new(44_100) }
    }

    fn read(&mut self, now: Instant) -> [f64; 3] {
        let analyzer = &mut self.analyzer;
        if now.duration_since(self.changed) >= Duration::from_millis(150) {
            *analyzer = Analyzer::new(analyzer.rate);
            self.changed = now;
        }
        let before = self.cursor;
        TAP.read(&mut self.cursor, |sample, rate| {
            if rate != analyzer.rate {
                *analyzer = Analyzer::new(rate);
            }
            analyzer.push(sample);
        });
        if self.cursor != before {
            self.changed = now;
        }
        analyzer.levels
    }
}

// ---------- состояние воркера ----------

/// Случайные числа воркера: начало времени и разброс оттенков. Точность не важна.
struct Rng {
    state: u64,
    /// Постоянное значение вместо случайного: так порт сверяется с воркером оригинала.
    fixed: Option<f64>,
}

impl Rng {
    fn new() -> Rng {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        Rng { state: nanos | 1, fixed: None }
    }

    #[cfg(test)]
    fn fixed(value: f64) -> Rng {
        Rng { state: 1, fixed: Some(value) }
    }

    fn unit(&mut self) -> f64 {
        if let Some(v) = self.fixed {
            return v;
        }
        let s = &mut self.state;
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 11) as f64 / (1u64 << 53) as f64
    }

    /// `Math.floor(Math.random() * (max - min + 1)) + min`.
    fn range(&mut self, min: f64, max: f64) -> f64 {
        (self.unit() * (max.floor() - min + 1.0)).floor() + min
    }
}

/// Плавное значение воркера: каждый кадр подходит к цели на долю, растущую со временем.
/// Когда время перехода вышло, значение встаёт точно на цель.
#[derive(Clone, Copy)]
struct Tween {
    cur: f64,
    target: f64,
    elapsed: f64,
    duration: f64,
}

impl Tween {
    fn new(v: f64, duration: f64) -> Tween {
        Tween { cur: v, target: v, elapsed: 0.0, duration }
    }

    fn update(&mut self, target: f64) {
        self.target = target;
        self.elapsed = 0.0;
    }

    fn next(&mut self, dt: f64) {
        let k = (self.elapsed / self.duration).clamp(0.0, 1.0);
        self.elapsed += dt;
        self.cur += (self.target - self.cur) * k;
    }
}

fn hue_color(h: f64) -> [f64; 3] {
    hsl_color([h, 1.0, 0.5])
}

fn hsl_color([h, s, l]: [f64; 3]) -> [f64; 3] {
    let amplitude = s * l.min(1.0 - l);
    let f = |n: f64| {
        let k = (n + h / 30.0) % 12.0;
        l - amplitude * (k - 3.0).min(9.0 - k).clamp(-1.0, 1.0)
    };
    [f(0.0), f(8.0), f(4.0)]
}

/// Цвет, все три канала которого идут к цели за 3 секунды.
#[derive(Clone, Copy)]
struct Tint([Tween; 3]);

impl Tint {
    fn new(hue: f64) -> Tint {
        Tint(hue_color(hue).map(|c| Tween::new(c, 3000.0)))
    }

    fn update(&mut self, rgb: [f64; 3]) {
        for (t, c) in self.0.iter_mut().zip(rgb) {
            t.update(c);
        }
    }

    fn value(&self) -> [f32; 3] {
        self.0.map(|t| t.cur as f32)
    }
}

/// Настройки трека из playAnimation. Без оттенка воркер показывает исходные цвета.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Palette {
    hue: Option<f64>,
    collection_hue: f64,
    custom: Option<[[f64; 3]; 3]>,
    energy: f64,
}

impl Palette {
    pub const DEFAULT: Palette = Palette { hue: None, collection_hue: 10.0, custom: None, energy: 0.6 };

    pub fn from_hue(hue: f64) -> Palette {
        Palette { hue: Some(hue.clamp(0.0, 360.0)), ..Self::DEFAULT }
    }

    /// customColors: для каждого круга (оттенок в градусах, насыщенность, светлота).
    pub fn from_hsl(top: [f64; 3], middle: [f64; 3], bottom: [f64; 3]) -> Palette {
        let custom = [top, middle, bottom].map(|[h, s, l]| [h.clamp(0.0, 360.0), s.clamp(0.0, 1.0), l.clamp(0.0, 1.0)]);
        Palette { custom: Some(custom), ..Self::DEFAULT }
    }

    pub fn with_collection_hue(self, collection_hue: f64) -> Palette {
        Palette { collection_hue, ..self }
    }

    fn use_default(self) -> bool {
        self.hue.is_none() && self.custom.is_none()
    }

    pub fn with_energy(self, energy: f64) -> Palette {
        Palette { energy, ..self }
    }
}

fn shifted(hue: f64) -> f64 {
    (hue + 280.0) % 360.0
}

fn wrap(hue: f64, base: f64) -> f64 {
    if (280.0..360.0).contains(&base) { hue % 360.0 } else { hue }
}

/// Шесть цветов шейдера: начало и конец градиента каждого круга.
struct Colors {
    top: [Tint; 2],
    middle: [Tint; 2],
    bottom: [Tint; 2],
}

impl Colors {
    /// Начальные цвета воркера: `collectionHue` по умолчанию 10.
    fn new(rng: &mut Rng) -> Colors {
        let e = shifted(Palette::DEFAULT.collection_hue);
        let i = wrap(e + rng.range(30.0, 40.0), e);
        Colors { top: [Tint::new(50.0), Tint::new(50.0)], middle: [Tint::new(300.0), Tint::new(320.0)], bottom: [Tint::new(e), Tint::new(i)] }
    }

    fn tints(&mut self) -> impl Iterator<Item = &mut Tween> {
        [&mut self.top, &mut self.middle, &mut self.bottom].into_iter().flatten().flat_map(|t| t.0.iter_mut())
    }

    fn update(&mut self, palette: Palette, rng: &mut Rng) {
        if let Some(custom) = palette.custom {
            for (pair, hsl) in [&mut self.top, &mut self.middle, &mut self.bottom].into_iter().zip(custom) {
                for tint in pair {
                    tint.update(hsl_color(hsl));
                }
            }
            return;
        }
        let Some(hue) = palette.hue.filter(|&h| h != 0.0 && palette.collection_hue != 0.0) else {
            return;
        };
        // В gt.update() все четыре сдвига отсчитываются в порядке вызовов Math.random().
        let top = shifted(hue);
        let middle = wrap(top + rng.range(40.0, 80.0), top);
        let bottom = shifted(palette.collection_hue);
        for (pair, base) in [(&mut self.top, top), (&mut self.middle, middle), (&mut self.bottom, bottom)] {
            pair[0].update(hue_color(base));
            pair[1].update(hue_color(wrap(base + rng.range(30.0, 40.0), top)));
        }
    }

    fn next(&mut self, dt: f64) {
        self.tints().for_each(|t| t.next(dt));
    }

    /// Порядок `vColor`: начала нижнего, среднего и верхнего круга, затем их концы.
    fn ordered(&self) -> [&Tint; 6] {
        [&self.bottom[0], &self.middle[0], &self.top[0], &self.bottom[1], &self.middle[1], &self.top[1]]
    }

    fn value(&self) -> [[f32; 3]; 6] {
        self.ordered().map(Tint::value)
    }
}

/// Юниформы шейдера на один кадр.
#[derive(Clone, Copy, Debug)]
pub struct Uniforms {
    pub time: f32,
    pub blobs: [[f32; 4]; 3],
    pub colors: [[f32; 3]; 6],
    pub audio: [f32; 3],
    pub react: [f32; 3],
}

impl Uniforms {
    /// syncBlobParams: смещение, ширина перехода и яркость слоя. До записи
    /// в Float32Array воркер считает фазы по исходному времени двойной точности.
    pub fn blob_params(time: f64) -> [[f32; 4]; 3] {
        const ROTATION: [[f64; 3]; 3] = [[-0.3, 0.3, 0.2], [-0.3, -0.3, -0.2], [-0.3, -0.3, 0.2]];
        std::array::from_fn(|i| {
            let [x, y, speed] = ROTATION[i];
            let (sin, cos) = (time * speed).sin_cos();
            let offset = 1.57 * i as f64;
            [x * cos - y * sin, x * sin + y * cos, (time + offset).sin() + 1.0, -(time * 2.0 + offset * 0.5).sin() * 0.5].map(|v| v as f32)
        })
    }
}

/// Состояние воркера между кадрами.
pub struct State {
    rng: Rng,
    palette: Palette,
    playing: bool,
    default_colors: [[f32; 3]; 6],
    energy: Tween,
    time: f64,
    colors: Colors,
    audio: [f64; 3],
    audio_ratio: Tween,
    freq: Option<[f64; 3]>,
    react: [Tween; 3],
    /// Отложенные шаги анимации лайка: (когда по часам воркера в мс, какой круг, к какому значению).
    timers: Vec<(f64, usize, f64)>,
}

impl Default for State {
    fn default() -> Self {
        State::new(Rng::new())
    }
}

impl State {
    fn new(mut rng: Rng) -> State {
        let time = (3600.0 * rng.unit()).floor();
        let colors = Colors::new(&mut rng);
        State {
            rng,
            palette: Palette::DEFAULT,
            playing: false,
            default_colors: colors.value(),
            energy: Tween::new(0.2, 250.0),
            time,
            colors,
            audio: [0.0; 3],
            audio_ratio: Tween::new(0.0, 1000.0),
            freq: None,
            react: [Tween::new(0.0, 600.0); 3],
            timers: Vec::new(),
        }
    }

    pub fn apply(&mut self, palette: Palette) {
        let hue_changed = self.palette.hue != palette.hue || self.palette.collection_hue != palette.collection_hue || self.palette.custom != palette.custom;
        if hue_changed {
            self.colors.update(palette, &mut self.rng);
        }
        if self.playing && palette.energy != 0.0 {
            let target = 0.4 * (palette.energy + 1.0);
            if hue_changed {
                self.energy.update(target);
            } else {
                self.update_energy(target);
            }
        }
        self.palette = palette;
    }

    /// UPDATE_ENERGY передаёт готовую скорость, включая ноль, и сохраняет ход перехода.
    pub fn update_energy(&mut self, target: f64) {
        self.energy.target = target;
    }

    pub fn play(&mut self) {
        self.playing = true;
        self.audio_ratio.update(1.0);
        // applySettings воркера пропускает нулевую энергию.
        if self.palette.energy != 0.0 {
            self.energy.update(0.4 * (self.palette.energy + 1.0));
        }
    }

    pub fn listen(&mut self, listener: &mut Listener, now: Instant) {
        self.freq = Some(listener.read(now));
    }

    pub fn idle(&mut self) {
        self.playing = false;
        self.energy.update(0.2);
        self.audio_ratio.update(0.0);
    }

    /// Лайк: круги вспыхивают по очереди и гаснут через 0,85–1,05 секунды.
    pub fn like(&mut self, now: f64) {
        self.fire_timers(now);
        self.react[0].update(0.7);
        for (ms, circle, value) in [(100.0, 1, 0.7), (150.0, 2, 0.7), (850.0, 0, 0.0), (950.0, 1, 0.0), (1050.0, 2, 0.0)] {
            self.timers.push((now + ms, circle, value));
        }
        self.timers.sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    /// Сработать таймерам, чьё время пришло: у оригинала это `setTimeout` между кадрами.
    pub fn fire_timers(&mut self, now: f64) {
        let due = self.timers.partition_point(|&(at, _, _)| at <= now);
        for (_, circle, value) in self.timers.drain(..due) {
            self.react[circle].update(value);
        }
    }

    pub fn update(&mut self, dt: f64) {
        self.update_with_energy(dt, 1.0);
    }

    /// Множитель меняет ход шейдерного времени, сохраняя темп реакции на звук и лайки.
    pub fn update_with_energy(&mut self, dt: f64, energy: f64) {
        self.energy.next(dt);
        self.colors.next(dt);
        // При useDefaultHue геттер воркера заново выбирает конец нижнего градиента каждый кадр.
        if self.palette.use_default() {
            self.default_colors = Colors::new(&mut self.rng).value();
        }
        self.react.iter_mut().for_each(|t| t.next(dt));
        self.time = (self.time + self.energy.cur * dt * energy / 1000.0) % 86400.0;
        if let Some(freq) = self.freq {
            self.audio_ratio.next(dt);
            // Время полного спада в миллисекундах: низкие, средние, высокие.
            for ((a, f), release) in self.audio.iter_mut().zip(freq).zip([350.0, 500.0, 220.0]) {
                *a = audio_param(*a, f, dt, release) * self.audio_ratio.cur;
            }
        }
    }

    /// Неподвижный кадр с целевой палитрой. Часы и переходы анимации не меняются.
    pub fn still(&self) -> Uniforms {
        let colors = if !self.palette.use_default() {
            self.colors.ordered().map(|t| t.0.map(|v| v.target as f32))
        } else {
            self.default_colors
        };
        Uniforms { time: self.time as f32, blobs: Uniforms::blob_params(self.time), colors, audio: [0.0; 3], react: [0.0; 3] }
    }

    pub fn uniforms(&self) -> Uniforms {
        let colors = if !self.palette.use_default() { self.colors.value() } else { self.default_colors };
        Uniforms { time: self.time as f32, blobs: Uniforms::blob_params(self.time), colors, audio: self.audio.map(|v| v as f32), react: self.react.map(|t| t.cur as f32) }
    }
}

/// Уровень полосы растёт сразу, а спадает пропорционально времени между кадрами.
fn audio_param(prev: f64, new: f64, dt: f64, release: f64) -> f64 {
    let (s, n) = (prev.clamp(0.0, 1.0), new.clamp(0.0, 1.0));
    if n > s {
        n
    } else if n < s {
        s - (s - n).min(dt.max(0.0) / release.max(1.0))
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_scales_motion_only() {
        let frame = |energy| {
            let mut state = State::new(Rng::fixed(0.5));
            state.time = 0.0;
            state.play();
            state.freq = Some([0.9, 0.7, 0.5]);
            state.like(0.0);
            state.update_with_energy(40.0, energy);
            state.uniforms()
        };
        let normal = frame(1.0);
        for energy in [0.5, 2.0] {
            let scaled = frame(energy);
            assert_eq!(scaled.time, normal.time * energy as f32);
            assert_eq!(scaled.audio, normal.audio);
            assert_eq!(scaled.react, normal.react);
        }
    }

    #[test]
    fn idle_keeps_moving_after_sound_and_like_fade() {
        let mut state = State::new(Rng::fixed(0.5));
        state.play();
        state.freq = Some([0.9, 0.7, 0.5]);
        for _ in 0..30 {
            state.update(40.0);
        }
        state.like(0.0);
        state.idle();
        for frame in 1..=50 {
            state.fire_timers(frame as f64 * 40.0);
            state.update(40.0);
        }
        let u = state.uniforms();
        assert_eq!(u.audio, [0.0; 3]);
        assert_eq!(u.react, [0.0; 3]);
        state.update(40.0);
        assert!((state.uniforms().time - u.time - 0.008).abs() < 0.0002);
    }

    #[test]
    fn gradients_match_worker() {
        let mut state = State::new(Rng::fixed(0.5));
        assert_eq!(state.uniforms().colors, [290., 300., 50., 325., 320., 50.].map(|h| hue_color(h).map(|v| v as f32)));
        state.apply(Palette::from_hue(55.0));
        let still = state.still();
        assert_ne!(still.colors, state.uniforms().colors);
        state.update(3000.0);
        state.update(40.0);
        assert_eq!(still.colors, state.uniforms().colors);
        assert_eq!(state.uniforms().colors, [290., 35., 335., 325., 70., 10.].map(|h| hue_color(h).map(|v| v as f32)));
    }

    #[test]
    fn audio_bands_follow_the_dominant_frequency() {
        for rate in [44_100, 48_000, 96_000] {
            for (band, hz) in [60.0, 700.0, 8000.0].into_iter().enumerate() {
                let mut analyzer = Analyzer::new(rate);
                for i in 0..rate / 10 {
                    analyzer.push(0.1 * (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin());
                }
                let levels = analyzer.levels;
                assert!(levels[band] > 0.5);
                assert_eq!(levels[band], levels.into_iter().fold(0.0, f64::max));
            }
        }
    }

    #[test]
    fn overlapping_likes_fire_in_deadline_order() {
        let mut state = State::default();
        state.like(0.0);
        state.like(830.0);
        state.fire_timers(1100.0);
        assert_eq!(state.react.map(|t| t.target), [0.0; 3]);
        state.like(1200.0);
        state.like(2100.0);
        state.fire_timers(2300.0);
        assert_eq!(state.react.map(|t| t.target), [0.7; 3]);
    }

    #[test]
    fn zero_settings_and_energy_retarget_match_worker() {
        let mut state = State::new(Rng::fixed(0.5));
        let initial = state.still().colors;
        state.apply(Palette::from_hue(0.0).with_energy(0.0));
        state.play();
        state.update(125.0);
        assert_eq!(state.still().colors, initial);
        assert_eq!(state.energy.cur, 0.2);
        state.apply(Palette::from_hue(0.0).with_energy(0.5));
        state.update(40.0);
        assert!((state.energy.cur - 0.4).abs() < 1e-9);
    }

    #[test]
    fn custom_hsl_overrides_both_gradient_ends() {
        let mut state = State::new(Rng::fixed(0.5));
        state.apply(Palette::from_hsl([40.0, 0.2, 0.8], [120.0, 0.7, 0.3], [210.0, 1.5, 0.7]));
        state.update(3000.0);
        state.update(40.0);
        let rgb = [[0.4, 0.7, 1.0], [0.09, 0.51, 0.09], [0.84, 0.81333333, 0.76]];
        assert_eq!(state.uniforms().colors, [rgb[0], rgb[1], rgb[2], rgb[0], rgb[1], rgb[2]]);
        state.apply(Palette::from_hue(55.0).with_collection_hue(80.0));
        assert_eq!(state.still().colors[0], [1.0, 0.0, 0.0]);
    }

    #[test]
    fn direct_energy_accepts_zero_without_restarting_transition() {
        let mut state = State::new(Rng::fixed(0.5));
        state.play();
        state.update(250.0);
        state.update_energy(0.0);
        let time = state.time;
        state.update(40.0);
        assert_eq!(state.time, time);
    }

    #[test]
    fn audio_release_depends_on_band_and_elapsed_time() {
        let mut state = State {
            audio_ratio: Tween::new(1.0, 1000.0),
            freq: Some([1.0; 3]),
            ..State::default()
        };
        state.update(10.0);
        assert_eq!(state.audio, [1.0; 3]);
        state.freq = Some([0.0; 3]);
        state.update(175.0);
        assert_eq!(state.audio, [0.5, 0.65, 1.0 - 175.0 / 220.0]);
        state.update(175.0);
        assert_eq!(state.uniforms().audio, [0.0, 0.3, 0.0]);
    }

    /// Тот же сценарий, что проигран настоящему воркеру оригинала (кадры монитора 60 Гц,
    /// тикер 25 кадров/с, `Math.random() = 0.5`): покой, игра со звуком, лайк, снова покой.
    /// Возвращает юниформы каждого кадра.
    fn replay() -> Vec<Uniforms> {
        let mut state = State::new(Rng::fixed(0.5));
        let mut out = Vec::new();
        let mut now = 0.0;
        let mut ticker = ticker::Ticker::default();
        let mut run = |state: &mut State, ms: f64, now: &mut f64, out: &mut Vec<Uniforms>| {
            let end = *now + ms;
            while *now + 1000.0 / 60.0 <= end + 1e-9 {
                *now += 1000.0 / 60.0;
                state.fire_timers(*now);
                if let Some(n) = ticker.tick(*now) {
                    state.update(n);
                    out.push(state.uniforms());
                }
            }
        };
        state.apply(Palette::DEFAULT);
        state.idle();
        run(&mut state, 2000.0, &mut now, &mut out);
        state.apply(Palette::from_hue(271.0).with_energy(0.75));
        state.play();
        for i in 0..100 {
            let v = 0.5 + 0.5 * (i as f64 * 0.37).sin();
            state.freq = Some([v, v * 0.8, v * 0.5]);
            run(&mut state, 40.0, &mut now, &mut out);
            if i == 40 {
                state.like(now);
            }
        }
        state.idle();
        state.apply(Palette::DEFAULT);
        run(&mut state, 3000.0, &mut now, &mut out);
        out
    }

    /// Кадры vibeAnimationNew.js при hue=271, energy=0.75 и collectionHue=10.
    /// Номер кадра, vTime, начало верхнего градиента, vAudio[0] и vReact[0].
    const ORIGINAL: &[(usize, f32, [f32; 3], f32, f32)] = &[
        (10, 1800.09, [1.0, 0.8333333, 0.0], 0.0, 0.0),
        (30, 1800.25, [1.0, 0.8333333, 0.0], 0.0, 0.0),
        (70, 1800.9374, [0.042906005, 0.81738174, 0.957094], 0.7533451, 0.0),
        (90, 1801.4974, [9.809592e-7, 0.81666666, 0.99999905], 0.17047463, 0.56506366),
        (110, 1802.0574, [9.091106e-17, 0.81666666, 1.0], 0.9767034, 0.20692062),
        (130, 1802.6174, [0.0, 0.81666666, 1.0], 0.3163254, 0.0),
        (150, 1802.8756, [1.0, 0.8333333, 0.0], 1.6077607e-5, 0.0),
        (170, 1803.0355, [1.0, 0.8333333, 0.0], 0.0, 0.0),
        (200, 1803.2756, [1.0, 0.8333333, 0.0], 0.0, 0.0),
    ];

    #[test]
    fn state_matches_original_worker() {
        let frames = replay();
        assert_eq!(frames.len(), 208);
        // vAudio, vReact и vBlobParams всех трёх слоёв во время затухания лайка.
        assert_eq!(frames[110].audio, [0.9767034, 0.7813627, 0.4883517]);
        assert_eq!(frames[110].react, [0.20692062, 0.44510674, 0.7]);
        assert_eq!(frames[110].blobs, [
            [-0.03655988, -0.4226859, 0.062006675, 0.3251585],
            [-0.03655988, 0.4226859, 1.3459063, 0.49848777],
            [0.4226859, -0.03655988, 1.9385443, 0.3800903],
        ]);
        for &(i, time, color, audio, react) in ORIGINAL {
            let u = frames[i];
            let close = |a: f32, b: f32| (a - b).abs() < 2e-5 * b.abs().max(1.0);
            assert_eq!(u.time, time, "кадр {i}");
            for ch in 0..3 {
                assert!(close(u.colors[2][ch], color[ch]), "кадр {i}: цвет {:?} вместо {color:?}", u.colors[2]);
            }
            assert!(close(u.audio[0], audio), "кадр {i}: звук {} вместо {audio}", u.audio[0]);
            assert!(close(u.react[0], react), "кадр {i}: лайк {} вместо {react}", u.react[0]);
        }
    }
}
