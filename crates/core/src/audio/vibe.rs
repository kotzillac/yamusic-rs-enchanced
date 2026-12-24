//! Параметры шейдера «Моей волны» и анализ звука по модели vibeAnimation.js.

use super::output::{TAP, TAP_LEN};
use std::time::{Duration, Instant};

// ---------- звук ----------

/// Размер окна анализатора: `analyser.fftSize = 32`.
const FFT: usize = TAP_LEN;

/// Средние уровни трёх полос, как `getAverageFrequencies` оригинала: 0–250, 500–2000 и
/// 2000–4000 Гц. Ширину полосы оригинал считает как `sampleRate / frequencyBinCount`,
/// то есть вдвое шире настоящей, — так и оставлено, иначе отклик был бы другим.
fn bands(x: &[f32; FFT], rate: u32) -> [f64; 3] {
    let bytes = byte_frequency_data(x);
    let width = rate.max(8000) as f64 / (FFT / 2) as f64;
    let mut out = [0f64; 3];
    for (o, (low, high)) in out.iter_mut().zip([(0.0, 250.0), (500.0, 2000.0), (2000.0, 4000.0)]) {
        let (a, b) = ((low / width).floor() as usize, (high / width).floor() as usize);
        let sum: f64 = (a..=b).map(|i| bytes.get(i).copied().unwrap_or(0) as f64 / 256.0).sum();
        *o = sum / (b - a + 1) as f64;
    }
    out
}

/// `AnalyserNode.getByteFrequencyData` при `smoothingTimeConstant = 0`: окно Блэкмана, БПФ,
/// модуль, делённый на размер окна, децибелы от −100 до −30 в байт.
fn byte_frequency_data(x: &[f32; FFT]) -> [u8; FFT / 2] {
    use std::f64::consts::PI;
    let mut w = [0f64; FFT];
    for (i, v) in w.iter_mut().enumerate() {
        let p = i as f64 / FFT as f64;
        let window = 0.42 - 0.5 * (2.0 * PI * p).cos() + 0.08 * (4.0 * PI * p).cos();
        *v = x[i] as f64 * window;
    }
    let mut out = [0u8; FFT / 2];
    for (k, o) in out.iter_mut().enumerate() {
        let (mut re, mut im) = (0f64, 0f64);
        for (n, v) in w.iter().enumerate() {
            let a = 2.0 * PI * (k * n) as f64 / FFT as f64;
            re += v * a.cos();
            im -= v * a.sin();
        }
        let mag = (re * re + im * im).sqrt() / FFT as f64;
        let db = if mag == 0.0 { -100.0 } else { 20.0 * mag.log10() };
        *o = (255.0 * (db + 100.0) / 70.0).clamp(0.0, 255.0) as u8;
    }
    out
}

/// Чтение отвода звука ([`TAP`]): если звуковой поток не писал дольше 150 мс (выход закрыт
/// или переоткрывается), в кольце старые сэмплы — для анализатора это тишина.
pub struct Listener {
    writes: u32,
    changed: Instant,
}

impl Listener {
    pub fn new(now: Instant) -> Self {
        Self { writes: 0, changed: now }
    }

    pub fn bands(&mut self, now: Instant) -> [f64; 3] {
        let (writes, samples, rate) = TAP.snapshot();
        if writes != self.writes {
            self.writes = writes;
            self.changed = now;
        }
        let fresh = now.duration_since(self.changed) < Duration::from_millis(150);
        bands(if fresh { &samples } else { &[0.0; FFT] }, rate)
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

/// Воркер переводит оттенок HSL в RGB при насыщенности 100% и светлоте 50%.
fn hue_color(h: f64) -> [f64; 3] {
    let f = |n: f64| {
        let k = (n + h / 30.0) % 12.0;
        0.5 - 0.5 * (k - 3.0).min(9.0 - k).clamp(-1.0, 1.0)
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

    fn update(&mut self, hue: f64) {
        for (t, c) in self.0.iter_mut().zip(hue_color(hue)) {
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
    energy: f64,
}

impl Palette {
    pub const DEFAULT: Palette = Palette { hue: None, energy: 0.6 };

    pub fn from_hue(hue: f64) -> Palette {
        Palette { hue: Some(hue.clamp(0.0, 360.0)), ..Self::DEFAULT }
    }

    pub fn with_energy(self, energy: f64) -> Palette {
        Palette { energy, ..self }
    }
}

/// У приложения нет collectionHue, поэтому берём значение по умолчанию из воркера.
const COLLECTION_HUE: f64 = 10.0;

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
        let e = shifted(COLLECTION_HUE);
        let i = wrap(e + rng.range(30.0, 40.0), e);
        Colors { top: [Tint::new(50.0), Tint::new(50.0)], middle: [Tint::new(300.0), Tint::new(320.0)], bottom: [Tint::new(e), Tint::new(i)] }
    }

    fn tints(&mut self) -> impl Iterator<Item = &mut Tween> {
        [&mut self.top, &mut self.middle, &mut self.bottom].into_iter().flatten().flat_map(|t| t.0.iter_mut())
    }

    /// В dt.update() все четыре сдвига отсчитываются в порядке вызовов Math.random().
    fn update(&mut self, hue: f64, rng: &mut Rng) {
        let top = shifted(hue);
        let middle = wrap(top + rng.range(40.0, 80.0), top);
        let bottom = shifted(COLLECTION_HUE);
        for (pair, base) in [(&mut self.top, top), (&mut self.middle, middle), (&mut self.bottom, bottom)] {
            pair[0].update(base);
            pair[1].update(wrap(base + rng.range(30.0, 40.0), top));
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
    pub colors: [[f32; 3]; 6],
    pub audio: [f32; 3],
    pub react: [f32; 3],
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
    pub freq: Option<[f64; 3]>,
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
        if let Some(hue) = palette.hue {
            self.colors.update(hue, &mut self.rng);
        }
        if self.playing && self.palette.energy != palette.energy {
            self.energy.update(0.4 * (palette.energy + 1.0));
        }
        self.palette = palette;
    }

    pub fn play(&mut self) {
        self.playing = true;
        self.audio_ratio.update(1.0);
        self.energy.update(0.4 * (self.palette.energy + 1.0));
    }

    pub fn idle(&mut self) {
        self.playing = false;
        self.energy.update(0.2);
        self.audio_ratio.update(0.0);
    }

    /// Лайк: круги вспыхивают по очереди и гаснут через 0,85–1,05 секунды.
    pub fn like(&mut self, now: f64) {
        self.react[0].update(0.7);
        for (ms, circle, value) in [(100.0, 1, 0.7), (150.0, 2, 0.7), (850.0, 0, 0.0), (950.0, 1, 0.0), (1050.0, 2, 0.0)] {
            self.timers.push((now + ms, circle, value));
        }
    }

    /// Сработать таймерам, чьё время пришло: у оригинала это `setTimeout` между кадрами.
    pub fn fire_timers(&mut self, now: f64) {
        let mut due = Vec::new();
        self.timers.retain(|&(at, circle, value)| {
            let fire = at <= now;
            if fire {
                due.push((circle, value));
            }
            !fire
        });
        for (circle, value) in due {
            self.react[circle].update(value);
        }
    }

    pub fn update(&mut self, dt: f64) {
        self.energy.next(dt);
        self.colors.next(dt);
        // При useDefaultHue геттер воркера заново выбирает конец нижнего градиента каждый кадр.
        if self.palette.hue.is_none() {
            self.default_colors = Colors::new(&mut self.rng).value();
        }
        self.react.iter_mut().for_each(|t| t.next(dt));
        self.time = (self.time + self.energy.cur * dt / 1000.0) % 86400.0;
        if let Some(freq) = self.freq {
            self.audio_ratio.next(dt);
            for (a, f) in self.audio.iter_mut().zip(freq) {
                *a = audio_param(*a, f) * self.audio_ratio.cur;
            }
        }
    }

    /// Неподвижный кадр с целевой палитрой. Часы и переходы анимации не меняются.
    pub fn still(&self) -> Uniforms {
        let colors = if self.palette.hue.is_some() {
            self.colors.ordered().map(|t| t.0.map(|v| v.target as f32))
        } else {
            self.default_colors
        };
        Uniforms { time: self.time as f32, colors, audio: [0.0; 3], react: [0.0; 3] }
    }

    pub fn uniforms(&self) -> Uniforms {
        let colors = if self.palette.hue.is_some() { self.colors.value() } else { self.default_colors };
        Uniforms { time: self.time as f32, colors, audio: self.audio.map(|v| v as f32), react: self.react.map(|t| t.cur as f32) }
    }
}

/// Уровень полосы растёт сразу, а спадает не быстрее 0,02 за кадр.
fn audio_param(prev: f64, new: f64) -> f64 {
    let (s, n) = (prev.clamp(0.0, 1.0), new.clamp(0.0, 1.0));
    if n > s {
        n
    } else if n < s {
        s - (s - n).min(0.02)
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn silence_and_full_scale() {
        assert_eq!(byte_frequency_data(&[0.0; FFT]), [0; FFT / 2]);
        // Постоянный уровень 1: нулевая полоса на пределе шкалы.
        assert_eq!(byte_frequency_data(&[1.0; FFT])[0], 255);
        assert_eq!(bands(&[0.0; FFT], 48_000), [0.0; 3]);
    }

    /// Тот же сценарий, что проигран настоящему воркеру оригинала (кадры монитора 60 Гц,
    /// тикер 25 кадров/с, `Math.random() = 0.5`): покой, игра со звуком, лайк, снова покой.
    /// Возвращает юниформы каждого кадра.
    fn replay() -> Vec<Uniforms> {
        let mut state = State::new(Rng::fixed(0.5));
        let mut out = Vec::new();
        let (mut now, mut ticked) = (0f64, 0f64);
        let mut run = |state: &mut State, ms: f64, now: &mut f64, out: &mut Vec<Uniforms>| {
            let end = *now + ms;
            while *now + 1000.0 / 60.0 <= end + 1e-9 {
                *now += 1000.0 / 60.0;
                state.fire_timers(*now);
                let n = *now - ticked;
                if n >= 40.0 - 0.1 {
                    ticked = *now - n % 40.0;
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

    /// Кадры vibeAnimation.js при hue=271, energy=0.75 и collectionHue=10.
    /// Номер кадра, vTime, начало верхнего градиента, vAudio[0] и vReact[0].
    const ORIGINAL: &[(usize, f32, [f32; 3], f32, f32)] = &[
        (10, 1800.1046, [1.0, 0.8333333, 0.0], 0.0, 0.0),
        (30, 1800.2966, [1.0, 0.8333333, 0.0], 0.0, 0.0),
        (70, 1801.0151, [0.0955896, 0.8182598, 0.9044104], 0.8395811, 0.0),
        (90, 1801.6918, [0.0000013, 0.8166667, 0.9999987], 0.97871494, 0.0),
        (110, 1802.3615, [0.0, 0.8166667, 1.0], 0.91876316, 0.7),
        (130, 1803.0452, [0.0, 0.8166667, 1.0], 0.8589911, 3.0908723e-6),
        (150, 1803.6993, [1.0, 0.8333333, 0.0], 0.76190007, 0.0),
        (170, 1803.9065, [1.0, 0.8333333, 0.0], 3.62753e-11, 0.0),
        (210, 1804.2798, [1.0, 0.8333333, 0.0], 0.0, 0.0),
    ];

    #[test]
    fn state_matches_original_worker() {
        let frames = replay();
        for &(i, time, color, audio, react) in ORIGINAL {
            let u = frames[i];
            let close = |a: f32, b: f32| (a - b).abs() < 2e-5 * b.abs().max(1.0);
            assert!(close(u.time, time), "кадр {i}: время {} вместо {time}", u.time);
            for ch in 0..3 {
                assert!(close(u.colors[2][ch], color[ch]), "кадр {i}: цвет {:?} вместо {color:?}", u.colors[2]);
            }
            assert!(close(u.audio[0], audio), "кадр {i}: звук {} вместо {audio}", u.audio[0]);
            assert!(close(u.react[0], react), "кадр {i}: лайк {} вместо {react}", u.react[0]);
        }
    }
}
