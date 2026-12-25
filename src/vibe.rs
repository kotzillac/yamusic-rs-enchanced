//! «Моя волна» из vibeAnimationNew.js. Общий с Android воркер считает параметры,
//! здесь программный рендерер Slint воспроизводит прозрачный вариант GLSL.
//! Пока страница видна, тикер работает и на паузе с пониженной скоростью.
//!
//! Как в воркере, сначала строим текстуры шума RGBA8 в половинном разрешении и
//! искр 512×1, затем читаем их с линейной фильтрацией в проходе наложения кругов.

use slint::{Rgba8Pixel, SharedPixelBuffer};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use yamusic_core::audio::output::TAP;
use yamusic_core::audio::vibe::ticker::Ticker;
pub use yamusic_core::audio::vibe::Palette;
use yamusic_core::audio::vibe::{Listener, State, Uniforms};

/// Сторона холста: `desktopSizePx` оригинала. Браузер растягивает его на 250% ширины блока.
#[cfg(test)]
const SIZE: usize = 650;
/// `desktopScale`: во сколько раз сцена меньше холста.
const SCALE: f32 = 0.35;
/// `.VibeWidgetAnimation_root_visible { opacity: .8 }`.
const OPACITY: f32 = 0.8;
/// `transition: opacity 1s ease-in-out`.
const FADE_MS: f32 = 1000.0;
/// Пиксели прозрачнее 3/255 не рисуются: на любом фоне они меняют цвет не больше чем на 2/255,
/// а без бледных кончиков лучей прямоугольник кадра, который окно перерисовывает, на треть меньше.
const MIN_ALPHA: u8 = 3;
/// Периодическая текстура искр воркера. Угол пикселя хранится с 7 битами дробной части.
const LUT: usize = 512;
const LUT_SUB: usize = 128;

const CIRCLE_WIDTH_BASE: f32 = 0.8;
const CIRCLE_WIDTH_STEP: f32 = 0.2;
const SPARK_STRENGTH_BASE: f32 = 1.0;
const SPARK_STRENGTH_STEP: f32 = 0.3;
const CIRCLE_RADIUS_BASE: f32 = 0.95;
const CIRCLE_RADIUS_STEP: f32 = 0.15;
const CIRCLE_OFFSET_STEP: f32 = 1.57;
/// Константы шейдера: от округления зависит расположение шва.
#[allow(clippy::approx_constant)]
const PI_GL: f32 = 3.1415;
const INV_TWO_EFFECT_PI: f32 = 0.159_159_63;

// ---------- шейдер ----------

#[inline]
fn fract(x: f32) -> f32 {
    x - x.floor()
}

#[inline]
fn mod289(x: f32) -> f32 {
    x - 289.0 * (x / 289.0).floor()
}

#[inline]
fn permute(x: f32) -> f32 {
    mod289((x * 34.0 + 1.0) * x)
}

/// `smoothstep` GLSL.
#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Симплекс-шум Ashima из шейдера.
fn snoise3(v: [f32; 3]) -> f32 {
    const CX: f32 = 0.166_666_7;
    const CY: f32 = 0.333_333_3;
    let s = (v[0] + v[1] + v[2]) * CY;
    let mut i = [(v[0] + s).floor(), (v[1] + s).floor(), (v[2] + s).floor()];
    let t = (i[0] + i[1] + i[2]) * CX;
    let x0 = [v[0] - i[0] + t, v[1] - i[1] + t, v[2] - i[2] + t];

    let step = |edge: f32, x: f32| if x < edge { 0.0f32 } else { 1.0 };
    let g = [step(x0[1], x0[0]), step(x0[2], x0[1]), step(x0[0], x0[2])];
    let l = [1.0 - g[0], 1.0 - g[1], 1.0 - g[2]];
    let i1 = [g[0].min(l[2]), g[1].min(l[0]), g[2].min(l[1])];
    let i2 = [g[0].max(l[2]), g[1].max(l[0]), g[2].max(l[1])];

    let x1 = [x0[0] - i1[0] + CX, x0[1] - i1[1] + CX, x0[2] - i1[2] + CX];
    let x2 = [x0[0] - i2[0] + 2.0 * CX, x0[1] - i2[1] + 2.0 * CX, x0[2] - i2[2] + 2.0 * CX];
    let x3 = [x0[0] - 1.0 + 3.0 * CX, x0[1] - 1.0 + 3.0 * CX, x0[2] - 1.0 + 3.0 * CX];

    i = [mod289(i[0]), mod289(i[1]), mod289(i[2])];
    let oz = [0.0, i1[2], i2[2], 1.0];
    let oy = [0.0, i1[1], i2[1], 1.0];
    let ox = [0.0, i1[0], i2[0], 1.0];

    const N: f32 = 0.142_857_15;
    let ns = [2.0 * N, 0.5 * N - 1.0, N];
    let corners = [x0, x1, x2, x3];
    let mut sum = 0.0;
    for k in 0..4 {
        let p = permute(permute(permute(i[2] + oz[k]) + i[1] + oy[k]) + i[0] + ox[k]);
        let j = p - 49.0 * (p * ns[2] * ns[2]).floor();
        let x_ = (j * ns[2]).floor();
        let y_ = (j - 7.0 * x_).floor();
        let x = x_ * ns[0] + ns[1];
        let y = y_ * ns[0] + ns[1];
        let h = 1.0 - x.abs() - y.abs();
        let sh = if h > 0.0 { 0.0 } else { -1.0 };
        let mut grad = [x + (x.floor() * 2.0 + 1.0) * sh, y + (y.floor() * 2.0 + 1.0) * sh, h];
        let norm = 1.792_842_9 - 0.853_734_73 * (grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]);
        grad = [grad[0] * norm, grad[1] * norm, grad[2] * norm];
        let c = corners[k];
        let m = (0.6 - (c[0] * c[0] + c[1] * c[1] + c[2] * c[2])).max(0.0);
        let m = m * m;
        sum += m * m * (grad[0] * c[0] + grad[1] * c[1] + grad[2] * c[2]);
    }
    42.0 * sum
}

#[inline]
fn tri(x: f32) -> f32 {
    (fract(x) - 0.5).abs()
}

fn tri_noise(mut p: [f32; 3], time: f32) -> f32 {
    let mut z = 0.4f32;
    let mut rz = 0.1f32;
    let mut bp = p;
    let shift = time * 0.01;
    for _ in 0..5 {
        let q = [bp[0] * 0.01, bp[1] * 0.01, bp[2] * 0.01];
        let dg = [tri(q[2] + tri(q[1] * 20.0)), tri(q[2] + tri(q[0])), tri(q[1] + tri(q[0]))];
        for a in 0..3 {
            p[a] += dg[a] + shift;
            bp[a] *= 4.0;
        }
        z *= 0.9;
        for v in &mut p {
            *v *= 1.6;
        }
        rz += tri(p[2] + tri(0.6 * p[0] + 0.1 * tri(p[1]))) / z;
    }
    smoothstep(0.0, 8.0, rz + (rz + z.sin() * 2.8).sin() * 2.2)
}

/// Искра до квантования и фильтрации в текстуре `vSparkLut`.
fn raw_spark(idx: f32, time: f32) -> f32 {
    let mut shifted = idx * (2.0 * PI_GL) + PI_GL;
    if shifted > std::f32::consts::PI {
        shifted -= std::f32::consts::TAU;
    }
    let mut v = tri_noise([idx, 0.0, 0.0], time);
    let seam = smoothstep(0.9, 1.0, ((shifted + PI_GL) * 0.5).sin());
    if seam > 0.0 {
        let other = shifted * INV_TWO_EFFECT_PI;
        v += (tri_noise([other, 0.0, other], time) - v) * seam;
    }
    v
}

fn shape_spark(raw: f32) -> f32 {
    let v = raw * 0.2 + raw.powi(10);
    smoothstep(0.0, v.max(1e-5), 0.3) * v
}

/// Кривая времени CSS: `cubic-bezier(x1, y1, x2, y2)`.
fn cubic_bezier(x1: f32, y1: f32, x2: f32, y2: f32, x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    let at = |a: f32, b: f32, t: f32| ((1.0 - 3.0 * b + 3.0 * a) * t + (3.0 * b - 6.0 * a)) * t * t + 3.0 * a * t;
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    let mut t = x;
    for _ in 0..24 {
        let v = at(x1, x2, t);
        if (v - x).abs() < 1e-5 {
            break;
        }
        if v < x {
            lo = t;
        } else {
            hi = t;
        }
        t = (lo + hi) / 2.0;
    }
    at(y1, y2, t)
}

/// Таблицы, которые не меняются от кадра к кадру, и рабочие буферы.
struct Renderer {
    res: usize,
    /// Координата сцены по центру пикселя: по x слева направо, по y снизу вверх.
    axis: Vec<f32>,
    /// Место пикселя в таблице искры: отсчёт × `LUT_SUB` + доля.
    angle: Vec<u16>,
    lut: [f32; LUT + 1],
    /// Центры текселей и координаты билинейной выборки для каждой оси.
    noise_axis: Vec<f32>,
    samples: Vec<(usize, usize, f32)>,
    /// RGBA8: общий шум и три круга. Считаем только тексели, попавшие в видимую область.
    noise_cache: Vec<Option<[u8; 4]>>,
    /// Холст целиком и прямоугольник, закрашенный прошлым кадром: чистить нужно только его.
    canvas: Vec<Rgba8Pixel>,
    painted: [usize; 4],
}

/// Кадр: закрашенный прямоугольник холста (x, y, ширина, высота в пикселях) и его
/// пиксели с умноженной альфой.
pub struct Frame {
    pub side: usize,
    pub rect: [usize; 4],
    pub pixels: SharedPixelBuffer<Rgba8Pixel>,
}

/// Постоянные одного круга на кадр.
#[derive(Clone, Copy, Default)]
struct Layer {
    radius: f32,
    width: f32,
    spark_k: f32,
    like: f32,
    react_k: f32,
    strength_base: f32,
    scale: f32,
    shift: [f32; 2],
    softness: f32,
    c1: [f32; 3],
    dc: [f32; 3],
}

impl Renderer {
    fn new(res: usize) -> Renderer {
        let axis: Vec<f32> = (0..res).map(|i| ((i as f32 + 0.5) / res as f32 * 2.0 - 1.0) / SCALE).collect();
        let mut angle = vec![0u16; res * res];
        for row in 0..res {
            let y = axis[res - 1 - row];
            for col in 0..res {
                let x = fract(y.atan2(axis[col]) * INV_TWO_EFFECT_PI + 0.5);
                // Тексели лежат в центрах интервалов. REPEAT соединяет последний и первый.
                let pos = ((x * LUT as f32 - 0.5) * LUT_SUB as f32).round();
                angle[row * res + col] = (pos as i32).rem_euclid((LUT * LUT_SUB) as i32) as u16;
            }
        }
        let side = res.div_ceil(2);
        let noise_axis = (0..side).map(|i| ((i as f32 + 0.5) / side as f32 * 2.0 - 1.0) / SCALE).collect();
        let samples = (0..res).map(|i| {
            let pos = ((i as f32 + 0.5) * side as f32 / res as f32 - 0.5).clamp(0.0, (side - 1) as f32);
            let lo = pos as usize;
            (lo, (lo + 1).min(side - 1), fract(pos))
        }).collect();
        Renderer {
            res,
            axis,
            angle,
            lut: [0.0; LUT + 1],
            noise_axis,
            samples,
            noise_cache: vec![None; side * side],
            canvas: vec![Rgba8Pixel { r: 0, g: 0, b: 0, a: 0 }; res * res],
            painted: [0; 4],
        }
    }

    /// Нарисовать кадр и отдать только его закрашенную часть с прозрачной каймой в 2 пикселя
    /// (чтобы растянутый край сходил на нет): интерфейсу тогда перерисовывать не весь холст,
    /// а одно пятно.
    fn frame(&mut self, u: &Uniforms, circles: usize, opacity: f32, crop: [usize; 4]) -> Frame {
        let [x0, y0, x1, y1] = self.render(u, circles, opacity, crop);
        if x1 <= x0 || y1 <= y0 {
            return Frame { side: self.res, rect: [0, 0, 1, 1], pixels: SharedPixelBuffer::new(1, 1) };
        }
        let res = self.res;
        let (x0, y0) = (x0.saturating_sub(2), y0.saturating_sub(2));
        let (x1, y1) = ((x1 + 2).min(res), (y1 + 2).min(res));
        let (w, h) = (x1 - x0, y1 - y0);
        let mut pixels = SharedPixelBuffer::<Rgba8Pixel>::new(w as u32, h as u32);
        for (row, line) in pixels.make_mut_slice().chunks_exact_mut(w).enumerate() {
            let at = (y0 + row) * res + x0;
            line.copy_from_slice(&self.canvas[at..at + w]);
        }
        Frame { side: res, rect: [x0, y0, w, h], pixels }
    }

    /// В первом проходе шейдера все четыре канала хранятся в одной текстуре.
    fn noise_texel(&mut self, x: usize, y: usize, layers: &[Layer], time: f32) -> [u8; 4] {
        let at = y * self.noise_axis.len() + x;
        if let Some(texel) = self.noise_cache[at] {
            return texel;
        }
        let (ux, uy) = (self.noise_axis[x], self.noise_axis[y]);
        let encode = |n: f32| ((n * 0.5 + 0.5) * 255.0).round() as u8;
        let mut texel = [128; 4];
        texel[0] = encode(snoise3([ux * 1.2, uy * 1.2, time * 0.5]));
        for (i, l) in layers.iter().enumerate() {
            let offset = CIRCLE_OFFSET_STEP * i as f32;
            let lx = ux * l.scale + l.shift[0];
            let ly = uy * l.scale + l.shift[1];
            texel[i + 1] = encode(snoise3([lx * 1.2 + offset, ly * 1.2 + offset, time * 0.5 + offset]));
        }
        self.noise_cache[at] = Some(texel);
        texel
    }

    fn noise(&mut self, col: usize, row: usize, layers: &[Layer], time: f32) -> [f32; 4] {
        let (x0, x1, tx) = self.samples[col];
        let (y0, y1, ty) = self.samples[self.res - 1 - row];
        let a = self.noise_texel(x0, y0, layers, time);
        let b = self.noise_texel(x1, y0, layers, time);
        let c = self.noise_texel(x0, y1, layers, time);
        let d = self.noise_texel(x1, y1, layers, time);
        std::array::from_fn(|ch| {
            let top = a[ch] as f32 + (b[ch] as f32 - a[ch] as f32) * tx;
            let bottom = c[ch] as f32 + (d[ch] as f32 - c[ch] as f32) * tx;
            (top + (bottom - top) * ty) / 255.0
        })
    }

    /// Нарисовать кадр на холсте (`res`×`res`, альфа уже умножена). Вне `crop`
    /// (x0, y0, x1, y1 в пикселях холста) и вне кругов пиксели остаются прозрачными.
    /// Возвращает закрашенный прямоугольник: x0, y0, x1, y1.
    fn render(&mut self, u: &Uniforms, circles: usize, opacity: f32, crop: [usize; 4]) -> [usize; 4] {
        let res = self.res;
        let [px0, py0, px1, py1] = self.painted;
        for row in py0..py1 {
            self.canvas[row * res + px0..row * res + px1].fill(Rgba8Pixel { r: 0, g: 0, b: 0, a: 0 });
        }
        let mut painted = [res, res, 0, 0];
        let time = u.time;
        for (k, v) in self.lut.iter_mut().take(LUT).enumerate() {
            let idx = (k as f32 + 0.5) / LUT as f32 - 0.5;
            *v = (raw_spark(idx, time) * 255.0).round() / 255.0;
        }
        self.lut[LUT] = self.lut[0];
        self.noise_cache.fill(None);

        let mut layers = [Layer::default(); 3];
        for (i, l) in layers.iter_mut().enumerate() {
            let fi = i as f32;
            let like = u.react[i];
            let audio = u.audio[i];
            let [dx, dy, softness, pulse] = u.blobs[i];
            let strength = like.max(audio);
            *l = Layer {
                radius: CIRCLE_RADIUS_BASE - CIRCLE_RADIUS_STEP * fi,
                width: CIRCLE_WIDTH_BASE - CIRCLE_WIDTH_STEP * fi,
                spark_k: SPARK_STRENGTH_BASE - SPARK_STRENGTH_STEP * fi,
                like,
                react_k: like.max(audio * 0.6) * 50.0,
                strength_base: 0.15 * (1.0 + 1.5 * pulse) + 0.3 * strength,
                scale: 1.0 - like * 0.5,
                shift: [dx, dy],
                softness,
                c1: u.colors[i],
                dc: [u.colors[i + 3][0] - u.colors[i][0], u.colors[i + 3][1] - u.colors[i][1], u.colors[i + 3][2] - u.colors[i][2]],
            };
        }
        let circles = circles.min(3);
        let [x0, y0, x1, y1] = crop.map(|v| v.min(res));

        for row in y0..y1 {
            let uy = self.axis[res - 1 - row];
            for col in x0..x1 {
                let ux = self.axis[col];
                let len = (ux * ux + uy * uy).sqrt();
                let pos = self.angle[row * res + col] as usize;
                let (k, f) = (pos / LUT_SUB, (pos % LUT_SUB) as f32 / LUT_SUB as f32);
                let spark = shape_spark(self.lut[k] + (self.lut[k + 1] - self.lut[k]) * f);

                // Край круга без общего шума: шум добавит не больше 0,3.
                let mut edge = [0f32; 3];
                let mut reach = 0f32;
                for i in 0..circles {
                    let l = &layers[i];
                    let base = l.spark_k * spark;
                    edge[i] = l.radius + l.width * 0.5 + base * (1.0 + l.react_k * base);
                    reach = reach.max(edge[i]);
                }
                if len >= reach + 0.3 {
                    continue;
                }
                let noise = self.noise(col, row, &layers[..circles], time);
                let n0 = noise[0] * 2.0 - 1.0;

                let mut rgb = [0f32; 3];
                let mut alpha = 0f32;
                for i in 0..circles {
                    let l = layers[i];
                    let outer = edge[i] + 0.3 * n0;
                    if len >= outer {
                        continue;
                    }
                    let (lx, ly) = (ux * l.scale + l.shift[0], uy * l.scale + l.shift[1]);
                    let llen = (lx * lx + ly * ly).sqrt();
                    let r0 = noise[i + 1];
                    let v0 = 1.0 - smoothstep(r0, r0 + 0.1 + l.softness, llen);
                    let a = v0 * (1.0 - smoothstep(0.5, outer, len));
                    if a <= 0.0 {
                        continue;
                    }
                    let d0 = (llen - r0).abs();
                    let glow = l.strength_base / (1.0 + d0 + d0 * 10.0);
                    let flash = 0.6 * l.like * (1.0 - smoothstep(0.2, outer * 0.8, len));
                    let m = ly * 2.0;
                    for ch in 0..3 {
                        let col = (l.c1[ch] + l.dc[ch] * m + glow).clamp(0.0, 1.0) + flash;
                        rgb[ch] += (col - rgb[ch]) * a;
                    }
                    alpha = alpha.max(a);
                }
                if alpha <= 0.0 {
                    continue;
                }
                // Холст оригинала без premultipliedAlpha: браузер сам умножает цвет на альфу.
                let a = alpha.min(1.0) * opacity;
                let px = |c: f32| (c.clamp(0.0, 1.0) * a * 255.0 + 0.5) as u8;
                let alpha8 = (a * 255.0 + 0.5) as u8;
                if alpha8 < MIN_ALPHA {
                    continue;
                }
                self.canvas[row * res + col] = Rgba8Pixel { r: px(rgb[0]), g: px(rgb[1]), b: px(rgb[2]), a: alpha8 };
                painted = [painted[0].min(col), painted[1].min(row), painted[2].max(col + 1), painted[3].max(row + 1)];
            }
        }
        self.painted = if painted[2] > painted[0] { painted } else { [0; 4] };
        self.painted
    }
}

// ---------- поток анимации ----------

#[derive(Clone, Copy, PartialEq)]
pub struct Settings {
    pub refresh: Duration,
    pub fps: u32,
    pub resolution: usize,
    pub energy: f32,
}

/// Запас в два пикселя нужен для билинейной фильтрации у границ окна.
fn crop_pixels([x0, y0, x1, y1]: [f32; 4], resolution: usize) -> [usize; 4] {
    let side = resolution as f32;
    let lo = |v: f32| (v * side - 2.0).clamp(0.0, side) as usize;
    let hi = |v: f32| (v * side + 2.0).clamp(0.0, side).ceil() as usize;
    [lo(x0), lo(y0), hi(x1), hi(y1)]
}

pub enum Msg {
    /// Страница волны показана или скрыта. При показе пятно проявляется заново за секунду.
    Mount(bool),
    /// Окно видно или свёрнуто: `enable` и `disable` оригинала.
    Visible(bool),
    Playing(bool),
    Like,
    Palette(Palette),
    Settings(Settings),
    /// Видимая часть холста в долях стороны: x0, y0, x1, y1.
    Crop([f32; 4]),
}

/// Что поток анимации сообщает интерфейсу.
pub enum Event {
    Frame(Frame),
    /// Кадры не успевают даже с двумя кругами: дальше показывать неподвижную картинку.
    Fallback(Settings),
}

#[derive(Clone)]
pub struct Vibe {
    tx: Sender<Msg>,
    /// Интерфейс ещё не забрал прошлый кадр: новый рисовать незачем.
    busy: Arc<AtomicBool>,
}

impl Vibe {
    pub fn spawn(settings: Settings, emit: impl Fn(Event) + Send + 'static) -> Vibe {
        let (tx, rx) = channel();
        let busy = Arc::new(AtomicBool::new(false));
        let flag = busy.clone();
        std::thread::Builder::new()
            .name("vibe".into())
            .spawn(move || run(rx, flag, settings, emit))
            .expect("vibe thread");
        Vibe { tx, busy }
    }

    pub fn send(&self, msg: Msg) {
        let _ = self.tx.send(msg);
    }

    /// Интерфейс показал кадр.
    pub fn frame_shown(&self) {
        self.busy.store(false, Ordering::Release);
    }
}

fn run(rx: Receiver<Msg>, busy: Arc<AtomicBool>, mut settings: Settings, emit: impl Fn(Event)) {
    let mut state = State::default();
    let mut renderer: Option<Renderer> = None;
    let (mut mounted, mut visible, mut playing) = (false, true, false);
    let mut palette: Option<Palette> = None;
    let mut crop = [0.0, 0.0, 1.0, 1.0];
    let mut circles = 3;
    let mut fallback = false;
    let mut ticker = Ticker::new(settings.fps.into());
    // Часы воркера в миллисекундах: по ним идут отложенные шаги лайка.
    let clock = Instant::now();
    let ms = |t: Instant| t.duration_since(clock).as_secs_f64() * 1000.0;
    let mut started = clock;
    let mut shown_at = clock;
    let mut listener = Listener::new(clock);
    // Замер скорости, как у оригинала: среднее за 10 секунд, три плохих замера подряд.
    let (mut spent, mut frames, mut slow) = (Duration::ZERO, 0u32, 0u32);

    loop {
        let active = mounted && visible && !fallback;
        // Звук нужен анализатору, только пока пятно играет на экране.
        TAP.listen(active && playing);
        let msg = if active {
            let next = started + ticker.next_frame(settings.refresh);
            match rx.recv_timeout(next.saturating_duration_since(Instant::now())) {
                Ok(m) => Some(m),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return,
            }
        } else {
            match rx.recv() {
                Ok(m) => Some(m),
                Err(_) => return,
            }
        };
        if let Some(msg) = msg {
            let now = Instant::now();
            if !active {
                // Пока кадры стояли, время воркера не шло: тикер начинает с этого момента.
                started = now;
                ticker = Ticker::new(settings.fps.into());
            }
            match msg {
                Msg::Mount(on) => {
                    if on && !mounted {
                        // Оригинал при каждом показе страницы создаёт воркер заново: случайное
                        // начало времени и исходные цвета, из которых пятно переходит к нужным.
                        state = State::default();
                        if let Some(p) = palette {
                            state.apply(p);
                        }
                        if playing {
                            state.play();
                        } else {
                            state.idle();
                        }
                        shown_at = now;
                        fallback = false;
                    }
                    if !on {
                        // Таблицы и холст без страницы волны не нужны.
                        renderer = None;
                    }
                    mounted = on;
                }
                Msg::Visible(on) => visible = on,
                Msg::Playing(on) => {
                    playing = on;
                    if on {
                        state.play();
                    } else {
                        state.idle();
                    }
                }
                Msg::Like => state.like(ms(now)),
                Msg::Palette(p) => {
                    palette = Some(p);
                    state.apply(p);
                }
                Msg::Crop(c) => crop = c,
                Msg::Settings(s) => {
                    if settings.fps != s.fps {
                        started = now;
                        ticker = Ticker::new(s.fps.into());
                    }
                    if settings.fps != s.fps || settings.resolution != s.resolution {
                        (spent, frames, slow) = (Duration::ZERO, 0, 0);
                    }
                    if settings.resolution != s.resolution {
                        renderer = None;
                        circles = 3;
                    }
                    settings = s;
                    fallback = false;
                }
            }
            continue;
        }

        let now = Instant::now();
        let elapsed = now.duration_since(started).as_secs_f64();
        let period = settings.refresh.as_secs_f64();
        let display_ms = (elapsed / period).floor() * period * 1000.0;
        let Some(dt) = ticker.tick(display_ms) else { continue };
        // Страница оригинала шлёт воркеру уровни звука, только пока трек играет.
        if playing {
            state.listen(&mut listener, now);
        }
        state.fire_timers(ms(now));
        state.update_with_energy(dt, settings.energy.into());
        if busy.swap(true, Ordering::AcqRel) {
            continue;
        }
        let fade = (now.duration_since(shown_at).as_secs_f32() * 1000.0 / FADE_MS).min(1.0);
        let opacity = OPACITY * cubic_bezier(0.42, 0.0, 0.58, 1.0, fade);
        let canvas = renderer.get_or_insert_with(|| Renderer::new(settings.resolution));
        let frame = canvas.frame(&state.uniforms(), circles, opacity, crop_pixels(crop, canvas.res));
        emit(Event::Frame(frame));
        spent += now.elapsed();
        frames += 1;
        if frames >= settings.fps * 10 {
            let per_frame = spent / frames;
            (spent, frames) = (Duration::ZERO, 0);
            // На низкой частоте даём рендереру весь интервал между кадрами.
            let budget = Duration::from_secs_f64(1.0 / settings.fps.min(20) as f64);
            if per_frame > budget {
                slow += 1;
            } else {
                slow = 0;
            }
            if slow >= 3 {
                slow = 0;
                if circles == 3 {
                    circles = 2;
                } else {
                    fallback = true;
                    renderer = None;
                    emit(Event::Fallback(settings));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RES: usize = yamusic_core::config::DEFAULT_VIBE_RESOLUTION as usize;

    #[test]
    fn crop_follows_canvas_resolution() {
        let crop = [0.25, 0.0, 0.75, 1.0];
        assert_eq!(crop_pixels(crop, 125), [29, 0, 96, 125]);
        assert_eq!(crop_pixels(crop, 325), [79, 0, 246, 325]);
        assert_eq!(crop_pixels(crop, 650), [160, 0, 490, 650]);
    }

    #[test]
    fn frame_uses_selected_resolution() {
        let u = dump_uniforms(1234.5, 0.5, 0.0);
        for side in [125, RES, 650, 1000] {
            let mut renderer = Renderer::new(side);
            let frame = renderer.frame(&u, 3, OPACITY, [0, 0, side, side]);
            let [x, y, w, h] = frame.rect;
            assert_eq!(frame.side, side);
            assert!(w > 1 && h > 1 && x + w <= side && y + h <= side);
            assert_eq!((frame.pixels.width(), frame.pixels.height()), (w as u32, h as u32));
        }
    }

    #[test]
    fn cached_shader_matches_worker_pixels() {
        // Три прохода GLSL из vibeAnimationNew.js на GLES, прозрачный кадр с активным лайком.
        // Нечётная сторона заодно проверяет округление размера кэша шума до 63×63.
        let mut renderer = Renderer::new(125);
        renderer.render(&dump_uniforms(1234.5, 0.4, 0.7), 3, 1.0, [0, 0, 125, 125]);
        for (x, y, rgba) in [
            (58, 50, [86, 181, 249, 249]),
            (80, 56, [118, 33, 137, 172]),
            (73, 41, [11, 1, 10, 53]),
            (62, 62, [132, 255, 255, 255]),
            (56, 81, [23, 10, 59, 101]),
            (37, 76, [28, 7, 41, 96]),
        ] {
            let p = renderer.canvas[y * 125 + x];
            let actual = [p.r, p.g, p.b, p.a];
            assert!(actual.iter().zip(rgba).all(|(a, b)| a.abs_diff(b) <= 4), "({x}, {y}): {actual:?} ≠ {rgba:?}");
        }
    }

    #[test]
    fn lite_animation_ignores_audio_of_the_third_layer() {
        let mut renderer = Renderer::new(RES);
        let mut frame = |audio| {
            let mut u = dump_uniforms(1234.5, 0.0, 0.0);
            u.audio = audio;
            renderer.render(&u, 2, OPACITY, [0, 0, RES, RES]);
            renderer.canvas.clone()
        };
        let resting = frame([0.0; 3]);
        assert!(frame([1.0, 0.0, 0.0]) != resting);
        assert!(frame([0.0, 0.0, 1.0]) == resting);
    }

    #[test]
    fn noise_stays_in_range() {
        let mut max = 0f32;
        for i in 0..4000 {
            let f = i as f32 * 0.137;
            let v = snoise3([f.sin() * 3.0, f.cos() * 3.0, f * 0.31]);
            assert!(v.is_finite());
            max = max.max(v.abs());
        }
        assert!(max > 0.5 && max <= 1.01, "{max}");
    }

    #[test]
    fn bezier_ends() {
        assert!(cubic_bezier(0.42, 0.0, 0.58, 1.0, 0.0).abs() < 1e-4);
        assert!((cubic_bezier(0.42, 0.0, 0.58, 1.0, 1.0) - 1.0).abs() < 1e-4);
        assert!((cubic_bezier(0.42, 0.0, 0.58, 1.0, 0.5) - 0.5).abs() < 1e-3);
    }

    /// Цвета кадра при hue=271 и Math.random() = 0.5.
    fn dump_uniforms(time: f32, audio: f32, react: f32) -> Uniforms {
        let colors = [
            [0.8333333, 0.0, 1.0], [0.1833333, 0.0, 1.0], [0.0, 0.8166667, 1.0],
            [1.0, 0.0, 0.5833333], [0.7666667, 0.0, 1.0], [0.0, 0.2333333, 1.0],
        ];
        Uniforms { time, blobs: Uniforms::blob_params(time.into()), colors, audio: [audio; 3], react: [react; 3] }
    }

    /// Холст поверх фона страницы #121212 — как в браузере.
    fn over_page(r: &Renderer) -> Vec<[f32; 3]> {
        r.canvas.iter().map(|p| [p.r, p.g, p.b].map(|c| c as f32 + 18.0 * (1.0 - p.a as f32 / 255.0))).collect()
    }

    /// Билинейно растянуть картинку `side`×`side` до `to`×`to`, как это делает окно.
    fn upscale(img: &[[f32; 3]], side: usize, to: usize) -> Vec<[f32; 3]> {
        let at = |x: usize, y: usize| img[y.min(side - 1) * side + x.min(side - 1)];
        let mut out = Vec::with_capacity(to * to);
        for y in 0..to {
            let fy = ((y as f32 + 0.5) * side as f32 / to as f32 - 0.5).max(0.0);
            for x in 0..to {
                let fx = ((x as f32 + 0.5) * side as f32 / to as f32 - 0.5).max(0.0);
                let (ix, iy, tx, ty) = (fx as usize, fy as usize, fract(fx), fract(fy));
                let mut px = [0f32; 3];
                for (c, p) in px.iter_mut().enumerate() {
                    let top = at(ix, iy)[c] * (1.0 - tx) + at(ix + 1, iy)[c] * tx;
                    let bottom = at(ix, iy + 1)[c] * (1.0 - tx) + at(ix + 1, iy + 1)[c] * tx;
                    *p = top * (1.0 - ty) + bottom * ty;
                }
                out.push(px);
            }
        }
        out
    }

    /// Сравнить кадры на экране при обычном и полном разрешении с учётом
    /// масштабирования и половинной текстуры шума на каждом холсте.
    #[test]
    fn default_canvas_looks_like_reference() {
        for (time, audio, react) in [(1234.5, 0.0, 0.0), (3141.7, 0.4, 0.7), (60.2, 1.0, 0.0)] {
            let u = dump_uniforms(time, audio, react);
            let (mut full, mut standard) = (Renderer::new(SIZE), Renderer::new(RES));
            full.render(&u, 3, OPACITY, [0, 0, SIZE, SIZE]);
            standard.render(&u, 3, OPACITY, [0, 0, RES, RES]);
            // Холст на экране: 650 → 1950 (окно 1900 px в ширину при масштабе 100%).
            let to = SIZE * 3;
            let (a, b) = (upscale(&over_page(&full), SIZE, to), upscale(&over_page(&standard), RES, to));
            let diffs: Vec<f32> = a.iter().zip(&b).flat_map(|(p, q)| (0..3).map(move |c| (p[c] - q[c]).abs())).collect();
            let mean = diffs.iter().sum::<f32>() / diffs.len() as f32;
            let mut sorted = diffs;
            sorted.sort_by(f32::total_cmp);
            let p999 = sorted[sorted.len() * 999 / 1000];
            println!("время {time}: средняя разница {mean:.2}, 99,9% пикселей не дальше {p999:.0} из 255");
            assert!(mean < 0.5 && p999 < 10.0, "время {time}: средняя {mean}, 99,9% — {p999}");
        }
    }

    /// Кадр для сверки с шейдером оригинала (tools/ref форка) и замер скорости:
    /// `VIBE_DUMP=out.png cargo test --release vibe::tests::dump -- --nocapture`.
    #[test]
    fn dump() {
        let Ok(path) = std::env::var("VIBE_DUMP") else { return };
        let get = |name: &str, default: f32| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
        let u = dump_uniforms(get("VIBE_TIME", 1234.5), get("VIBE_AUDIO", 0.0), get("VIBE_REACT", 0.0));
        let res = get("VIBE_RES", RES as f32) as usize;
        let mut r = Renderer::new(res);
        let started = Instant::now();
        let rounds = 20;
        let mut rect = [0; 4];
        for _ in 0..rounds {
            rect = r.frame(&u, 3, 1.0, [0, 0, res, res]).rect;
        }
        println!("кадр {res}×{res}: {:?}, пятно {rect:?}", started.elapsed() / rounds);
        let page = upscale(&over_page(&r), res, SIZE);
        let mut img = image::RgbImage::new(SIZE as u32, SIZE as u32);
        for (p, o) in page.iter().zip(img.pixels_mut()) {
            *o = image::Rgb(p.map(|c| (c + 0.5) as u8));
        }
        img.save(path).unwrap();
    }
}
