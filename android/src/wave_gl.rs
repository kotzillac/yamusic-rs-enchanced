//! Фон «Моей волны». Состояние воркера общее с десктопом, кадр рисует GLES перед Slint.
//! При 100% текстура втрое меньше экрана по обеим осям, на экран её растягивает билинейная фильтрация.

use glow::HasContext;
use std::time::{Duration, Instant};
use yamusic_core::api::Mood;
use yamusic_core::audio::output::TAP;
use yamusic_core::audio::vibe::ticker::Ticker;
use yamusic_core::audio::vibe::{Listener, Palette, State, Uniforms};
use yamusic_core::config::log;

/// База процентной шкалы в profile.slint, независимая от настроек по умолчанию.
const BASE_RESOLUTION: i32 = 325;
const DOWNSCALE: i32 = 3;
const SCENE_OFFSET_Y: f32 = -0.225;

const VERTEX: &str = "attribute vec2 a_position;
varying highp vec2 v_uv;
void main() {
    v_uv = a_position * 0.5 + 0.5;
    gl_Position = vec4(a_position, 0.0, 1.0);
}
";

const BLIT: &str = "precision mediump float;
varying highp vec2 v_uv;
uniform sampler2D u_tex;
void main() {
    gl_FragColor = texture2D(u_tex, v_uv);
}
";

struct Target {
    fbo: glow::Framebuffer,
    tex: glow::Texture,
    width: i32,
    height: i32,
}

impl Target {
    unsafe fn begin(&self, gl: &glow::Context, program: glow::Program) {
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
        gl.viewport(0, 0, self.width, self.height);
        gl.use_program(Some(program));
    }

    unsafe fn delete(self, gl: &glow::Context) {
        gl.delete_framebuffer(self.fbo);
        gl.delete_texture(self.tex);
    }
}

/// Общие координаты для прохода шума и итоговой сборки.
struct Scene {
    size: Option<glow::UniformLocation>,
    offset_y: Option<glow::UniformLocation>,
    scale: Option<glow::UniformLocation>,
    react: Option<glow::UniformLocation>,
    blobs: Option<glow::UniformLocation>,
}

impl Scene {
    unsafe fn new(gl: &glow::Context, program: glow::Program, scale: &str) -> Self {
        let loc = |name| gl.get_uniform_location(program, name);
        Self {
            size: loc("vScreenSize"),
            offset_y: loc("vSceneOffsetY"),
            scale: loc(scale),
            react: loc("vReact"),
            blobs: loc("vBlobParams"),
        }
    }

    unsafe fn set(&self, gl: &glow::Context, target: &Target, scale: f32, frame: &Uniforms) {
        gl.uniform_2_f32(self.size.as_ref(), target.width as f32, target.height as f32);
        gl.uniform_1_f32(self.offset_y.as_ref(), SCENE_OFFSET_Y);
        gl.uniform_1_f32(self.scale.as_ref(), scale);
        gl.uniform_1_f32_slice(self.react.as_ref(), &frame.react);
        gl.uniform_4_f32_slice(self.blobs.as_ref(), frame.blobs.as_flattened());
    }
}

/// Вариант vibeAnimationNew.js: общий шум и шум трёх слоёв в RGBA8,
/// сырые значения лучей по углу в зацикленной таблице 512×1.
struct Caches {
    noise: glow::Program,
    spark: glow::Program,
    noise_time: Option<glow::UniformLocation>,
    spark_time: Option<glow::UniformLocation>,
    scene: Scene,
    noise_target: Option<Target>,
    spark_target: Target,
    noise_sampler: Option<glow::UniformLocation>,
    spark_sampler: Option<glow::UniformLocation>,
}

impl Caches {
    unsafe fn new(gl: &glow::Context, layers: u8) -> Result<(glow::Program, Self), String> {
        let variant = |source: &str| format!("#define VIBE_LAYERS {layers}\n{source}");
        let wave = program(gl, VERTEX, &variant(include_str!("wave.frag")))?;
        let mut programs = vec![wave];
        let mut compile = |source: &str| {
            let p = program(gl, VERTEX, source)?;
            programs.push(p);
            Ok::<_, String>(p)
        };
        let result = (|| {
            let noise = compile(&variant(include_str!("wave_noise.frag")))?;
            let spark = compile(include_str!("wave_spark.frag"))?;
            let spark_target = make_target(gl, 512, 1, glow::REPEAT)?;
            let caches = Self {
                noise,
                spark,
                noise_time: gl.get_uniform_location(noise, "vTime"),
                spark_time: gl.get_uniform_location(spark, "vTime"),
                scene: Scene::new(gl, noise, "vScale"),
                noise_target: None,
                spark_target,
                noise_sampler: gl.get_uniform_location(wave, "vNoiseCache"),
                spark_sampler: gl.get_uniform_location(wave, "vSparkLut"),
            };
            Ok((wave, caches))
        })();
        if result.is_err() {
            for p in programs {
                gl.delete_program(p);
            }
        }
        result
    }

    unsafe fn render(
        &mut self,
        gl: &glow::Context,
        wave: glow::Program,
        target: &Target,
        scale: f32,
        frame: &Uniforms,
    ) -> Result<(), String> {
        let (w, h) = ((target.width + 1) / 2, (target.height + 1) / 2);
        if self.noise_target.as_ref().is_none_or(|t| t.width != w || t.height != h) {
            if let Some(old) = self.noise_target.take() {
                old.delete(gl);
            }
            self.noise_target = Some(make_target(gl, w, h, glow::CLAMP_TO_EDGE)?);
        }
        let noise = self.noise_target.as_ref().unwrap();
        noise.begin(gl, self.noise);
        self.scene.set(gl, target, scale, frame);
        gl.uniform_1_f32(self.noise_time.as_ref(), frame.time);
        gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);

        self.spark_target.begin(gl, self.spark);
        gl.uniform_1_f32(self.spark_time.as_ref(), frame.time);
        gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);

        target.begin(gl, wave);
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(noise.tex));
        gl.uniform_1_i32(self.noise_sampler.as_ref(), 0);
        gl.active_texture(glow::TEXTURE1);
        gl.bind_texture(glow::TEXTURE_2D, Some(self.spark_target.tex));
        gl.uniform_1_i32(self.spark_sampler.as_ref(), 1);
        Ok(())
    }

    unsafe fn delete(self, gl: &glow::Context) {
        if let Some(t) = self.noise_target {
            t.delete(gl);
        }
        self.spark_target.delete(gl);
        gl.delete_program(self.noise);
        gl.delete_program(self.spark);
    }
}

struct Locations {
    scene: Scene,
    time: Option<glow::UniformLocation>,
    alpha: Option<glow::UniformLocation>,
    blobs_alpha: Option<glow::UniformLocation>,
    offset_x: Option<glow::UniformLocation>,
    audio: Option<glow::UniformLocation>,
    background: Option<glow::UniformLocation>,
    gradient: Option<glow::UniformLocation>,
    color: Option<glow::UniformLocation>,
    rotation: Option<glow::UniformLocation>,
    interaction: Option<glow::UniformLocation>,
    point: Option<glow::UniformLocation>,
    horizontal: Option<glow::UniformLocation>,
    volume: Option<glow::UniformLocation>,
}

pub struct Wave {
    gl: glow::Context,
    wave: glow::Program,
    blit: glow::Program,
    blit_tex: Option<glow::UniformLocation>,
    quad: glow::Buffer,
    vao: Option<glow::VertexArray>,
    target: Option<Target>,
    u: Locations,
    state: State,
    listener: Listener,
    start: Instant,
    ticker: Option<(Instant, Ticker)>,
    fps: i32,
    frame: Uniforms,
    playing: bool,
    palette: Palette,
    dirty: bool,
    caches: Option<Caches>,
}

/// Движется ли пятно волны.
#[derive(Clone, Copy, PartialEq)]
pub enum Motion {
    Still,
    Moving,
}

/// Состояние GL, которое Skia держит у себя в кэше: после волны его надо вернуть как было.
struct Saved {
    program: u32,
    array_buffer: u32,
    framebuffer: u32,
    textures: [u32; 2],
    active_texture: i32,
    vao: Option<u32>,
    samplers: [Option<u32>; 2],
    viewport: [i32; 4],
    blend: bool,
    scissor: bool,
    depth: bool,
    stencil: bool,
    cull: bool,
}

impl Wave {
    /// # Safety
    /// `gl` должен быть контекстом, который сейчас текущий в этом потоке.
    pub unsafe fn new(gl: glow::Context) -> Result<Wave, String> {
        let (wave, mut caches) = match Caches::new(&gl, 3).or_else(|error| {
            log(format!("волна: {error}, пробуем два слоя"));
            Caches::new(&gl, 2)
        }) {
            Ok((wave, caches)) => (wave, Some(caches)),
            Err(error) => {
                // Запасной вариант для устройств, на которых драйвер не принял шейдер воркера.
                log(format!("волна: {error}"));
                let source = crate::original::Apk::open_installed()
                    .and_then(|mut apk| crate::original::wave_shader(&mut apk))
                    .ok_or(error)?;
                (program(&gl, VERTEX, &source)?, None)
            }
        };
        let (blit, quad) = program(&gl, VERTEX, BLIT)
            .and_then(|blit| gl.create_buffer().inspect_err(|_| gl.delete_program(blit)).map(|quad| (blit, quad)))
            .inspect_err(|_| {
                gl.delete_program(wave);
                if let Some(caches) = caches.take() {
                    caches.delete(&gl);
                }
            })?;
        let saved_buffer = gl.get_parameter_i32(glow::ARRAY_BUFFER_BINDING);
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(quad));
        let verts: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        let bytes: Vec<u8> = verts.iter().flat_map(|v| v.to_ne_bytes()).collect();
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, &bytes, glow::STATIC_DRAW);
        gl.bind_buffer(glow::ARRAY_BUFFER, native(saved_buffer).map(glow::NativeBuffer));
        let vao = if gl.version().major >= 3 { Some(gl.create_vertex_array()?) } else { None };
        let loc = |name: &str| gl.get_uniform_location(wave, name);
        let u = Locations {
            time: loc("vTime"),
            alpha: loc("vAlpha"),
            blobs_alpha: loc("vBlobsAlpha"),
            scene: Scene::new(&gl, wave, if caches.is_some() { "vScale" } else { "vSceneScale" }),
            offset_x: loc("vSceneOffsetX"),
            audio: loc("vAudio"),
            background: loc("vColorBackground"),
            gradient: loc("vColorBackgroundGradient"),
            color: loc("vColor"),
            rotation: loc("vRotation"),
            interaction: loc("vInteraction"),
            point: loc("vInteractionPoint"),
            horizontal: loc("vGradientHorizontal"),
            volume: loc("vVolumeBackgroundEnabled"),
        };
        let blit_tex = gl.get_uniform_location(blit, "u_tex");
        let now = Instant::now();
        let state = State::default();
        Ok(Wave {
            gl,
            wave,
            blit,
            blit_tex,
            quad,
            vao,
            target: None,
            u,
            frame: state.uniforms(),
            state,
            listener: Listener::new(now),
            start: now,
            ticker: None,
            fps: 25,
            playing: false,
            palette: Palette::DEFAULT,
            dirty: true,
            caches,
        })
    }

    /// События плеера приходят чаще, чем меняется трек. Повторные настройки сбросили бы переходы.
    pub fn sync(&mut self, mood: Option<Mood>, playing: bool, like: bool) -> bool {
        let palette = mood.map_or(Palette::DEFAULT, |m| Palette::from_hue(m.hue.into()).with_energy(m.energy.into()));
        if !like && self.playing == playing && self.palette == palette {
            return false;
        }
        if self.palette != palette {
            self.state.apply(palette);
            self.palette = palette;
        }
        if playing != self.playing {
            self.playing = playing;
            if playing {
                self.state.play();
            } else {
                self.state.idle();
            }
        }
        if like {
            self.state.like(self.start.elapsed().as_secs_f64() * 1000.0);
        }
        self.dirty = true;
        true
    }

    pub fn set_fps(&mut self, fps: i32) {
        if self.fps != fps {
            self.fps = fps;
            if self.ticker.is_some() {
                self.ticker = Some((Instant::now(), Ticker::new(fps.into())));
            }
        }
    }

    fn tick(&mut self, now: Instant, motion: Motion, energy: f32) -> bool {
        TAP.listen(motion == Motion::Moving && self.playing);
        if motion == Motion::Still {
            if self.ticker.take().is_none() && !self.dirty {
                return false;
            }
            self.frame = self.state.still();
        } else {
            let (start, ticker) = self.ticker.get_or_insert_with(|| (now, Ticker::new(self.fps.into())));
            let Some(dt) = ticker.tick(now.duration_since(*start).as_secs_f64() * 1000.0) else {
                return false;
            };
            if self.playing {
                self.state.listen(&mut self.listener, now);
            }
            self.state.fire_timers(now.duration_since(self.start).as_secs_f64() * 1000.0);
            self.state.update_with_energy(dt, energy.into());
            self.frame = self.state.uniforms();
        }
        self.dirty = false;
        true
    }

    pub fn next_redraw(&self) -> Option<Duration> {
        let (start, ticker) = self.ticker.as_ref()?;
        let next = ticker.next_frame(Duration::from_millis(1));
        Some(next.saturating_sub(start.elapsed()).max(Duration::from_millis(1)))
    }

    /// Нарисовать кадр волны во весь экран `width`×`height` (в пикселях).
    ///
    /// # Safety
    /// Вызывать только из колбэка отрисовки Slint, где контекст GL текущий.
    /// `shift` сдвигает центр пятна по горизонтали, в пикселях экрана.
    pub unsafe fn draw(&mut self, width: u32, height: u32, shift: i32, motion: Motion, resolution: i32, energy: f32) {
        if width == 0 || height == 0 {
            return;
        }
        let mut changed = self.tick(Instant::now(), motion, energy);

        let saved = self.save();
        let gl = &self.gl;
        // Со сдвигом кадр волны шире экрана, чтобы его центр встал куда надо, а края не обрезались.
        let (w, h) = (width as i32 + 2 * shift.abs(), height as i32);
        let left = shift.min(0) * 2;
        let scaled = |side: i32| (side * resolution / (BASE_RESOLUTION * DOWNSCALE)).max(1);
        let (tw, th) = (scaled(w), scaled(h));
        if self.target.as_ref().is_none_or(|t| t.width != tw || t.height != th) {
            if let Some(old) = self.target.take() {
                old.delete(gl);
            }
            self.target = make_target(gl, tw, th, glow::CLAMP_TO_EDGE).ok();
            changed = true;
        }
        let Some(target) = &self.target else {
            self.restore(&saved);
            return;
        };

        if self.vao.is_some() {
            gl.bind_sampler(0, None);
            gl.bind_sampler(1, None);
        }
        gl.disable(glow::BLEND);
        gl.disable(glow::SCISSOR_TEST);
        gl.disable(glow::DEPTH_TEST);
        gl.disable(glow::STENCIL_TEST);
        gl.disable(glow::CULL_FACE);
        if let Some(vao) = self.vao {
            gl.bind_vertex_array(Some(vao));
        }
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.quad));
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 0, 0);

        // Slint перерисовывается и между тиками воркера. Тогда текстура уже готова.
        if changed {
            // На телефоне квадрат воркера вписывается в колонку с заголовком.
            let column = (width as i32 - 2 * shift.abs()).clamp(1, h);
            let scale = if self.caches.is_some() { 0.4 * column as f32 / w as f32 } else { 1.0 };
            if let Some(caches) = &mut self.caches {
                if let Err(error) = caches.render(gl, self.wave, target, scale, &self.frame) {
                    log(format!("волна: {error}"));
                    self.restore(&saved);
                    return;
                }
            } else {
                target.begin(gl, self.wave);
            }
            let u = &self.u;
            u.scene.set(gl, target, scale, &self.frame);
            gl.uniform_1_f32(u.time.as_ref(), self.frame.time);
            gl.uniform_1_f32(u.alpha.as_ref(), 1.0);
            gl.uniform_1_f32(u.blobs_alpha.as_ref(), 0.8);
            gl.uniform_1_f32(u.offset_x.as_ref(), 0.0);
            gl.uniform_1_f32_slice(u.audio.as_ref(), &self.frame.audio);
            gl.uniform_3_f32(u.background.as_ref(), 0.0, 0.0, 0.0);
            gl.uniform_3_f32(u.gradient.as_ref(), 0.0, 0.0, 0.0);
            gl.uniform_3_f32_slice(u.color.as_ref(), self.frame.colors.as_flattened());
            gl.uniform_3_f32_slice(u.rotation.as_ref(), &[-0.3, 0.3, 0.2, -0.3, -0.3, -0.2, -0.3, -0.3, 0.2]);
            gl.uniform_1_f32(u.interaction.as_ref(), 0.0);
            gl.uniform_2_f32(u.point.as_ref(), 0.0, 0.0);
            gl.uniform_1_f32(u.horizontal.as_ref(), 0.0);
            gl.uniform_1_i32(u.volume.as_ref(), 0);
            gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);
        }

        // Растянуть на экран с билинейной фильтрацией.
        gl.bind_framebuffer(glow::FRAMEBUFFER, native(saved.framebuffer as i32).map(glow::NativeFramebuffer));
        gl.viewport(left, 0, w, h);
        gl.use_program(Some(self.blit));
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(target.tex));
        gl.uniform_1_i32(self.blit_tex.as_ref(), 0);
        gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4);

        self.restore(&saved);
    }

    unsafe fn save(&self) -> Saved {
        let gl = &self.gl;
        let int = |p| gl.get_parameter_i32(p);
        let mut viewport = [0; 4];
        gl.get_parameter_i32_slice(glow::VIEWPORT, &mut viewport);
        let es3 = self.vao.is_some();
        let active_texture = int(glow::ACTIVE_TEXTURE);
        let mut textures = [0; 2];
        let mut samplers = [None; 2];
        for unit in 0..2 {
            gl.active_texture(glow::TEXTURE0 + unit as u32);
            textures[unit] = int(glow::TEXTURE_BINDING_2D) as u32;
            samplers[unit] = es3.then(|| int(glow::SAMPLER_BINDING) as u32);
        }
        let saved = Saved {
            program: int(glow::CURRENT_PROGRAM) as u32,
            array_buffer: int(glow::ARRAY_BUFFER_BINDING) as u32,
            framebuffer: int(glow::FRAMEBUFFER_BINDING) as u32,
            textures,
            active_texture,
            vao: es3.then(|| int(glow::VERTEX_ARRAY_BINDING) as u32),
            samplers,
            viewport,
            blend: gl.is_enabled(glow::BLEND),
            scissor: gl.is_enabled(glow::SCISSOR_TEST),
            depth: gl.is_enabled(glow::DEPTH_TEST),
            stencil: gl.is_enabled(glow::STENCIL_TEST),
            cull: gl.is_enabled(glow::CULL_FACE),
        };
        gl.active_texture(active_texture as u32);
        saved
    }

    unsafe fn restore(&self, s: &Saved) {
        let gl = &self.gl;
        let flag = |cap, on: bool| if on { gl.enable(cap) } else { gl.disable(cap) };
        flag(glow::BLEND, s.blend);
        flag(glow::SCISSOR_TEST, s.scissor);
        flag(glow::DEPTH_TEST, s.depth);
        flag(glow::STENCIL_TEST, s.stencil);
        flag(glow::CULL_FACE, s.cull);
        for (unit, texture) in s.textures.iter().enumerate() {
            gl.active_texture(glow::TEXTURE0 + unit as u32);
            gl.bind_texture(glow::TEXTURE_2D, native(*texture as i32).map(glow::NativeTexture));
            if let Some(sampler) = s.samplers[unit] {
                gl.bind_sampler(unit as u32, native(sampler as i32).map(glow::NativeSampler));
            }
        }
        gl.active_texture(s.active_texture as u32);
        if let Some(vao) = s.vao {
            gl.bind_vertex_array(native(vao as i32).map(glow::NativeVertexArray));
        }
        gl.bind_buffer(glow::ARRAY_BUFFER, native(s.array_buffer as i32).map(glow::NativeBuffer));
        gl.use_program(native(s.program as i32).map(glow::NativeProgram));
        gl.bind_framebuffer(glow::FRAMEBUFFER, native(s.framebuffer as i32).map(glow::NativeFramebuffer));
        let [x, y, w, h] = s.viewport;
        gl.viewport(x, y, w, h);
    }
}

impl Drop for Wave {
    fn drop(&mut self) {
        TAP.listen(false);
        // SAFETY: Slint зовёт RenderingTeardown, пока контекст ещё текущий.
        unsafe {
            if let Some(t) = self.target.take() {
                t.delete(&self.gl);
            }
            if let Some(caches) = self.caches.take() {
                caches.delete(&self.gl);
            }
            if let Some(vao) = self.vao {
                self.gl.delete_vertex_array(vao);
            }
            self.gl.delete_buffer(self.quad);
            self.gl.delete_program(self.wave);
            self.gl.delete_program(self.blit);
        }
    }
}

fn native(id: i32) -> Option<std::num::NonZeroU32> {
    std::num::NonZeroU32::new(id as u32)
}

unsafe fn program(gl: &glow::Context, vertex: &str, fragment: &str) -> Result<glow::Program, String> {
    let p = gl.create_program()?;
    let mut shaders = Vec::new();
    for (kind, src) in [(glow::VERTEX_SHADER, vertex), (glow::FRAGMENT_SHADER, fragment)] {
        let s = gl.create_shader(kind).inspect_err(|_| {
            for &shader in &shaders {
                gl.delete_shader(shader);
            }
            gl.delete_program(p);
        })?;
        gl.shader_source(s, src);
        gl.compile_shader(s);
        if !gl.get_shader_compile_status(s) {
            let log = gl.get_shader_info_log(s);
            gl.delete_shader(s);
            for shader in shaders {
                gl.delete_shader(shader);
            }
            gl.delete_program(p);
            return Err(format!("шейдер не собрался: {log}"));
        }
        gl.attach_shader(p, s);
        shaders.push(s);
    }
    gl.bind_attrib_location(p, 0, "a_position");
    gl.link_program(p);
    for s in shaders {
        gl.detach_shader(p, s);
        gl.delete_shader(s);
    }
    if !gl.get_program_link_status(p) {
        let log = gl.get_program_info_log(p);
        gl.delete_program(p);
        return Err(format!("шейдер не слинковался: {log}"));
    }
    Ok(p)
}

unsafe fn make_target(gl: &glow::Context, width: i32, height: i32, wrap_s: u32) -> Result<Target, String> {
    let tex = gl.create_texture()?;
    let prev_tex = gl.get_parameter_i32(glow::TEXTURE_BINDING_2D);
    gl.bind_texture(glow::TEXTURE_2D, Some(tex));
    gl.tex_image_2d(
        glow::TEXTURE_2D,
        0,
        glow::RGBA as i32,
        width,
        height,
        0,
        glow::RGBA,
        glow::UNSIGNED_BYTE,
        glow::PixelUnpackData::Slice(None),
    );
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, wrap_s as i32);
    gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
    gl.bind_texture(glow::TEXTURE_2D, native(prev_tex).map(glow::NativeTexture));
    let prev_fbo = gl.get_parameter_i32(glow::FRAMEBUFFER_BINDING);
    let fbo = gl.create_framebuffer().inspect_err(|_| gl.delete_texture(tex))?;
    gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
    gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(tex), 0);
    let ok = gl.check_framebuffer_status(glow::FRAMEBUFFER) == glow::FRAMEBUFFER_COMPLETE;
    gl.bind_framebuffer(glow::FRAMEBUFFER, native(prev_fbo).map(glow::NativeFramebuffer));
    if !ok {
        gl.delete_framebuffer(fbo);
        gl.delete_texture(tex);
        return Err("framebuffer волны не собрался".into());
    }
    Ok(Target { fbo, tex, width, height })
}
