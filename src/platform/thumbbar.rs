//! Обложка текущего трека и кнопки управления в миниатюре панели задач Windows.

use image::{imageops, Rgba, RgbaImage};
use std::cell::RefCell;
use std::ptr::{null, null_mut};
use windows::Win32::Foundation::HWND;
use windows::Win32::System::Com::{CoCreateInstance, CLSCTX_INPROC_SERVER};
use windows::Win32::UI::Shell::{
    ITaskbarList3, TaskbarList, THBF_DISABLED, THBF_ENABLED, THBN_CLICKED, THB_FLAGS, THB_ICON, THB_TOOLTIP, THUMBBUTTON,
};
use windows::Win32::UI::WindowsAndMessaging::HICON;
use windows_sys::Win32::Foundation::{HWND as RawHwnd, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Dwm::{
    DwmInvalidateIconicBitmaps, DwmSetIconicLivePreviewBitmap, DwmSetIconicThumbnail, DwmSetWindowAttribute,
    DWMWA_FORCE_ICONIC_REPRESENTATION, DWMWA_HAS_ICONIC_BITMAP,
};
use windows_sys::Win32::Graphics::Gdi::{
    CreateBitmap, CreateDIBSection, DeleteObject, BITMAPINFO, BI_RGB, DIB_RGB_COLORS, HBITMAP,
};
use windows_sys::Win32::UI::Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    CreateIconIndirect, DestroyIcon, GetClientRect, GetSystemMetrics, RegisterWindowMessageW, ICONINFO, SM_CXSMICON,
    WM_COMMAND, WM_DWMSENDICONICLIVEPREVIEWBITMAP, WM_DWMSENDICONICTHUMBNAIL, WM_NCDESTROY,
};
use yamusic_core::config::log;
use yamusic_core::player::Repeat;

use super::sys::wide;
use super::tray::{emit, Event};

const SHUFFLE: u32 = 1;
const DISLIKE: u32 = 2;
const PREV: u32 = 3;
const PLAY: u32 = 4;
const NEXT: u32 = 5;
const LIKE: u32 = 6;
const REPEAT: u32 = 7;
const WIDTH: u32 = 480;
const HEIGHT: u32 = 270;
pub const COVER_SIZE: u32 = 320;

#[derive(Clone, Copy, PartialEq)]
pub struct State {
    pub has_track: bool,
    pub playing: bool,
    pub liked: bool,
    pub disliked: bool,
    pub shuffle: bool,
    pub repeat: Repeat,
    pub can_shuffle: bool,
    pub can_repeat: bool,
}

#[derive(Clone, Copy)]
enum Glyph {
    Shuffle,
    ShuffleOn,
    Dislike,
    Disliked,
    Prev,
    Play,
    Pause,
    Next,
    Like,
    Liked,
    Repeat,
    RepeatOn,
    RepeatOne,
}

struct Bar {
    list: ITaskbarList3,
    hwnd: RawHwnd,
    /// Windows шлёт его, когда у окна появляется кнопка на панели задач: и после трея тоже.
    button_created: u32,
    /// В порядке Glyph.
    icons: [HICON; 13],
    state: State,
    cover_url: Option<String>,
    thumbnail: RgbaImage,
}

thread_local! {
    static BAR: RefCell<Option<Bar>> = const { RefCell::new(None) };
}

impl Glyph {
    fn icon(self, size: u32, light: bool) -> HICON {
        let (svg, active) = match self {
            Self::Shuffle => (include_bytes!("../../icons/classic/shuffle.svg").as_slice(), false),
            Self::ShuffleOn => (include_bytes!("../../icons/classic/shuffle.svg").as_slice(), true),
            Self::Dislike => (include_bytes!("../../icons/classic/dislike.svg").as_slice(), false),
            Self::Disliked => (include_bytes!("../../icons/classic/disliked.svg").as_slice(), true),
            Self::Prev => (include_bytes!("../../icons/classic/prev.svg").as_slice(), false),
            Self::Play => (include_bytes!("../../icons/classic/play.svg").as_slice(), false),
            Self::Pause => (include_bytes!("../../icons/classic/pause.svg").as_slice(), false),
            Self::Next => (include_bytes!("../../icons/classic/next.svg").as_slice(), false),
            Self::Like => (include_bytes!("../../icons/classic/like.svg").as_slice(), false),
            Self::Liked => (include_bytes!("../../icons/classic/liked.svg").as_slice(), true),
            Self::Repeat => (include_bytes!("../../icons/classic/repeat.svg").as_slice(), false),
            Self::RepeatOn => (include_bytes!("../../icons/classic/repeat.svg").as_slice(), true),
            Self::RepeatOne => (include_bytes!("../../icons/classic/repeat1.svg").as_slice(), true),
        };
        let Some(pixels) = slint::Image::load_from_svg_data(svg).ok().and_then(|i| i.to_rgba8()) else {
            return HICON(null_mut());
        };
        let Some(rgba) = RgbaImage::from_raw(pixels.width(), pixels.height(), pixels.as_bytes().to_vec()) else {
            return HICON(null_mut());
        };
        let mut rgba = imageops::resize(&rgba, size, size, imageops::FilterType::Lanczos3);
        let ink = match (light, active) {
            (true, true) => [0xa0, 0x65, 0x00],
            (false, true) => [0xff, 0xce, 0x00],
            (true, false) => [0x1a; 3],
            (false, false) => [0xff; 3],
        };
        for pixel in rgba.pixels_mut() {
            pixel.0[..3].copy_from_slice(&ink);
        }
        unsafe {
            let color = bitmap(&rgba);
            if color.is_null() {
                return HICON(null_mut());
            }
            let mask = CreateBitmap(size as i32, size as i32, 1, 1, null());
            let icon = CreateIconIndirect(&ICONINFO { fIcon: 1, xHotspot: 0, yHotspot: 0, hbmMask: mask, hbmColor: color });
            DeleteObject(color);
            DeleteObject(mask);
            HICON(icon)
        }
    }
}

/// DWM и Windows используют BGRA с предварительно умноженным альфа-каналом.
fn bitmap(image: &RgbaImage) -> HBITMAP {
    let mut info: BITMAPINFO = unsafe { std::mem::zeroed() };
    info.bmiHeader.biSize = std::mem::size_of_val(&info.bmiHeader) as u32;
    info.bmiHeader.biWidth = image.width() as i32;
    info.bmiHeader.biHeight = -(image.height() as i32);
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    let mut bits = null_mut();
    let handle = unsafe { CreateDIBSection(null_mut(), &info, DIB_RGB_COLORS, &mut bits, null_mut(), 0) };
    if handle.is_null() || bits.is_null() {
        if !handle.is_null() {
            unsafe { DeleteObject(handle) };
        }
        return null_mut();
    }
    let output = unsafe { std::slice::from_raw_parts_mut(bits.cast::<u8>(), image.as_raw().len()) };
    let (pixels, _) = output.as_chunks_mut::<4>();
    for (dst, src) in pixels.iter_mut().zip(image.pixels()) {
        let a = src[3] as u16;
        for (d, s) in dst[..3].iter_mut().zip([src[2], src[1], src[0]]) {
            *d = (s as u16 * a / 255) as u8;
        }
        dst[3] = src[3];
    }
    handle
}

fn fit(image: &RgbaImage, max_width: u32, max_height: u32) -> RgbaImage {
    let (width, height) = image.dimensions();
    let ratio = (max_width as f64 / width as f64).min(max_height as f64 / height as f64);
    let width = ((width as f64 * ratio).round() as u32).clamp(1, max_width);
    let height = ((height as f64 * ratio).round() as u32).clamp(1, max_height);
    imageops::thumbnail(image, width, height)
}

/// Широкая миниатюра: по центру целая обложка, по краям приглушённый фон из неё.
fn compose(cover: Option<&RgbaImage>) -> RgbaImage {
    let (mut canvas, art) = if let Some(cover) = cover {
        let small = imageops::resize(cover, 24, 14, imageops::FilterType::Triangle);
        let mut background = imageops::resize(&imageops::blur(&small, 3.0), WIDTH, HEIGHT, imageops::FilterType::Triangle);
        for pixel in background.pixels_mut() {
            *pixel = Rgba([pixel[0] / 2, pixel[1] / 2, pixel[2] / 2, 255]);
        }
        (background, fit(cover, HEIGHT, HEIGHT))
    } else {
        let fallback = image::load_from_memory(include_bytes!("../../packaging/icons/256.png"))
            .expect("app icon").into_rgba8();
        (
            RgbaImage::from_pixel(WIDTH, HEIGHT, Rgba([30, 30, 32, 255])),
            fit(&fallback, 110, 110),
        )
    };
    let x = (WIDTH - art.width()) / 2;
    let y = (HEIGHT - art.height()) / 2;
    imageops::overlay(&mut canvas, &art, x.into(), y.into());
    canvas
}

impl Bar {
    fn buttons(&self) -> [THUMBBUTTON; 7] {
        let state = self.state;
        let play = if state.playing { (Glyph::Pause, "Пауза") } else { (Glyph::Play, "Воспроизведение") };
        let shuffle = if state.shuffle { (Glyph::ShuffleOn, "Играть подряд") } else { (Glyph::Shuffle, "Играть в случайном порядке") };
        let dislike = if state.disliked { Glyph::Disliked } else { Glyph::Dislike };
        let like = if state.liked { (Glyph::Liked, "Удалить из фонотеки") } else { (Glyph::Like, "Нравится") };
        let repeat = match state.repeat {
            Repeat::Off => (Glyph::Repeat, "Повтор"),
            Repeat::All => (Glyph::RepeatOn, "Повторять трек"),
            Repeat::One => (Glyph::RepeatOne, "Не повторять"),
        };
        [
            (SHUFFLE, shuffle, state.can_shuffle),
            (DISLIKE, (dislike, "Не нравится"), true),
            (PREV, (Glyph::Prev, "Предыдущая песня"), true),
            (PLAY, play, true),
            (NEXT, (Glyph::Next, "Следующая песня"), true),
            (LIKE, like, true),
            (REPEAT, repeat, state.can_repeat),
        ].map(|(id, (glyph, tip), enabled)| {
            let mut b = THUMBBUTTON {
                dwMask: THB_ICON | THB_TOOLTIP | THB_FLAGS,
                iId: id,
                hIcon: self.icons[glyph as usize],
                dwFlags: if state.has_track && enabled { THBF_ENABLED } else { THBF_DISABLED },
                ..Default::default()
            };
            for (d, s) in b.szTip.iter_mut().zip(wide(&crate::i18n::tr(tip)).into_iter().take(259)) {
                *d = s;
            }
            b
        })
    }

    fn add(&self) {
        if let Err(e) = unsafe { self.list.ThumbBarAddButtons(HWND(self.hwnd), &self.buttons()) } {
            log(format!("кнопки на панели задач: {e}"));
        }
    }

    fn image_for(&self, width: u32, height: u32) -> Option<(RgbaImage, HBITMAP)> {
        if width == 0 || height == 0 {
            return None;
        }
        let image = fit(&self.thumbnail, width.min(WIDTH), height.min(HEIGHT));
        let handle = bitmap(&image);
        (!handle.is_null()).then_some((image, handle))
    }

    fn send_thumbnail(&self, width: u32, height: u32) {
        if let Some((_, handle)) = self.image_for(width, height) {
            unsafe {
                DwmSetIconicThumbnail(self.hwnd, handle, 0);
                DeleteObject(handle);
            }
        }
    }

    fn send_live_preview(&self) {
        let mut rect: RECT = unsafe { std::mem::zeroed() };
        if unsafe { GetClientRect(self.hwnd, &mut rect) } == 0 {
            return;
        }
        let width = (rect.right - rect.left).max(0) as u32;
        let height = (rect.bottom - rect.top).max(0) as u32;
        if let Some((image, handle)) = self.image_for(width, height) {
            let offset = POINT { x: (width - image.width()) as i32 / 2, y: (height - image.height()) as i32 / 2 };
            unsafe {
                DwmSetIconicLivePreviewBitmap(self.hwnd, handle, &offset, 0);
                DeleteObject(handle);
            }
        }
    }
}

impl Drop for Bar {
    fn drop(&mut self) {
        unsafe {
            RemoveWindowSubclass(self.hwnd, Some(proc), 1);
            for icon in self.icons {
                if !icon.0.is_null() {
                    DestroyIcon(icon.0);
                }
            }
        }
    }
}

fn install(hwnd: RawHwnd, state: State, cover_url: Option<String>) -> windows::core::Result<Bar> {
    unsafe {
        let list: ITaskbarList3 = CoCreateInstance(&TaskbarList, None, CLSCTX_INPROC_SERVER)?;
        list.HrInit()?;
        let size = GetSystemMetrics(SM_CXSMICON).max(1) as u32;
        let light = super::sys::taskbar_light_theme();
        let icons = [
            Glyph::Shuffle, Glyph::ShuffleOn, Glyph::Dislike, Glyph::Disliked,
            Glyph::Prev, Glyph::Play, Glyph::Pause, Glyph::Next, Glyph::Like, Glyph::Liked,
            Glyph::Repeat, Glyph::RepeatOn, Glyph::RepeatOne,
        ].map(|g| g.icon(size, light));
        let button_created = RegisterWindowMessageW(wide("TaskbarButtonCreated").as_ptr());
        SetWindowSubclass(hwnd, Some(proc), 1, 0);
        Ok(Bar { list, hwnd, button_created, icons, state, cover_url, thumbnail: compose(None) })
    }
}

fn enable_thumbnail(hwnd: RawHwnd) {
    let enabled = 1i32;
    unsafe {
        for attr in [DWMWA_HAS_ICONIC_BITMAP, DWMWA_FORCE_ICONIC_REPRESENTATION] {
            let result = DwmSetWindowAttribute(hwnd, attr as u32, (&enabled as *const i32).cast(), std::mem::size_of_val(&enabled) as u32);
            if result < 0 {
                log(format!("миниатюра панели задач: {result:#x}"));
            }
        }
    }
}

/// Обновить кнопки, сбросить старую обложку и вернуть URL для асинхронной загрузки.
pub fn update(window: &slint::Window, state: State, cover_url: Option<String>) -> Option<String> {
    let hwnd = super::sys::raw_handle(window);
    if hwnd.is_null() {
        return None;
    }
    let (installed, cover_changed) = BAR.with(|b| {
        let mut b = b.borrow_mut();
        if let Some(bar) = b.as_mut().filter(|b| b.hwnd == hwnd) {
            if bar.state != state {
                bar.state = state;
                let _ = unsafe { bar.list.ThumbBarUpdateButtons(HWND(hwnd), &bar.buttons()) };
            }
            if bar.cover_url != cover_url {
                bar.cover_url = cover_url.clone();
                bar.thumbnail = compose(None);
                return (false, true);
            }
        } else {
            match install(hwnd, state, cover_url.clone()) {
                Ok(bar) => {
                    bar.add();
                    *b = Some(bar);
                    return (true, true);
                }
                Err(e) => log(format!("кнопки на панели задач: {e}")),
            }
        }
        (false, false)
    });
    if installed {
        enable_thumbnail(hwnd);
    }
    if cover_changed {
        unsafe { DwmInvalidateIconicBitmaps(hwnd) };
        return cover_url;
    }
    None
}

/// Картинка может прийти после смены песни; URL проверяется до замены миниатюры.
pub fn set_cover(url: &str, image: &slint::Image) {
    let Some(px) = image.to_rgba8() else { return };
    if px.width() == 0 || px.height() == 0 {
        return;
    }
    let Some(cover) = RgbaImage::from_raw(px.width(), px.height(), px.as_bytes().to_vec()) else { return };
    let hwnd = BAR.with(|b| {
        let mut b = b.borrow_mut();
        let bar = b.as_mut().filter(|bar| bar.cover_url.as_deref() == Some(url))?;
        bar.thumbnail = compose(Some(&cover));
        Some(bar.hwnd)
    });
    if let Some(hwnd) = hwnd {
        unsafe { DwmInvalidateIconicBitmaps(hwnd) };
    }
}

unsafe extern "system" fn proc(hwnd: RawHwnd, msg: u32, wp: WPARAM, lp: LPARAM, _: usize, _: usize) -> LRESULT {
    if msg == WM_COMMAND && (wp >> 16) as u32 & 0xffff == THBN_CLICKED {
        let event = match wp as u32 & 0xffff {
            SHUFFLE => Event::Shuffle,
            DISLIKE => Event::Dislike,
            PREV => Event::Prev,
            PLAY => Event::PlayPause,
            NEXT => Event::Next,
            LIKE => Event::Like,
            REPEAT => Event::Repeat,
            _ => return DefSubclassProc(hwnd, msg, wp, lp),
        };
        emit(event);
        return 0;
    }
    if msg == WM_NCDESTROY {
        BAR.with(|b| {
            if let Ok(mut b) = b.try_borrow_mut() {
                if b.as_ref().is_some_and(|bar| bar.hwnd == hwnd) {
                    *b = None;
                }
            }
        });
        RemoveWindowSubclass(hwnd, Some(proc), 1);
    }
    // Панель задач может прислать сообщение, пока update ждёт её ответа.
    BAR.with(|b| {
        if let Some(bar) = b.try_borrow().ok().as_ref().and_then(|b| b.as_ref()).filter(|b| b.hwnd == hwnd) {
            if bar.button_created == msg {
                bar.add();
            }
            match msg {
                WM_DWMSENDICONICTHUMBNAIL => bar.send_thumbnail(((lp >> 16) & 0xffff) as u32, (lp & 0xffff) as u32),
                WM_DWMSENDICONICLIVEPREVIEWBITMAP => bar.send_live_preview(),
                _ => {}
            }
        }
    });
    if msg == WM_DWMSENDICONICTHUMBNAIL || msg == WM_DWMSENDICONICLIVEPREVIEWBITMAP {
        return 0;
    }
    DefSubclassProc(hwnd, msg, wp, lp)
}
