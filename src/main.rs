//! Яндекс Музыка RS — неофициальный клиент Яндекс Музыки. Точка входа: один экземпляр
//! на пользователя, выбор рендерера, запуск окна.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod gui;
mod i18n;
mod platform;
mod sprites;
mod vibe;
mod yandex_id;

/// С `panic = "abort"` и без консоли паника закрывает приложение без следа. Пишем в log.txt
/// поток, сообщение и место: стек в сборке со `strip` — одни адреса.
fn log_panics() {
    let default = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        yamusic_core::config::log(format!("паника в потоке «{}»: {}", thread.name().unwrap_or("без имени"), info.to_string().replace('\n', " ")));
        default(info);
    }));
}

fn main() -> Result<(), slint::PlatformError> {
    if yamusic_core::lyrics::run_cuda_worker_if_requested() {
        return Ok(());
    }
    platform::init_config();
    log_panics();
    platform::init_process();
    // После обновления старая версия ещё закрывается: ждём её до 15 секунд.
    let after_update = std::env::args().any(|a| a == platform::update::AFTER_UPDATE);
    let mut claimed = platform::sys::claim_instance();
    for _ in 0..60 {
        if claimed || !after_update {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
        claimed = platform::sys::claim_instance();
    }
    if !claimed {
        // Второй запуск просто показывает уже открытое окно.
        platform::sys::wake_existing();
        return Ok(());
    }
    // На Windows Skia использует аппаратное ускорение через Direct3D 12.
    // На остальных платформах сохраняем программную отрисовку.
    // Режим работы («Плавный» или «Лёгкий») меняет только анимации
    // и кэши и переключается на лету (gui::apply_mode).
    #[cfg(target_os = "windows")]
    slint::BackendSelector::new().backend_name("winit".into()).renderer_name("skia".into()).require_d3d().select()?;
    #[cfg(not(target_os = "windows"))]
    slint::BackendSelector::new().backend_name("winit".into()).renderer_name("skia-software".into()).select()?;
    // По app_id (Wayland) и WM_CLASS (X11) окружение находит .desktop и значок.
    #[cfg(target_os = "linux")]
    slint::set_xdg_app_id("yamusic-rs")?;
    platform::update::cleanup();
    platform::sys::refresh_autostart();
    let start_hidden = std::env::args().any(|a| a == "--tray");
    gui::run(start_hidden)
}
