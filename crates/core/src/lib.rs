//! Ядро Яндекс Музыка RS: клиент API, звук, плеер, кэш и настройки без UI.

pub mod api;
pub mod audio;
pub mod config;
pub mod data;
pub mod fmt;
#[cfg(not(target_os = "android"))]
pub mod lyrics;
pub mod player;
pub mod update;
