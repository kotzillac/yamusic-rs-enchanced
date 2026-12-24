//! Общий источник текста для полноэкранного плеера, карточки и классического окна.

use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use slint::ComponentHandle;
use yamusic_core::api::Track;
use yamusic_core::data::net_store::Data;
use yamusic_core::lyrics;

use super::{with_ctx, App, Ctx};

pub(super) struct Job {
    serial: u64,
    track_id: String,
    result: Option<Result<Arc<Data>, String>>,
}

pub(super) enum View {
    Unavailable,
    Idle,
    Loading(String),
    Ready(Arc<Data>),
    Failed(String),
}

impl View {
    /// Статус и кнопка для ручного запуска или повторной обработки.
    pub(super) fn presentation(&self, ai: bool) -> (String, String, bool) {
        let tr = crate::i18n::tr;
        match self {
            Self::Idle => (tr("Текст можно распознать с помощью ИИ"), tr("Распознать текст"), false),
            Self::Loading(status) => (status.clone(), String::new(), true),
            Self::Failed(error) if ai => (error.clone(), tr("Повторить"), false),
            Self::Ready(_) if ai => (String::new(), tr("Распознать заново"), false),
            _ => (String::new(), String::new(), false),
        }
    }
}

impl Ctx {
    pub(super) fn ai_lyrics_enabled(&self) -> bool {
        self.st.borrow().cfg.ai_lyrics_enabled
    }

    pub(super) fn ai_lyrics_automatic(&self) -> bool {
        self.st.borrow().cfg.ai_lyrics_automatic
    }

    pub(super) fn has_lyrics(&self, track: &Track) -> bool {
        if self.ai_lyrics_enabled() { !track.is_nonmusic() } else { track.lyrics }
    }

    pub(super) fn lyrics_key(&self, track: &Track) -> String {
        let st = self.st.borrow();
        let cfg = &st.cfg;
        if cfg.ai_lyrics_enabled {
            format!("ai:{}:{}:{}:{}:{}:{}", st.uid, cfg.ai_lyrics_quality, cfg.ai_lyrics_device,
                cfg.ai_lyrics_vocals, cfg.ai_lyrics_word_sync, track.id)
        } else {
            format!("lyrics:{}", track.id)
        }
    }

    /// `start` разрешает первый запуск, `retry` заново
    /// распознаёт уже сохранённый текст. При ручном режиме кэш открывается сразу.
    pub(super) fn lyrics_view(&self, track: &Track, start: bool, retry: bool) -> View {
        if !self.has_lyrics(track) {
            return View::Unavailable;
        }
        let net = self.st.borrow().net.clone();
        let Some(net) = net else {
            return View::Loading(String::new());
        };
        let key = self.lyrics_key(track);
        if !self.ai_lyrics_enabled() {
            return match net.get(&key) {
                None => View::Loading(String::new()),
                Some(Ok(data)) => View::Ready(data),
                Some(Err(error)) => View::Failed(error),
            };
        }
        {
            let st = self.st.borrow();
            if let Some(job) = st.lyrics.jobs.get(&key) {
                match &job.result {
                    None => return View::Loading(ai_status(&track.id)),
                    Some(Ok(data)) if !retry => return View::Ready(data.clone()),
                    Some(Err(error)) if !retry => return View::Failed(error.clone()),
                    _ => {}
                }
            }
        }
        if !retry && !start && !lyrics::cached(&track.id, &self.st.borrow().cfg) {
            return View::Idle;
        }
        let cfg = self.st.borrow().cfg.clone();
        let serial = {
            let mut st = self.st.borrow_mut();
            st.lyrics.next_job += 1;
            let serial = st.lyrics.next_job;
            if st.lyrics.jobs.len() >= 32 {
                let oldest = st.lyrics.jobs.iter().filter(|(_, job)| job.result.is_some())
                    .min_by_key(|(_, job)| job.serial).map(|(key, _)| key.clone());
                if let Some(oldest) = oldest {
                    st.lyrics.jobs.remove(&oldest);
                }
            }
            st.lyrics.jobs.insert(key.clone(), Job { serial, track_id: track.id.clone(), result: None });
            serial
        };
        let id = track.id.clone();
        std::thread::spawn(move || {
            let result = lyrics::recognize(&net.api, &id, &cfg, retry)
                .map(|lyrics| Arc::new(Data::Lyrics(lyrics)));
            let _ = slint::invoke_from_event_loop(move || {
                with_ctx(|c| {
                    {
                        let mut st = c.st.borrow_mut();
                        if let Some(job) = st.lyrics.jobs.get_mut(&key).filter(|job| job.serial == serial) {
                            job.result = Some(result);
                        }
                    }
                    c.sync_player();
                });
            });
        });
        View::Loading(ai_status(&track.id))
    }

    pub(super) fn lyrics_action(self: &Rc<Self>, track: &Track) {
        if !self.ai_lyrics_enabled() {
            return;
        }
        let retry = match self.lyrics_view(track, false, false) {
            View::Idle => false,
            View::Ready(_) | View::Failed(_) => true,
            _ => return,
        };
        self.lyrics_view(track, true, retry);
        self.sync_player();
    }

    pub(super) fn sync_automatic_lyrics(&self, track: Option<&Track>) {
        let Some(track) = track.filter(|t| self.has_lyrics(t) && self.ai_lyrics_enabled()) else {
            self.st.borrow_mut().lyrics.automatic_since = None;
            return;
        };
        let key = self.lyrics_key(track);
        {
            let mut st = self.st.borrow_mut();
            if !st.cfg.ai_lyrics_automatic {
                st.lyrics.automatic_since = None;
                return;
            }
            let since = st.lyrics.automatic_since.get_or_insert_with(|| (key.clone(), Instant::now()));
            if since.0 != key {
                *since = (key, Instant::now());
            }
            if since.1.elapsed() < Duration::from_secs(2) {
                return;
            }
        }
        self.lyrics_view(track, true, false);
    }

    pub(super) fn lyrics_track_changed(&self, id: Option<String>) {
        let mut st = self.st.borrow_mut();
        if let Some(previous) = st.lyrics.track.clone() {
            st.lyrics.jobs.retain(|_, job| job.track_id != previous || matches!(job.result, Some(Ok(_))));
        }
        st.lyrics.automatic_since = None;
        let current = id.clone().unwrap_or_default();
        st.lyrics.track = id;
        drop(st);
        lyrics::current_track(&current);
    }

    pub(super) fn ai_lyrics_settings_changed(self: &Rc<Self>) {
        self.st.borrow_mut().lyrics.jobs.retain(|_, job| matches!(job.result, Some(Ok(_))));
        self.reset_lyrics();
        self.sync_player();
        // Пункты меню зависят от доступности выбранного источника.
        self.ui().global::<App>().set_menu_open(false);
    }

    pub(super) fn ai_lyrics_cache_cleared(self: &Rc<Self>) {
        self.st.borrow_mut().lyrics.jobs.clear();
        self.st.borrow_mut().lyrics.automatic_since = None;
        self.ai_lyrics_settings_changed();
    }
}

fn ai_status(id: &str) -> String {
    let status = lyrics::status(id);
    if status.is_empty() { crate::i18n::tr("Распознавание текста") } else { status }
}
