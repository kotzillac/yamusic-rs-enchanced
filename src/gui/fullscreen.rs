//! Полноэкранный плеер и караоке-текст песни.

use std::rc::Rc;
use std::time::Duration;

use slint::{ComponentHandle, ModelRc, Timer, TimerMode, VecModel};
use yamusic_core::data::net_store::Data;
use yamusic_core::player::Cmd;

use super::{with_ctx, App, Ctx, LyricLine};
use super::lyrics::View;

// Разметка хранит те же фрагменты, из которых собран текст строки.
// Считаем от позиции плеера, чтобы перемотка работала в обе стороны.
fn lyric_parts(line: &yamusic_core::api::SyncLine, pos: f32) -> (&str, &str, &str, f32) {
    let Some(i) = line.words.iter().rposition(|w| w.from <= pos) else {
        return ("", "", &line.text, 0.0);
    };
    let word = &line.words[i];
    let start = line.words[..i].iter().map(|w| w.text.len()).sum();
    let Some((sung, remaining)) = line.text.split_at_checked(start) else {
        return ("", "", &line.text, 0.0);
    };
    let Some((current, rest)) = remaining.split_at_checked(word.text.len()) else {
        return ("", "", &line.text, 0.0);
    };
    let duration = word.to.map_or(0.3, |end| (end - word.from).max(0.01));
    let progress = ((pos - word.from) / duration).clamp(0.0, 1.0);
    (sung, current, rest, progress)
}

#[test]
fn lyric_highlight_follows_playback_in_both_directions() {
    use yamusic_core::api::types::{SyncLine, SyncWord};
    let line = SyncLine {
        from: 1.0,
        to: None,
        text: "Раз, два".into(),
        words: vec![
            SyncWord { from: 1.25, to: Some(1.5), text: "Раз, ".into() },
            SyncWord { from: 1.5, to: None, text: "два".into() },
        ],
    };
    assert_eq!(lyric_parts(&line, 1.0), ("", "", "Раз, два", 0.0));
    assert_eq!(lyric_parts(&line, 1.5), ("Раз, ", "два", "", 0.0));
    assert_eq!(lyric_parts(&line, 2.0), ("Раз, ", "два", "", 1.0));
    assert_eq!(lyric_parts(&line, 1.375), ("", "Раз, ", "два", 0.5));
}

impl Ctx {
    // ---------- полноэкранный плеер ----------

    pub(super) fn open_fullscreen(self: &Rc<Self>, mode: i32) {
        let ui = self.ui();
        let app = ui.global::<App>();
        if self.player.state().track.is_none() {
            return;
        }
        app.set_fs_mode(mode);
        app.set_fullscreen(true);
        app.set_menu_open(false);
        app.set_eq_open(false);
        self.load_cover_big();
        self.sync_lyrics();
    }

    pub(super) fn load_cover_big(self: &Rc<Self>) {
        let Some(t) = self.player.state().track else { return };
        let size = self.size_for(400.0);
        let Some(url) = t.cover_url(size) else { return };
        let w = self.ui.clone();
        let id = t.id.clone();
        self.images.get(&url, size, move |img| {
            with_ctx(|c| {
                if c.st.borrow().track_id.as_deref() == Some(id.as_str()) {
                    if let Some(ui) = w.upgrade() {
                        ui.global::<App>().set_cover_big(img.clone());
                    }
                }
            })
        });
    }

    /// Показывает состояние выбранного источника текста.
    pub(super) fn sync_lyrics(self: &Rc<Self>) {
        let ui = self.ui();
        let app = ui.global::<App>();
        if !app.get_fullscreen() || app.get_fs_mode() != 2 {
            return;
        }
        let Some(t) = self.player.state().track else { return };
        let key = self.lyrics_key(&t);
        let view = self.lyrics_view(&t, self.ai_lyrics_automatic(), false);
        let (status, action, loading) = view.presentation(self.ai_lyrics_enabled());
        match view {
            View::Ready(res) => {
                if self.st.borrow().lyrics.for_key.as_deref() == Some(key.as_str()) {
                    app.set_lyrics_loading(loading);
                    app.set_lyrics_status(status.into());
                    app.set_lyrics_action_label(action.into());
                    return;
                }
                self.st.borrow_mut().lyrics.for_key = Some(key);
                let (lines, writers, source, synced) = match &*res {
                    Data::Lyrics(l) if !l.synced.is_empty() => (l.synced.clone(), l.writers.clone(), l.source.clone(), true),
                    Data::Lyrics(l) => (
                        l.text.iter().map(|s| yamusic_core::api::SyncLine { from: -1.0, to: None, text: s.clone(), words: Vec::new() }).collect(),
                        l.writers.clone(),
                        l.source.clone(),
                        false,
                    ),
                    _ => (Vec::new(), String::new(), String::new(), false),
                };
                app.set_lyrics_writers(writers.into());
                app.set_lyrics_source(source.into());
                app.set_lyrics(ModelRc::from(Rc::new(VecModel::from(
                    lines.iter().map(|l| LyricLine {
                        text: l.text.clone().into(), time: l.from, enhanced: !l.words.is_empty(),
                    }).collect::<Vec<_>>(),
                ))));
                {
                    let mut st = self.st.borrow_mut();
                    st.lyrics.lines = lines;
                    st.lyrics.is_static = !synced;
                    st.lyrics.target = -1;
                }
                app.set_lyrics_scrolled(!synced);
                app.set_lyrics_epoch(app.get_lyrics_epoch() + 1);
                self.update_lyric_current(self.player.state().position);
            }
            _ => {
                if self.st.borrow().lyrics.for_key.is_some() {
                    self.reset_lyrics();
                }
            }
        }
        app.set_lyrics_loading(loading);
        app.set_lyrics_status(status.into());
        app.set_lyrics_action_label(action.into());
    }

    pub(super) fn reset_lyrics(&self) {
        {
            let mut st = self.st.borrow_mut();
            st.lyrics.for_key = None;
            st.lyrics.lines.clear();
            st.lyrics.is_static = false;
            st.lyrics.target = -1;
            st.lyrics.wheel_timer = None;
        }
        let ui = self.ui();
        let app = ui.global::<App>();
        app.set_lyrics(ModelRc::default());
        app.set_lyrics_loading(false);
        app.set_lyrics_status(Default::default());
        app.set_lyrics_action_label(Default::default());
        app.set_lyrics_writers(Default::default());
        app.set_lyrics_source(Default::default());
        app.set_lyric_current(-1);
        app.set_lyric_target(-1);
        app.set_lyrics_scrolled(false);
        app.set_lyrics_epoch(app.get_lyrics_epoch() + 1);
    }

    /// Стадия и текущая строка, как у SyncLyricsScroller: до первой строки — точки,
    /// за 3 с до неё — отсчёт, после конца последней — финал.
    pub(super) fn update_lyric_current(&self, pos: f32) {
        let ui = self.ui();
        let app = ui.global::<App>();
        let mut st = self.st.borrow_mut();
        if st.lyrics.is_static || st.lyrics.lines.is_empty() {
            app.set_lyric_state(2);
            app.set_lyric_current(-1);
            return;
        }
        let start = st.lyrics.lines[0].from;
        let end = st.lyrics.lines.last().and_then(|l| l.to);
        let state = if start >= 3.0 && start - pos > 0.0 && start - pos <= 3.0 {
            1
        } else if start > 0.0 && start > pos {
            0
        } else if end.is_some_and(|e| pos > e) {
            3
        } else {
            2
        };
        let active = if (start > 0.0 && pos < start) || end.is_some_and(|e| pos > e) {
            None
        } else {
            st.lyrics.lines.iter().rposition(|l| pos >= l.from && l.to.is_none_or(|to| to >= pos))
        };
        if let Some(i) = active {
            st.lyrics.target = i as i32;
            let line = &st.lyrics.lines[i];
            if !line.words.is_empty() {
                let (sung, word, rest, progress) = lyric_parts(line, pos);
                if app.get_lyric_sung().as_str() != sung || app.get_lyric_word().as_str() != word
                    || app.get_lyric_rest().as_str() != rest {
                    app.set_lyric_sung(sung.into());
                    app.set_lyric_word(word.into());
                    app.set_lyric_rest(rest.into());
                }
                app.set_lyric_progress(if app.get_motion() { progress } else { 1.0 });
            }
        }
        if state != 2 {
            st.lyrics.target = -1;
        }
        app.set_lyric_state(state);
        app.set_lyric_counter(if state == 1 { (start - pos).ceil() as i32 } else { 0 });
        app.set_lyric_current(active.map(|i| i as i32).unwrap_or(-1));
        app.set_lyric_target(st.lyrics.target);
    }

    /// Колесо над текстом: все строки видны и кликабельны, через 3 с без прокрутки — обратно.
    pub(super) fn lyrics_wheel(self: &Rc<Self>) {
        let ui = self.ui();
        let app = ui.global::<App>();
        app.set_lyrics_upper(false);
        app.set_lyrics_scrolled(true);
        if self.st.borrow().lyrics.is_static {
            return;
        }
        let w = self.ui.clone();
        let t = Timer::default();
        t.start(TimerMode::SingleShot, Duration::from_secs(3), move || {
            if let Some(ui) = w.upgrade() {
                ui.global::<App>().set_lyrics_scrolled(false);
            }
        });
        self.st.borrow_mut().lyrics.wheel_timer = Some(t);
    }

    /// Мышь двигалась: на 3 с видны строки выше текущей.
    pub(super) fn lyrics_mouse(self: &Rc<Self>) {
        let ui = self.ui();
        let app = ui.global::<App>();
        if app.get_lyrics_scrolled() {
            return;
        }
        app.set_lyrics_upper(true);
        if let Some(t) = &self.st.borrow().lyrics.mouse_timer {
            t.restart();
            return;
        }
        let w = self.ui.clone();
        let t = Timer::default();
        t.start(TimerMode::SingleShot, Duration::from_secs(3), move || {
            if let Some(ui) = w.upgrade() {
                ui.global::<App>().set_lyrics_upper(false);
            }
        });
        self.st.borrow_mut().lyrics.mouse_timer = Some(t);
    }
}

/// Привязать колбэки полноэкранного плеера и прокрутки текста.
pub(super) fn bind(app: &App) {
    app.on_open_fullscreen(|m| with_ctx(|c| c.open_fullscreen(m)));
    app.on_seek_lyric(|i| {
        with_ctx(|c| {
            let t = c.st.borrow().lyrics.lines.get(i.max(0) as usize).map(|l| l.from);
            if let Some(t) = t.filter(|t| *t >= 0.0) {
                c.player.send(Cmd::Seek(t + 0.01));
                c.st.borrow_mut().lyrics.wheel_timer = None;
                c.ui().global::<App>().set_lyrics_scrolled(false);
                c.update_lyric_current(t + 0.01);
            }
        })
    });
    app.on_lyrics_wheel(|| with_ctx(|c| c.lyrics_wheel()));
    app.on_lyrics_mouse(|| with_ctx(|c| c.lyrics_mouse()));
    app.on_lyrics_action(|| with_ctx(|c| {
        if let Some(track) = c.player.state().track {
            c.lyrics_action(&track);
        }
    }));
}
