#![cfg_attr(windows, windows_subsystem = "windows")]

mod cuda;
mod platform;
mod release;

use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc::{self, Receiver, Sender},
    thread,
    time::{Duration, Instant},
};

use eframe::egui::{self, ProgressBar, RichText, Ui};
use platform::Platform;
use release::{Choice, Selection};

enum Status {
    Checking,
    Ready,
    Downloading { asset: String, done: u64, size: u64 },
    Launching,
    Launched,
    Failed(String),
}

struct Available {
    tag: String,
    selection: Selection,
}

struct Installed {
    choice: Choice,
    path: PathBuf,
}

enum Event {
    Platform(Platform),
    Available(Available),
    Progress {
        asset: String,
        done: u64,
        size: u64,
    },
    Installed {
        app: Installed,
        note: Option<String>,
    },
    Launched,
    Failed(String),
}

struct JobEvents {
    sender: Sender<Event>,
    ctx: egui::Context,
}

impl JobEvents {
    fn send(&self, event: Event) {
        let _ = self.sender.send(event);
        self.ctx.request_repaint();
    }
}

struct Launcher {
    status: Status,
    platform: Option<Platform>,
    available: Option<Available>,
    installed: Option<Installed>,
    events: Option<Receiver<Event>>,
    force_cpu: bool,
    note: Option<String>,
}

impl Launcher {
    fn new(ctx: &egui::Context) -> Self {
        let mut launcher = Self {
            status: Status::Checking,
            platform: None,
            available: None,
            installed: None,
            events: None,
            force_cpu: false,
            note: None,
        };
        launcher.check(ctx);
        launcher
    }

    fn task(&mut self, ctx: &egui::Context, work: impl FnOnce(JobEvents) + Send + 'static) {
        let (sender, receiver) = mpsc::channel();
        self.events = Some(receiver);
        let ctx = ctx.clone();
        thread::spawn(move || work(JobEvents { sender, ctx }));
    }

    fn check(&mut self, ctx: &egui::Context) {
        self.status = Status::Checking;
        self.available = None;
        self.installed = None;
        self.force_cpu = false;
        self.note = None;
        self.task(ctx, |events| {
            let platform = Platform::detect();
            events.send(Event::Platform(platform.clone()));
            let matching_release = if platform.os.release_names().is_none()
                || platform.tiers.is_empty()
            {
                Err(format!(
                    "No precompiled desktop builds are supported for {} / {}.",
                    std::env::consts::OS,
                    platform.native
                ))
            } else {
                release::latest()
                    .map_err(|error| format!("Could not check GitHub Releases. {error}"))
                    .and_then(|release| {
                        let selection = release::select(&platform, &release).ok_or_else(|| {
                            format!(
                                "Release {} has no compatible precompiled app.",
                                release.tag_name
                            )
                        })?;
                        Ok(Available {
                            tag: release.tag_name,
                            selection,
                        })
                    })
            };
            match matching_release {
                Ok(available) => events.send(Event::Available(available)),
                Err(error) => events.send(Event::Failed(error)),
            }
        });
    }

    fn download(&mut self, ctx: &egui::Context, choice: Choice) {
        let Some(available) = &self.available else {
            return;
        };
        let tag = available.tag.clone();
        let fallback = available.selection.cpu_fallback.clone();
        self.status = Status::Downloading {
            asset: choice.asset.name.clone(),
            done: 0,
            size: choice.asset.size,
        };
        self.note = None;
        self.task(ctx, move |events| {
            let install = |choice: Choice| {
                let mut last_notice = Instant::now() - Duration::from_secs(1);
                let mut progress = |done| {
                    if done == 0 || last_notice.elapsed() >= Duration::from_millis(100) {
                        events.send(Event::Progress {
                            asset: choice.asset.name.clone(),
                            done,
                            size: choice.asset.size,
                        });
                        last_notice = Instant::now();
                    }
                };
                progress(0);
                release::download(&tag, &choice.asset, progress)
                    .map(|path| Installed { choice, path })
            };
            let is_cuda = choice.cuda;
            let (result, note) = match (install(choice), is_cuda, fallback) {
                (Err(error), true, Some(fallback)) => {
                    let note = format!("CUDA download failed. Using the CPU build. {error}");
                    (install(fallback), Some(note))
                }
                (result, _, _) => (result, None),
            };
            match result {
                Ok(app) => events.send(Event::Installed { app, note }),
                Err(error) => events.send(Event::Failed(format!(
                    "Could not download the app. {error}"
                ))),
            }
        });
    }

    fn launch(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.status = Status::Launching;
        self.task(ctx, move |events| match spawn_app(&path) {
            Ok(()) => events.send(Event::Launched),
            Err(error) => events.send(Event::Failed(format!("Could not start the app. {error}"))),
        });
    }

    fn receive(&mut self) {
        let Some(receiver) = &self.events else { return };
        while let Ok(event) = receiver.try_recv() {
            match event {
                Event::Platform(platform) => self.platform = Some(platform),
                Event::Available(available) => {
                    self.available = Some(available);
                    self.status = Status::Ready;
                }
                Event::Progress { asset, done, size } => {
                    self.status = Status::Downloading { asset, done, size };
                }
                Event::Installed { app, note } => {
                    if note.is_some() {
                        self.force_cpu = true;
                    }
                    self.installed = Some(app);
                    self.note = note;
                    self.status = Status::Ready;
                }
                Event::Launched => self.status = Status::Launched,
                Event::Failed(message) => {
                    if matches!(self.status, Status::Launching)
                        && self.installed.as_ref().is_some_and(|app| app.choice.cuda)
                        && self
                            .available
                            .as_ref()
                            .is_some_and(|x| x.selection.cpu_fallback.is_some())
                    {
                        self.force_cpu = true;
                        self.note = Some("The CPU build is available below.".to_owned());
                    }
                    self.status = Status::Failed(message);
                }
            }
        }
    }

    fn show(&mut self, ui: &mut Ui) {
        ui.heading("YaMusic RS Launcher");
        if let Some(platform) = &self.platform {
            let architecture = if platform.process == platform.native {
                platform.native.to_string()
            } else {
                format!("{} host · {} launcher", platform.native, platform.process)
            };
            let acceleration = if platform.cuda_works {
                "CUDA available"
            } else {
                "CPU mode"
            };
            ui.label(format!(
                "{} · {architecture} · {acceleration}",
                std::env::consts::OS
            ));
        }
        ui.add_space(12.0);
        match &self.status {
            Status::Checking => {
                ui.spinner();
                ui.label("Detecting hardware and checking GitHub Releases…");
                return;
            }
            Status::Downloading { asset, done, size } => {
                ui.label(asset);
                ui.add(ProgressBar::new(*done as f32 / *size as f32).show_percentage());
                return;
            }
            Status::Launching => {
                ui.spinner();
                ui.label("Starting YaMusic RS…");
                return;
            }
            Status::Launched => {
                ui.label("YaMusic RS started.");
            }
            Status::Failed(error) => {
                ui.label(RichText::new(error).color(ui.visuals().error_fg_color));
            }
            Status::Ready => {}
        }
        if let Some(note) = &self.note {
            ui.label(note);
        }
        let ctx = ui.ctx().clone();
        if let Some(available) = &self.available {
            ui.label(format!("Release {}", available.tag));
            let preferred = &available.selection.preferred;
            let choice = if let Some(cpu) = &available.selection.cpu_fallback {
                ui.checkbox(&mut self.force_cpu, "Use CPU build");
                if self.force_cpu {
                    cpu
                } else {
                    preferred
                }
            } else {
                preferred
            };
            ui.label(&choice.asset.name);
            ui.add_space(8.0);
            if let Some(app) = self
                .installed
                .as_ref()
                .filter(|app| app.choice.asset.name == choice.asset.name)
            {
                if ui.button("Launch YaMusic RS").clicked() {
                    self.launch(&ctx, app.path.clone());
                }
            } else if ui.button("Download").clicked() {
                self.download(&ctx, choice.clone());
            }
        }
        if ui.button("Check for release").clicked() {
            self.check(&ctx);
        }
    }
}

impl eframe::App for Launcher {
    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        self.receive();
        egui::CentralPanel::default().show(ui, |ui| self.show(ui));
    }
}

fn spawn_app(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut command = Command::new(path);
    command
        .arg("--launcher-managed")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(target_os = "linux")]
    command.env("APPIMAGE_EXTRACT_AND_RUN", "1");
    let mut child = command.spawn()?;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(2) {
        if let Some(status) = child.try_wait()? {
            return if status.success() {
                Ok(())
            } else {
                Err(format!("Exited with {status}.").into())
            };
        }
        thread::sleep(Duration::from_millis(50));
    }
    // Reap the app when it finally closes without keeping the UI worker occupied.
    thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

fn main() -> eframe::Result {
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--probe-cuda")) {
        std::process::exit(if cuda::works() { 0 } else { 1 });
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([480.0, 310.0])
            .with_min_inner_size([360.0, 260.0]),
        ..Default::default()
    };
    eframe::run_native(
        "YaMusic RS Launcher",
        options,
        Box::new(|creation| Ok(Box::new(Launcher::new(&creation.egui_ctx)))),
    )
}
