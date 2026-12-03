//! The window: a header with the engine's state and controls, a sidebar of
//! pages, and a status bar of GPU meters.

use gpui::{
    AnyElement, App, ClickEvent, Context, ElementId, Entity, FocusHandle, PathPromptOptions,
    ScrollStrategy, SharedString, Subscription, UniformListScrollHandle, Window, div, prelude::*,
    px, uniform_list,
};
use std::path::PathBuf;

use crate::engine::{self, Engine, Level, Status};
use crate::form::{self, FormChanged, LaunchForm};
use crate::models::{self, ModelFile, Role};
use crate::monitor::{self, GpuSample, Monitor, Target};
use crate::settings::Settings;
use crate::text_input::TextInput;
use crate::theme;
use crate::tray;
use crate::widgets::{self, Tone};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Launch,
    Models,
    Console,
    Monitor,
}

impl Page {
    const ALL: [Page; 4] = [Page::Launch, Page::Models, Page::Console, Page::Monitor];

    fn title(self) -> &'static str {
        match self {
            Page::Launch => "Launch",
            Page::Models => "Models",
            Page::Console => "Console",
            Page::Monitor => "Monitor",
        }
    }
}

pub struct Workspace {
    page: Page,
    settings: Settings,
    form: Entity<LaunchForm>,
    engine: Entity<Engine>,
    monitor: Entity<Monitor>,
    models_dir: Entity<TextInput>,
    models: Vec<ModelFile>,
    scanning: bool,
    scanned: Option<PathBuf>,
    console_scroll: UniformListScrollHandle,
    follow: bool,
    console_seen: usize,
    /// Why the last start was refused.
    notice: Option<String>,
    /// The next window close is a hide, whatever `close_to_tray` says.
    hide_requested: bool,
    focus_handle: FocusHandle,
    _subscriptions: Vec<Subscription>,
}

impl Workspace {
    pub fn new(
        settings: Settings,
        engine: Entity<Engine>,
        monitor: Entity<Monitor>,
        cx: &mut Context<Self>,
    ) -> Self {
        let form = cx.new(|cx| LaunchForm::new(&settings, cx));
        let models_dir_default = if settings.models_dir.is_empty() {
            let guess = form::current_dir().join("models");
            if guess.is_dir() {
                guess.to_string_lossy().into_owned()
            } else {
                String::new()
            }
        } else {
            settings.models_dir.clone()
        };
        let models_dir =
            cx.new(|cx| TextInput::new(cx, "a folder of .gguf files", models_dir_default));
        let subscriptions = vec![
            cx.observe(&engine, |workspace, engine, cx| {
                let engine = engine.read(cx);
                let status = engine.status().clone();
                let target = match (engine.pid(), engine.launch()) {
                    (Some(pid), Some(launch)) => Target {
                        pid: Some(pid),
                        host: launch.host.clone(),
                        port: launch.port,
                        api_key: launch.api_key.clone(),
                    },
                    _ => Target::default(),
                };
                workspace.monitor.read(cx).set_target(target);
                let tooltip = match (&status, engine.launch()) {
                    (Status::Serving, Some(launch)) => {
                        format!("llmcuda — serving on {}:{}", launch.host, launch.port)
                    }
                    (status, _) => format!("llmcuda — {}", status.label().to_lowercase()),
                };
                tray::update(cx, &tooltip, status.is_running());
                cx.notify();
            }),
            cx.observe(&monitor, |workspace, monitor, cx| {
                let present = monitor.read(cx).latest().nvidia_present;
                workspace
                    .form
                    .update(cx, |form, cx| form.set_nvidia_present(present, cx));
                cx.notify();
            }),
            cx.subscribe(&form, |workspace, _, _: &FormChanged, cx| {
                workspace.notice = None;
                cx.notify();
            }),
        ];
        let follow = settings.follow_console;
        let mut workspace = Self {
            page: Page::Launch,
            settings,
            form,
            engine,
            monitor,
            models_dir,
            models: Vec::new(),
            scanning: false,
            scanned: None,
            console_scroll: UniformListScrollHandle::new(),
            follow,
            console_seen: 0,
            notice: None,
            hide_requested: false,
            focus_handle: cx.focus_handle(),
            _subscriptions: subscriptions,
        };
        workspace.scan(cx);
        workspace
    }

    pub fn engine(&self) -> &Entity<Engine> {
        &self.engine
    }

    /// Whether closing the window should leave the app in the tray.
    pub fn take_stay_in_tray(&mut self) -> bool {
        std::mem::take(&mut self.hide_requested) || self.settings.close_to_tray
    }

    pub fn save(&mut self, cx: &App) {
        self.form.read(cx).store(&mut self.settings, cx);
        self.settings.models_dir = self.models_dir.read(cx).text().trim().to_owned();
        self.settings.follow_console = self.follow;
        self.settings.save();
    }

    pub fn start(&mut self, cx: &mut Context<Self>) {
        match self.form.read(cx).build_launch(cx) {
            Ok(launch) => {
                self.notice = None;
                self.save(cx);
                self.engine
                    .update(cx, |engine, cx| engine.start(launch, cx));
                self.page = Page::Console;
                self.follow = true;
            }
            Err(error) => {
                self.notice = Some(error);
                self.page = Page::Launch;
            }
        }
        cx.notify();
    }

    pub fn stop(&mut self, cx: &mut Context<Self>) {
        self.engine.update(cx, |engine, cx| engine.stop(cx));
    }

    fn restart(&mut self, cx: &mut Context<Self>) {
        match self.form.read(cx).build_launch(cx) {
            Ok(launch) => {
                self.notice = None;
                self.save(cx);
                self.engine
                    .update(cx, |engine, cx| engine.restart(launch, cx));
                self.page = Page::Console;
                self.follow = true;
            }
            Err(error) => {
                self.notice = Some(error);
                self.page = Page::Launch;
            }
        }
        cx.notify();
    }

    fn hide_to_tray(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.hide_requested = true;
        self.save(cx);
        window.remove_window();
    }

    fn scan(&mut self, cx: &mut Context<Self>) {
        let text = self.models_dir.read(cx).text().trim().to_owned();
        if text.is_empty() || self.scanning {
            return;
        }
        let dir = PathBuf::from(text);
        self.scanning = true;
        let task = cx.background_executor().spawn({
            let dir = dir.clone();
            async move { models::scan(&dir) }
        });
        cx.spawn(async move |workspace, cx| {
            let found = task.await;
            let _ = workspace.update(cx, |workspace, cx| {
                workspace.models = found;
                workspace.scanning = false;
                workspace.scanned = Some(dir);
                cx.notify();
            });
        })
        .detach();
        cx.notify();
    }

    fn browse_models(&mut self, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: false,
            directories: true,
            multiple: false,
            prompt: Some("Scan this folder".into()),
        });
        cx.spawn(async move |workspace, cx| {
            let Ok(Ok(Some(paths))) = paths.await else {
                return;
            };
            let Some(path) = paths.into_iter().next() else {
                return;
            };
            let _ = workspace.update(cx, |workspace, cx| {
                let text = path.to_string_lossy().into_owned();
                workspace
                    .models_dir
                    .update(cx, |input, cx| input.set_text(text, cx));
                workspace.scan(cx);
            });
        })
        .detach();
    }

    fn use_file(&mut self, file: &ModelFile, cx: &mut Context<Self>) {
        let path = file.path.to_string_lossy().into_owned();
        self.form.update(cx, |form, cx| match file.role {
            Role::Projector => form.set_text("mmproj", path, cx),
            Role::Drafter => {
                form.set_text("spec_dflash", path, cx);
                form.set_choice("spec_type", "spec-dflash".to_owned(), cx);
            }
            _ => form.set_text("model", path, cx),
        });
        cx.notify();
    }
}

fn status_color(status: &Status) -> gpui::Rgba {
    match status {
        Status::Serving => theme::green(),
        Status::Starting | Status::Stopping => theme::amber(),
        Status::Exited { code: Some(0) } | Status::Stopped => theme::faint(),
        Status::Exited { .. } | Status::Failed(_) => theme::red(),
    }
}

fn id(parts: &[&str]) -> ElementId {
    ElementId::Name(SharedString::from(parts.join("-")))
}

fn short_gpu_name(name: &str) -> String {
    name.trim_start_matches("NVIDIA ")
        .trim_start_matches("AMD ")
        .trim_start_matches("Radeon ")
        .to_owned()
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

impl Workspace {
    fn render_header(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let engine = self.engine.read(cx);
        let status = engine.status().clone();
        let running = status.is_running();
        let mut facts: Vec<String> = Vec::new();
        if let Some(launch) = engine.launch().filter(|_| running) {
            facts.push(format!("http://{}:{}", launch.host, launch.port));
        }
        if let Some(pid) = engine.pid() {
            facts.push(format!("pid {pid}"));
        }
        if let Some(uptime) = engine.uptime() {
            facts.push(format!("up {}", engine::format_duration(uptime)));
        }
        if let Some(model) = self
            .monitor
            .read(cx)
            .latest()
            .endpoint
            .as_ref()
            .and_then(|e| e.model.as_ref())
        {
            facts.push(model.id.clone());
        }
        let tray_available = tray::available(cx);
        div()
            .flex()
            .items_center()
            .gap_3()
            .h(px(52.))
            .px_4()
            .border_b_1()
            .border_color(theme::border())
            .bg(theme::panel())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_base()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(theme::text())
                            .child("llmcuda"),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_2()
                            .px_2()
                            .py(px(3.))
                            .rounded_md()
                            .bg(theme::panel_raised())
                            .child(widgets::dot(status_color(&status)))
                            .child(
                                div()
                                    .text_sm()
                                    .text_color(theme::text())
                                    .child(status.label()),
                            ),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_sm()
                    .text_color(theme::muted())
                    .child(facts.join("  ·  ")),
            )
            .child(
                div()
                    .flex()
                    .gap_2()
                    .when(!running, |bar| {
                        bar.child(
                            widgets::button("start", "Start", Tone::Primary, true).on_click(
                                cx.listener(|this, _: &ClickEvent, _, cx| this.start(cx)),
                            ),
                        )
                    })
                    .when(running, |bar| {
                        bar.child(
                            widgets::button(
                                "stop",
                                "Stop",
                                Tone::Danger,
                                status != Status::Stopping,
                            )
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.stop(cx))),
                        )
                    })
                    .child(
                        widgets::button("restart", "Restart", Tone::Secondary, running).on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| {
                                if this.engine.read(cx).status().is_running() {
                                    this.restart(cx)
                                }
                            }),
                        ),
                    )
                    .when(tray_available, |bar| {
                        bar.child(
                            widgets::button("hide", "Hide to tray", Tone::Ghost, true).on_click(
                                cx.listener(|this, _: &ClickEvent, window, cx| {
                                    this.hide_to_tray(window, cx)
                                }),
                            ),
                        )
                    }),
            )
    }

    fn render_sidebar(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let line_count = self.engine.read(cx).lines().len();
        let gpus = self.monitor.read(cx).latest().gpus.len();
        let tray_available = tray::available(cx);
        div()
            .flex()
            .flex_col()
            .justify_between()
            .w(px(180.))
            .flex_none()
            .p_2()
            .border_r_1()
            .border_color(theme::border())
            .bg(theme::panel())
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .children(Page::ALL.map(|page| {
                        let selected = self.page == page;
                        let count = match page {
                            Page::Console if line_count > 0 => Some(line_count.to_string()),
                            Page::Monitor if gpus > 0 => Some(format!("{gpus} GPU")),
                            Page::Models if !self.models.is_empty() => {
                                Some(self.models.len().to_string())
                            }
                            _ => None,
                        };
                        div()
                            .id(id(&["page", page.title()]))
                            .flex()
                            .items_center()
                            .justify_between()
                            .px_3()
                            .py_2()
                            .rounded_md()
                            .cursor_pointer()
                            .text_sm()
                            .when(selected, |item| {
                                item.bg(theme::accent_soft()).text_color(theme::text())
                            })
                            .when(!selected, |item| {
                                item.text_color(theme::muted()).hover(|style| {
                                    style.bg(theme::panel_raised()).text_color(theme::text())
                                })
                            })
                            .child(page.title())
                            .when_some(count, |item, count| {
                                item.child(div().text_xs().text_color(theme::faint()).child(count))
                            })
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.page = page;
                                cx.notify();
                            }))
                    })),
            )
            .when(tray_available, |sidebar| {
                sidebar.child(
                    widgets::checkbox(
                        "close-to-tray",
                        self.settings.close_to_tray,
                        "Close to tray",
                    )
                    .text_xs()
                    .p_2()
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.settings.close_to_tray = !this.settings.close_to_tray;
                        this.save(cx);
                        cx.notify();
                    })),
                )
            })
    }

    fn render_launch(&mut self, _cx: &mut Context<Self>) -> AnyElement {
        div()
            .id("launch-page")
            .size_full()
            .overflow_y_scroll()
            .p_4()
            .flex()
            .flex_col()
            .gap_4()
            .when_some(self.notice.clone(), |page, notice| {
                page.child(
                    div()
                        .p_3()
                        .rounded_md()
                        .border_1()
                        .border_color(theme::red())
                        .bg(gpui::rgb(0x2a1517))
                        .text_sm()
                        .text_color(theme::red())
                        .child(format!("Cannot start: {notice}")),
                )
            })
            .child(self.form.clone())
            .into_any_element()
    }

    fn render_models(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let form = self.form.read(cx);
        let chosen = |id: &str| form.value(id, cx).map(|v| form.resolve(&v, cx));
        let (model, mmproj, drafter) = (chosen("model"), chosen("mmproj"), chosen("spec_dflash"));
        let rows: Vec<AnyElement> = self
            .models
            .iter()
            .enumerate()
            .map(|(index, file)| {
                let in_use = [&model, &mmproj, &drafter]
                    .iter()
                    .any(|chosen| chosen.as_deref() == Some(file.path.as_path()));
                let (role, color, action) = match file.role {
                    Role::Model { supported: true } => {
                        ("model", theme::green(), Some("Use as model"))
                    }
                    Role::Model { supported: false } => ("unsupported", theme::red(), None),
                    Role::Projector => {
                        ("vision projector", theme::accent(), Some("Use for vision"))
                    }
                    Role::Drafter => ("drafter", theme::accent(), Some("Use as drafter")),
                    Role::Unreadable => ("unreadable", theme::red(), None),
                };
                let file_name = file
                    .path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let file_for_click = file.clone();
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .p_3()
                    .rounded_md()
                    .border_1()
                    .border_color(if in_use {
                        theme::accent()
                    } else {
                        theme::border()
                    })
                    .bg(theme::panel())
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div().text_sm().text_color(theme::text()).truncate().child(
                                            file.name.clone().unwrap_or_else(|| file_name.clone()),
                                        ),
                                    )
                                    .child(widgets::badge(role, color))
                                    .when_some(
                                        file.architecture.clone().filter(|a| !a.is_empty()),
                                        |line, arch| {
                                            line.child(widgets::badge(arch, theme::muted()))
                                        },
                                    )
                                    .when(file.mtp, |line| {
                                        line.child(widgets::badge("MTP", theme::green()))
                                    })
                                    .when(in_use, |line| {
                                        line.child(widgets::badge("selected", theme::accent()))
                                    }),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_family(theme::mono())
                                    .text_color(theme::faint())
                                    .truncate()
                                    .child(file.path.to_string_lossy().into_owned()),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme::muted())
                                    .child(file.details.clone()),
                            ),
                    )
                    .child(
                        div()
                            .flex_none()
                            .text_sm()
                            .text_color(theme::muted())
                            .child(models::human_bytes(file.size)),
                    )
                    .when_some(action, |row, action| {
                        row.child(
                            widgets::button(
                                id(&["use", &index.to_string()]),
                                action,
                                Tone::Secondary,
                                true,
                            )
                            .on_click(cx.listener(
                                move |this, _: &ClickEvent, _, cx| {
                                    this.use_file(&file_for_click, cx)
                                },
                            )),
                        )
                    })
                    .into_any_element()
            })
            .collect();
        let empty = rows.is_empty();
        let status = if self.scanning {
            "Scanning…".to_owned()
        } else if let Some(dir) = &self.scanned {
            format!("{} GGUF files under {}", self.models.len(), dir.display())
        } else {
            "Choose a folder to scan for .gguf files.".to_owned()
        };
        div()
            .id("models-page")
            .size_full()
            .overflow_y_scroll()
            .p_4()
            .flex()
            .flex_col()
            .gap_3()
            .child(
                widgets::card("Model folder")
                    .child(
                        div()
                            .flex()
                            .gap_2()
                            .child(self.models_dir.clone())
                            .child(
                                widgets::button("models-browse", "Browse…", Tone::Secondary, true)
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.browse_models(cx))),
                            )
                            .child(
                                widgets::button("models-scan", "Scan", Tone::Primary, !self.scanning)
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.scan(cx))),
                            ),
                    )
                    .child(widgets::muted(format!(
                        "{status}. Each file is identified by its own general.architecture: a model, a \
                         vision projector (clip) for --mmproj, or a DFlash/DSpark drafter for --spec-dflash."
                    ))),
            )
            .children(rows)
            .when(empty && !self.scanning && self.scanned.is_some(), |page| {
                page.child(widgets::muted("No .gguf files found."))
            })
            .into_any_element()
    }

    fn render_console(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let engine = self.engine.read(cx);
        let count = engine.lines().len();
        let seen = engine.evicted() + count;
        if self.follow && seen != self.console_seen && count > 0 {
            self.console_scroll
                .scroll_to_item(count - 1, ScrollStrategy::Bottom);
        }
        self.console_seen = seen;
        let evicted = engine.evicted();
        let list = uniform_list(
            "console",
            count,
            cx.processor(move |this, range: std::ops::Range<usize>, _window, cx| {
                let engine = this.engine.read(cx);
                range
                    .filter_map(|index| {
                        let line = engine.lines().get(index)?;
                        let color = match line.level {
                            Level::Info => theme::text(),
                            Level::Debug => theme::muted(),
                            Level::Warn => theme::amber(),
                            Level::Error => theme::red(),
                            Level::Gui => theme::accent(),
                        };
                        Some(
                            div()
                                .flex()
                                .gap_3()
                                .px_3()
                                .h(px(18.))
                                .whitespace_nowrap()
                                .child(
                                    div()
                                        .w(px(52.))
                                        .flex_none()
                                        .text_color(theme::faint())
                                        .child(format!("{:>6}", evicted + index + 1)),
                                )
                                .child(div().text_color(color).child(line.text.clone())),
                        )
                    })
                    .collect::<Vec<_>>()
            }),
        )
        .track_scroll(&self.console_scroll)
        .flex_1()
        .font_family(theme::mono())
        .text_xs();
        div()
            .size_full()
            .flex()
            .flex_col()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_3()
                    .px_4()
                    .py_2()
                    .border_b_1()
                    .border_color(theme::border())
                    .child(
                        widgets::checkbox("follow", self.follow, "Follow output").on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.follow = !this.follow;
                                this.console_seen = 0;
                                cx.notify();
                            }),
                        ),
                    )
                    .child(div().flex_1())
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::muted())
                            .child(format!("{count} lines")),
                    )
                    .child(
                        widgets::button("copy-log", "Copy all", Tone::Secondary, count > 0)
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                let text = this.engine.read(cx).log_text();
                                cx.write_to_clipboard(gpui::ClipboardItem::new_string(text));
                            })),
                    )
                    .child(
                        widgets::button("clear-log", "Clear", Tone::Secondary, count > 0).on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.engine.update(cx, |engine, cx| engine.clear_log(cx));
                            }),
                        ),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .py_2()
                    .bg(theme::input_bg())
                    .when(count == 0, |area| {
                        area.child(
                            div()
                                .p_4()
                                .text_sm()
                                .text_color(theme::faint())
                                .child("The server's output appears here once it starts."),
                        )
                    })
                    .when(count > 0, |area| area.child(list)),
            )
            .into_any_element()
    }

    fn render_gpu_card(&self, index: usize, gpu: &GpuSample, cx: &App) -> AnyElement {
        let monitor = self.monitor.read(cx);
        let history = monitor.history(index);
        let util = gpu.util.unwrap_or(0.0) / 100.0;
        let mem = gpu.mem_fraction();
        let mut facts: Vec<(&str, String)> = Vec::new();
        if let Some(t) = gpu.temp_c {
            facts.push(("Temperature", format!("{t} °C")));
        }
        if let Some(p) = gpu.power_w {
            facts.push((
                "Power",
                match gpu.power_limit_w {
                    Some(limit) => format!("{p:.0} W of {limit:.0} W"),
                    None => format!("{p:.0} W"),
                },
            ));
        }
        if let Some(c) = gpu.sm_clock_mhz {
            facts.push((
                "Clocks",
                match gpu.mem_clock_mhz {
                    Some(m) => format!("{c} MHz core, {m} MHz memory"),
                    None => format!("{c} MHz core"),
                },
            ));
        }
        if let Some(f) = gpu.fan_pct {
            facts.push(("Fan", format!("{f}%")));
        }
        if let Some(bytes) = gpu.engine_mem {
            facts.push(("Engine holds", format!("{:.2} GiB", gib(bytes))));
        }
        div()
            .w(px(380.))
            .flex()
            .flex_col()
            .gap_3()
            .p_4()
            .rounded_lg()
            .border_1()
            .border_color(theme::border())
            .bg(theme::panel())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::faint())
                            .child(format!("GPU {index}")),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .text_sm()
                            .text_color(theme::text())
                            .child(gpu.name.clone()),
                    )
                    .child(widgets::badge(gpu.source, theme::faint())),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .text_xs()
                            .child(div().text_color(theme::muted()).child("Utilisation"))
                            .child(div().text_color(theme::text()).child(match gpu.util {
                                Some(u) => format!("{u:.0}%"),
                                None => "—".to_owned(),
                            })),
                    )
                    .child(widgets::sparkline(
                        history.map(|h| &h.0),
                        monitor::HISTORY,
                        theme::load_color(util),
                        44.,
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .flex()
                            .justify_between()
                            .text_xs()
                            .child(div().text_color(theme::muted()).child("Memory"))
                            .child(div().text_color(theme::text()).child(
                                match (gpu.mem_used, gpu.mem_total) {
                                    (Some(used), Some(total)) => format!(
                                        "{:.2} / {:.2} GiB ({:.0}%)",
                                        gib(used),
                                        gib(total),
                                        100.0 * used as f64 / total.max(1) as f64
                                    ),
                                    (Some(used), None) => format!("{:.2} GiB", gib(used)),
                                    _ => "—".to_owned(),
                                },
                            )),
                    )
                    .child(widgets::meter(
                        mem.unwrap_or(0.0),
                        theme::load_color(mem.unwrap_or(0.0)),
                    ))
                    .child(widgets::sparkline(
                        history.map(|h| &h.1),
                        monitor::HISTORY,
                        theme::accent(),
                        28.,
                    )),
            )
            .children(
                facts
                    .into_iter()
                    .map(|(label, value)| widgets::kv(label, value)),
            )
            .into_any_element()
    }

    fn render_monitor(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let snapshot = self.monitor.read(cx).latest().clone();
        let sampled = self.monitor.read(cx).has_sampled();
        let engine = self.engine.read(cx);
        let status = engine.status().clone();
        let gpu_cards: Vec<AnyElement> = snapshot
            .gpus
            .iter()
            .enumerate()
            .map(|(i, gpu)| self.render_gpu_card(i, gpu, cx))
            .collect();

        let mut engine_card = widgets::card("Engine").w(px(380.)).child(widgets::kv(
            "Status",
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::dot(status_color(&status)))
                .child(status.label()),
        ));
        if let Some(launch) = engine.launch() {
            engine_card = engine_card.child(widgets::kv(
                "Binary",
                div()
                    .truncate()
                    .child(launch.binary.to_string_lossy().into_owned()),
            ));
        }
        if let Some(pid) = engine.pid() {
            engine_card = engine_card.child(widgets::kv("Process", format!("pid {pid}")));
        }
        if let Some(uptime) = engine.uptime() {
            engine_card = engine_card.child(widgets::kv("Uptime", engine::format_duration(uptime)));
        }
        if let Some(process) = &snapshot.process {
            engine_card = engine_card
                .child(widgets::kv(
                    "Host memory",
                    format!("{:.2} GiB resident", gib(process.rss)),
                ))
                .child(widgets::kv(
                    "CPU",
                    format!(
                        "{:.0}% of one core ({} cores)",
                        process.cpu, snapshot.host.cpus
                    ),
                ));
        }
        if let Some(endpoint) = &snapshot.endpoint {
            engine_card = engine_card
                .child(widgets::kv("Endpoint", endpoint.url.clone()))
                .child(widgets::kv(
                    "Health",
                    match &endpoint.health {
                        Ok(latency) => div()
                            .text_color(theme::green())
                            .child(format!("ok in {:.1} ms", latency.as_secs_f64() * 1000.0)),
                        Err(error) => div()
                            .text_color(theme::muted())
                            .child(format!("not answering ({error})")),
                    },
                ));
            if let Some(model) = &endpoint.model {
                engine_card = engine_card
                    .child(widgets::kv("Serving", model.id.clone()))
                    .child(widgets::kv(
                        "Modalities",
                        format!("{} → {}", model.input.join(", "), model.output.join(", ")),
                    ));
            }
        }

        let host = &snapshot.host;
        let host_used = host.total.saturating_sub(host.available);
        let host_fraction = host_used as f32 / host.total.max(1) as f32;
        let host_card = widgets::card("Host")
            .w(px(380.))
            .child(widgets::kv(
                "Memory",
                format!("{:.1} / {:.1} GiB in use", gib(host_used), gib(host.total)),
            ))
            .child(widgets::meter(host_fraction, theme::load_color(host_fraction)))
            .child(widgets::muted(
                "The prefix cache's snapshots are pinned host memory: --cache-ram, by default a quarter \
                 of what is available at startup.",
            ));

        div()
            .id("monitor-page")
            .size_full()
            .overflow_y_scroll()
            .p_4()
            .flex()
            .flex_col()
            .gap_4()
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_4()
                    .child(engine_card)
                    .child(host_card),
            )
            .child(div().flex().flex_wrap().gap_4().children(gpu_cards).when(
                snapshot.gpus.is_empty(),
                |row| {
                    row.child(widgets::muted(if sampled {
                        "No GPU reported by any source."
                    } else {
                        "Sampling…"
                    }))
                },
            ))
            .when(!snapshot.gpu_errors.is_empty(), |page| {
                page.child(widgets::muted(format!(
                    "Unavailable sources: {}",
                    snapshot.gpu_errors.join("; ")
                )))
            })
            .into_any_element()
    }

    fn render_status_bar(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let snapshot = self.monitor.read(cx).latest();
        div()
            .flex()
            .items_center()
            .gap_4()
            .h(px(30.))
            .px_4()
            .border_t_1()
            .border_color(theme::border())
            .bg(theme::panel())
            .text_xs()
            .children(snapshot.gpus.iter().enumerate().map(|(i, gpu)| {
                let util = gpu.util.unwrap_or(0.0);
                let mem = gpu.mem_fraction().unwrap_or(0.0);
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_color(theme::muted())
                            .child(format!("{i}: {}", short_gpu_name(&gpu.name))),
                    )
                    .child(div().w(px(48.)).child(widgets::meter(
                        util / 100.0,
                        theme::load_color(util / 100.0),
                    )))
                    .child(div().text_color(theme::text()).child(format!("{util:.0}%")))
                    .child(div().w(px(48.)).child(widgets::meter(mem, theme::accent())))
                    .child(div().text_color(theme::text()).child(match gpu.mem_used {
                        Some(used) => format!("{:.1} GiB", gib(used)),
                        None => "—".to_owned(),
                    }))
            }))
    }
}

impl Render for Workspace {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let page = match self.page {
            Page::Launch => self.render_launch(cx),
            Page::Models => self.render_models(cx),
            Page::Console => self.render_console(cx),
            Page::Monitor => self.render_monitor(cx),
        };
        div()
            .track_focus(&self.focus_handle)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::bg())
            .text_color(theme::text())
            .child(self.render_header(cx))
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .child(self.render_sidebar(cx))
                    .child(div().flex_1().min_w_0().min_h_0().child(page)),
            )
            .child(self.render_status_bar(cx))
    }
}
