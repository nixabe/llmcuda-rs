//! The window, laid out as a website: a header that is the title bar and
//! the site's navigation, and under it pages of rounded cards centred on a
//! quiet background, each scrolling with a scrollbar at the right edge.

use gpui::{
    AnyElement, App, ClickEvent, Context, Div, ElementId, Entity, FocusHandle, MouseButton,
    PathPromptOptions, ScrollHandle, SharedString, Stateful, Subscription, Window,
    WindowControlArea, deferred, div, prelude::*, px,
};
use std::path::PathBuf;

use crate::console::Console;
use crate::engine::{self, Engine, Status};
use crate::form::{self, FormChanged, LaunchForm, ProfileRequest};
use crate::icon;
use crate::models::{self, ModelFile, Role};
use crate::monitor::{self, GpuSample, Monitor, Target};
use crate::scrollbar;
use crate::settings::{self, Settings};
use crate::text_input::TextInput;
use crate::theme;
use crate::title_bar;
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
    console: Entity<Console>,
    models_scroll: ScrollHandle,
    monitor_scroll: ScrollHandle,
    drag: scrollbar::Drag,
    /// The next window close is a hide, whatever `close_to_tray` says.
    hide_requested: bool,
    /// The left button went down on the title bar, where the GUI moves the
    /// window itself.
    should_move: bool,
    /// The header's menu is open.
    menu_open: bool,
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
            cx.subscribe(&form, |_, _, _: &FormChanged, cx| cx.notify()),
            cx.subscribe(&form, |workspace, _, request: &ProfileRequest, cx| {
                workspace.profile(request, cx)
            }),
        ];
        let follow = settings.follow_console;
        let console = cx.new(|cx| Console::new(engine.clone(), follow, cx));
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
            console,
            models_scroll: ScrollHandle::new(),
            monitor_scroll: ScrollHandle::new(),
            drag: scrollbar::Drag::default(),
            hide_requested: false,
            should_move: false,
            menu_open: false,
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

    /// Do what the profile card asked, and show the form the profile that
    /// is then in use; refused, say why and leave the form as it is.
    fn profile(&mut self, request: &ProfileRequest, cx: &mut Context<Self>) {
        self.form.read(cx).store(&mut self.settings.launch, cx);
        let done = match request {
            ProfileRequest::Switch(name) => self.settings.switch_profile(name),
            ProfileRequest::Add(name) => self.settings.add_profile(name),
            ProfileRequest::Rename(name) => self.settings.rename_profile(name),
            ProfileRequest::Remove => self.settings.remove_profile(),
        };
        match done {
            Ok(()) => {
                let (names, name) = (self.settings.profile_names(), self.settings.profile.clone());
                let profile = self.settings.launch.clone();
                self.form
                    .update(cx, |form, cx| form.show_profile(names, name, &profile, cx));
                self.save(cx);
            }
            Err(why) => self
                .form
                .update(cx, |form, cx| form.set_profile_notice(Some(why), cx)),
        }
        cx.notify();
    }

    pub fn save(&mut self, cx: &App) {
        self.form.read(cx).store(&mut self.settings.launch, cx);
        self.settings.models_dir = self.models_dir.read(cx).text().trim().to_owned();
        self.settings.follow_console = self.console.read(cx).follow;
        self.settings.dark_theme = theme::is_dark();
        self.settings.save();
    }

    fn set_theme(&mut self, dark: bool, cx: &mut Context<Self>) {
        theme::set_dark(dark);
        self.save(cx);
        cx.refresh_windows();
    }

    pub fn start(&mut self, cx: &mut Context<Self>) {
        match self.form.read(cx).build_launch(cx) {
            Ok(launch) => {
                self.form.update(cx, |form, cx| form.set_notice(None, cx));
                self.save(cx);
                self.engine
                    .update(cx, |engine, cx| engine.start(launch, cx));
                self.page = Page::Console;
                self.console
                    .update(cx, |console, cx| console.follow_output(cx));
            }
            Err(error) => {
                self.form
                    .update(cx, |form, cx| form.set_notice(Some(error), cx));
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
                self.form.update(cx, |form, cx| form.set_notice(None, cx));
                self.save(cx);
                self.engine
                    .update(cx, |engine, cx| engine.restart(launch, cx));
                self.page = Page::Console;
                self.console
                    .update(cx, |console, cx| console.follow_output(cx));
            }
            Err(error) => {
                self.form
                    .update(cx, |form, cx| form.set_notice(Some(error), cx));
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
        Status::Serving => theme::success(),
        Status::Starting | Status::Stopping => theme::amber(),
        Status::Exited { code: Some(0) } | Status::Stopped => theme::ink_faint(),
        Status::Exited { .. } | Status::Failed(_) => theme::red(),
    }
}

fn id(parts: &[&str]) -> ElementId {
    ElementId::Name(SharedString::from(parts.join("-")))
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// The mark beside the name, drawn from the same shapes as the tray and
/// window icon (`icon.rs`): a blue tile with a lighter stem and bar.
fn mark() -> Div {
    const SIZE: f32 = 22.;
    let scale = SIZE / 32.;
    let rgb = |[r, g, b]: [u8; 3]| gpui::rgb(u32::from_be_bytes([0, r, g, b]));
    let shape = |[left, top, right, bottom]: [f32; 4]| {
        div()
            .absolute()
            .left(px(left * scale))
            .top(px(top * scale))
            .w(px((right - left) * scale))
            .h(px((bottom - top) * scale))
            .bg(rgb(icon::LIGHT))
    };
    let (inset, radius) = icon::TILE;
    div()
        .relative()
        .flex_none()
        .size(px(SIZE))
        .child(
            div()
                .absolute()
                .left(px(inset * scale))
                .top(px(inset * scale))
                .size(px((32. - 2. * inset) * scale))
                .rounded(px(radius * scale))
                .bg(rgb(icon::BLUE)),
        )
        .child(shape(icon::STEM))
        .child(shape(icon::BAR))
}

/// A label over a value, as a dashboard lists the smaller facts.
fn fact(label: &str, value: String) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(2.))
        .child(
            div()
                .text_size(px(theme::TEXT_XS))
                .text_color(theme::ink_muted())
                .child(label.to_owned()),
        )
        .child(
            div()
                .font_family(theme::mono())
                .text_size(px(theme::TEXT_SM))
                .text_color(theme::ink_body())
                .child(value),
        )
}

/// A titled card whose body is padded rather than divided into rows.
fn panel(heading: &str, body: impl IntoElement) -> Div {
    widgets::card()
        .child(
            div()
                .px(px(24.))
                .pt(px(20.))
                .pb(px(4.))
                .child(widgets::title(heading.to_owned())),
        )
        .child(div().px(px(24.)).pb(px(20.)).child(body))
}

impl Workspace {
    /// The title bar, which is also the site's navigation: the name, the
    /// pages, the server's state, its main action, the window's buttons.
    fn render_title_bar(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Stateful<Div> {
        let engine = self.engine.read(cx);
        let status = engine.status().clone();
        let running = status.is_running();

        let nav = div()
            .flex()
            .flex_none()
            .items_center()
            .gap(px(2.))
            .ml(px(28.))
            .children(Page::ALL.map(|page| {
                let selected = self.page == page;
                div()
                    .id(id(&["page", page.title()]))
                    .occlude()
                    .flex()
                    .items_center()
                    .h(px(32.))
                    .px(px(12.))
                    .rounded(px(theme::CONTROL_RADIUS))
                    .cursor_pointer()
                    .text_size(px(theme::TEXT_MD))
                    .when(selected, |item| {
                        item.bg(theme::control())
                            .text_color(theme::ink())
                            .font_weight(theme::WEIGHT_LABEL)
                    })
                    .when(!selected, |item| {
                        item.text_color(theme::ink_muted())
                            .hover(|style| style.text_color(theme::ink()))
                    })
                    .child(page.title())
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.page = page;
                        this.menu_open = false;
                        cx.notify();
                    }))
            }));

        let state = div()
            .flex()
            .flex_none()
            .items_center()
            .gap_2()
            .h(px(28.))
            .px(px(10.))
            .rounded_full()
            .border_1()
            .border_color(theme::hairline())
            .bg(theme::surface())
            .child(widgets::dot(status_color(&status)))
            .child(
                div()
                    .text_size(px(theme::TEXT_SM))
                    .text_color(theme::ink_body())
                    .child(status.label()),
            );

        let actions = div()
            .flex()
            .gap_2()
            .when(running, |row| {
                row.child(
                    widgets::button("restart", "Restart", Tone::Secondary, true)
                        .occlude()
                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.restart(cx))),
                )
                .child(
                    widgets::button(
                        "stop",
                        "Stop server",
                        Tone::Danger,
                        status != Status::Stopping,
                    )
                    .occlude()
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.stop(cx))),
                )
            })
            .when(!running, |row| {
                row.child(
                    widgets::button("start", "Start server", Tone::Primary, true)
                        .occlude()
                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.start(cx))),
                )
            });
        let menu = self.render_menu(cx);

        let captions = title_bar::caption_buttons(window);
        let has_captions = captions.is_some();
        div()
            .id("title-bar")
            .flex()
            .flex_none()
            .items_center()
            .w_full()
            .h(px(theme::TITLE_BAR_HEIGHT))
            .pl(title_bar::leading_inset() + px(4.))
            .bg(theme::canvas())
            .border_b_1()
            .border_color(theme::hairline_soft())
            .window_control_area(WindowControlArea::Drag)
            .when(title_bar::MOVES_WINDOW, |bar| {
                bar.on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, _, _, _| this.should_move = true),
                )
                .on_mouse_up(
                    MouseButton::Left,
                    cx.listener(|this, _, _, _| this.should_move = false),
                )
                .on_mouse_move(cx.listener(|this, _, window, _| {
                    if std::mem::take(&mut this.should_move) {
                        window.start_window_move();
                    }
                }))
                .on_click(|event, window, _| {
                    if event.click_count() == 2 {
                        window.titlebar_double_click();
                    }
                })
            })
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .gap(px(10.))
                    .child(mark())
                    .child(
                        div()
                            .text_size(px(theme::TEXT_LG))
                            .font_weight(theme::WEIGHT_TITLE)
                            .text_color(theme::ink())
                            .child("llmcuda"),
                    ),
            )
            .child(nav)
            .child(div().flex_1().min_w_0().h_full())
            .child(
                div()
                    .flex()
                    .flex_none()
                    .items_center()
                    .gap(px(10.))
                    .child(state)
                    .child(actions)
                    .child(menu),
            )
            .when_some(captions, |bar, captions| {
                bar.child(div().ml_4().h_full().child(captions))
            })
            .when(!has_captions, |bar| bar.pr_6())
    }

    /// The gear in the header and the menu it opens: the palette, the
    /// tray, where settings are kept.
    fn render_menu(&mut self, cx: &mut Context<Self>) -> Div {
        let open = self.menu_open;
        let tray_available = tray::available(cx);
        let dark = theme::is_dark();
        let gear = div()
            .id("menu-toggle")
            .occlude()
            .flex()
            .items_center()
            .justify_center()
            .size(px(theme::CONTROL_HEIGHT))
            .rounded(px(theme::CONTROL_RADIUS))
            .cursor_pointer()
            .text_color(theme::ink_muted())
            .when(open, |gear| {
                gear.bg(theme::control()).text_color(theme::ink())
            })
            .hover(|style| style.bg(theme::control()).text_color(theme::ink()))
            .map(|gear| match theme::icon_font() {
                // The settings gear of Segoe Fluent Icons / MDL2 Assets.
                Some(font) => gear.font_family(font).text_size(px(15.)).child("\u{e713}"),
                None => gear.text_size(px(theme::TEXT_LG)).child("⋯"),
            })
            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                this.menu_open = !this.menu_open;
                cx.notify();
            }));
        let settings_path = settings::path()
            .map(|path| path.display().to_string())
            .unwrap_or_else(|| "not saved: no configuration directory".to_owned());
        let section = |label: &'static str| {
            div()
                .flex()
                .flex_col()
                .gap(px(10.))
                .px(px(16.))
                .py(px(14.))
                .child(widgets::overline(label))
        };
        let panel = div()
            .id("menu")
            .occlude()
            .absolute()
            .top(px(theme::CONTROL_HEIGHT + 10.))
            .right_0()
            .w(px(320.))
            .flex()
            .flex_col()
            .rounded(px(theme::CARD_RADIUS))
            .border_1()
            .border_color(theme::hairline())
            .bg(theme::surface())
            .shadow_lg()
            .overflow_hidden()
            .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                this.menu_open = false;
                cx.notify();
            }))
            .child(
                section("Appearance").child(
                    widgets::segments()
                        .child(widgets::segment("theme-dark", "Dark", dark).on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| this.set_theme(true, cx)),
                        ))
                        .child(widgets::segment("theme-light", "Light", !dark).on_click(
                            cx.listener(|this, _: &ClickEvent, _, cx| this.set_theme(false, cx)),
                        )),
                ),
            )
            .child(
                section("Window")
                    .border_t_1()
                    .border_color(theme::hairline_soft())
                    .when(tray_available, |column| {
                        column
                            .child(
                                widgets::toggle(
                                    "close-to-tray",
                                    self.settings.close_to_tray,
                                    "Closing the window hides it to the tray",
                                )
                                .on_click(cx.listener(
                                    |this, _: &ClickEvent, _, cx| {
                                        this.settings.close_to_tray = !this.settings.close_to_tray;
                                        this.save(cx);
                                        cx.notify();
                                    },
                                )),
                            )
                            .child(widgets::link("hide-to-tray", "Hide to tray now").on_click(
                                cx.listener(|this, _: &ClickEvent, window, cx| {
                                    this.menu_open = false;
                                    this.hide_to_tray(window, cx)
                                }),
                            ))
                    })
                    .when(!tray_available, |column| {
                        column.child(widgets::muted("No tray: closing the window quits."))
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap_1()
                    .px(px(16.))
                    .py(px(12.))
                    .border_t_1()
                    .border_color(theme::hairline_soft())
                    .bg(theme::sunken())
                    .text_size(px(theme::TEXT_XS))
                    .text_color(theme::ink_muted())
                    .child(format!("llmcuda-gui {}", env!("CARGO_PKG_VERSION")))
                    .child(
                        div()
                            .font_family(theme::mono())
                            .child(format!("Settings: {settings_path}")),
                    ),
            );
        div()
            .relative()
            .flex_none()
            .child(gear)
            .when(open, |menu| menu.child(deferred(panel).with_priority(1)))
    }

    fn render_models(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let form = self.form.read(cx);
        let chosen = |id: &str| form.value(id, cx).map(|v| form.resolve(&v, cx));
        let (model, mmproj, drafter) = (chosen("model"), chosen("mmproj"), chosen("spec_dflash"));
        let rows: Vec<Div> = self
            .models
            .iter()
            .enumerate()
            .map(|(index, file)| {
                let in_use = [&model, &mmproj, &drafter]
                    .iter()
                    .any(|chosen| chosen.as_deref() == Some(file.path.as_path()));
                let (role, color, action) = match file.role {
                    Role::Model { supported: true } => {
                        ("model", theme::success(), Some("Use as model"))
                    }
                    Role::Model { supported: false } => ("unsupported", theme::red(), None),
                    Role::Projector => (
                        "vision projector",
                        theme::ink_muted(),
                        Some("Use for vision"),
                    ),
                    Role::Drafter => ("drafter", theme::ink_muted(), Some("Use as drafter")),
                    Role::Unreadable => ("unreadable", theme::red(), None),
                };
                let file_name = file
                    .path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let file_for_click = file.clone();
                widgets::row()
                    .items_center()
                    .gap_6()
                    .when(in_use, |row| row.bg(theme::accent_wash()))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(
                                div()
                                    .flex()
                                    .flex_wrap()
                                    .items_center()
                                    .gap_2()
                                    .child(
                                        div()
                                            .text_size(px(theme::TEXT_MD))
                                            .font_weight(theme::WEIGHT_LABEL)
                                            .text_color(theme::ink())
                                            .child(
                                                file.name
                                                    .clone()
                                                    .unwrap_or_else(|| file_name.clone()),
                                            ),
                                    )
                                    .child(widgets::badge(role, color))
                                    .when_some(
                                        file.architecture.clone().filter(|a| !a.is_empty()),
                                        |line, arch| {
                                            line.child(widgets::badge(arch, theme::ink_muted()))
                                        },
                                    )
                                    .when(file.mtp, |line| {
                                        line.child(widgets::badge("MTP", theme::accent()))
                                    })
                                    .when(in_use, |line| {
                                        line.child(widgets::badge("in use", theme::accent()))
                                    }),
                            )
                            .child(
                                div()
                                    .text_size(px(theme::TEXT_XS))
                                    .font_family(theme::mono())
                                    .text_color(theme::ink_faint())
                                    .truncate()
                                    .child(file.path.to_string_lossy().into_owned()),
                            )
                            .child(
                                div()
                                    .text_size(px(theme::TEXT_SM))
                                    .text_color(theme::ink_muted())
                                    .child(file.details.clone()),
                            ),
                    )
                    .child(
                        div()
                            .w(px(84.))
                            .flex_none()
                            .flex()
                            .justify_end()
                            .font_family(theme::mono())
                            .text_size(px(theme::TEXT_SM))
                            .text_color(theme::ink_body())
                            .child(models::human_bytes(file.size)),
                    )
                    .child(
                        div()
                            .w(px(136.))
                            .flex_none()
                            .flex()
                            .justify_end()
                            .when_some(action, |cell, action| {
                                cell.child(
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
                            }),
                    )
            })
            .collect();
        let empty = rows.is_empty();
        let status = if self.scanning {
            "Scanning…".to_owned()
        } else if let Some(dir) = &self.scanned {
            let count = self.models.len();
            format!(
                "{count} GGUF {} under {}",
                if count == 1 { "file" } else { "files" },
                dir.display()
            )
        } else {
            "No folder scanned yet".to_owned()
        };

        let folder = widgets::card()
            .child(widgets::card_header(
                "Model folder",
                "Every .gguf under it, four levels deep, is identified by its own \
                 general.architecture: a model the engine serves, a vision projector, or a \
                 DFlash/DSpark drafter. Use one and it fills the Launch page.",
            ))
            .child(
                widgets::row()
                    .gap_2()
                    .child(div().flex_1().min_w_0().child(self.models_dir.clone()))
                    .child(
                        widgets::button("models-browse", "Browse…", Tone::Secondary, true)
                            .on_click(
                                cx.listener(|this, _: &ClickEvent, _, cx| this.browse_models(cx)),
                            ),
                    )
                    .child(
                        widgets::button("models-scan", "Scan", Tone::Primary, !self.scanning)
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.scan(cx))),
                    ),
            );

        let files = widgets::card()
            .child(widgets::card_header("Files", status))
            .children(rows)
            .when(empty, |card| {
                card.child(
                    widgets::row()
                        .py(px(28.))
                        .justify_center()
                        .child(widgets::muted(if self.scanning {
                            "Scanning…"
                        } else if self.scanned.is_some() {
                            "No .gguf files found under this folder."
                        } else {
                            "Choose a folder above to list its .gguf files."
                        })),
                )
            });

        widgets::scroll_page(
            "models-page",
            &self.models_scroll,
            &self.drag,
            theme::CONTENT_WIDTH,
            0.,
            vec![folder.into_any_element(), files.into_any_element()],
        )
        .into_any_element()
    }

    /// One GPU as a card: what it is, then its utilisation and memory side
    /// by side, then the smaller facts.
    fn render_gpu(&self, index: usize, gpu: &GpuSample, cx: &App) -> Div {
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
            facts.push(("Core clock", format!("{c} MHz")));
        }
        if let Some(m) = gpu.mem_clock_mhz {
            facts.push(("Memory clock", format!("{m} MHz")));
        }
        if let Some(f) = gpu.fan_pct {
            facts.push(("Fan", format!("{f}%")));
        }
        if let Some(bytes) = gpu.engine_mem {
            facts.push(("Engine holds", format!("{:.2} GiB", gib(bytes))));
        }
        let header = div()
            .flex()
            .items_center()
            .gap_3()
            .px(px(24.))
            .pt(px(20.))
            .pb(px(16.))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(widgets::overline(format!("GPU {index}")))
                    .child(widgets::title(gpu.name.clone())),
            )
            .child(widgets::badge(gpu.source, theme::ink_muted()));
        let utilisation = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap_3()
            .child(widgets::stat(
                match gpu.util {
                    Some(u) => format!("{u:.0}%"),
                    None => "—".to_owned(),
                },
                "Utilisation",
            ))
            .child(widgets::sparkline(
                history.map(|h| &h.0),
                monitor::HISTORY,
                theme::load_color(util),
                64.,
            ));
        let memory = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap_3()
            .child(widgets::stat(
                match gpu.mem_used {
                    Some(used) => format!("{:.2} GiB", gib(used)),
                    None => "—".to_owned(),
                },
                match gpu.mem_total {
                    Some(total) => format!(
                        "Memory, of {:.2} GiB ({:.0}%)",
                        gib(total),
                        100.0 * mem.unwrap_or(0.0)
                    ),
                    None => "Memory".to_owned(),
                },
            ))
            .child(widgets::sparkline(
                history.map(|h| &h.1),
                monitor::HISTORY,
                theme::load_color(mem.unwrap_or(0.0)),
                64.,
            ));
        widgets::card()
            .child(header)
            .child(
                widgets::row()
                    .gap(px(32.))
                    .pb(px(20.))
                    .child(utilisation)
                    .child(memory),
            )
            .when(!facts.is_empty(), |card| {
                card.child(
                    widgets::row()
                        .flex_wrap()
                        .gap_x(px(36.))
                        .gap_y(px(12.))
                        .bg(theme::sunken())
                        .children(facts.into_iter().map(|(label, value)| fact(label, value))),
                )
            })
    }

    fn render_monitor(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let snapshot = self.monitor.read(cx).latest().clone();
        let sampled = self.monitor.read(cx).has_sampled();
        let mut items: Vec<AnyElement> = Vec::new();
        let engine = self.engine.read(cx);
        let status = engine.status().clone();

        // The headline numbers, each in a small card.
        let host = &snapshot.host;
        let host_used = host.total.saturating_sub(host.available);
        let host_fraction = host_used as f32 / host.total.max(1) as f32;
        let mut stats = vec![widgets::stat(status.label(), "Server")];
        for (i, gpu) in snapshot.gpus.iter().enumerate() {
            stats.push(widgets::stat(
                match gpu.util {
                    Some(u) => format!("{u:.0}%"),
                    None => "—".to_owned(),
                },
                format!("GPU {i} busy"),
            ));
        }
        stats.push(widgets::stat(
            format!("{:.0}%", 100.0 * host_fraction),
            "Host memory",
        ));
        if let Some(endpoint) = &snapshot.endpoint {
            stats.push(widgets::stat(
                match &endpoint.health {
                    Ok(latency) => format!("{:.0} ms", latency.as_secs_f64() * 1000.0),
                    Err(_) => "—".to_owned(),
                },
                "Health check",
            ));
        }
        items.push(
            div()
                .flex()
                .gap_4()
                .children(stats.into_iter().map(|stat| {
                    widgets::card()
                        .flex_1()
                        .min_w_0()
                        .px(px(20.))
                        .py(px(16.))
                        .child(stat)
                }))
                .into_any_element(),
        );

        for (i, gpu) in snapshot.gpus.iter().enumerate() {
            items.push(self.render_gpu(i, gpu, cx).into_any_element());
        }
        if snapshot.gpus.is_empty() {
            items.push(
                widgets::card()
                    .child(
                        div()
                            .flex()
                            .justify_center()
                            .py(px(28.))
                            .child(widgets::muted(if sampled {
                                "No GPU reported by any source."
                            } else {
                                "Sampling…"
                            })),
                    )
                    .into_any_element(),
            );
        }

        let mut engine_rows = div().flex().flex_col().child(widgets::kv(
            "Status",
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::dot(status_color(&status)))
                .child(status.label()),
        ));
        if let Some(launch) = engine.launch() {
            engine_rows = engine_rows.child(widgets::kv(
                "Binary",
                div()
                    .truncate()
                    .font_family(theme::mono())
                    .text_size(px(theme::TEXT_XS))
                    .child(launch.binary.to_string_lossy().into_owned()),
            ));
        }
        if let Some(pid) = engine.pid() {
            engine_rows = engine_rows.child(widgets::kv("Process", format!("pid {pid}")));
        }
        if let Some(uptime) = engine.uptime() {
            engine_rows = engine_rows.child(widgets::kv("Uptime", engine::format_duration(uptime)));
        }
        if let Some(process) = &snapshot.process {
            engine_rows = engine_rows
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
            engine_rows = engine_rows
                .child(widgets::kv(
                    "Endpoint",
                    div().text_color(theme::link()).child(endpoint.url.clone()),
                ))
                .child(widgets::kv(
                    "Health",
                    match &endpoint.health {
                        Ok(latency) => div()
                            .text_color(theme::success())
                            .child(format!("ok in {:.1} ms", latency.as_secs_f64() * 1000.0)),
                        Err(error) => div()
                            .text_color(theme::ink_muted())
                            .child(format!("not answering ({error})")),
                    },
                ));
            if let Some(model) = &endpoint.model {
                engine_rows = engine_rows
                    .child(widgets::kv("Serving", model.id.clone()))
                    .child(widgets::kv(
                        "Modalities",
                        format!("{} → {}", model.input.join(", "), model.output.join(", ")),
                    ));
            }
        }

        let host_body = div()
            .flex()
            .flex_col()
            .gap_3()
            .pt(px(12.))
            .child(widgets::stat(
                format!("{:.1} GiB", gib(host_used)),
                format!("In use, of {:.1} GiB", gib(host.total)),
            ))
            .child(widgets::meter(
                host_fraction,
                theme::load_color(host_fraction),
            ))
            .child(widgets::muted(
                "The prefix cache's snapshots are pinned host memory: --cache-ram, by default \
                 a quarter of what is available at startup.",
            ));
        items.push(
            div()
                .flex()
                .items_start()
                .gap_4()
                .child(div().flex_1().min_w_0().child(panel("Engine", engine_rows)))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(panel("Host memory", host_body)),
                )
                .into_any_element(),
        );

        let mut note = "Sampled every second, two minutes kept. A value a source does not \
                        report is shown as —, not as zero."
            .to_owned();
        if !snapshot.gpu_errors.is_empty() {
            note = format!(
                "{note} Unavailable sources: {}.",
                snapshot.gpu_errors.join("; ")
            );
        }
        items.push(
            div()
                .px(px(4.))
                .child(widgets::muted(note))
                .into_any_element(),
        );

        widgets::scroll_page(
            "monitor-page",
            &self.monitor_scroll,
            &self.drag,
            theme::CONTENT_WIDTH,
            0.,
            items,
        )
        .into_any_element()
    }

    /// The console as one card filling the page.
    fn render_console(&mut self, _cx: &mut Context<Self>) -> AnyElement {
        div()
            .size_full()
            .flex()
            .justify_center()
            .px(px(32.))
            .pt(px(28.))
            .pb(px(32.))
            .child(
                widgets::card()
                    .size_full()
                    .max_w(px(theme::CONTENT_WIDTH + 220.))
                    .child(self.console.clone()),
            )
            .into_any_element()
    }
}

impl Render for Workspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let page = match self.page {
            Page::Launch => self.form.clone().into_any_element(),
            Page::Models => self.render_models(cx),
            Page::Console => self.render_console(cx),
            Page::Monitor => self.render_monitor(cx),
        };
        div()
            .track_focus(&self.focus_handle)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::canvas())
            .font_family(theme::sans())
            .text_size(px(theme::TEXT_MD))
            .text_color(theme::ink_body())
            .child(self.render_title_bar(window, cx))
            .child(div().flex_1().min_h_0().child(page))
    }
}
