//! The window: its pages, and what its commands do.

use std::path::PathBuf;

use gpui::prelude::*;
use gpui::{
    App, Context, Entity, FocusHandle, PathPromptOptions, ScrollHandle, Subscription, Window,
};

use crate::console::Console;
use crate::engine::{Engine, Status};
use crate::form::{FormChanged, LaunchForm, ProfileRequest};
use crate::models::{ModelFile, Role};
use crate::monitor::{Monitor, Target};
use crate::settings::Settings;
use crate::text_input::TextInput;
use crate::{form, models, scrollbar, theme, tray};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Launch,
    Models,
    Console,
    Monitor,
}

impl Page {
    pub(super) const ALL: [Page; 4] = [Page::Launch, Page::Models, Page::Console, Page::Monitor];

    pub(super) fn title(self) -> &'static str {
        match self {
            Page::Launch => "Launch",
            Page::Models => "Models",
            Page::Console => "Console",
            Page::Monitor => "Monitor",
        }
    }
}

pub struct Workspace {
    pub(super) page: Page,
    pub(super) settings: Settings,
    pub(super) form: Entity<LaunchForm>,
    pub(super) engine: Entity<Engine>,
    pub(super) monitor: Entity<Monitor>,
    pub(super) models_dir: Entity<TextInput>,
    pub(super) models: Vec<ModelFile>,
    pub(super) scanning: bool,
    pub(super) scanned: Option<PathBuf>,
    pub(super) console: Entity<Console>,
    pub(super) models_scroll: ScrollHandle,
    pub(super) monitor_scroll: ScrollHandle,
    pub(super) drag: scrollbar::Drag,
    /// The next window close is a hide, whatever `close_to_tray` says.
    hide_requested: bool,
    /// The left button went down on the title bar, where the GUI moves the
    /// window itself.
    pub(super) should_move: bool,
    /// The header's menu is open.
    pub(super) menu_open: bool,
    pub(super) focus_handle: FocusHandle,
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

    pub(super) fn set_theme(&mut self, dark: bool, cx: &mut Context<Self>) {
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

    pub(super) fn restart(&mut self, cx: &mut Context<Self>) {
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

    pub(super) fn hide_to_tray(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.hide_requested = true;
        self.save(cx);
        window.remove_window();
    }

    pub(super) fn scan(&mut self, cx: &mut Context<Self>) {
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

    pub(super) fn browse_models(&mut self, cx: &mut Context<Self>) {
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

    pub(super) fn use_file(&mut self, file: &ModelFile, cx: &mut Context<Self>) {
        let path = file.path.to_string_lossy().into_owned();
        self.form.update(cx, |form, cx| match file.role {
            Role::Projector => form.set_text("mmproj", path, cx),
            Role::Drafter => {
                form.set_text("spec_dflash", path, cx);
                let decoder = if file.mtp { "draft-mtp" } else { "spec-dflash" };
                form.set_choice("spec_type", decoder.to_owned(), cx);
            }
            _ => form.set_text("model", path, cx),
        });
        cx.notify();
    }
}
