//! The launch page: every server flag as a control, the binary to run, and
//! the command line they make together.

use gpui::{
    App, ClickEvent, Context, ElementId, Entity, EventEmitter, PathPromptOptions, SharedString,
    Subscription, Window, div, prelude::*, px,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::engine::Launch;
use crate::models::{self, ModelFile, Role};
use crate::schema::{self, Field, Kind, Section};
use crate::settings::{self, Backend, Settings};
use crate::text_input::{Changed, TextInput};
use crate::theme;
use crate::widgets::{self, Tone};

/// Emitted when anything on the form changes.
pub struct FormChanged;

pub enum Control {
    Text(Entity<TextInput>),
    Flag(bool),
    Choice(String),
}

pub struct FieldState {
    pub field: Field,
    pub control: Control,
}

/// Fields whose path is a GGUF worth describing under the control.
const DESCRIBED: [&str; 3] = ["model", "mmproj", "spec_dflash"];

pub struct LaunchForm {
    fields: Vec<FieldState>,
    backend: Backend,
    custom_binary: Entity<TextInput>,
    working_dir: Entity<TextInput>,
    log_level: String,
    /// What each described path holds, keyed by field id: the path it was
    /// read from and what was found.
    described: HashMap<String, (PathBuf, Option<ModelFile>)>,
    nvidia_present: bool,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<FormChanged> for LaunchForm {}

impl LaunchForm {
    pub fn new(settings: &Settings, cx: &mut Context<Self>) -> Self {
        let mut subscriptions = Vec::new();
        let mut fields = Vec::new();
        for field in schema::fields() {
            let control = match &field.kind {
                Kind::Flag => {
                    Control::Flag(settings.flags.get(&field.id).copied().unwrap_or(false))
                }
                Kind::Choice(choices) => Control::Choice(
                    settings
                        .values
                        .get(&field.id)
                        .filter(|value| choices.contains(value))
                        .cloned()
                        .or_else(|| field.default.clone())
                        .unwrap_or_else(|| choices[0].clone()),
                ),
                Kind::Value { .. } => {
                    let placeholder = match &field.default {
                        Some(default) => format!("default: {default}"),
                        None => "not set".to_owned(),
                    };
                    let initial = if field.secret {
                        String::new()
                    } else {
                        settings.values.get(&field.id).cloned().unwrap_or_default()
                    };
                    let secret = field.secret;
                    let input = cx.new(|cx| {
                        let input = TextInput::new(cx, placeholder, initial);
                        if secret { input.secret() } else { input }
                    });
                    let id = field.id.clone();
                    subscriptions.push(cx.subscribe(&input, move |form, _, _: &Changed, cx| {
                        form.changed(Some(&id), cx);
                    }));
                    Control::Text(input)
                }
            };
            fields.push(FieldState { field, control });
        }
        let custom_binary = cx.new(|cx| {
            TextInput::new(
                cx,
                "path to llmcuda or llmcuda-hip",
                settings.custom_binary.clone(),
            )
        });
        let working_dir = cx.new(|cx| {
            TextInput::new(
                cx,
                format!("default: {}", current_dir().display()),
                settings.working_dir.clone(),
            )
        });
        subscriptions.push(cx.subscribe(&custom_binary, |form, _, _: &Changed, cx| {
            form.changed(None, cx)
        }));
        subscriptions.push(cx.subscribe(&working_dir, |form, _, _: &Changed, cx| {
            // Relative model paths resolve against it.
            for id in DESCRIBED {
                form.describe(id, cx);
            }
            form.changed(None, cx)
        }));
        let mut form = Self {
            fields,
            backend: settings.backend,
            custom_binary,
            working_dir,
            log_level: settings.log_level.clone(),
            described: HashMap::new(),
            nvidia_present: false,
            _subscriptions: subscriptions,
        };
        for id in DESCRIBED {
            form.describe(id, cx);
        }
        form
    }

    fn changed(&mut self, id: Option<&str>, cx: &mut Context<Self>) {
        if let Some(id) = id
            && DESCRIBED.contains(&id)
        {
            self.describe(id, cx);
        }
        cx.emit(FormChanged);
        cx.notify();
    }

    pub fn set_nvidia_present(&mut self, present: bool, cx: &mut Context<Self>) {
        if self.nvidia_present != present {
            self.nvidia_present = present;
            cx.notify();
        }
    }

    fn field(&self, id: &str) -> Option<&FieldState> {
        self.fields.iter().find(|state| state.field.id == id)
    }

    /// The value a field will be launched with, its default included.
    pub fn value(&self, id: &str, cx: &App) -> Option<String> {
        let state = self.field(id)?;
        match &state.control {
            Control::Text(input) => {
                let text = input.read(cx).text().trim();
                if text.is_empty() {
                    state.field.default.clone()
                } else {
                    Some(text.to_owned())
                }
            }
            Control::Choice(value) => Some(value.clone()),
            Control::Flag(on) => on.then(|| "true".to_owned()),
        }
    }

    pub fn spec_type(&self, cx: &App) -> String {
        self.value("spec_type", cx)
            .unwrap_or_else(|| "none".to_owned())
    }

    /// Put a value in a text field, as the Models page does with a path.
    pub fn set_text(&mut self, id: &str, value: String, cx: &mut Context<Self>) {
        if let Some(FieldState {
            control: Control::Text(input),
            ..
        }) = self.fields.iter().find(|s| s.field.id == id)
        {
            input.update(cx, |input, cx| input.set_text(value, cx));
        }
    }

    pub fn set_choice(&mut self, id: &str, value: String, cx: &mut Context<Self>) {
        if let Some(state) = self.fields.iter_mut().find(|s| s.field.id == id) {
            state.control = Control::Choice(value);
        }
        self.changed(Some(id), cx);
    }

    fn toggle(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Some(state) = self.fields.iter_mut().find(|s| s.field.id == id)
            && let Control::Flag(on) = &mut state.control
        {
            *on = !*on;
        }
        self.changed(Some(id), cx);
    }

    fn working_dir_path(&self, cx: &App) -> Option<PathBuf> {
        let text = self.working_dir.read(cx).text().trim();
        (!text.is_empty()).then(|| PathBuf::from(text))
    }

    /// A path as the server will resolve it: relative to its working directory.
    pub fn resolve(&self, path: &str, cx: &App) -> PathBuf {
        let path = PathBuf::from(path);
        if path.is_absolute() {
            path
        } else {
            self.working_dir_path(cx)
                .unwrap_or_else(current_dir)
                .join(path)
        }
    }

    fn describe(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(value) = self.value(id, cx) else {
            self.described.remove(id);
            return;
        };
        let path = self.resolve(&value, cx);
        if self
            .described
            .get(id)
            .is_some_and(|(known, _)| *known == path)
        {
            return;
        }
        self.described.insert(id.to_owned(), (path.clone(), None));
        let id = id.to_owned();
        let task = cx.background_executor().spawn({
            let path = path.clone();
            async move { path.is_file().then(|| models::describe(&path)) }
        });
        cx.spawn(async move |form, cx| {
            let found = task.await;
            let _ = form.update(cx, |form, cx| {
                if let Some((known, info)) = form.described.get_mut(&id)
                    && *known == path
                {
                    *info = found;
                    cx.notify();
                }
            });
        })
        .detach();
    }

    /// The arguments and environment a launch passes, without validation.
    pub fn command_line(&self, cx: &App) -> (Vec<String>, Vec<(String, String)>) {
        let spec_type = self.spec_type(cx);
        let mut args = Vec::new();
        let mut env = Vec::new();
        for state in &self.fields {
            let field = &state.field;
            if !field.applies(&spec_type) {
                continue;
            }
            match &state.control {
                Control::Flag(true) => args.push(format!("--{}", field.long)),
                Control::Flag(false) => {}
                Control::Choice(value) => {
                    if field.default.as_ref() != Some(value) {
                        args.push(format!("--{}", field.long));
                        args.push(value.clone());
                    }
                }
                Control::Text(input) => {
                    let value = input.read(cx).text().trim();
                    if value.is_empty() || field.default.as_deref() == Some(value) {
                        continue;
                    }
                    match (&field.env, field.secret) {
                        (Some(name), true) => env.push((name.clone(), value.to_owned())),
                        _ => {
                            args.push(format!("--{}", field.long));
                            args.push(value.to_owned());
                        }
                    }
                }
            }
        }
        (args, env)
    }

    /// Everything a launch needs, or why there cannot be one.
    pub fn build_launch(&self, cx: &App) -> Result<Launch, String> {
        let (mut args, env) = self.command_line(cx);
        schema::validate(&args)?;
        if self.log_level != "info" {
            args.push("--log-level".to_owned());
            args.push(self.log_level.clone());
        }
        let binary = settings::resolve_binary(&self.settings_snapshot(cx), self.nvidia_present)?;
        let working_dir = self.working_dir_path(cx);
        if let Some(dir) = &working_dir
            && !dir.is_dir()
        {
            return Err(format!(
                "working directory {} does not exist",
                dir.display()
            ));
        }
        let port = self
            .value("port", cx)
            .and_then(|port| port.parse().ok())
            .unwrap_or(8000);
        Ok(Launch {
            binary,
            args,
            api_key: env
                .iter()
                .find(|(name, _)| name == "LLMCUDA_API_KEY")
                .map(|(_, key)| key.clone()),
            env,
            working_dir,
            host: self
                .value("host", cx)
                .unwrap_or_else(|| "127.0.0.1".to_owned()),
            port,
        })
    }

    fn settings_snapshot(&self, cx: &App) -> Settings {
        let mut settings = Settings::default();
        self.store(&mut settings, cx);
        settings
    }

    /// Write the form into `settings`, leaving secrets out.
    pub fn store(&self, settings: &mut Settings, cx: &App) {
        settings.backend = self.backend;
        settings.custom_binary = self.custom_binary.read(cx).text().trim().to_owned();
        settings.working_dir = self.working_dir.read(cx).text().trim().to_owned();
        settings.log_level = self.log_level.clone();
        settings.values.clear();
        settings.flags.clear();
        for state in &self.fields {
            let field = &state.field;
            match &state.control {
                Control::Flag(on) => {
                    if *on {
                        settings.flags.insert(field.id.clone(), true);
                    }
                }
                Control::Choice(value) => {
                    if field.default.as_ref() != Some(value) {
                        settings.values.insert(field.id.clone(), value.clone());
                    }
                }
                Control::Text(input) => {
                    let value = input.read(cx).text().trim();
                    if !field.secret && !value.is_empty() {
                        settings.values.insert(field.id.clone(), value.to_owned());
                    }
                }
            }
        }
    }

    fn browse(&mut self, target: BrowseTarget, directories: bool, cx: &mut Context<Self>) {
        let paths = cx.prompt_for_paths(PathPromptOptions {
            files: !directories,
            directories,
            multiple: false,
            prompt: Some("Select".into()),
        });
        cx.spawn(async move |form, cx| {
            let Ok(Ok(Some(paths))) = paths.await else {
                return;
            };
            let Some(path) = paths.into_iter().next() else {
                return;
            };
            let text = path.to_string_lossy().into_owned();
            let _ = form.update(cx, |form, cx| match &target {
                BrowseTarget::Field(id) => form.set_text(id, text, cx),
                BrowseTarget::Binary => form
                    .custom_binary
                    .update(cx, |input, cx| input.set_text(text, cx)),
                BrowseTarget::WorkingDir => form
                    .working_dir
                    .update(cx, |input, cx| input.set_text(text, cx)),
            });
        })
        .detach();
    }
}

#[derive(Clone)]
enum BrowseTarget {
    Field(String),
    Binary,
    WorkingDir,
}

pub fn current_dir() -> PathBuf {
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn element_id(parts: &[&str]) -> ElementId {
    ElementId::Name(SharedString::from(parts.join("-")))
}

/// A form row: a label column and a control column.
fn row(label: impl IntoElement, control: impl IntoElement) -> gpui::Div {
    div()
        .flex()
        .gap_4()
        .py_2()
        .border_t_1()
        .border_color(theme::border())
        .child(div().w(px(230.)).flex_none().pt(px(4.)).child(label))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap_1()
                .child(control),
        )
}

fn flag_label(field: &Field) -> gpui::Div {
    div()
        .flex()
        .flex_col()
        .gap(px(2.))
        .child(
            div()
                .font_family(theme::mono())
                .text_sm()
                .text_color(theme::text())
                .child(format!("--{}", field.long)),
        )
        .when_some(field.env.as_ref(), |label, env| {
            label.child(
                div()
                    .text_xs()
                    .text_color(theme::faint())
                    .child(if field.secret {
                        format!("passed as {env}")
                    } else {
                        env.clone()
                    }),
            )
        })
}

impl LaunchForm {
    fn render_binary(&self, cx: &mut Context<Self>) -> gpui::Div {
        let backend_pills =
            div()
                .flex()
                .flex_wrap()
                .gap_1()
                .children(Backend::ALL.map(|backend| {
                    widgets::pill(
                        element_id(&["backend", backend.label()]),
                        backend.label(),
                        self.backend == backend,
                    )
                    .on_click(cx.listener(
                        move |form, _: &ClickEvent, _, cx| {
                            form.backend = backend;
                            form.changed(None, cx);
                        },
                    ))
                }));
        let resolved = settings::resolve_binary(&self.settings_snapshot(cx), self.nvidia_present);
        let resolved = match resolved {
            Ok(path) => div()
                .text_xs()
                .font_family(theme::mono())
                .text_color(theme::muted())
                .child(format!("runs {}", path.display())),
            Err(error) => div().text_xs().text_color(theme::amber()).child(error),
        };
        let log_pills = div()
            .flex()
            .gap_1()
            .children(schema::LOG_LEVELS.map(|level| {
                widgets::pill(element_id(&["log", level]), level, self.log_level == level).on_click(
                    cx.listener(move |form, _: &ClickEvent, _, cx| {
                        form.log_level = level.to_owned();
                        form.changed(None, cx);
                    }),
                )
            }));
        widgets::card("Engine binary")
            .child(
                div()
                    .flex()
                    .flex_col()
                    .child(row(
                        div().text_sm().text_color(theme::text()).child("Backend"),
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(backend_pills)
                            .when(self.backend == Backend::Custom, |col| {
                                col.child(
                                    div()
                                        .flex()
                                        .gap_2()
                                        .child(self.custom_binary.clone())
                                        .child(
                                            widgets::button("browse-binary", "Browse…", Tone::Secondary, true)
                                                .on_click(cx.listener(|form, _: &ClickEvent, _, cx| {
                                                    form.browse(BrowseTarget::Binary, false, cx)
                                                })),
                                        ),
                                )
                            })
                            .child(resolved)
                            .child(widgets::muted(
                                "Auto runs the CUDA build when an NVIDIA driver answers, else the HIP build. \
                                 The HIP build serves inkling2_loop only.",
                            )),
                    ))
                    .child(row(
                        div().text_sm().text_color(theme::text()).child("Working directory"),
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(
                                div()
                                    .flex()
                                    .gap_2()
                                    .child(self.working_dir.clone())
                                    .child(
                                        widgets::button("browse-cwd", "Browse…", Tone::Secondary, true)
                                            .on_click(cx.listener(|form, _: &ClickEvent, _, cx| {
                                                form.browse(BrowseTarget::WorkingDir, true, cx)
                                            })),
                                    ),
                            )
                            .child(widgets::muted("Relative paths, the default model's included, resolve here.")),
                    ))
                    .child(row(
                        div()
                            .flex()
                            .flex_col()
                            .child(div().font_family(theme::mono()).text_sm().text_color(theme::text()).child("--log-level"))
                            .child(div().text_xs().text_color(theme::faint()).child("read by llmcuda_log")),
                        div()
                            .flex()
                            .flex_col()
                            .gap_1()
                            .child(log_pills)
                            .child(widgets::muted("Console verbosity; warnings and errors always show.")),
                    )),
            )
    }

    fn render_field(&self, state: &FieldState, cx: &mut Context<Self>) -> gpui::Div {
        let field = &state.field;
        let id = field.id.clone();
        let control = match &state.control {
            Control::Flag(on) => widgets::checkbox(
                element_id(&["flag", &id]),
                *on,
                if *on { "on" } else { "off" },
            )
            .on_click(cx.listener(move |form, _: &ClickEvent, _, cx| form.toggle(&id, cx)))
            .into_any_element(),
            Control::Choice(selected) => {
                let Kind::Choice(choices) = &field.kind else {
                    unreachable!("a choice control has a choice field")
                };
                div()
                    .flex()
                    .flex_wrap()
                    .gap_1()
                    .children(choices.iter().map(|choice| {
                        let id = id.clone();
                        let value = choice.clone();
                        widgets::pill(
                            element_id(&["choice", &id, choice]),
                            choice.clone(),
                            selected == choice,
                        )
                        .on_click(cx.listener(
                            move |form, _: &ClickEvent, _, cx| {
                                form.set_choice(&id, value.clone(), cx)
                            },
                        ))
                    }))
                    .into_any_element()
            }
            Control::Text(input) => {
                let path = matches!(field.kind, Kind::Value { path: true });
                div()
                    .flex()
                    .gap_2()
                    .child(input.clone())
                    .when(path, |line| {
                        let target = BrowseTarget::Field(id.clone());
                        line.child(
                            widgets::button(
                                element_id(&["browse", &id]),
                                "Browse…",
                                Tone::Secondary,
                                true,
                            )
                            .on_click(cx.listener(
                                move |form, _: &ClickEvent, _, cx| {
                                    form.browse(target.clone(), false, cx)
                                },
                            )),
                        )
                    })
                    .into_any_element()
            }
        };
        let described = self
            .described
            .get(&field.id)
            .map(|(path, info)| self.render_described(path, info.as_ref()));
        row(
            flag_label(field),
            div()
                .flex()
                .flex_col()
                .gap_1()
                .child(control)
                .children(described)
                .when(!field.help.is_empty(), |col| {
                    col.child(widgets::muted(field.help.clone()))
                }),
        )
    }

    fn render_described(&self, path: &Path, info: Option<&ModelFile>) -> gpui::AnyElement {
        let line = div().flex().items_center().gap_2().text_xs();
        match info {
            None if !path.is_file() => line
                .text_color(theme::amber())
                .child(format!("{} does not exist", path.display()))
                .into_any_element(),
            None => line
                .text_color(theme::faint())
                .child("reading…")
                .into_any_element(),
            Some(file) => {
                let (label, color) = match file.role {
                    Role::Model { supported: true } => ("model", theme::green()),
                    Role::Model { supported: false } => ("unsupported", theme::red()),
                    Role::Projector => ("projector", theme::accent()),
                    Role::Drafter => ("drafter", theme::accent()),
                    Role::Unreadable => ("unreadable", theme::red()),
                };
                line.child(widgets::badge(label, color))
                    .when_some(file.architecture.as_ref(), |line, arch| {
                        line.child(widgets::badge(arch.clone(), theme::muted()))
                    })
                    .child(div().text_color(theme::muted()).child(format!(
                                "{}{} · {}",
                                file.name.as_deref().map(|n| format!("{n} · ")).unwrap_or_default(),
                                models::human_bytes(file.size),
                                file.details
                            )))
                    .into_any_element()
            }
        }
    }

    fn render_command(&self, cx: &mut Context<Self>) -> gpui::Div {
        let launch = self.build_launch(cx);
        let body = match &launch {
            Ok(launch) => div()
                .font_family(theme::mono())
                .text_xs()
                .text_color(theme::text())
                .child(launch.display())
                .when(!launch.env.is_empty(), |body| {
                    body.child(div().text_color(theme::faint()).child(format!(
                            "with {} set in the environment",
                            launch
                                .env
                                .iter()
                                .map(|(name, _)| name.as_str())
                                .collect::<Vec<_>>()
                                .join(", ")
                        )))
                }),
            Err(error) => div()
                .text_sm()
                .text_color(theme::red())
                .child(error.clone()),
        };
        let copyable = launch.as_ref().ok().map(Launch::display);
        widgets::card("Command line")
            .child(
                div()
                    .p_3()
                    .rounded_md()
                    .bg(theme::input_bg())
                    .border_1()
                    .border_color(theme::border())
                    .child(body),
            )
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(
                        widgets::button("copy-command", "Copy command", Tone::Secondary, copyable.is_some())
                            .on_click(cx.listener(move |_, _: &ClickEvent, _, cx| {
                                if let Some(text) = copyable.clone() {
                                    cx.write_to_clipboard(gpui::ClipboardItem::new_string(text));
                                }
                            })),
                    )
                    .child(div().flex_1().min_w_0().child(widgets::muted(
                        "Checked against the server's own argument parser. LLMCUDA_* variables in the \
                         GUI's environment are not passed on: this form is the whole configuration.",
                    ))),
            )
    }
}

impl Render for LaunchForm {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let spec_type = self.spec_type(cx);
        let mut page = div()
            .flex()
            .flex_col()
            .gap_4()
            .child(self.render_command(cx))
            .child(self.render_binary(cx));
        for section in Section::ALL {
            let indices: Vec<usize> = self
                .fields
                .iter()
                .enumerate()
                .filter(|(_, s)| s.field.section == section && s.field.applies(&spec_type))
                .map(|(i, _)| i)
                .collect();
            if indices.is_empty() {
                continue;
            }
            let mut rows = div().flex().flex_col();
            for index in indices {
                rows = rows.child(self.render_field(&self.fields[index], cx));
            }
            if section == Section::Speculative && spec_type == "none" {
                rows = rows.child(widgets::muted(
                    "Choose a decoder above to see its settings. draft-mtp needs a GGUF with a complete \
                     MTP head; spec-dflash needs a drafter file.",
                ));
            }
            page = page.child(widgets::card(section.title()).child(rows));
        }
        page
    }
}
