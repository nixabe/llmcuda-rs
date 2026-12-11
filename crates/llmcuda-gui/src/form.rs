//! The launch page: every server flag as a control, the binary to run, and
//! the command line they make together.

use gpui::{
    AnyElement, App, ClickEvent, Context, Div, ElementId, Entity, EventEmitter, PathPromptOptions,
    ScrollHandle, SharedString, Subscription, Window, div, prelude::*, px,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::engine::Launch;
use crate::models::{self, ModelFile, Role};
use crate::schema::{self, Field, Kind, Section, Target};
use crate::scrollbar;
use crate::settings::{self, Backend, Profile, Settings};
use crate::text_input::{Changed, TextInput};
use crate::theme;
use crate::widgets::{self, Tone};

/// Emitted when anything on the form changes.
pub struct FormChanged;

/// Emitted when the profile card asks for something only the owner of the
/// settings can do; it answers with [`LaunchForm::show_profile`].
pub enum ProfileRequest {
    /// Use the profile of this name.
    Switch(String),
    /// Keep the form as a new profile of this name, and use it.
    Add(String),
    /// Give the profile in use this name.
    Rename(String),
    /// Forget the profile in use.
    Remove,
}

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
    /// The saved profiles' names and the one in use, as the settings have
    /// them.
    profiles: Vec<String>,
    profile: String,
    /// The name a new profile, or the one in use, is to take.
    profile_name: Entity<TextInput>,
    /// Why the last profile request was refused.
    profile_notice: Option<String>,
    fields: Vec<FieldState>,
    backend: Backend,
    custom_binary: Entity<TextInput>,
    working_dir: Entity<TextInput>,
    log_level: String,
    /// What each described path holds, keyed by field id: the path it was
    /// read from and what was found.
    described: HashMap<String, (PathBuf, Option<ModelFile>)>,
    nvidia_present: bool,
    /// The advanced settings are open.
    show_advanced: bool,
    /// The command line is shown.
    show_command: bool,
    /// Why the last start was refused, shown until the next attempt.
    notice: Option<String>,
    scroll: ScrollHandle,
    drag: scrollbar::Drag,
    _subscriptions: Vec<Subscription>,
}

impl EventEmitter<FormChanged> for LaunchForm {}
impl EventEmitter<ProfileRequest> for LaunchForm {}

impl LaunchForm {
    pub fn new(settings: &Settings, cx: &mut Context<Self>) -> Self {
        let (profiles, profile) = (settings.profile_names(), settings.profile.clone());
        let settings = &settings.launch;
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
        let profile_name = cx.new(|cx| TextInput::new(cx, "a name for a profile", ""));
        subscriptions.push(cx.subscribe(&profile_name, |form, _, _: &Changed, cx| {
            form.profile_notice = None;
            cx.notify();
        }));
        let mut form = Self {
            profiles,
            profile,
            profile_name,
            profile_notice: None,
            fields,
            backend: settings.backend,
            custom_binary,
            working_dir,
            log_level: settings.log_level.clone(),
            described: HashMap::new(),
            nvidia_present: false,
            show_advanced: false,
            show_command: false,
            notice: None,
            scroll: ScrollHandle::new(),
            drag: scrollbar::Drag::default(),
            _subscriptions: subscriptions,
        };
        for id in DESCRIBED {
            form.describe(id, cx);
        }
        form
    }

    fn changed(&mut self, id: Option<&str>, cx: &mut Context<Self>) {
        self.notice = None;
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

    /// What the launch is aimed at: the model's architecture, once its file
    /// is read, and which build would serve it.
    pub fn target(&self, cx: &App) -> Target {
        let model = self
            .described
            .get("model")
            .and_then(|(_, info)| info.as_ref());
        let binary = settings::resolve_binary(&self.settings_snapshot(cx), self.nvidia_present);
        let hip = binary.ok().and_then(|path| {
            let stem = path.file_stem()?.to_str()?.to_ascii_lowercase();
            match self.backend {
                // Someone's own binary says which it is only by its name.
                Backend::Custom if stem.contains("hip") => Some(true),
                Backend::Custom if stem == "llmcuda" => Some(false),
                Backend::Custom => None,
                _ => Some(stem.contains("hip")),
            }
        });
        Target {
            architecture: model.and_then(|file| file.architecture.clone()),
            mtp: model.is_some_and(|file| file.mtp),
            hip,
        }
    }

    /// Whether a field goes on the command line: it applies to the decoder
    /// chosen and the server takes it for this model and build.
    fn passed(&self, state: &FieldState, spec_type: &str, target: &Target) -> bool {
        let field = &state.field;
        let choice_ok = match &state.control {
            Control::Choice(value) => field.choice_incompatible(value, target).is_none(),
            _ => true,
        };
        field.applies(spec_type) && field.incompatible(target).is_none() && choice_ok
    }

    /// The decoder a launch runs: the one chosen, or none where the server
    /// would not take it for this model.
    pub fn spec_type(&self, cx: &App) -> String {
        let none = || "none".to_owned();
        let chosen = self.value("spec_type", cx).unwrap_or_else(none);
        let target = self.target(cx);
        let refused = self.field("spec_type").is_some_and(|state| {
            state.field.incompatible(&target).is_some()
                || state.field.choice_incompatible(&chosen, &target).is_some()
        });
        if refused { none() } else { chosen }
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
        let target = self.target(cx);
        let mut args = Vec::new();
        let mut env = Vec::new();
        for state in &self.fields {
            let field = &state.field;
            // An option the server would refuse for this model is kept in
            // the profile and left off the command line.
            if !self.passed(state, &spec_type, &target) {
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

    fn settings_snapshot(&self, cx: &App) -> Profile {
        let mut settings = Profile::default();
        self.store(&mut settings, cx);
        settings
    }

    /// Show `profile` in the form, as [`Self::new`] would have: every
    /// control takes the profile's value or its default. Secrets, which no
    /// profile holds, stay as typed. `names` and `name` are the saved
    /// profiles and the one this is.
    pub fn show_profile(
        &mut self,
        names: Vec<String>,
        name: String,
        profile: &Profile,
        cx: &mut Context<Self>,
    ) {
        self.profiles = names;
        self.profile = name;
        self.profile_notice = None;
        self.profile_name
            .update(cx, |input, cx| input.set_text("", cx));
        self.backend = profile.backend;
        self.log_level = profile.log_level.clone();
        self.custom_binary.update(cx, |input, cx| {
            input.set_text(profile.custom_binary.clone(), cx)
        });
        self.working_dir.update(cx, |input, cx| {
            input.set_text(profile.working_dir.clone(), cx)
        });
        for state in &mut self.fields {
            let field = &state.field;
            match (&mut state.control, &field.kind) {
                (Control::Flag(on), _) => {
                    *on = profile.flags.get(&field.id).copied().unwrap_or(false);
                }
                (Control::Choice(value), Kind::Choice(choices)) => {
                    *value = profile
                        .values
                        .get(&field.id)
                        .filter(|value| choices.contains(value))
                        .cloned()
                        .or_else(|| field.default.clone())
                        .unwrap_or_else(|| choices[0].clone());
                }
                (Control::Text(input), _) if !field.secret => {
                    let text = profile.values.get(&field.id).cloned().unwrap_or_default();
                    input.update(cx, |input, cx| input.set_text(text, cx));
                }
                _ => {}
            }
        }
        self.described.clear();
        for id in DESCRIBED {
            self.describe(id, cx);
        }
        self.changed(None, cx);
    }

    /// Say why a profile request was refused.
    pub fn set_profile_notice(&mut self, notice: Option<String>, cx: &mut Context<Self>) {
        self.profile_notice = notice;
        cx.notify();
    }

    /// Write the form into `settings`, leaving secrets out.
    pub fn store(&self, settings: &mut Profile, cx: &App) {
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

/// A choice with at most this many options is a segmented control; more
/// wrap as pills.
const MAX_SEGMENTS: usize = 4;

/// Width of the control column for a setting set beside its label.
const CONTROL_WIDTH: f32 = 280.;

/// A setting's name, its flag and variable, and its help: the left side of
/// a row, or the top of a full-width one.
fn label_block(name: &str, flag: Option<String>, env: Option<String>, help: &str) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(3.))
        .child(
            div()
                .flex()
                .flex_wrap()
                .items_baseline()
                .gap_x(px(8.))
                .child(
                    div()
                        .text_size(px(theme::TEXT_MD))
                        .font_weight(theme::WEIGHT_LABEL)
                        .text_color(theme::ink())
                        .child(name.to_owned()),
                )
                .when_some(flag, |line, flag| {
                    line.child(
                        div()
                            .font_family(theme::mono())
                            .text_size(px(theme::TEXT_XS))
                            .text_color(theme::ink_muted())
                            .child(flag),
                    )
                })
                .when_some(env, |line, env| {
                    line.child(
                        div()
                            .font_family(theme::mono())
                            .text_size(px(theme::TEXT_XS))
                            .text_color(theme::ink_faint())
                            .child(env),
                    )
                }),
        )
        .when(!help.is_empty(), |block| {
            block.child(widgets::muted(help.to_owned()))
        })
}

fn field_label(field: &Field) -> Div {
    label_block(
        &field.label,
        Some(format!("--{}", field.long)),
        field.env.as_ref().map(|env| {
            if field.secret {
                format!("passed as {env}")
            } else {
                env.clone()
            }
        }),
        &field.help,
    )
}

/// A choice's label, with a line for each of its values the server does
/// not take for this model: which, why, and — when it is the one chosen —
/// that the launch leaves it out.
fn choice_label(field: &Field, selected: &str, choices: &[String], target: &Target) -> Div {
    let refused: Vec<(&String, &'static str)> = choices
        .iter()
        .filter_map(|choice| Some((choice, field.choice_incompatible(choice, target)?)))
        .collect();
    if refused.is_empty() {
        return field_label(field);
    }
    div()
        .flex()
        .flex_col()
        .gap(px(6.))
        .child(field_label(field))
        .children(refused.into_iter().map(|(choice, why)| {
            let note = if choice == selected {
                format!("{choice}: {why} — the launch uses the default")
            } else {
                format!("{choice}: {why}")
            };
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(widgets::badge("incompatible", theme::amber()))
                .child(
                    div()
                        .text_size(px(theme::TEXT_XS))
                        .text_color(theme::ink_muted())
                        .child(note),
                )
        }))
}

/// A row with the label on the left and a compact control on the right.
fn beside(label: Div, control: impl IntoElement) -> Div {
    widgets::row()
        .items_center()
        .gap(px(32.))
        .child(div().flex_1().min_w_0().child(label))
        .child(div().flex().flex_none().justify_end().child(control))
}

/// A row with the label above a control that needs the width.
fn below(label: Div, control: impl IntoElement, extra: Vec<AnyElement>) -> Div {
    widgets::row()
        .flex_col()
        .gap(px(10.))
        .child(label)
        .child(control)
        .children(extra)
}

/// A chevron that points down when closed and up when open.
fn chevron(open: bool) -> Div {
    let glyph = match (theme::icon_font(), open) {
        (Some(_), false) => "\u{e70d}",
        (Some(_), true) => "\u{e70e}",
        (None, false) => "▾",
        (None, true) => "▴",
    };
    div()
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .size(px(28.))
        .rounded(px(theme::CONTROL_RADIUS))
        .bg(theme::control())
        .text_color(theme::ink_muted())
        .when_some(theme::icon_font(), |chevron, font| {
            chevron.font_family(font).text_size(px(11.))
        })
        .child(glyph)
}

/// The clickable header of a card that opens and closes.
fn collapsible_header(
    id: &'static str,
    heading: &str,
    badge: Option<Div>,
    summary: impl IntoElement,
    open: bool,
) -> gpui::Stateful<Div> {
    div()
        .id(id)
        .flex()
        .items_center()
        .gap_4()
        .px(px(24.))
        .py(px(18.))
        .cursor_pointer()
        .hover(|style| style.bg(theme::sunken()))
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
                        .items_center()
                        .gap_2()
                        .child(widgets::title(heading.to_owned()))
                        .children(badge),
                )
                .child(
                    div()
                        .min_w_0()
                        .text_size(px(theme::TEXT_SM))
                        .line_height(px(20.))
                        .text_color(theme::ink_muted())
                        .child(summary),
                ),
        )
        .child(chevron(open))
}

/// Choosing `choice` for the choice field `id`.
fn pick(
    id: &str,
    choice: &str,
    cx: &mut Context<LaunchForm>,
) -> impl Fn(&ClickEvent, &mut Window, &mut App) + 'static {
    let id = id.to_owned();
    let value = choice.to_owned();
    cx.listener(move |form: &mut LaunchForm, _: &ClickEvent, _, cx| {
        form.set_choice(&id, value.clone(), cx)
    })
}

/// Where a card sits on the page, for the page's own navigation.
struct Anchor {
    title: &'static str,
    item: usize,
}

impl LaunchForm {
    /// Whether a field is set to something other than its default.
    fn is_changed(&self, state: &FieldState, cx: &App) -> bool {
        match &state.control {
            Control::Flag(on) => *on,
            Control::Choice(value) => state.field.default.as_ref() != Some(value),
            Control::Text(input) => {
                let text = input.read(cx).text().trim();
                !text.is_empty() && state.field.default.as_deref() != Some(text)
            }
        }
    }

    /// How many advanced settings differ from their defaults, the binary,
    /// working directory and log level included.
    fn advanced_changes(&self, spec_type: &str, cx: &App) -> usize {
        let target = self.target(cx);
        let fields = self
            .fields
            .iter()
            .filter(|s| s.field.section.advanced() && self.passed(s, spec_type, &target))
            .filter(|s| self.is_changed(s, cx))
            .count();
        let runtime = [
            self.backend != Backend::Auto,
            !self.working_dir.read(cx).text().trim().is_empty(),
            self.log_level != "info",
        ]
        .into_iter()
        .filter(|changed| *changed)
        .count();
        fields + runtime
    }

    /// Show why the last start was refused, until the form changes.
    pub fn set_notice(&mut self, notice: Option<String>, cx: &mut Context<Self>) {
        self.notice = notice;
        cx.notify();
    }

    /// The binary, the working directory and the log level: settings of
    /// the launch rather than of the server.
    fn render_runtime(&self, cx: &mut Context<Self>) -> Div {
        let backends = widgets::segments().children(Backend::ALL.map(|backend| {
            widgets::segment(
                element_id(&["backend", backend.label()]),
                backend.label(),
                self.backend == backend,
            )
            .on_click(cx.listener(move |form, _: &ClickEvent, _, cx| {
                form.backend = backend;
                form.changed(None, cx);
            }))
        }));
        let resolved = settings::resolve_binary(&self.settings_snapshot(cx), self.nvidia_present);
        let resolved = match resolved {
            Ok(path) => div()
                .font_family(theme::mono())
                .text_size(px(theme::TEXT_XS))
                .text_color(theme::ink_muted())
                .child(format!("Runs {}", path.display())),
            Err(error) => div()
                .text_size(px(theme::TEXT_SM))
                .text_color(theme::amber())
                .child(error),
        };
        let levels = widgets::segments().children(schema::LOG_LEVELS.map(|level| {
            widgets::segment(element_id(&["log", level]), level, self.log_level == level).on_click(
                cx.listener(move |form, _: &ClickEvent, _, cx| {
                    form.log_level = level.to_owned();
                    form.changed(None, cx);
                }),
            )
        }));
        let browse =
            |id: &'static str, target: BrowseTarget, directories: bool, cx: &mut Context<Self>| {
                widgets::button(id, "Browse…", Tone::Secondary, true).on_click(cx.listener(
                    move |form, _: &ClickEvent, _, cx| form.browse(target.clone(), directories, cx),
                ))
            };
        widgets::card()
            .child(widgets::card_header(
                "Engine and logging",
                "Which server build runs, where, and how much it says.",
            ))
            .child(beside(
                label_block(
                    "Engine binary",
                    None,
                    None,
                    "Auto runs the CUDA build when an NVIDIA driver answers, else the HIP build. \
                     The HIP build serves inkling2_loop and qwen4exp only.",
                ),
                backends,
            ))
            .when(self.backend == Backend::Custom, |card| {
                card.child(below(
                    label_block("Custom binary", None, None, ""),
                    div()
                        .flex()
                        .gap_2()
                        .child(self.custom_binary.clone())
                        .child(browse("browse-binary", BrowseTarget::Binary, false, cx)),
                    Vec::new(),
                ))
            })
            .child(widgets::row().child(resolved))
            .child(below(
                label_block(
                    "Working directory",
                    None,
                    None,
                    "Relative paths, the default model's included, resolve here.",
                ),
                div()
                    .flex()
                    .gap_2()
                    .child(self.working_dir.clone())
                    .child(browse("browse-cwd", BrowseTarget::WorkingDir, true, cx)),
                Vec::new(),
            ))
            .child(beside(
                label_block(
                    "Log level",
                    Some("--log-level".to_owned()),
                    None,
                    "Console verbosity, read by llmcuda_log; warnings and errors always show.",
                ),
                levels,
            ))
    }

    /// A setting the server does not take for this model or build: its row
    /// greyed, tagged, and its control out of reach. What it was set to is
    /// kept, and shown, for a model that does take it.
    fn render_incompatible(&self, state: &FieldState, why: &'static str, cx: &App) -> Div {
        let field = &state.field;
        let id = &field.id;
        let label = div()
            .flex()
            .flex_col()
            .gap(px(6.))
            .child(div().opacity(0.5).child(field_label(field)))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap_2()
                    .child(widgets::badge("incompatible", theme::amber()))
                    .child(
                        div()
                            .text_size(px(theme::TEXT_XS))
                            .text_color(theme::ink_muted())
                            .child(why),
                    ),
            );
        match &state.control {
            Control::Flag(on) => beside(
                label,
                widgets::disabled(widgets::switch(element_id(&["flag", id]), *on)),
            ),
            Control::Choice(selected) => {
                let Kind::Choice(choices) = &field.kind else {
                    unreachable!("a choice control has a choice field")
                };
                if choices.len() <= MAX_SEGMENTS {
                    let control = widgets::segments().children(choices.iter().map(|choice| {
                        widgets::segment(
                            element_id(&["choice", id, choice]),
                            choice.clone(),
                            selected == choice,
                        )
                        .font_family(theme::mono())
                    }));
                    beside(label, widgets::disabled(control))
                } else {
                    let control = div()
                        .flex()
                        .flex_wrap()
                        .gap_2()
                        .children(choices.iter().map(|choice| {
                            widgets::pill(
                                element_id(&["choice", id, choice]),
                                choice.clone(),
                                selected == choice,
                            )
                        }));
                    below(label, widgets::disabled(control), Vec::new())
                }
            }
            Control::Text(input) => {
                let text = input.read(cx).text().trim().to_owned();
                let value = widgets::disabled(widgets::readonly_value(if text.is_empty() {
                    "not set".to_owned()
                } else {
                    text
                }));
                if matches!(field.kind, Kind::Value { path: true }) {
                    below(label, value.w_full(), Vec::new())
                } else {
                    beside(label, value.w(px(CONTROL_WIDTH)))
                }
            }
        }
    }

    fn render_field(&self, state: &FieldState, target: &Target, cx: &mut Context<Self>) -> Div {
        let field = &state.field;
        let id = field.id.clone();
        match &state.control {
            Control::Flag(on) => beside(
                field_label(field),
                widgets::switch(element_id(&["flag", &id]), *on)
                    .on_click(cx.listener(move |form, _: &ClickEvent, _, cx| form.toggle(&id, cx))),
            ),
            Control::Choice(selected) => {
                let Kind::Choice(choices) = &field.kind else {
                    unreachable!("a choice control has a choice field")
                };

                if choices.len() <= MAX_SEGMENTS {
                    let control = widgets::segments().children(choices.iter().map(|choice| {
                        let segment = widgets::segment(
                            element_id(&["choice", &id, choice]),
                            choice.clone(),
                            selected == choice,
                        )
                        .font_family(theme::mono());
                        match field.choice_incompatible(choice, target) {
                            Some(_) => widgets::disabled(segment).into_any_element(),
                            None => segment.on_click(pick(&id, choice, cx)).into_any_element(),
                        }
                    }));
                    beside(choice_label(field, selected, choices, target), control)
                } else {
                    let control = div()
                        .flex()
                        .flex_wrap()
                        .gap_2()
                        .children(choices.iter().map(|choice| {
                            let pill = widgets::pill(
                                element_id(&["choice", &id, choice]),
                                choice.clone(),
                                selected == choice,
                            );
                            match field.choice_incompatible(choice, target) {
                                Some(_) => widgets::disabled(pill).into_any_element(),
                                None => pill.on_click(pick(&id, choice, cx)).into_any_element(),
                            }
                        }));
                    below(
                        choice_label(field, selected, choices, target),
                        control,
                        Vec::new(),
                    )
                }
            }
            Control::Text(input) => {
                if matches!(field.kind, Kind::Value { path: true }) {
                    let target = BrowseTarget::Field(id.clone());
                    let control = div().flex().gap_2().child(input.clone()).child(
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
                    );
                    let described: Vec<AnyElement> = self
                        .described
                        .get(&field.id)
                        .map(|(path, info)| self.render_described(path, info.as_ref()))
                        .into_iter()
                        .collect();
                    below(field_label(field), control, described)
                } else {
                    beside(
                        field_label(field),
                        div().flex().w(px(CONTROL_WIDTH)).child(input.clone()),
                    )
                }
            }
        }
    }

    fn render_described(&self, path: &Path, info: Option<&ModelFile>) -> AnyElement {
        let line = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap_2()
            .text_size(px(theme::TEXT_SM));
        match info {
            None if !path.is_file() => line
                .text_color(theme::amber())
                .child(format!("{} does not exist", path.display()))
                .into_any_element(),
            None => line
                .text_color(theme::ink_faint())
                .child("Reading…")
                .into_any_element(),
            Some(file) => {
                let (label, color) = match file.role {
                    Role::Model { supported: true } => ("model", theme::success()),
                    Role::Model { supported: false } => ("unsupported", theme::red()),
                    Role::Projector => ("projector", theme::accent()),
                    Role::Drafter => ("drafter", theme::accent()),
                    Role::Unreadable => ("unreadable", theme::red()),
                };
                line.child(widgets::badge(label, color))
                    .when_some(file.architecture.as_ref(), |line, arch| {
                        line.child(widgets::badge(arch.clone(), theme::ink_muted()))
                    })
                    .child(div().text_color(theme::ink_muted()).child(format!(
                        "{}{} · {}",
                        file.name
                            .as_deref()
                            .map(|n| format!("{n} · "))
                            .unwrap_or_default(),
                        models::human_bytes(file.size),
                        file.details
                    )))
                    .into_any_element()
            }
        }
    }

    /// The profiles: the saved ones to choose from, and a name to keep the
    /// form under, or to give the one in use.
    fn render_profiles(&self, cx: &mut Context<Self>) -> Div {
        let chosen = div()
            .flex()
            .flex_wrap()
            .gap_2()
            .children(self.profiles.iter().map(|name| {
                let wanted = name.clone();
                widgets::pill(
                    element_id(&["profile", name]),
                    name.clone(),
                    *name == self.profile,
                )
                .on_click(cx.listener(move |form, _: &ClickEvent, _, cx| {
                    if form.profile != wanted {
                        cx.emit(ProfileRequest::Switch(wanted.clone()));
                    }
                }))
            }));
        let named = !self.profile_name.read(cx).text().trim().is_empty();
        let request = |make: fn(String) -> ProfileRequest| {
            cx.listener(move |form, _: &ClickEvent, _, cx| {
                let name = form.profile_name.read(cx).text().trim().to_owned();
                if !name.is_empty() {
                    cx.emit(make(name));
                }
            })
        };
        let add = widgets::button("profile-add", "Save as new", Tone::Secondary, named)
            .on_click(request(ProfileRequest::Add));
        let rename = widgets::button("profile-rename", "Rename", Tone::Secondary, named)
            .on_click(request(ProfileRequest::Rename));
        let several = self.profiles.len() > 1;
        let remove = widgets::button("profile-remove", "Delete", Tone::Danger, several).on_click(
            cx.listener(|form, _: &ClickEvent, _, cx| {
                if form.profiles.len() > 1 {
                    cx.emit(ProfileRequest::Remove);
                }
            }),
        );
        widgets::card()
            .child(widgets::card_header(
                "Profile",
                "A named set of everything on this page but the API key. Changes are kept in \
                 the profile in use; choosing another shows its settings, and a running \
                 server keeps the ones it started with until it is restarted.",
            ))
            .child(widgets::row().child(chosen))
            .child(below(
                label_block(
                    "Name",
                    None,
                    None,
                    "Save as new keeps this page as another profile and uses it. Rename and \
                     Delete act on the profile in use.",
                ),
                div()
                    .flex()
                    .gap_2()
                    .child(self.profile_name.clone())
                    .child(add)
                    .child(rename)
                    .child(remove),
                self.profile_notice
                    .iter()
                    .map(|notice| {
                        div()
                            .text_size(px(theme::TEXT_SM))
                            .text_color(theme::amber())
                            .child(notice.clone())
                            .into_any_element()
                    })
                    .collect(),
            ))
    }

    /// The command a launch will run: a card whose header says what it runs,
    /// or why it cannot, and opens to the whole command and a copy button.
    fn render_command(&self, cx: &mut Context<Self>) -> Div {
        let launch = self.build_launch(cx);
        let open = self.show_command;
        let summary = match &launch {
            Ok(launch) => {
                let flags = launch
                    .args
                    .iter()
                    .filter(|arg| arg.starts_with("--"))
                    .count();
                div().child(format!(
                    "Runs {} with {flags} {}",
                    launch
                        .binary
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default(),
                    if flags == 1 { "flag" } else { "flags" }
                ))
            }
            Err(error) => div()
                .text_color(theme::red())
                .child(format!("Cannot start: {error}")),
        };
        let header = collapsible_header("command-toggle", "Command line", None, summary, open)
            .on_click(cx.listener(|form, _: &ClickEvent, _, cx| {
                form.show_command = !form.show_command;
                cx.notify();
            }));
        let body = launch.ok().filter(|_| open).map(|launch| {
            let text = launch.display();
            div()
                .flex()
                .flex_col()
                .child(
                    div().px(px(24.)).pb(px(20.)).child(
                        div()
                            .px(px(16.))
                            .py(px(14.))
                            .rounded(px(theme::CONTROL_RADIUS))
                            .border_1()
                            .border_color(theme::hairline_soft())
                            .bg(theme::sunken())
                            .font_family(theme::mono())
                            .text_size(px(theme::TEXT_SM))
                            .line_height(px(21.))
                            .text_color(theme::ink_body())
                            .child(text.clone())
                            .when(!launch.env.is_empty(), |body| {
                                body.child(div().text_color(theme::ink_faint()).child(format!(
                                    "with {} set in the environment",
                                    launch
                                        .env
                                        .iter()
                                        .map(|(name, _)| name.as_str())
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                )))
                            }),
                    ),
                )
                .child(widgets::card_footer(
                    div()
                        .flex()
                        .items_center()
                        .gap_4()
                        .child(div().flex_1().min_w_0().child(
                            "Only settings that differ from the server's defaults are \
                                 passed, checked against its own argument parser. LLMCUDA_* \
                                 variables in the GUI's environment are not passed on.",
                        ))
                        .child(
                            widgets::button("copy-command", "Copy command", Tone::Secondary, true)
                                .on_click(move |_, _, cx| {
                                    cx.write_to_clipboard(gpui::ClipboardItem::new_string(
                                        text.clone(),
                                    ))
                                }),
                        ),
                ))
        });
        widgets::card().child(header).children(body)
    }

    fn render_section(
        &self,
        section: Section,
        spec_type: &str,
        cx: &mut Context<Self>,
    ) -> Option<Div> {
        let target = self.target(cx);
        let rows: Vec<Div> = self
            .fields
            .iter()
            .filter(|s| s.field.section == section && s.field.applies(spec_type))
            .map(|state| match state.field.incompatible(&target) {
                Some(why) => self.render_incompatible(state, why, cx),
                None => self.render_field(state, &target, cx),
            })
            .collect();
        if rows.is_empty() {
            return None;
        }
        Some(
            widgets::card()
                .child(widgets::card_header(section.title(), section.description()))
                .children(rows)
                .when(
                    section == Section::Speculative && spec_type == "none",
                    |card| {
                        card.child(widgets::card_footer(
                            "Choose a decoder to see its settings. draft-mtp needs a GGUF with \
                             a complete MTP head; spec-dflash needs a drafter file.",
                        ))
                    },
                ),
        )
    }

    /// The card that opens and closes the advanced settings.
    fn render_disclosure(&self, spec_type: &str, cx: &mut Context<Self>) -> Div {
        let changed = self.advanced_changes(spec_type, cx);
        widgets::card().child(
            collapsible_header(
                "advanced-toggle",
                "Advanced settings",
                (changed > 0)
                    .then(|| widgets::badge(format!("{changed} changed"), theme::accent())),
                "Memory and scheduling, drafter tuning, prompt templates, integrations, the \
                 engine binary and logging. The defaults suit most launches.",
                self.show_advanced,
            )
            .on_click(cx.listener(|form, _: &ClickEvent, _, cx| {
                form.show_advanced = !form.show_advanced;
                cx.notify();
            })),
        )
    }

    /// The page's own navigation, left of the cards: one link a card,
    /// the one in view marked.
    fn render_contents(&self, anchors: &[Anchor], cx: &mut Context<Self>) -> Div {
        let top = self.scroll.top_item();
        let current = anchors
            .iter()
            .rposition(|anchor| anchor.item <= top)
            .unwrap_or(0);
        div()
            .w(px(CONTENTS_WIDTH))
            .flex()
            .flex_col()
            .gap(px(2.))
            .child(widgets::overline("On this page").pb(px(8.)).pl(px(12.)))
            .children(anchors.iter().enumerate().map(|(index, anchor)| {
                let item = anchor.item;
                let selected = index == current;
                div()
                    .id(element_id(&["contents", anchor.title]))
                    .flex()
                    .items_center()
                    .h(px(32.))
                    .px(px(12.))
                    .rounded(px(theme::CONTROL_RADIUS))
                    .cursor_pointer()
                    .text_size(px(theme::TEXT_MD))
                    .when(selected, |link| {
                        link.bg(theme::control())
                            .text_color(theme::ink())
                            .font_weight(theme::WEIGHT_LABEL)
                    })
                    .when(!selected, |link| {
                        link.text_color(theme::ink_muted())
                            .hover(|style| style.text_color(theme::ink()))
                    })
                    .child(anchor.title)
                    .on_click(cx.listener(move |form, _: &ClickEvent, _, cx| {
                        form.scroll.scroll_to_top_of_item(item);
                        cx.notify();
                    }))
            }))
    }
}

/// Width of the page's own navigation, and the room left for it.
const CONTENTS_WIDTH: f32 = 180.;
const CONTENTS_GUTTER: f32 = 220.;
/// Width of the cards.
const PAGE_WIDTH: f32 = 780.;

impl Render for LaunchForm {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let spec_type = self.spec_type(cx);
        let mut items: Vec<AnyElement> = Vec::new();
        let mut anchors = Vec::new();
        if let Some(notice) = self.notice.clone() {
            items.push(widgets::callout(format!("Cannot start: {notice}")).into_any_element());
        }
        anchors.push(Anchor {
            title: "Profile",
            item: items.len(),
        });
        items.push(self.render_profiles(cx).into_any_element());
        anchors.push(Anchor {
            title: "Command line",
            item: items.len(),
        });
        items.push(self.render_command(cx).into_any_element());
        for section in Section::ESSENTIAL {
            if let Some(card) = self.render_section(section, &spec_type, cx) {
                anchors.push(Anchor {
                    title: section.title(),
                    item: items.len(),
                });
                items.push(card.into_any_element());
            }
        }
        anchors.push(Anchor {
            title: "Advanced settings",
            item: items.len(),
        });
        items.push(self.render_disclosure(&spec_type, cx).into_any_element());
        if self.show_advanced {
            for section in Section::ADVANCED {
                if let Some(card) = self.render_section(section, &spec_type, cx) {
                    items.push(card.into_any_element());
                }
            }
            items.push(self.render_runtime(cx).into_any_element());
        }
        let contents = self.render_contents(&anchors, cx);
        div()
            .relative()
            .size_full()
            .child(widgets::scroll_page(
                "launch-page",
                &self.scroll,
                &self.drag,
                PAGE_WIDTH,
                CONTENTS_GUTTER,
                items,
            ))
            // The navigation stays put while the cards scroll: it is laid
            // over the page, in the gutter the cards leave.
            .child(
                div()
                    .absolute()
                    .top_0()
                    .left_0()
                    .right_0()
                    .flex()
                    .justify_center()
                    .px(px(32.))
                    .pt(px(28.))
                    .child(
                        div()
                            .w_full()
                            .max_w(px(PAGE_WIDTH + CONTENTS_GUTTER))
                            .child(contents),
                    ),
            )
    }
}

#[cfg(test)]
mod tests {
    use gpui::TestAppContext;

    use super::*;

    /// A model file as the form would have read it.
    fn model(architecture: &str, mtp: bool) -> ModelFile {
        ModelFile {
            path: PathBuf::from("model.gguf"),
            size: 0,
            name: None,
            architecture: Some(architecture.to_owned()),
            role: Role::Model { supported: true },
            details: String::new(),
            mtp,
        }
    }

    /// A profile set up for one model keeps its settings when the form is
    /// pointed at another, and the launch leaves out what that one refuses.
    #[gpui::test]
    fn what_a_model_refuses_stays_off_the_command_line(cx: &mut TestAppContext) {
        let mut settings = Settings::default();
        settings.launch.backend = Backend::Hip;
        for (id, value) in [
            ("engram", "device"),
            ("host_expert_layers", "10"),
            ("host_expert_cache", "64"),
            ("cache_type_k", "q8_0"),
            ("spec_type", "draft-mtp"),
            ("spec_draft_n_max", "5"),
            ("port", "8189"),
        ] {
            settings
                .launch
                .values
                .insert(id.to_owned(), value.to_owned());
        }
        settings
            .launch
            .flags
            .insert("host_embeddings".to_owned(), true);
        let window = cx.add_window(|_, cx| LaunchForm::new(&settings, cx));
        let args_for = |cx: &mut TestAppContext, file: Option<ModelFile>| {
            window
                .update(cx, |form, _, cx| {
                    let path = PathBuf::from("model.gguf");
                    form.described.insert("model".to_owned(), (path, file));
                    form.command_line(cx).0.join(" ")
                })
                .expect("the window is open")
        };

        // Not read yet: everything as set.
        let unknown = args_for(cx, None);
        for flag in [
            "--engram device",
            "--host-embeddings",
            "--spec-type draft-mtp",
        ] {
            assert!(unknown.contains(flag), "{flag} in `{unknown}`");
        }

        // qwen4exp on the HIP build: its own settings, its MTP block's
        // drafting, and nothing of Inkling's.
        let qwen4 = args_for(cx, Some(model("qwen4exp", true)));
        for flag in [
            "--engram device",
            "--host-expert-layers 10",
            "--host-expert-cache 64",
            "--cache-type-k q8_0",
            "--spec-type draft-mtp",
            "--spec-draft-n-max 5",
            "--port 8189",
        ] {
            assert!(qwen4.contains(flag), "{flag} in `{qwen4}`");
        }
        assert!(!qwen4.contains("--host-embeddings"), "in `{qwen4}`");
        // A file of it without the block: no decoder.
        let bare = args_for(cx, Some(model("qwen4exp", false)));
        for flag in ["--spec-type", "--spec-draft-n-max"] {
            assert!(!bare.contains(flag), "{flag} in `{bare}`");
        }

        // inkling2_loop: the reverse, and no MTP head to draft with, so its
        // decoder's settings go too.
        let inkling = args_for(cx, Some(model("inkling2_loop", false)));
        for flag in ["--host-embeddings", "--cache-type-k q8_0", "--port 8189"] {
            assert!(inkling.contains(flag), "{flag} in `{inkling}`");
        }
        for flag in [
            "--engram",
            "--host-expert-layers",
            "--host-expert-cache",
            "--spec-type",
            "--spec-draft-n-max",
        ] {
            assert!(!inkling.contains(flag), "{flag} in `{inkling}`");
        }
    }
}
