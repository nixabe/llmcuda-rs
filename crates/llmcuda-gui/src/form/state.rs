//! The form's fields and what they hold.

use std::collections::HashMap;
use std::path::PathBuf;

use gpui::prelude::*;
use gpui::{App, Context, Entity, EventEmitter, PathPromptOptions, ScrollHandle, Subscription};

use crate::models::ModelFile;
use crate::schema::{Field, Kind};
use crate::settings::{Backend, Profile, Settings};
use crate::text_input::{Changed, TextInput};
use crate::{schema, scrollbar};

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
    pub(super) profiles: Vec<String>,
    pub(super) profile: String,
    /// The name a new profile, or the one in use, is to take.
    pub(super) profile_name: Entity<TextInput>,
    /// Why the last profile request was refused.
    pub(super) profile_notice: Option<String>,
    pub(super) fields: Vec<FieldState>,
    pub(super) backend: Backend,
    pub(super) custom_binary: Entity<TextInput>,
    pub(super) working_dir: Entity<TextInput>,
    pub(super) log_level: String,
    /// What each described path holds, keyed by field id: the path it was
    /// read from and what was found.
    pub(super) described: HashMap<String, (PathBuf, Option<ModelFile>)>,
    pub(super) nvidia_present: bool,
    /// The advanced settings are open.
    pub(super) show_advanced: bool,
    /// The command line is shown.
    pub(super) show_command: bool,
    /// Why the last start was refused, shown until the next attempt.
    pub(super) notice: Option<String>,
    pub(super) scroll: ScrollHandle,
    pub(super) drag: scrollbar::Drag,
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
        let custom_binary =
            cx.new(|cx| TextInput::new(cx, "path to llmcuda", settings.custom_binary.clone()));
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

    pub(super) fn changed(&mut self, id: Option<&str>, cx: &mut Context<Self>) {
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

    pub(super) fn field(&self, id: &str) -> Option<&FieldState> {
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

    pub(super) fn toggle(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Some(state) = self.fields.iter_mut().find(|s| s.field.id == id)
            && let Control::Flag(on) = &mut state.control
        {
            *on = !*on;
        }
        self.changed(Some(id), cx);
    }

    pub(super) fn settings_snapshot(&self, cx: &App) -> Profile {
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

    pub(super) fn browse(
        &mut self,
        target: BrowseTarget,
        directories: bool,
        cx: &mut Context<Self>,
    ) {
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
pub(super) enum BrowseTarget {
    Field(String),
    Binary,
    WorkingDir,
}

pub fn current_dir() -> PathBuf {
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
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
    pub(super) fn advanced_changes(&self, spec_type: &str, cx: &App) -> usize {
        let target = self.target();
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
}
