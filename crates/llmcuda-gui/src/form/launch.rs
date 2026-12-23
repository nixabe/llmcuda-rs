//! The command line a launch passes.

use std::path::PathBuf;

use gpui::{App, Context};

use super::state::{Control, FieldState, LaunchForm, current_dir};
use crate::engine::Launch;
use crate::schema::Target;
use crate::settings::Backend;
use crate::{models, schema, settings};

impl LaunchForm {
    /// What the launch is aimed at: the model's architecture, once its file
    /// is read, and which backend would serve it.
    pub fn target(&self) -> Target {
        let model = self
            .described
            .get("model")
            .and_then(|(_, info)| info.as_ref());
        let hip = match self.backend {
            Backend::Auto => Some(!self.nvidia_present),
            Backend::Cuda => Some(false),
            Backend::Hip => Some(true),
            // Someone's own binary does not say.
            Backend::Custom => None,
        };
        Target {
            architecture: model.and_then(|file| file.architecture.clone()),
            mtp: model.is_some_and(|file| file.mtp),
            hip,
        }
    }

    /// Whether a field goes on the command line: it applies to the decoder
    /// chosen and the server takes it for this model and build.
    pub(super) fn passed(&self, state: &FieldState, spec_type: &str, target: &Target) -> bool {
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
        let target = self.target();
        let refused = self.field("spec_type").is_some_and(|state| {
            state.field.incompatible(&target).is_some()
                || state.field.choice_incompatible(&chosen, &target).is_some()
        });
        if refused { none() } else { chosen }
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

    pub(super) fn describe(&mut self, id: &str, cx: &mut Context<Self>) {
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
        let target = self.target();
        let mut args = Vec::new();
        let mut env = Vec::new();
        if let Some(backend) = self.backend.flag() {
            args.extend(["--backend".to_owned(), backend.to_owned()]);
        }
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
        let binary = settings::resolve_binary(&self.settings_snapshot(cx))?;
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
}
