//! One card at a time.

use std::path::Path;

use gpui::prelude::*;
use gpui::{AnyElement, App, ClickEvent, Context, Div, div, px};

use super::labels::{
    CONTROL_WIDTH, MAX_SEGMENTS, below, beside, choice_label, collapsible_header, element_id,
    field_label, label_block, pick,
};
use super::state::{BrowseTarget, Control, FieldState, LaunchForm, ProfileRequest};
use crate::models::{ModelFile, Role};
use crate::schema::{Kind, Target};
use crate::settings::Backend;
use crate::widgets::Tone;
use crate::{models, schema, settings, theme, widgets};

impl LaunchForm {
    /// The binary, the working directory and the log level: settings of
    /// the launch rather than of the server.
    pub(super) fn render_runtime(&self, cx: &mut Context<Self>) -> Div {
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
        let resolved = settings::resolve_binary(&self.settings_snapshot(cx));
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
                "What the server runs on, where, and how much it says.",
            ))
            .child(beside(
                label_block(
                    "Backend",
                    None,
                    None,
                    "Auto serves on CUDA when an NVIDIA driver answers, else on HIP. The server \
                     must have been built with the backend it is to serve on.",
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
    pub(super) fn render_incompatible(
        &self,
        state: &FieldState,
        why: &'static str,
        cx: &App,
    ) -> Div {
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

    pub(super) fn render_field(
        &self,
        state: &FieldState,
        target: &Target,
        cx: &mut Context<Self>,
    ) -> Div {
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
    pub(super) fn render_profiles(&self, cx: &mut Context<Self>) -> Div {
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
    pub(super) fn render_command(&self, cx: &mut Context<Self>) -> Div {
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
}
