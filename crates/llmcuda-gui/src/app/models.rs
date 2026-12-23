//! The models page.

use gpui::prelude::*;
use gpui::{AnyElement, ClickEvent, Context, Div, div, px};

use super::parts::id;
use super::workspace::Workspace;
use crate::models::Role;
use crate::widgets::Tone;
use crate::{models, theme, widgets};

impl Workspace {
    pub(super) fn render_models(&mut self, cx: &mut Context<Self>) -> AnyElement {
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
}
