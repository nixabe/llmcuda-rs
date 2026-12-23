//! A field's name, its description and its place beside its control.

use gpui::prelude::*;
use gpui::{AnyElement, App, ClickEvent, Context, Div, ElementId, SharedString, Window, div, px};

use super::state::LaunchForm;
use crate::schema::{Field, Target};
use crate::{theme, widgets};

pub(super) fn element_id(parts: &[&str]) -> ElementId {
    ElementId::Name(SharedString::from(parts.join("-")))
}

/// A choice with at most this many options is a segmented control; more
/// wrap as pills.
pub(super) const MAX_SEGMENTS: usize = 4;

/// Width of the control column for a setting set beside its label.
pub(super) const CONTROL_WIDTH: f32 = 280.;

/// A setting's name, its flag and variable, and its help: the left side of
/// a row, or the top of a full-width one.
pub(super) fn label_block(
    name: &str,
    flag: Option<String>,
    env: Option<String>,
    help: &str,
) -> Div {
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

pub(super) fn field_label(field: &Field) -> Div {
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
pub(super) fn choice_label(
    field: &Field,
    selected: &str,
    choices: &[String],
    target: &Target,
) -> Div {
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
pub(super) fn beside(label: Div, control: impl IntoElement) -> Div {
    widgets::row()
        .items_center()
        .gap(px(32.))
        .child(div().flex_1().min_w_0().child(label))
        .child(div().flex().flex_none().justify_end().child(control))
}

/// A row with the label above a control that needs the width.
pub(super) fn below(label: Div, control: impl IntoElement, extra: Vec<AnyElement>) -> Div {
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
pub(super) fn collapsible_header(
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
pub(super) fn pick(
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
