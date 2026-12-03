//! The handful of controls the GUI draws, as element builders. Callers
//! attach behaviour with `.on_click(...)` on what is returned.

use gpui::{
    AnyElement, Div, ElementId, Rgba, SharedString, Stateful, div, prelude::*, px, relative,
};
use std::collections::VecDeque;

use crate::theme;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Primary,
    Secondary,
    Danger,
    Ghost,
}

pub fn button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    tone: Tone,
    enabled: bool,
) -> Stateful<Div> {
    let (bg, fg, border, hover) = match tone {
        Tone::Primary => (
            theme::accent(),
            gpui::rgb(0x0b1020),
            theme::accent(),
            gpui::rgb(0x8ab6ff),
        ),
        Tone::Danger => (
            gpui::rgb(0x3a1a1d),
            theme::red(),
            gpui::rgb(0x5a2a2e),
            gpui::rgb(0x4a2226),
        ),
        Tone::Secondary => (
            theme::panel_raised(),
            theme::text(),
            theme::border(),
            gpui::rgb(0x262b36),
        ),
        Tone::Ghost => (
            gpui::rgba(0x00000000),
            theme::muted(),
            gpui::rgba(0x00000000),
            theme::panel_raised(),
        ),
    };
    let base = div()
        .id(id)
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .h(px(28.))
        .px_3()
        .rounded_md()
        .border_1()
        .border_color(border)
        .bg(bg)
        .text_sm()
        .text_color(fg)
        .whitespace_nowrap()
        .child(label.into());
    if enabled {
        base.cursor_pointer().hover(move |style| style.bg(hover))
    } else {
        base.opacity(0.45)
    }
}

/// One choice of a set, drawn as a pill; the selected one is filled.
pub fn pill(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    selected: bool,
) -> Stateful<Div> {
    div()
        .id(id)
        .flex_none()
        .px_2()
        .py(px(3.))
        .rounded_md()
        .border_1()
        .text_xs()
        .cursor_pointer()
        .whitespace_nowrap()
        .when(selected, |pill| {
            pill.bg(theme::accent_soft())
                .border_color(theme::accent())
                .text_color(theme::text())
        })
        .when(!selected, |pill| {
            pill.border_color(theme::border())
                .text_color(theme::muted())
                .hover(|style| style.bg(theme::panel_raised()).text_color(theme::text()))
        })
        .child(label.into())
}

pub fn checkbox(
    id: impl Into<ElementId>,
    checked: bool,
    label: impl Into<SharedString>,
) -> Stateful<Div> {
    div()
        .id(id)
        .flex()
        .items_center()
        .gap_2()
        .cursor_pointer()
        .text_sm()
        .text_color(theme::text())
        .child(
            div()
                .flex()
                .items_center()
                .justify_center()
                .size(px(16.))
                .rounded_sm()
                .border_1()
                .border_color(if checked {
                    theme::accent()
                } else {
                    theme::border_strong()
                })
                .bg(if checked {
                    theme::accent()
                } else {
                    theme::input_bg()
                })
                .text_color(gpui::rgb(0x0b1020))
                .text_xs()
                .when(checked, |b| {
                    b.child(div().size(px(8.)).rounded_sm().bg(gpui::rgb(0x0b1020)))
                }),
        )
        .child(label.into())
}

pub fn badge(text: impl Into<SharedString>, color: Rgba) -> Div {
    div()
        .flex_none()
        .px(px(6.))
        .py(px(1.))
        .rounded_sm()
        .border_1()
        .border_color(color)
        .text_xs()
        .text_color(color)
        .child(text.into())
}

/// A status dot.
pub fn dot(color: Rgba) -> Div {
    div().flex_none().size(px(8.)).rounded_full().bg(color)
}

/// A horizontal bar filled to `fraction`.
pub fn meter(fraction: f32, color: Rgba) -> Div {
    let fraction = fraction.clamp(0.0, 1.0);
    div()
        .h(px(6.))
        .w_full()
        .rounded_full()
        .bg(theme::input_bg())
        .overflow_hidden()
        .child(
            div()
                .h_full()
                .w(relative(fraction))
                .rounded_full()
                .bg(color),
        )
}

/// A bar chart of the last values, oldest on the left, each in 0..=1.
pub fn sparkline(values: Option<&VecDeque<f32>>, capacity: usize, color: Rgba, height: f32) -> Div {
    let values: Vec<f32> = values
        .map(|v| v.iter().copied().collect())
        .unwrap_or_default();
    let pad = capacity.saturating_sub(values.len());
    div()
        .flex()
        .items_end()
        .gap(px(1.))
        .h(px(height))
        .w_full()
        .rounded_sm()
        .bg(theme::input_bg())
        .overflow_hidden()
        .children((0..pad).map(|_| div().flex_1().h(px(0.))))
        .children(values.into_iter().map(move |value| {
            div()
                .flex_1()
                .h(px((value.clamp(0.0, 1.0) * height).max(1.0)))
                .bg(color)
                .opacity(0.85)
        }))
}

/// A titled card.
pub fn card(title: impl Into<SharedString>) -> Div {
    div()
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
                .text_xs()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(theme::muted())
                .child(title.into().to_uppercase()),
        )
}

/// A label and a value on one line.
pub fn kv(label: impl Into<SharedString>, value: impl IntoElement) -> Div {
    div()
        .flex()
        .gap_3()
        .text_sm()
        .child(
            div()
                .w(px(130.))
                .flex_none()
                .text_color(theme::muted())
                .child(label.into()),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .text_color(theme::text())
                .child(value),
        )
}

pub fn muted(text: impl Into<SharedString>) -> AnyElement {
    div()
        .text_xs()
        .text_color(theme::muted())
        .child(text.into())
        .into_any_element()
}
