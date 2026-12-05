//! The controls and containers the GUI draws, as element builders. Callers
//! attach behaviour with `.on_click(...)` on what is returned.
//!
//! Pages are laid out as a website's settings or dashboard pages: content
//! centred on a quiet background, grouped in rounded [`card`]s whose
//! settings are [`row`]s divided by hairlines.

use gpui::{
    AnyElement, Bounds, Div, ElementId, Hsla, Pixels, Rgba, ScrollHandle, SharedString, Stateful,
    canvas, div, fill, point, prelude::*, px, relative, size,
};
use std::collections::VecDeque;

use crate::scrollbar;
use crate::theme;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    /// The one main action: blue.
    Primary,
    /// A quiet button with a hairline border.
    Secondary,
    /// A secondary button whose label warns: stopping the server.
    Danger,
}

pub fn button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    tone: Tone,
    enabled: bool,
) -> Stateful<Div> {
    let (bg, fg, border, hover) = match tone {
        Tone::Primary => (
            theme::primary(),
            theme::on_primary(),
            theme::primary(),
            theme::primary_hover(),
        ),
        Tone::Secondary => (
            theme::control(),
            theme::ink(),
            theme::hairline(),
            theme::control_hover(),
        ),
        Tone::Danger => (
            theme::control(),
            theme::red(),
            theme::hairline(),
            theme::control_hover(),
        ),
    };
    let base = div()
        .id(id)
        .flex()
        .flex_none()
        .items_center()
        .justify_center()
        .h(px(theme::CONTROL_HEIGHT))
        .px(px(14.))
        .rounded(px(theme::CONTROL_RADIUS))
        .border_1()
        .border_color(border)
        .bg(bg)
        .text_size(px(theme::TEXT_MD))
        .font_weight(theme::WEIGHT_LABEL)
        .text_color(fg)
        .whitespace_nowrap()
        .child(label.into());
    if enabled {
        base.cursor_pointer().hover(move |style| style.bg(hover))
    } else {
        base.opacity(0.45)
    }
}

/// One choice of many, as a rounded pill that wraps with its siblings;
/// the chosen one is tinted blue. Values are what the server is passed, so
/// they are set in mono.
pub fn pill(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    selected: bool,
) -> Stateful<Div> {
    div()
        .id(id)
        .flex()
        .flex_none()
        .items_center()
        .h(px(28.))
        .px(px(12.))
        .rounded_full()
        .border_1()
        .font_family(theme::mono())
        .text_size(px(theme::TEXT_SM))
        .cursor_pointer()
        .whitespace_nowrap()
        .when(selected, |pill| {
            pill.bg(theme::accent_wash())
                .border_color(theme::accent())
                .text_color(theme::accent())
        })
        .when(!selected, |pill| {
            pill.bg(theme::surface())
                .border_color(theme::hairline())
                .text_color(theme::ink_body())
                .hover(|style| style.bg(theme::control()).text_color(theme::ink()))
        })
        .child(label.into())
}

/// The track of a segmented control; its children are [`segment`]s.
pub fn segments() -> Div {
    div()
        .flex()
        .flex_none()
        .p(px(3.))
        .gap(px(2.))
        .rounded(px(theme::CONTROL_RADIUS))
        .bg(theme::control())
}

/// One segment of a segmented control; the chosen one is raised.
pub fn segment(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    selected: bool,
) -> Stateful<Div> {
    div()
        .id(id)
        .flex()
        .items_center()
        .h(px(28.))
        .px(px(12.))
        .rounded(px(6.))
        .text_size(px(theme::TEXT_SM))
        .cursor_pointer()
        .whitespace_nowrap()
        .when(selected, |segment| {
            segment
                .bg(theme::surface())
                .border_1()
                .border_color(theme::hairline())
                .text_color(theme::ink())
                .font_weight(theme::WEIGHT_LABEL)
        })
        .when(!selected, |segment| {
            segment
                .text_color(theme::ink_muted())
                .hover(|style| style.text_color(theme::ink()))
        })
        .child(label.into())
}

/// An on/off switch: a rounded track with a knob that sits right when on.
pub fn switch(id: impl Into<ElementId>, on: bool) -> Stateful<Div> {
    div()
        .id(id)
        .flex()
        .flex_none()
        .items_center()
        .w(px(38.))
        .h(px(22.))
        .p(px(3.))
        .rounded_full()
        .cursor_pointer()
        .when(on, |track| track.justify_end().bg(theme::primary()))
        .when(!on, |track| {
            track
                .justify_start()
                .bg(theme::hairline_strong())
                .hover(|style| style.bg(theme::ink_faint()))
        })
        .child(div().size(px(16.)).rounded_full().bg(gpui::rgb(0xffffff)))
}

/// A switch with a label after it, the whole row clickable.
pub fn toggle(id: impl Into<ElementId>, on: bool, label: impl Into<SharedString>) -> Stateful<Div> {
    let id: ElementId = id.into();
    div()
        .id(id.clone())
        .flex()
        .items_center()
        .gap(px(10.))
        .cursor_pointer()
        .text_size(px(theme::TEXT_MD))
        .text_color(theme::ink_body())
        .child(switch(ElementId::Name(format!("{id}-switch").into()), on))
        .child(label.into())
}

/// A control that cannot be used: dimmed, and under a layer that takes the
/// pointer, so nothing in it answers a click or a hover. The wheel passes
/// through: the page still scrolls with the pointer over one.
pub fn disabled(control: impl IntoElement) -> Div {
    div()
        .relative()
        .flex()
        .opacity(0.4)
        .child(control)
        .child(div().absolute().inset_0().block_mouse_except_scroll())
}

/// A text setting that cannot be edited: its value, or nothing, in the
/// outline of an input.
pub fn readonly_value(text: impl Into<SharedString>) -> Div {
    div()
        .flex()
        .flex_1()
        .min_w_0()
        .h(px(theme::CONTROL_HEIGHT))
        .px_3()
        .items_center()
        .overflow_hidden()
        .rounded(px(theme::CONTROL_RADIUS))
        .border_1()
        .border_color(theme::hairline())
        .bg(theme::sunken())
        .font_family(theme::mono())
        .text_size(px(theme::TEXT_SM))
        .text_color(theme::ink_faint())
        .whitespace_nowrap()
        .child(text.into())
}

/// A small rounded tag tinted with its colour: a file's role, its
/// architecture, a count.
pub fn badge(text: impl Into<SharedString>, color: Rgba) -> Div {
    let mut tint: Hsla = color.into();
    tint.a = 0.14;
    div()
        .flex()
        .flex_none()
        .items_center()
        .h(px(20.))
        .px(px(8.))
        .rounded_full()
        .bg(tint)
        .text_size(px(theme::TEXT_XS))
        .font_weight(theme::WEIGHT_LABEL)
        .text_color(color)
        .child(text.into())
}

/// A status dot.
pub fn dot(color: Rgba) -> Div {
    div().flex_none().size(px(8.)).rounded_full().bg(color)
}

/// A small uppercase label over a group: "GPU 0", "Appearance".
pub fn overline(text: impl Into<SharedString>) -> Div {
    let text: SharedString = text.into();
    div()
        .text_size(px(theme::TEXT_XS))
        .font_weight(theme::WEIGHT_LABEL)
        .text_color(theme::ink_muted())
        .child(text.to_uppercase())
}

/// A rounded card: the unit every page is built from.
pub fn card() -> Div {
    div()
        .flex()
        .flex_col()
        .rounded(px(theme::CARD_RADIUS))
        .border_1()
        .border_color(theme::hairline())
        .bg(theme::surface())
        .overflow_hidden()
}

/// A card title.
pub fn title(text: impl Into<SharedString>) -> Div {
    div()
        .text_size(px(theme::TEXT_LG))
        .line_height(px(24.))
        .font_weight(theme::WEIGHT_TITLE)
        .text_color(theme::ink())
        .child(text.into())
}

/// A card's opening: its title and what it is for.
pub fn card_header(heading: impl Into<SharedString>, description: impl Into<SharedString>) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(4.))
        .px(px(24.))
        .pt(px(20.))
        .pb(px(16.))
        .child(title(heading))
        .child(
            div()
                .text_size(px(theme::TEXT_SM))
                .line_height(px(20.))
                .text_color(theme::ink_muted())
                .child(description.into()),
        )
}

/// A row inside a card, under a hairline.
pub fn row() -> Div {
    div()
        .flex()
        .px(px(24.))
        .py(px(16.))
        .border_t_1()
        .border_color(theme::hairline_soft())
}

/// A card's closing strip, for notes about the whole card.
pub fn card_footer(content: impl IntoElement) -> Div {
    div()
        .px(px(24.))
        .py(px(12.))
        .border_t_1()
        .border_color(theme::hairline_soft())
        .bg(theme::sunken())
        .text_size(px(theme::TEXT_SM))
        .line_height(px(20.))
        .text_color(theme::ink_muted())
        .child(content)
}

/// A scrolling page: `items` centred at most `width` wide, `gutter` kept
/// clear on their left (for a page's own navigation), with a scrollbar
/// down the window's right edge. Each item is a direct child of the
/// scrolling element, so `handle.scroll_to_top_of_item(i)` reaches it.
pub fn scroll_page(
    id: impl Into<ElementId>,
    handle: &ScrollHandle,
    drag: &scrollbar::Drag,
    width: f32,
    gutter: f32,
    items: Vec<AnyElement>,
) -> Div {
    let last = items.len().saturating_sub(1);
    div()
        .relative()
        .size_full()
        .child(
            div()
                .id(id)
                .size_full()
                .overflow_y_scroll()
                .track_scroll(handle)
                .children(items.into_iter().enumerate().map(|(index, item)| {
                    div()
                        .w_full()
                        .flex()
                        .justify_center()
                        .px(px(32.))
                        .pt(px(if index == 0 { 28. } else { 0. }))
                        .pb(px(if index == last { 56. } else { 20. }))
                        .child(
                            div()
                                .w_full()
                                .max_w(px(width + gutter))
                                .pl(px(gutter))
                                .child(item),
                        )
                })),
        )
        .child(scrollbar::overlay(handle, drag))
}

/// A number as a dashboard shows one: a caption over large mono numerals.
pub fn stat(value: impl Into<SharedString>, caption: impl Into<SharedString>) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(4.))
        .child(
            div()
                .text_size(px(theme::TEXT_SM))
                .text_color(theme::ink_muted())
                .child(caption.into()),
        )
        .child(
            div()
                .font_family(theme::mono())
                .text_size(px(theme::TEXT_STAT))
                .line_height(px(34.))
                .text_color(theme::ink())
                .child(value.into()),
        )
}

/// A horizontal bar filled to `fraction`.
pub fn meter(fraction: f32, color: Rgba) -> Div {
    let fraction = fraction.clamp(0.0, 1.0);
    div()
        .h(px(6.))
        .w_full()
        .rounded_full()
        .bg(theme::control())
        .overflow_hidden()
        .child(
            div()
                .h_full()
                .w(relative(fraction))
                .rounded_full()
                .bg(color),
        )
}

/// Faint horizontal rules every 12 px, behind a chart.
fn chart_grid() -> impl IntoElement {
    canvas(
        |_, _, _| (),
        |bounds: Bounds<Pixels>, _, window, _| {
            let color = theme::grid_line();
            let mut y = bounds.bottom() - px(12.);
            while y > bounds.top() {
                window.paint_quad(fill(
                    Bounds::new(point(bounds.left(), y), size(bounds.size.width, px(1.))),
                    color,
                ));
                y -= px(12.);
            }
        },
    )
    .absolute()
    .size_full()
}

/// A bar chart of the last values, oldest on the left, each in 0..=1.
pub fn sparkline(values: Option<&VecDeque<f32>>, capacity: usize, color: Rgba, height: f32) -> Div {
    let values: Vec<f32> = values
        .map(|v| v.iter().copied().collect())
        .unwrap_or_default();
    let pad = capacity.saturating_sub(values.len());
    div()
        .relative()
        .h(px(height))
        .w_full()
        .rounded(px(theme::CONTROL_RADIUS))
        .bg(theme::sunken())
        .overflow_hidden()
        .child(chart_grid())
        .child(
            div()
                .absolute()
                .size_full()
                .px(px(4.))
                .pt(px(4.))
                .flex()
                .items_end()
                .gap(px(1.))
                .children((0..pad).map(|_| div().flex_1().h(px(0.))))
                .children(values.into_iter().map(move |value| {
                    div()
                        .flex_1()
                        .h(px((value.clamp(0.0, 1.0) * (height - 6.)).max(1.0)))
                        .rounded_t(px(1.))
                        .bg(color)
                        .opacity(0.85)
                })),
        )
}

/// A label and a value on one line, under a hairline.
pub fn kv(label: impl Into<SharedString>, value: impl IntoElement) -> Div {
    div()
        .flex()
        .gap_4()
        .py(px(9.))
        .border_t_1()
        .border_color(theme::hairline_soft())
        .text_size(px(theme::TEXT_SM))
        .child(
            div()
                .w(px(130.))
                .flex_none()
                .text_color(theme::ink_muted())
                .child(label.into()),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .text_color(theme::ink_body())
                .child(value),
        )
}

/// An error notice: a tinted, rounded box.
pub fn callout(text: impl Into<SharedString>) -> Div {
    div()
        .px(px(16.))
        .py(px(12.))
        .rounded(px(theme::CONTROL_RADIUS))
        .border_1()
        .border_color(theme::red())
        .bg(theme::red_wash())
        .text_size(px(theme::TEXT_SM))
        .line_height(px(20.))
        .text_color(theme::red())
        .child(text.into())
}

/// Text that acts like a link.
pub fn link(id: impl Into<ElementId>, text: impl Into<SharedString>) -> Stateful<Div> {
    div()
        .id(id)
        .cursor_pointer()
        .text_size(px(theme::TEXT_MD))
        .text_color(theme::link())
        .hover(|style| style.underline())
        .child(text.into())
}

/// Help text.
pub fn muted(text: impl Into<SharedString>) -> AnyElement {
    div()
        .text_size(px(theme::TEXT_SM))
        .line_height(px(19.))
        .text_color(theme::ink_muted())
        .child(text.into())
        .into_any_element()
}
