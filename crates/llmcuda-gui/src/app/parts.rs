//! What the pages are drawn from.

use gpui::prelude::*;
use gpui::{Div, ElementId, SharedString, div, px};

use crate::engine::Status;
use crate::{icon, theme, widgets};

pub(super) fn status_color(status: &Status) -> gpui::Rgba {
    match status {
        Status::Serving => theme::success(),
        Status::Starting | Status::Stopping => theme::amber(),
        Status::Exited { code: Some(0) } | Status::Stopped => theme::ink_faint(),
        Status::Exited { .. } | Status::Failed(_) => theme::red(),
    }
}

pub(super) fn id(parts: &[&str]) -> ElementId {
    ElementId::Name(SharedString::from(parts.join("-")))
}

pub(super) fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// The mark beside the name, drawn from the same shapes as the tray and
/// window icon (`icon.rs`): a blue tile with a lighter stem and bar.
pub(super) fn mark() -> Div {
    const SIZE: f32 = 22.;
    let scale = SIZE / 32.;
    let rgb = |[r, g, b]: [u8; 3]| gpui::rgb(u32::from_be_bytes([0, r, g, b]));
    let shape = |[left, top, right, bottom]: [f32; 4]| {
        div()
            .absolute()
            .left(px(left * scale))
            .top(px(top * scale))
            .w(px((right - left) * scale))
            .h(px((bottom - top) * scale))
            .bg(rgb(icon::LIGHT))
    };
    let (inset, radius) = icon::TILE;
    div()
        .relative()
        .flex_none()
        .size(px(SIZE))
        .child(
            div()
                .absolute()
                .left(px(inset * scale))
                .top(px(inset * scale))
                .size(px((32. - 2. * inset) * scale))
                .rounded(px(radius * scale))
                .bg(rgb(icon::BLUE)),
        )
        .child(shape(icon::STEM))
        .child(shape(icon::BAR))
}

/// A label over a value, as a dashboard lists the smaller facts.
pub(super) fn fact(label: &str, value: String) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(2.))
        .child(
            div()
                .text_size(px(theme::TEXT_XS))
                .text_color(theme::ink_muted())
                .child(label.to_owned()),
        )
        .child(
            div()
                .font_family(theme::mono())
                .text_size(px(theme::TEXT_SM))
                .text_color(theme::ink_body())
                .child(value),
        )
}

/// A titled card whose body is padded rather than divided into rows.
pub(super) fn panel(heading: &str, body: impl IntoElement) -> Div {
    widgets::card()
        .child(
            div()
                .px(px(24.))
                .pt(px(20.))
                .pb(px(4.))
                .child(widgets::title(heading.to_owned())),
        )
        .child(div().px(px(24.)).pb(px(20.)).child(body))
}
