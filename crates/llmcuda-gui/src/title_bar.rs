//! The window's title bar, drawn by the GUI rather than the system so it can
//! carry the navigation and the server's controls.
//!
//! - **Windows:** the system caption is hidden (`appears_transparent`); the
//!   bar is a [`WindowControlArea::Drag`] region and the minimise, maximise
//!   and close buttons are drawn here as `Min`/`Max`/`Close` regions. GPUI's
//!   Windows backend answers `WM_NCHITTEST` from them, so dragging, snapping,
//!   double-click to maximise and the buttons themselves are the system's.
//! - **macOS:** the caption is transparent and the traffic lights stay; the
//!   bar leaves room for them and moves the window when dragged.
//! - **Linux:** the window manager keeps its own decorations, and the bar is
//!   the first row of the window under them.

use gpui::{
    AnyElement, Div, Pixels, Rgba, Stateful, TitlebarOptions, Window, WindowControlArea, div,
    prelude::*, px,
};

use crate::theme;

/// Width of one caption button, as Windows draws them.
const CAPTION_BUTTON_WIDTH: f32 = 46.;

pub fn options() -> TitlebarOptions {
    TitlebarOptions {
        title: Some("llmcuda".into()),
        appears_transparent: cfg!(any(target_os = "windows", target_os = "macos")),
        traffic_light_position: cfg!(target_os = "macos").then(|| gpui::point(px(16.), px(16.))),
    }
}

/// Room the bar leaves at its left for the system's own controls.
pub fn leading_inset() -> Pixels {
    if cfg!(target_os = "macos") {
        px(80.)
    } else {
        px(16.)
    }
}

/// Whether the GUI must move the window itself when the bar is dragged:
/// Windows does it from the drag region's hit test.
pub const MOVES_WINDOW: bool = cfg!(target_os = "macos");

/// The minimise, maximise and close buttons, where the GUI draws them.
pub fn caption_buttons(window: &Window) -> Option<AnyElement> {
    if !cfg!(target_os = "windows") {
        return None;
    }
    let maximized = window.is_maximized();
    Some(
        div()
            .flex()
            .flex_none()
            .h_full()
            .child(caption_button(
                "caption-min",
                WindowControlArea::Min,
                Glyph::Minimize,
            ))
            .child(caption_button(
                "caption-max",
                WindowControlArea::Max,
                if maximized {
                    Glyph::Restore
                } else {
                    Glyph::Maximize
                },
            ))
            .child(caption_button(
                "caption-close",
                WindowControlArea::Close,
                Glyph::Close,
            ))
            .into_any_element(),
    )
}

#[derive(Clone, Copy, PartialEq)]
enum Glyph {
    Minimize,
    Maximize,
    Restore,
    Close,
}

impl Glyph {
    /// The glyph in Segoe Fluent Icons / Segoe MDL2 Assets, which share
    /// these code points, and a plain fallback for a system with neither.
    fn text(self, icon_font: bool) -> &'static str {
        match (self, icon_font) {
            (Glyph::Minimize, true) => "\u{e921}",
            (Glyph::Maximize, true) => "\u{e922}",
            (Glyph::Restore, true) => "\u{e923}",
            (Glyph::Close, true) => "\u{e8bb}",
            (Glyph::Minimize, false) => "–",
            (Glyph::Maximize, false) => "□",
            (Glyph::Restore, false) => "❐",
            (Glyph::Close, false) => "✕",
        }
    }
}

fn caption_button(id: &'static str, area: WindowControlArea, glyph: Glyph) -> Stateful<Div> {
    let icons = theme::icon_font();
    let (hover_bg, hover_fg): (Rgba, Rgba) = if glyph == Glyph::Close {
        (gpui::rgb(0xe81123), gpui::rgb(0xffffff))
    } else {
        (theme::control(), theme::ink())
    };
    div()
        .id(id)
        // Above the drag region: without this the bar's hit test wins.
        .occlude()
        .flex()
        .items_center()
        .justify_center()
        .w(px(CAPTION_BUTTON_WIDTH))
        .h_full()
        .when_some(icons, |button, font| button.font_family(font))
        .text_size(px(10.))
        .text_color(theme::ink_muted())
        .hover(move |style| style.bg(hover_bg).text_color(hover_fg))
        .window_control_area(area)
        .child(glyph.text(icons.is_some()))
}
