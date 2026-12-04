//! Colours, fonts and sizes.
//!
//! The look is a modern website's: a quiet page, content in rounded cards
//! with a hairline border, one blue for the main action and for numbers,
//! monospace for anything machine-like (flags, paths, values).
//!
//! Two palettes over one layout: a dark one and a light one. Which one is
//! in force is process-wide, read by every colour function, so a switch
//! takes effect on the next frame.

use gpui::{App, FontWeight, Hsla, Rgba, rgb};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

static DARK: AtomicBool = AtomicBool::new(true);

pub fn set_dark(dark: bool) {
    DARK.store(dark, Ordering::Relaxed);
}

pub fn is_dark() -> bool {
    DARK.load(Ordering::Relaxed)
}

fn pick(light: u32, dark: u32) -> Rgba {
    rgb(if is_dark() { dark } else { light })
}

// Surfaces.

/// The page behind the cards.
pub fn canvas() -> Rgba {
    pick(0xf6f7f9, 0x0b0c0e)
}
/// Cards and the header's menu.
pub fn surface() -> Rgba {
    pick(0xffffff, 0x131418)
}
/// Inside a card: fields, code, the console, chart trays.
pub fn sunken() -> Rgba {
    pick(0xf4f5f7, 0x0d0e11)
}
/// Secondary buttons, a hovered row, the selected segment's track.
pub fn control() -> Rgba {
    pick(0xeff1f4, 0x1c1e23)
}
pub fn control_hover() -> Rgba {
    pick(0xe5e8ec, 0x262930)
}
/// The faint lines of the chart trays.
pub fn grid_line() -> Rgba {
    pick(0xeceef2, 0x16181c)
}

// Rules.

/// Dividers inside a card.
pub fn hairline_soft() -> Rgba {
    pick(0xebedf0, 0x1e2025)
}
/// Card and control borders.
pub fn hairline() -> Rgba {
    pick(0xe0e3e8, 0x272a30)
}
/// Field borders on hover, the scrollbar thumb.
pub fn hairline_strong() -> Rgba {
    pick(0xc8cdd5, 0x3a3e46)
}

// Text.

/// Titles and labels.
pub fn ink() -> Rgba {
    pick(0x0d1014, 0xf3f4f6)
}
/// Body text, values, console output.
pub fn ink_body() -> Rgba {
    pick(0x2b3038, 0xd5d8de)
}
/// Descriptions and help.
pub fn ink_muted() -> Rgba {
    pick(0x5d6470, 0x989fab)
}
/// Placeholders, line numbers, environment variable names.
pub fn ink_faint() -> Rgba {
    pick(0x969daa, 0x646a75)
}

// Accents.

/// The fill of the main button (Start server).
pub fn primary() -> Rgba {
    pick(0x2f6fde, 0x6aa2ff)
}
pub fn primary_hover() -> Rgba {
    pick(0x255ec4, 0x8ab6ff)
}
/// A label on `primary`.
pub fn on_primary() -> Rgba {
    pick(0xffffff, 0x0b1020)
}
/// Blue as text and marks: a focused field, a selected choice, the
/// meters and charts.
pub fn accent() -> Rgba {
    pick(0x1f62d6, 0x6aa2ff)
}
/// Tinted fills: a selected choice, a file in use.
pub fn accent_wash() -> Rgba {
    pick(0xe8f0fd, 0x1f3050)
}
/// Healthy: the server serving, a health check answered, a model the
/// engine serves.
pub fn success() -> Rgba {
    pick(0x1a7f37, 0x4cc38a)
}
/// Inline links, and the GUI's own lines in the console.
pub fn link() -> Rgba {
    pick(0x0055d5, 0xa2daff)
}
/// Warnings and errors.
pub fn amber() -> Rgba {
    pick(0x9a6700, 0xd29922)
}
pub fn red() -> Rgba {
    pick(0xcf222e, 0xf85149)
}
pub fn red_wash() -> Rgba {
    pick(0xffebe9, 0x2d1215)
}
pub fn selection() -> Hsla {
    if is_dark() {
        gpui::hsla(0.6, 0.8, 0.6, 0.30)
    } else {
        gpui::hsla(0.6, 0.8, 0.5, 0.22)
    }
}

// Sizes.

/// The widest the content gets, centred in the window.
pub const CONTENT_WIDTH: f32 = 1040.;
/// Height of the header, which is also the title bar.
pub const TITLE_BAR_HEIGHT: f32 = 56.;
/// Buttons and single-line fields.
pub const CONTROL_HEIGHT: f32 = 34.;
/// Corner radius of cards, and of controls.
pub const CARD_RADIUS: f32 = 12.;
pub const CONTROL_RADIUS: f32 = 8.;

/// The type scale, in pixels: every text in the GUI is one of these.
/// Badges, flags, captions.
pub const TEXT_XS: f32 = 12.;
/// Help, descriptions, field values.
pub const TEXT_SM: f32 = 13.;
/// Labels, buttons, navigation, body.
pub const TEXT_MD: f32 = 14.;
/// Card titles.
pub const TEXT_LG: f32 = 16.;
/// Statistics.
pub const TEXT_STAT: f32 = 26.;

pub const WEIGHT_TITLE: FontWeight = FontWeight::SEMIBOLD;
pub const WEIGHT_LABEL: FontWeight = FontWeight::MEDIUM;

// Fonts.

struct Fonts {
    sans: &'static str,
    mono: &'static str,
    icons: Option<&'static str>,
}

static FONTS: OnceLock<Fonts> = OnceLock::new();

/// The preferred faces where installed, else the nearest the platform has
/// (see `STYLE.md`).
const SANS: &[&str] = &[
    "Mona Sans",
    "Segoe UI Variable Text",
    "Segoe UI",
    "SF Pro Text",
    "Inter",
    "Cantarell",
    "DejaVu Sans",
];
const MONO: &[&str] = &[
    "Mona Sans Mono",
    "JetBrains Mono",
    "IBM Plex Mono",
    "Cascadia Mono",
    "Consolas",
    "SF Mono",
    "Menlo",
    "DejaVu Sans Mono",
];

/// The caption-button glyphs Windows' own title bars use: Fluent on
/// Windows 11, MDL2 on 10.
const ICONS: &[&str] = &["Segoe Fluent Icons", "Segoe MDL2 Assets"];

/// Choose the families once, from what the text system knows.
pub fn init(cx: &App) {
    let installed = cx.text_system().all_font_names();
    let find = |wanted: &[&'static str]| {
        wanted
            .iter()
            .copied()
            .find(|name| installed.iter().any(|font| font == name))
    };
    let _ = FONTS.set(Fonts {
        sans: find(SANS).unwrap_or(SANS[SANS.len() - 1]),
        mono: find(MONO).unwrap_or(MONO[MONO.len() - 1]),
        icons: find(ICONS),
    });
}

/// The family to draw caption buttons with, if one is installed.
pub fn icon_font() -> Option<&'static str> {
    FONTS.get().and_then(|fonts| fonts.icons)
}

pub fn sans() -> &'static str {
    FONTS.get().map_or("Segoe UI", |fonts| fonts.sans)
}

/// For numbers, labels, paths, flags and the console.
pub fn mono() -> &'static str {
    FONTS.get().map_or("Consolas", |fonts| fonts.mono)
}

/// Blue below 85%, amber below 95%, red above: utilisation and memory.
/// Only a meter near its limit changes colour.
pub fn load_color(fraction: f32) -> Rgba {
    if fraction < 0.85 {
        accent()
    } else if fraction < 0.95 {
        amber()
    } else {
        red()
    }
}
