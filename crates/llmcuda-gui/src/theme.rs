//! Colours and fonts. One dark palette; the GUI has no theme switching.

use gpui::{Hsla, Rgba, rgb};

pub fn bg() -> Rgba {
    rgb(0x0f1115)
}
pub fn panel() -> Rgba {
    rgb(0x161920)
}
pub fn panel_raised() -> Rgba {
    rgb(0x1d212a)
}
pub fn input_bg() -> Rgba {
    rgb(0x0c0e12)
}
pub fn border() -> Rgba {
    rgb(0x2a2f3a)
}
pub fn border_strong() -> Rgba {
    rgb(0x3a4150)
}
pub fn text() -> Rgba {
    rgb(0xe6e8ee)
}
pub fn muted() -> Rgba {
    rgb(0x8a91a0)
}
pub fn faint() -> Rgba {
    rgb(0x5c6370)
}
pub fn accent() -> Rgba {
    rgb(0x6aa2ff)
}
pub fn accent_soft() -> Rgba {
    rgb(0x1f3050)
}
pub fn green() -> Rgba {
    rgb(0x4cc38a)
}
pub fn amber() -> Rgba {
    rgb(0xf2b84b)
}
pub fn red() -> Rgba {
    rgb(0xf2555a)
}
pub fn selection() -> Hsla {
    gpui::hsla(0.6, 0.8, 0.6, 0.30)
}

/// A monospace family the platform ships, for the console and the command
/// preview.
pub fn mono() -> &'static str {
    if cfg!(target_os = "windows") {
        "Consolas"
    } else if cfg!(target_os = "macos") {
        "Menlo"
    } else {
        "DejaVu Sans Mono"
    }
}

/// Green below half, amber below 85%, red above: for utilisation and
/// memory meters.
pub fn load_color(fraction: f32) -> Rgba {
    if fraction < 0.5 {
        green()
    } else if fraction < 0.85 {
        amber()
    } else {
        red()
    }
}
