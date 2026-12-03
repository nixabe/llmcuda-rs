//! The llmcuda mark, drawn in code rather than shipped as an image: a
//! rounded blue tile with a lighter stem and bar across it.
//!
//! One drawing serves three places: the tray icon, the `.exe`'s icon
//! (`build.rs` includes this file and writes an `.ico` from it, which the
//! window and the taskbar show), and the mark in the title bar, which
//! draws the same shapes from [`TILE`], [`STEM`] and [`BAR`].

/// The tile's colour and the glyph's, as RGB.
pub const BLUE: [u8; 3] = [0x4a, 0x82, 0xe6];
pub const LIGHT: [u8; 3] = [0xe6, 0xee, 0xff];

/// The geometry on a 32-unit square: the tile's inset and corner radius,
/// and the stem and bar as `[left, top, right, bottom]`.
pub const TILE: (f32, f32) = (2.0, 6.0);
pub const STEM: [f32; 4] = [9.0, 8.0, 13.0, 24.0];
pub const BAR: [f32; 4] = [9.0, 14.0, 23.0, 18.0];

/// The mark as `size`×`size` RGBA pixels, rows top to bottom.
// Without the tray, only `build.rs` draws it.
#[cfg_attr(not(feature = "tray"), allow(dead_code))]
pub fn rgba(size: u32) -> Vec<u8> {
    let scale = size as f32 / 32.0;
    let inside =
        |rect: [f32; 4], x: f32, y: f32| x >= rect[0] && x < rect[2] && y >= rect[1] && y < rect[3];
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            // The pixel's centre, in the 32-unit design space.
            let (fx, fy) = ((x as f32 + 0.5) / scale, (y as f32 + 0.5) / scale);
            // Signed distance to the rounded tile, in pixels.
            let (inset, radius) = TILE;
            let half = 16.0 - inset;
            let qx = (fx - 16.0).abs() - (half - radius);
            let qy = (fy - 16.0).abs() - (half - radius);
            let outside =
                ((qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - radius)
                    * scale;
            let alpha = (0.5 - outside).clamp(0.0, 1.0);
            let [r, g, b] = if inside(STEM, fx, fy) || inside(BAR, fx, fy) {
                LIGHT
            } else {
                BLUE
            };
            pixels.extend_from_slice(&[r, g, b, (alpha * 255.0) as u8]);
        }
    }
    pixels
}
