//! Preprocessing for the `pixtral` tower: an RGB8 image to normalized
//! patches.
//!
//! An image is resized to whole 28-pixel cells, both edges rounded up, so
//! its aspect is stretched a little rather than padded: first to no more
//! than the longest edge, then to no more than a ceiling of cells. The
//! resize is OpenCV's bicubic on floating-point pixels, which neither
//! widens its filter when it shrinks nor clips its overshoot.
//!
//! Ported from llama.cpp at 0fd7adf8e, `tools/mtmd/mtmd-image.cpp`:
//! `mtmd_image_preprocessor_longest_edge` (with `image_round_half_even`),
//! `img_tool::calc_size_preserved_ratio` and `limit_long_edge`, and
//! `mtmd_image_f32::resize_bicubic_opencv`; and `mtmd_image_f32::normalize`
//! in `mtmd-impl.h`. Operation for operation in its precisions.

use llmcuda_model::PixtralConfig;

use crate::vision::PreprocessedImage;

/// Why an image cannot be preprocessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PixtralImageError {
    /// The image has a zero edge.
    #[error("the image is {width}x{height}; both edges must be at least one pixel")]
    Empty {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
    /// The pixel buffer is not `width * height * 3` bytes.
    #[error("the RGB8 buffer holds {found} bytes, but {expected} are needed")]
    BufferSize {
        /// Bytes needed.
        expected: u64,
        /// Bytes supplied.
        found: u64,
    },
    /// A ceiling of no cells.
    #[error("the image token ceiling must be at least one")]
    NoTokens,
}

/// Cells across and down that an image of `width × height` becomes under a
/// ceiling of `max_cells`, which counts cells only: not the tokens a prompt
/// puts between and after their rows.
pub fn image_grid(
    cfg: &PixtralConfig,
    width: u32,
    height: u32,
    max_cells: u32,
) -> Result<(u32, u32), PixtralImageError> {
    if width == 0 || height == 0 {
        return Err(PixtralImageError::Empty { width, height });
    }
    if max_cells == 0 {
        return Err(PixtralImageError::NoTokens);
    }
    let longest = cfg.longest_edge;
    // `get_target_size`: within the longest edge first, in f64, halves to
    // even.
    let ratio = f64::from(width.max(height)) / f64::from(longest);
    let shrink = |edge: u32| match ratio > 1.0 {
        true => ((f64::from(edge) / ratio).round_ties_even() as u32).max(1),
        false => edge,
    };
    let (w, h) = (shrink(width), shrink(height));

    // `calc_size_preserved_ratio`, in f32.
    let cell = cfg.cell();
    let (wf, hf, cf) = (w as f32, h as f32, cell as f32);
    let longest = longest.min(w.max(h)) as f32;
    let scale = (longest / wf).min(longest / hf);
    let up = |x: f32| (x / cf).ceil() as u64 * u64::from(cell);
    let down = |x: f32| ((x / cf).floor() as u64 * u64::from(cell)).max(u64::from(cell));
    let (mut tw, mut th) = (up(wf * scale), up(hf * scale));
    let max_pixels = u64::from(max_cells) * u64::from(cell) * u64::from(cell);
    if tw * th > max_pixels {
        let beta = (hf * wf / max_pixels as f32).sqrt();
        (tw, th) = (down(wf / beta), down(hf / beta));
    }
    // `limit_long_edge`: a thin image's short edge was raised to a cell.
    if tw * th > max_pixels {
        let (long, short) = match tw > th {
            true => (&mut tw, th),
            false => (&mut th, tw),
        };
        *long = (max_pixels / short / u64::from(cell) * u64::from(cell)).max(u64::from(cell));
    }
    Ok(((tw / u64::from(cell)) as u32, (th / u64::from(cell)) as u32))
}

/// One output position's four source pixels and their weights.
struct Taps {
    at: [usize; 4],
    w: [f32; 4],
}

/// OpenCV's cubic filter (`a = -0.75`) for each of `to` positions over
/// `from` pixels, edges clamped.
fn taps(from: u32, to: u32) -> Vec<Taps> {
    const A: f32 = -0.75;
    let scale = f64::from(from) / f64::from(to);
    (0..to)
        .map(|i| {
            let pos = ((f64::from(i) + 0.5) * scale - 0.5) as f32;
            let base = pos.floor() as i64;
            let x = pos - base as f32;
            let y = 1.0 - x;
            let near = |d: f32| ((A + 2.0) * d - (A + 3.0)) * d * d + 1.0;
            let (w0, w1, w2) = (A * x * y * y, near(x), near(y));
            Taps {
                at: core::array::from_fn(|j| {
                    (base + j as i64 - 1).clamp(0, i64::from(from) - 1) as usize
                }),
                w: [w0, w1, w2, 1.0 - w0 - w1 - w2],
            }
        })
        .collect()
}

/// Resize interleaved RGB8 to `to`, giving interleaved values in bytes'
/// scale over 255, not clipped. An image already that size is only scaled.
pub fn resize_bicubic_opencv(rgb: &[u8], from: (u32, u32), to: (u32, u32)) -> Vec<f32> {
    if from == to {
        return rgb.iter().map(|&v| f32::from(v) / 255.0).collect();
    }
    let (cols, rows) = (taps(from.0, to.0), taps(from.1, to.1));
    let stride = from.0 as usize * 3;
    let mut out = Vec::with_capacity(cols.len() * rows.len() * 3);
    for row in &rows {
        for col in &cols {
            let mut sum = [0.0f32; 3];
            for (&y, &wy) in row.at.iter().zip(&row.w) {
                for (&x, &wx) in col.at.iter().zip(&col.w) {
                    let w = wx * wy;
                    let pixel = &rgb[y * stride + x * 3..][..3];
                    for (s, &p) in sum.iter_mut().zip(pixel) {
                        *s += f32::from(p) * w;
                    }
                }
            }
            out.extend(sum.map(|v| v / 255.0));
        }
    }
    out
}

/// Size, resize, normalize and cut an interleaved RGB8 image under a
/// ceiling of `max_cells`.
///
/// Patches are in raster order, `p = y * grid_w + x`; inside a patch the
/// layout is `c * patch² + ky * patch + kx`, a row of the patch
/// convolution's weight, so the embedding is one product.
pub fn preprocess(
    cfg: &PixtralConfig,
    rgb: &[u8],
    width: u32,
    height: u32,
    max_cells: u32,
) -> Result<PreprocessedImage, PixtralImageError> {
    let (cells_w, cells_h) = image_grid(cfg, width, height, max_cells)?;
    let expected = u64::from(width) * u64::from(height) * 3;
    if rgb.len() as u64 != expected {
        return Err(PixtralImageError::BufferSize {
            expected,
            found: rgb.len() as u64,
        });
    }
    let (tw, th) = (cells_w * cfg.cell(), cells_h * cfg.cell());
    let resized = resize_bicubic_opencv(rgb, (width, height), (tw, th));
    let patch = cfg.patch_size as usize;
    let (grid_w, grid_h) = (cells_w * cfg.spatial_merge, cells_h * cfg.spatial_merge);
    let mut patches = Vec::with_capacity(resized.len());
    for py in 0..grid_h as usize {
        for px in 0..grid_w as usize {
            for c in 0..3 {
                let (mean, std) = (cfg.image_mean[c], cfg.image_std[c]);
                for y in py * patch..(py + 1) * patch {
                    for x in px * patch..(px + 1) * patch {
                        patches.push((resized[(y * tw as usize + x) * 3 + c] - mean) / std);
                    }
                }
            }
        }
    }
    Ok(PreprocessedImage {
        patches,
        grid_h,
        grid_w,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CFG: PixtralConfig = PixtralConfig::nemochonk();

    fn grid(w: u32, h: u32, max: u32) -> (u32, u32) {
        image_grid(&CFG, w, h, max).expect("a grid")
    }

    #[test]
    fn both_edges_round_up_to_whole_cells() {
        assert_eq!(grid(28, 28, 1024), (1, 1));
        assert_eq!(grid(29, 28, 1024), (2, 1));
        assert_eq!(grid(1, 1, 1024), (1, 1));
        assert_eq!(grid(640, 480, 1024), (23, 18));
        // The longest edge is 55 cells, and nothing exceeds it.
        assert_eq!(grid(1540, 1540, 3025), (55, 55));
        assert_eq!(grid(6000, 6000, 3025), (55, 55));
        assert_eq!(grid(3080, 100, 3025), (55, 2));
    }

    #[test]
    fn no_image_passes_its_ceiling() {
        for (w, h) in [
            (3840, 2160),
            (8000, 500),
            (500, 8000),
            (4000, 30),
            (30, 4000),
            (100_000, 1),
        ] {
            for max in [1, 20, 256, 1024, 3025] {
                let (gw, gh) = grid(w, h, max);
                assert!(
                    gw >= 1 && gh >= 1 && gw * gh <= max,
                    "{w}x{h} at {max}: {gw}x{gh}"
                );
            }
        }
    }

    #[test]
    fn the_filter_s_weights_sum_to_one_and_keep_a_flat_image_flat() {
        for (from, to) in [(10, 28), (100, 28), (1, 28), (3, 56)] {
            for t in taps(from, to) {
                assert!((t.w.iter().sum::<f32>() - 1.0).abs() < 1e-6);
                assert!(t.at.iter().all(|&i| i < from as usize));
            }
        }
        let flat = vec![200u8; 10 * 7 * 3];
        for v in resize_bicubic_opencv(&flat, (10, 7), (28, 28)) {
            assert!((v - 200.0 / 255.0).abs() < 1e-5);
        }
    }

    #[test]
    fn overshoot_is_not_clipped() {
        // A step from black to white rings past both.
        let rgb: Vec<u8> = (0..8)
            .flat_map(|x| [if x < 4 { 0 } else { 255 }; 3])
            .collect();
        let out = resize_bicubic_opencv(&rgb, (8, 1), (28, 1));
        assert!(out.iter().any(|&v| v < -0.01) && out.iter().any(|&v| v > 1.01));
    }

    #[test]
    fn patches_are_rows_of_the_convolution() {
        // An image of the target's size: only scaled and normalized.
        let (w, h) = (56u32, 28u32);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
        let image = preprocess(&CFG, &rgb, w, h, 1024).expect("preprocesses");
        assert_eq!((image.grid_w, image.grid_h), (4, 2));
        let elems = CFG.patch_elems() as usize;
        assert_eq!(image.patches.len(), 8 * elems);
        // Patch (3, 1), channel 2, row 5, column 9.
        let raw = rgb[(((14 + 5) * w + 3 * 14 + 9) * 3 + 2) as usize];
        let want = (f32::from(raw) / 255.0 - CFG.image_mean[2]) / CFG.image_std[2];
        assert_eq!(image.patches[(4 + 3) * elems + (2 * 14 + 5) * 14 + 9], want);
        assert!(preprocess(&CFG, &rgb[1..], w, h, 1024).is_err());
        assert!(preprocess(&CFG, &[], 0, 5, 1024).is_err());
    }
}
