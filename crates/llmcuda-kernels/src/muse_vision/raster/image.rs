//! An image sized and cut into patches.

use super::config::CELL;

// ---------------------------------------------------------------------------
// Preprocessing
// ---------------------------------------------------------------------------

/// The size, `(width, height)` in pixels, an image of `width × height` is
/// stretched to: `muse_glimmer_grid_size`, transformers'
/// `get_aspect_ratio_preserving_size`.
///
/// In f64: the image's extent in 28-pixel cells, scaled down (aspect kept)
/// to `max_tokens` cells if it is larger; then of the floor/ceil
/// candidates per axis, those with at least one cell each and at most
/// `max_tokens` cells, the one whose `rows / cols` is closest to
/// `height / width`, a tie going to more cells. If none qualifies, each
/// axis is rounded and clamped to at least one. Small images are scaled
/// up; nothing is padded.
pub fn grid_size(width: u32, height: u32, max_tokens: usize) -> (u32, u32) {
    let cell = f64::from(CELL);
    let mut i_nph = f64::from(height) / cell;
    let mut i_npw = f64::from(width) / cell;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_tokens as f64 {
        i_nph = (max_tokens as f64 / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    let hs = [i_nph.floor() as i64, i_nph.ceil() as i64];
    let ws = [i_npw.floor() as i64, i_npw.ceil() as i64];
    let target = f64::from(height) / f64::from(width);
    let mut best: Option<(i64, i64, f64)> = None;
    for nph in hs {
        for npw in ws {
            if nph < 1 || npw < 1 || nph * npw > max_tokens as i64 {
                continue;
            }
            let d = (nph as f64 / npw as f64 - target).abs();
            let better = match best {
                None => true,
                Some((bh, bw, bd)) => d < bd || (d == bd && nph * npw > bh * bw),
            };
            if better {
                best = Some((nph, npw, d));
            }
        }
    }
    let (nph, npw) = match best {
        Some((h, w, _)) => (h, w),
        // C's `lround`: halves away from zero, as `f64::round`.
        None => ((i_nph.round() as i64).max(1), (i_npw.round() as i64).max(1)),
    };
    (npw as u32 * CELL, nph as u32 * CELL)
}

/// Fractional bits of the resampler's fixed-point weights: an `i32`
/// accumulator, 8-bit pixels, two bits of headroom.
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// Pillow's Lanczos-3 kernel, `sinc(x) * sinc(x / 3)` on `[-3, 3)`.
fn lanczos(x: f64) -> f64 {
    fn sinc(v: f64) -> f64 {
        if v == 0.0 {
            return 1.0;
        }
        let pi_v = v * std::f64::consts::PI;
        pi_v.sin() / pi_v
    }
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// One axis of the resample: per output index, the first source index and
/// tap count, and `ksize` taps in 22-bit fixed point.
struct AxisWeights {
    ksize: usize,
    bounds: Vec<(usize, usize)>,
    weights: Vec<i32>,
}

/// `precompute_weights` in `img_tool::resize_pillow` with
/// `RESIZE_ALGO_LANCZOS`.
fn lanczos_weights(in_size: u32, out_size: u32) -> AxisWeights {
    const SUPPORT: f64 = 3.0;
    let scale = f64::from(in_size) / f64::from(out_size);
    let filterscale = scale.max(1.0);
    let support = SUPPORT * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let ss = 1.0 / filterscale;
    let mut bounds = Vec::with_capacity(out_size as usize);
    let mut weights = vec![0i32; out_size as usize * ksize];
    let mut taps = vec![0.0f64; ksize];
    for xx in 0..out_size as usize {
        let center = (xx as f64 + 0.5) * scale;
        // Truncating casts, as upstream's `static_cast<int>`.
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xmax = ((center + support + 0.5) as i64).min(i64::from(in_size));
        let count = (xmax - xmin).max(0) as usize;
        let mut total = 0.0f64;
        for (x, tap) in taps[..count].iter_mut().enumerate() {
            *tap = lanczos((x as f64 + xmin as f64 - center + 0.5) * ss);
            total += *tap;
        }
        for (tap, out) in taps[..count].iter().zip(&mut weights[xx * ksize..]) {
            let w = if total != 0.0 { tap / total } else { *tap };
            // Pillow adds ±0.5 and truncates toward zero.
            let fixed = w * f64::from(1u32 << PRECISION_BITS) + if w < 0.0 { -0.5 } else { 0.5 };
            *out = fixed as i32;
        }
        bounds.push((xmin as usize, count));
    }
    AxisWeights {
        ksize,
        bounds,
        weights,
    }
}

/// `clip8(acc >> 22)`.
fn clip8(acc: i32) -> u8 {
    (acc >> PRECISION_BITS).clamp(0, 255) as u8
}

/// `resample_horizontal`: every row of interleaved RGB8 from `in_w` to
/// `out_w` pixels.
fn resample_horizontal(src: &[u8], in_w: usize, in_h: usize, out_w: usize) -> Vec<u8> {
    let axis = lanczos_weights(in_w as u32, out_w as u32);
    let mut dst = vec![0u8; out_w * in_h * 3];
    for y in 0..in_h {
        let row = &src[y * in_w * 3..(y + 1) * in_w * 3];
        for xx in 0..out_w {
            let (first, count) = axis.bounds[xx];
            let k = &axis.weights[xx * axis.ksize..][..count];
            let mut acc = [1i32 << (PRECISION_BITS - 1); 3];
            for (i, &w) in k.iter().enumerate() {
                let p = &row[(first + i) * 3..][..3];
                for c in 0..3 {
                    acc[c] += i32::from(p[c]) * w;
                }
            }
            for c in 0..3 {
                dst[(y * out_w + xx) * 3 + c] = clip8(acc[c]);
            }
        }
    }
    dst
}

/// `resample_vertical`: interleaved RGB8 from `in_h` to `out_h` rows of
/// `w` pixels.
fn resample_vertical(src: &[u8], w: usize, in_h: usize, out_h: usize) -> Vec<u8> {
    let axis = lanczos_weights(in_h as u32, out_h as u32);
    let row_len = w * 3;
    let mut dst = vec![0u8; row_len * out_h];
    let mut acc = vec![0i32; row_len];
    for yy in 0..out_h {
        let (first, count) = axis.bounds[yy];
        let k = &axis.weights[yy * axis.ksize..][..count];
        acc.fill(1 << (PRECISION_BITS - 1));
        for (i, &wt) in k.iter().enumerate() {
            let row = &src[(first + i) * row_len..][..row_len];
            for (a, &p) in acc.iter_mut().zip(row) {
                *a += i32::from(p) * wt;
            }
        }
        for (d, &a) in dst[yy * row_len..][..row_len].iter_mut().zip(&acc) {
            *d = clip8(a);
        }
    }
    dst
}

/// Lanczos resize of interleaved RGB8 from `w × h` to `tw × th`, the
/// integer arithmetic of Pillow's `Image.resize((tw, th), Image.LANCZOS)`
/// and of llama.cpp's `img_tool::resize_pillow` with
/// `RESIZE_ALGO_LANCZOS`.
///
/// Separable, x first and then y, through a u8 intermediate; an axis that
/// does not change is not resampled, and an unchanged size is a copy.
/// Weights are normalized in f64 and rounded to 22 fractional bits; the
/// accumulator is `i32` with a half-unit bias, shifted and clamped.
///
/// # Panics
///
/// If `rgb` is not `w * h * 3` bytes or any edge is zero.
pub fn resize_lanczos(rgb: &[u8], w: u32, h: u32, tw: u32, th: u32) -> Vec<u8> {
    assert!(w > 0 && h > 0 && tw > 0 && th > 0, "empty image");
    assert_eq!(rgb.len(), w as usize * h as usize * 3, "RGB8 buffer size");
    let mut cur = rgb.to_vec();
    if tw != w {
        cur = resample_horizontal(&cur, w as usize, h as usize, tw as usize);
    }
    if th != h {
        cur = resample_vertical(&cur, tw as usize, h as usize, th as usize);
    }
    cur
}

/// An image ready for the tower.
#[derive(Debug, Clone, PartialEq)]
pub struct MusePreprocessed {
    /// Width in pixels after the resize, a multiple of [`CELL`].
    pub width: u32,
    /// Height in pixels after the resize, a multiple of [`CELL`].
    pub height: u32,
    /// `[height][width][3]` normalized RGB: `(v / 255 - 0.5) / 0.5`.
    pub pixels: Vec<f32>,
}

impl MusePreprocessed {
    /// The patch grid, `(Wp, Hp)`.
    pub fn grid(&self, patch: usize) -> (usize, usize) {
        (self.width as usize / patch, self.height as usize / patch)
    }

    /// Merged output tokens, `(Wp / 2) * (Hp / 2)`.
    pub fn tokens(&self) -> usize {
        (self.width / CELL * (self.height / CELL)) as usize
    }
}

/// Preprocess interleaved RGB8 (alpha already dropped, as llama.cpp's
/// loader does): stretch to [`grid_size`] with [`resize_lanczos`] and
/// normalize each channel to `(v / 255 - 0.5) / 0.5` in fp32.
pub fn preprocess(rgb: &[u8], w: u32, h: u32, max_tokens: usize) -> MusePreprocessed {
    let (tw, th) = grid_size(w, h, max_tokens);
    let resized = resize_lanczos(rgb, w, h, tw, th);
    MusePreprocessed {
        width: tw,
        height: th,
        pixels: resized
            .iter()
            .map(|&b| (f32::from(b) / 255.0 - 0.5) / 0.5)
            .collect(),
    }
}

/// The image cut into `patch × patch` patches, `[n][3 * patch * patch]`,
/// patch `t = py * Wp + px`, each in `(c, ky, kx)` order — the layout of
/// the patch kernel's rows.
pub fn patches(pre: &MusePreprocessed, patch: usize) -> Vec<f32> {
    let (w, h) = (pre.width as usize, pre.height as usize);
    assert!(
        w.is_multiple_of(patch) && h.is_multiple_of(patch),
        "image is not a whole number of patches"
    );
    assert_eq!(pre.pixels.len(), w * h * 3, "pixel buffer size");
    let (wp, hp) = (w / patch, h / patch);
    let mut out = Vec::with_capacity(pre.pixels.len());
    for py in 0..hp {
        for px in 0..wp {
            for c in 0..3 {
                for ky in 0..patch {
                    for kx in 0..patch {
                        let (x, y) = (px * patch + kx, py * patch + ky);
                        out.push(pre.pixels[(y * w + x) * 3 + c]);
                    }
                }
            }
        }
    }
    out
}
