//! Preprocessing for Muse Glimmer 1.5's encoder: an RGB8 image or video
//! frame to normalized patches.
//!
//! An image is resized, aspect kept as nearly as whole token cells allow and
//! stretched rather than padded, to a grid of 28-pixel cells (two patches a
//! side), at most `max_tokens` of them. A video frame is the same in 56-pixel
//! cells (two pooled patches a side) and at most 256. The resize is Pillow's
//! Lanczos, then each byte is normalized.
//!
//! Ported from llama.cpp at 79513e8: `muse_glimmer_grid_size`,
//! `mtmd_image_preprocessor_muse_glimmer::preprocess` and
//! `::preprocess_video_frame` in `tools/mtmd/mtmd-image.cpp`, with
//! `img_tool::resize_pillow` for the resize and
//! `mtmd_image_f32::normalize` for the normalization.

use llmcuda_model::MuseVisionConfig;

use crate::inkling_vision::{PillowFilter, resize_pillow};

/// The largest edge `img_tool::resize_pillow` accepts as a resize target.
pub const MAX_RESIZE_EDGE: u32 = 65_536;

/// Why an image cannot be preprocessed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MuseImageError {
    /// The image has a zero edge.
    #[error("the image is {width}x{height}; both edges must be at least one pixel")]
    Empty {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
    /// The target llama.cpp would resize to is past its resampler's limit.
    #[error("the image resizes to {width}x{height}, past the {MAX_RESIZE_EDGE}-pixel edge limit")]
    TooLarge {
        /// Target width in pixels.
        width: u32,
        /// Target height in pixels.
        height: u32,
    },
    /// A frame pair's frames differ in size.
    #[error("a frame pair's frames are {0}x{1} and {2}x{3}; they must match")]
    PairMismatch(u32, u32, u32, u32),
}

/// The pixel size an image of `width × height` is stretched to: whole
/// `cell`-pixel cells, at most `max_tokens` of them, their aspect as near
/// the image's as the cells allow, the larger count on a tie.
///
/// `muse_glimmer_grid_size`, which replicates transformers'
/// `get_aspect_ratio_preserving_size`, in f64 as there.
pub fn grid_size(width: u32, height: u32, cell: u32, max_tokens: u32) -> (u32, u32) {
    let mut i_nph = f64::from(height) / f64::from(cell);
    let mut i_npw = f64::from(width) / f64::from(cell);
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > f64::from(max_tokens) {
        i_nph = (f64::from(max_tokens) / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    // `(int)` of a floor and a ceil: exact on these magnitudes.
    let hs = [i_nph.floor() as i64, i_nph.ceil() as i64];
    let ws = [i_npw.floor() as i64, i_npw.ceil() as i64];
    let target_ar = f64::from(height) / f64::from(width);
    let mut best: Option<(i64, i64, f64)> = None;
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || nph * npw > i64::from(max_tokens) {
                continue;
            }
            let d = (nph as f64 / npw as f64 - target_ar).abs();
            let better = match best {
                None => true,
                Some((bh, bw, bd)) => d < bd || (d == bd && nph * npw > bh * bw),
            };
            if better {
                best = Some((nph, npw, d));
            }
        }
    }
    // No candidate under the cap: round and clamp (`std::lround`, half away
    // from zero, as `f64::round`).
    let (nph, npw) = best.map_or_else(
        || ((i_nph.round() as i64).max(1), (i_npw.round() as i64).max(1)),
        |(h, w, _)| (h, w),
    );
    (npw as u32 * cell, nph as u32 * cell)
}

/// The pixel size an image is stretched to under a token ceiling.
pub fn image_size(cfg: &MuseVisionConfig, width: u32, height: u32, max_tokens: u32) -> (u32, u32) {
    grid_size(width, height, cfg.image_cell(), max_tokens)
}

/// The pixel size a video frame is stretched to.
pub fn video_frame_size(cfg: &MuseVisionConfig, width: u32, height: u32) -> (u32, u32) {
    grid_size(width, height, cfg.video_cell(), cfg.video_pair_tokens)
}

/// Language-model tokens an image of `width × height` becomes.
pub fn image_tokens(cfg: &MuseVisionConfig, width: u32, height: u32, max_tokens: u32) -> usize {
    let (w, h) = image_size(cfg, width, height, max_tokens);
    ((w / cfg.image_cell()) * (h / cfg.image_cell())) as usize
}

/// Language-model tokens one video frame pair of `width × height` becomes.
pub fn pair_tokens(cfg: &MuseVisionConfig, width: u32, height: u32) -> usize {
    let (w, h) = video_frame_size(cfg, width, height);
    ((w / cfg.video_cell()) * (h / cfg.video_cell())) as usize
}

/// Normalize one byte as llama.cpp does, in two fp32 steps:
/// `mtmd_image_f32::from_u8` rescales (`v / 255`), then `normalize` takes
/// `(x - mean) / std`. Fusing them rounds differently.
pub fn normalize(cfg: &MuseVisionConfig, raw: u8, channel: usize) -> f32 {
    (f32::from(raw) / 255.0 - cfg.image_mean[channel]) / cfg.image_std[channel]
}

/// An image or a video frame pair, ready for the encoder.
#[derive(Debug, Clone, PartialEq)]
pub struct PreprocessedMuseImage {
    /// `[frames][grid_h * grid_w][3 * patch * patch]` normalized values.
    /// Patches are in raster order, `p = y * grid_w + x`; inside a patch the
    /// layout is `c * patch² + ky * patch + kx`, a patch conv weight's row
    /// layout, so each frame's embedding is one GEMM.
    pub patches: Vec<f32>,
    /// Patch columns.
    pub grid_w: u32,
    /// Patch rows.
    pub grid_h: u32,
    /// Whether this is a frame pair: two frames, pooled before the shuffle.
    /// An image is one frame, seen by both temporal convolutions.
    pub video: bool,
}

impl PreprocessedMuseImage {
    /// Patches in one frame.
    pub const fn n_patches(&self) -> usize {
        self.grid_w as usize * self.grid_h as usize
    }

    /// Frames held: two for a pair, one for an image.
    pub const fn frames(&self) -> usize {
        if self.video { 2 } else { 1 }
    }

    /// Frame `f`'s patches; an image's frame 1 is its frame 0.
    pub fn frame(&self, f: usize, patch_elems: usize) -> &[f32] {
        let len = self.n_patches() * patch_elems;
        let f = if self.video { f } else { 0 };
        &self.patches[f * len..(f + 1) * len]
    }

    /// Language-model tokens the encoder returns for this input.
    pub fn tokens(&self, cfg: &MuseVisionConfig) -> usize {
        cfg.output_tokens(self.grid_h, self.grid_w, self.video) as usize
    }
}

/// Resize one frame to `tw × th` and cut it into normalized patches,
/// appending to `out` in raster order.
fn patchify(
    cfg: &MuseVisionConfig,
    rgb: &[u8],
    width: u32,
    height: u32,
    tw: u32,
    th: u32,
    out: &mut Vec<f32>,
) {
    let resized = if (tw, th) == (width, height) {
        rgb.to_vec()
    } else {
        resize_pillow(rgb, width, height, tw, th, PillowFilter::Lanczos)
    };
    let patch = cfg.patch_size as usize;
    let (gw, gh) = (tw as usize / patch, th as usize / patch);
    let tw = tw as usize;
    out.reserve(gw * gh * 3 * patch * patch);
    for py in 0..gh {
        for px in 0..gw {
            for c in 0..3 {
                for ky in 0..patch {
                    for kx in 0..patch {
                        let (x, y) = (px * patch + kx, py * patch + ky);
                        out.push(normalize(cfg, resized[(y * tw + x) * 3 + c], c));
                    }
                }
            }
        }
    }
}

fn check_target(width: u32, height: u32, tw: u32, th: u32) -> Result<(), MuseImageError> {
    if width == 0 || height == 0 {
        return Err(MuseImageError::Empty { width, height });
    }
    if tw > MAX_RESIZE_EDGE || th > MAX_RESIZE_EDGE {
        return Err(MuseImageError::TooLarge {
            width: tw,
            height: th,
        });
    }
    Ok(())
}

/// Preprocess an interleaved RGB8 image under a token ceiling.
pub fn preprocess_image(
    cfg: &MuseVisionConfig,
    rgb: &[u8],
    width: u32,
    height: u32,
    max_tokens: u32,
) -> Result<PreprocessedMuseImage, MuseImageError> {
    let (tw, th) = if width == 0 || height == 0 {
        (0, 0)
    } else {
        image_size(cfg, width, height, max_tokens)
    };
    check_target(width, height, tw, th)?;
    let mut patches = Vec::new();
    patchify(cfg, rgb, width, height, tw, th, &mut patches);
    Ok(PreprocessedMuseImage {
        patches,
        grid_w: tw / cfg.patch_size,
        grid_h: th / cfg.patch_size,
        video: false,
    })
}

/// Preprocess two consecutive video frames of one size as a pair.
pub fn preprocess_pair(
    cfg: &MuseVisionConfig,
    first: &[u8],
    second: &[u8],
    width: u32,
    height: u32,
) -> Result<PreprocessedMuseImage, MuseImageError> {
    let (tw, th) = if width == 0 || height == 0 {
        (0, 0)
    } else {
        video_frame_size(cfg, width, height)
    };
    check_target(width, height, tw, th)?;
    let mut patches = Vec::new();
    patchify(cfg, first, width, height, tw, th, &mut patches);
    patchify(cfg, second, width, height, tw, th, &mut patches);
    Ok(PreprocessedMuseImage {
        patches,
        grid_w: tw / cfg.patch_size,
        grid_h: th / cfg.patch_size,
        video: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> MuseVisionConfig {
        MuseVisionConfig::muse_glimmer_1_5()
    }

    #[test]
    fn the_capture_s_cases_size_as_llama_cpp_says() {
        let c = cfg();
        // The sizes `capture_muse_vision` names for its cases.
        assert_eq!(image_size(&c, 64, 48, 1024), (84, 56));
        assert_eq!(image_size(&c, 333, 207, 1024), (308, 196));
        assert_eq!(image_size(&c, 1000, 600, 1024), (980, 588));
        assert_eq!(video_frame_size(&c, 320, 240), (280, 224));
        assert_eq!(video_frame_size(&c, 1280, 720), (1176, 672));
    }

    #[test]
    fn a_large_image_lands_under_its_ceiling() {
        let c = cfg();
        for &(w, h) in &[(3840, 2160), (8000, 500), (500, 8000), (4000, 300)] {
            for max in [20, 1024, 4096] {
                let tokens = image_tokens(&c, w, h, max);
                assert!(
                    tokens <= max as usize && tokens >= 1,
                    "{w}x{h} at {max}: {tokens}"
                );
            }
        }
    }

    #[test]
    fn an_image_no_grid_fits_rounds_past_the_ceiling() {
        // Under 20 tokens the edge would be 0.08 cells: no candidate is at
        // least one, so llama.cpp rounds and clamps, and the strip is
        // 258 tokens however low the ceiling.
        assert_eq!(image_size(&cfg(), 100_000, 30, 20), (258 * 28, 28));
    }

    #[test]
    fn a_pair_is_two_frames_of_one_grid() {
        let c = cfg();
        let a = vec![10u8; 320 * 240 * 3];
        let b = vec![200u8; 320 * 240 * 3];
        let pair = preprocess_pair(&c, &a, &b, 320, 240).expect("a pair");
        let elems = c.patch_elems() as usize;
        assert_eq!((pair.grid_w, pair.grid_h), (20, 16));
        assert_eq!(pair.patches.len(), 2 * 320 * elems);
        assert_ne!(pair.frame(0, elems), pair.frame(1, elems));
        assert_eq!(pair.tokens(&c), 20);
    }
}
