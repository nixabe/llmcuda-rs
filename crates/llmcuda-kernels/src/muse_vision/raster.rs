//! Reference forward pass of the Muse Glimmer 1.5 vision path: image
//! preprocessing, the 50-block windowed ViT, the 2×2 pixel shuffle and the
//! three-layer projector into the language model's residual width
//! (projector type `muse-glimmer-1.5`).
//!
//! Transcribed from llama.cpp at tag b13574 (`f9e6c25`):
//!
//! - preprocessing: `muse_glimmer_grid_size` and
//!   `mtmd_image_preprocessor_muse_glimmer::preprocess`, `img_tool::resize`
//!   and `img_tool::resize_pillow` (`tools/mtmd/mtmd-image.cpp`, itself a
//!   port of Pillow's `libImaging/Resample.c`), and `mtmd_image_f32::from_u8`
//!   / `normalize` (`tools/mtmd/mtmd-impl.h`);
//! - the graph: `mtmd_graph_muse_glimmer::build`
//!   (`tools/mtmd/models/muse-glimmer.cpp`), with `build_vit`,
//!   `build_rope_2d` and `build_inp_temporal_merge`
//!   (`tools/mtmd/mtmd-graph.cpp`);
//! - the host-side graph inputs (window permutation and mask, RoPE
//!   positions, pixel-shuffle gather): `mtmd_subcontext::set_input`, case
//!   `PROJECTOR_TYPE_MUSE_GLIMMER_1_5` (`tools/mtmd/mtmd-subcontext.cpp`);
//! - the ggml CPU operators those nodes run (`ggml/src/ggml-cpu/ops.cpp`:
//!   `ggml_compute_forward_upscale_f32` in its bilinear branch,
//!   `ggml_compute_forward_norm_f32`, `ggml_rope_cache_init` and
//!   `rotate_pairs`; `ggml/src/ggml-cpu/vec.h`: `ggml_gelu_erf_f32`).
//!
//! # Layout
//!
//! Activations are row-major `[rows][channels]` in one flat `Vec<f32>`.
//! Matrices are row-major `[out][in]`, the byte order of the GGUF tensors
//! as stored (ggml `ne0` is the input dimension), so loading dequantizes
//! and never transposes.
//!
//! The tower runs in raster patch order (`t = py * Wp + px`). llama.cpp
//! permutes the rows so that every 32×32 window is contiguous and masks
//! with a block diagonal; LayerNorm, the MLP and the projections are per
//! row, and the RoPE positions move with the rows, so masking "same window"
//! in raster order is the same function. Only fp32 summation order differs.
//!
//! # Precision
//!
//! fp32 throughout from the normalized pixels on, matmuls included, with a
//! fixed summation order ([`dot`]); LayerNorm statistics and the softmax
//! normalizer are summed in f64 as ggml sums them, and the error function
//! is evaluated in f64. llama.cpp departs from this in three places, none
//! of which the model requires: it rounds the pixels and the patch kernel
//! to F16 in `ggml_conv_2d`'s `im2col`, it quantizes activations to Q8_0
//! (CPU) or Q8_1 (GPU) to multiply them by Q8_0 weights, and with flash
//! attention it casts keys and values to F16.
//!
//! The output of [`encode`] is the projector output, `[N][6656]`: the
//! language model applies its weightless embedding RMSNorm to these rows
//! afterwards, as it does to token embeddings; that is not done here.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use llmcuda_gguf::{GgufArray, GgufFile, GgufValue};

use crate::f16::round_through_f16;
use crate::quant::{QK8_0, dequantize_q8_0, dequantize_tensor, quantize_q8_0};

/// The `clip.vision.projector_type` this module implements.
pub const PROJECTOR_TYPE: &str = "muse-glimmer-1.5";

/// Pixel edge of one patch. [`grid_size`] and [`preprocess`] assume it;
/// [`MuseVisionConfig::from_gguf`] rejects a file with another.
pub const PATCH: usize = 14;

/// Patches per edge of one merged output token. Assumed like [`PATCH`].
pub const MERGE: usize = 2;

/// Pixel edge of one merged output token, `PATCH * MERGE`.
pub const CELL: u32 = (PATCH * MERGE) as u32;

/// The output-token cap llama.cpp applies by default
/// (`set_default_max_tokens(32 * 32)`); the model's own limit is 4096.
pub const DEFAULT_MAX_TOKENS: usize = 1024;

/// Hyperparameters of the vision path, read from an mmproj GGUF.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseVisionConfig {
    /// `clip.vision.patch_size`, 14.
    pub patch: usize,
    /// `clip.vision.spatial_merge_size`, 2.
    pub merge: usize,
    /// `clip.vision.embedding_length`, 1536.
    pub width: usize,
    /// `clip.vision.attention.head_count`, 16.
    pub heads: usize,
    /// `clip.vision.block_count`, 50.
    pub layers: usize,
    /// `clip.vision.feed_forward_length`, 8960.
    pub ffn: usize,
    /// `clip.vision.attention.layer_norm_epsilon`, 1e-5, for every
    /// LayerNorm.
    pub eps: f32,
    /// Projector output width, `mm.2.weight` rows: 6656, the language
    /// model's residual width.
    pub out: usize,
    /// Edge of the learned position grid, `sqrt` of the
    /// `v.position_embd.weight` rows: 32.
    pub pos_side: usize,
    /// Edge of an attention window in patches; llama.cpp takes it from the
    /// position grid, so 32.
    pub window: usize,
    /// Every `global_every`-th block (and the last) attends globally, 4.
    /// llama.cpp's `muse_glimmer_sparse_factor`; not in the file.
    pub global_every: usize,
    /// 2D RoPE base, 1e4. llama.cpp's `rope_theta`; not in the file.
    pub rope_theta: f32,
    /// Cap on merged output tokens per image, [`DEFAULT_MAX_TOKENS`].
    pub max_tokens: usize,
}

fn meta_u32(file: &GgufFile, key: &str) -> Result<usize, String> {
    file.get_u32(key)
        .map(|v| v as usize)
        .ok_or_else(|| format!("missing or non-u32 metadata `{key}`"))
}

impl MuseVisionConfig {
    /// Read the configuration of a `muse-glimmer-1.5` mmproj.
    ///
    /// Fails on another projector type, on missing keys, on an image
    /// normalization other than mean 0.5 / std 0.5 (which [`preprocess`]
    /// hardcodes), and on a patch or merge size other than [`PATCH`] and
    /// [`MERGE`] (which [`grid_size`] hardcodes).
    pub fn from_gguf(file: &GgufFile) -> Result<Self, String> {
        match file.get_str("clip.vision.projector_type") {
            Some(PROJECTOR_TYPE) => {}
            other => {
                return Err(format!(
                    "projector type is {other:?}, expected `{PROJECTOR_TYPE}`"
                ));
            }
        }
        let patch = meta_u32(file, "clip.vision.patch_size")?;
        let merge = file
            .get_u32("clip.vision.spatial_merge_size")
            .map_or(2, |v| v as usize);
        if patch != PATCH || merge != MERGE {
            return Err(format!(
                "patch {patch} / merge {merge}; only {PATCH} / {MERGE} are implemented"
            ));
        }
        for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
            match file.get(key) {
                Some(GgufValue::Array(GgufArray::F32(v))) if v == &[0.5, 0.5, 0.5] => {}
                other => return Err(format!("`{key}` is {other:?}, expected [0.5; 3]")),
            }
        }
        let width = meta_u32(file, "clip.vision.embedding_length")?;
        let heads = meta_u32(file, "clip.vision.attention.head_count")?;
        if heads == 0 || !width.is_multiple_of(heads) || !(width / heads).is_multiple_of(4) {
            return Err(format!("width {width} does not split into {heads} heads"));
        }
        let eps = file
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .ok_or("missing `clip.vision.attention.layer_norm_epsilon`")?;
        let pos = file
            .tensor("v.position_embd.weight")
            .ok_or("missing `v.position_embd.weight`")?;
        let rows = pos.dims.get(1).copied().unwrap_or(0) as usize;
        let pos_side = rows.isqrt();
        if pos_side == 0 || pos_side * pos_side != rows {
            return Err(format!("position table has {rows} rows, not a square"));
        }
        let mm2 = file.tensor("mm.2.weight").ok_or("missing `mm.2.weight`")?;
        let out = mm2.dims.get(1).copied().unwrap_or(0) as usize;
        if let Some(dim) = file.get_u32("clip.vision.projection_dim")
            && dim as usize != out
        {
            return Err(format!("projection_dim {dim} but mm.2 has {out} rows"));
        }
        Ok(Self {
            patch,
            merge,
            width,
            heads,
            layers: meta_u32(file, "clip.vision.block_count")?,
            ffn: meta_u32(file, "clip.vision.feed_forward_length")?,
            eps,
            out,
            pos_side,
            window: pos_side,
            global_every: 4,
            rope_theta: 1e4,
            max_tokens: DEFAULT_MAX_TOKENS,
        })
    }

    /// Channels per attention head, 96.
    pub fn head_dim(&self) -> usize {
        self.width / self.heads
    }

    /// Whether block `layer` attends over the whole image rather than
    /// within its window: every `global_every`-th block and the last.
    pub fn is_global(&self, layer: usize) -> bool {
        layer + 1 == self.layers || (layer + 1).is_multiple_of(self.global_every)
    }

    /// Values in one patch, `3 * patch * patch`.
    pub fn patch_len(&self) -> usize {
        3 * self.patch * self.patch
    }
}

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

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

/// One block's weights, fp32, matrices `[out][in]`.
#[derive(Debug, Clone)]
pub struct MuseVisionLayerWeights {
    /// `v.blk.N.ln1.weight`, `[width]`.
    pub ln1_w: Vec<f32>,
    /// `v.blk.N.ln1.bias`.
    pub ln1_b: Vec<f32>,
    /// `v.blk.N.attn_q.weight`, `[width][width]`, in the interleaved
    /// (NORM) RoPE layout the converter writes.
    pub q_w: Vec<f32>,
    /// `v.blk.N.attn_q.bias`.
    pub q_b: Vec<f32>,
    /// `v.blk.N.attn_k.weight`, like `q_w`.
    pub k_w: Vec<f32>,
    /// `v.blk.N.attn_k.bias`.
    pub k_b: Vec<f32>,
    /// `v.blk.N.attn_v.weight`, `[width][width]`.
    pub v_w: Vec<f32>,
    /// `v.blk.N.attn_v.bias`.
    pub v_b: Vec<f32>,
    /// `v.blk.N.attn_out.weight`, `[width][width]`.
    pub o_w: Vec<f32>,
    /// `v.blk.N.attn_out.bias`.
    pub o_b: Vec<f32>,
    /// `v.blk.N.ln2.weight`.
    pub ln2_w: Vec<f32>,
    /// `v.blk.N.ln2.bias`.
    pub ln2_b: Vec<f32>,
    /// `v.blk.N.ffn_up.weight`, `[ffn][width]`.
    pub up_w: Vec<f32>,
    /// `v.blk.N.ffn_up.bias`, `[ffn]`.
    pub up_b: Vec<f32>,
    /// `v.blk.N.ffn_down.weight`, `[width][ffn]`.
    pub down_w: Vec<f32>,
    /// `v.blk.N.ffn_down.bias`.
    pub down_b: Vec<f32>,
}

/// The whole vision path's weights, dequantized to fp32.
#[derive(Debug, Clone)]
pub struct MuseVisionWeights {
    /// `v.patch_embd.weight`, `[width][3 * patch * patch]` in `(c, ky, kx)`
    /// order: the kernel of temporal frame 0. No bias.
    pub patch0: Vec<f32>,
    /// `v.patch_embd.weight.1`, the kernel of temporal frame 1. A still
    /// image is fed to both.
    pub patch1: Vec<f32>,
    /// `v.position_embd.weight`, `[pos_side * pos_side][width]`, row
    /// `gy * pos_side + gx`.
    pub pos: Vec<f32>,
    /// `v.pre_ln.weight`.
    pub pre_ln_w: Vec<f32>,
    /// `v.pre_ln.bias`.
    pub pre_ln_b: Vec<f32>,
    /// `v.post_ln.weight`.
    pub post_ln_w: Vec<f32>,
    /// `v.post_ln.bias`.
    pub post_ln_b: Vec<f32>,
    /// The blocks, in order.
    pub layers: Vec<MuseVisionLayerWeights>,
    /// `mm.0.weight`, `[mm_hidden][4 * width]`. No bias.
    pub mm0: Vec<f32>,
    /// `mm.1.weight`, `[mm_hidden][mm_hidden]`. No bias.
    pub mm1: Vec<f32>,
    /// `mm.2.weight`, `[out][mm_hidden]`. No bias.
    pub mm2: Vec<f32>,
    /// Inner width of the projector, `mm.0.weight` rows: 4096.
    pub mm_hidden: usize,
}

impl MuseVisionWeights {
    /// Dequantize every tensor of a `muse-glimmer-1.5` mmproj to fp32, in
    /// parallel. About 1.9 billion values (7.6 GB).
    ///
    /// Every tensor is checked against the shape `cfg` implies, and the
    /// file may hold no tensor the reference would ignore (a patch bias,
    /// projector biases, ...): llama.cpp's graph would use it.
    pub fn load(file: &GgufFile, cfg: &MuseVisionConfig) -> Result<Self, String> {
        let (c, p, f) = (cfg.width as u64, cfg.patch as u64, cfg.ffn as u64);
        let side = cfg.pos_side as u64;
        let merged = c * (cfg.merge * cfg.merge) as u64;
        let mm_hidden = file
            .tensor("mm.0.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or("missing `mm.0.weight`")?;
        let mut jobs: Vec<(String, Vec<u64>)> = vec![
            ("v.patch_embd.weight".into(), vec![p, p, 3, c]),
            ("v.patch_embd.weight.1".into(), vec![p, p, 3, c]),
            ("v.position_embd.weight".into(), vec![c, side * side]),
            ("v.pre_ln.weight".into(), vec![c]),
            ("v.pre_ln.bias".into(), vec![c]),
            ("v.post_ln.weight".into(), vec![c]),
            ("v.post_ln.bias".into(), vec![c]),
            ("mm.0.weight".into(), vec![merged, mm_hidden]),
            ("mm.1.weight".into(), vec![mm_hidden, mm_hidden]),
            ("mm.2.weight".into(), vec![mm_hidden, cfg.out as u64]),
        ];
        const LAYER: [&str; 16] = [
            "ln1.weight",
            "ln1.bias",
            "attn_q.weight",
            "attn_q.bias",
            "attn_k.weight",
            "attn_k.bias",
            "attn_v.weight",
            "attn_v.bias",
            "attn_out.weight",
            "attn_out.bias",
            "ln2.weight",
            "ln2.bias",
            "ffn_up.weight",
            "ffn_up.bias",
            "ffn_down.weight",
            "ffn_down.bias",
        ];
        for il in 0..cfg.layers {
            for name in LAYER {
                let dims = match name {
                    "ffn_up.weight" => vec![c, f],
                    "ffn_up.bias" => vec![f],
                    "ffn_down.weight" => vec![f, c],
                    n if n.ends_with(".weight") && n.starts_with("attn_") => vec![c, c],
                    _ => vec![c],
                };
                jobs.push((format!("v.blk.{il}.{name}"), dims));
            }
        }

        let mut problems = Vec::new();
        for (name, dims) in &jobs {
            match file.tensor(name) {
                None => problems.push(format!("missing `{name}`")),
                Some(t) if &t.dims != dims => {
                    problems.push(format!("`{name}` has dims {:?}, expected {dims:?}", t.dims));
                }
                Some(_) => {}
            }
        }
        let claimed: std::collections::HashSet<&str> =
            jobs.iter().map(|(n, _)| n.as_str()).collect();
        for t in file.tensors() {
            if !claimed.contains(t.name.as_str()) {
                problems.push(format!("unexpected tensor `{}`", t.name));
            }
        }
        if !problems.is_empty() {
            return Err(problems.join("; "));
        }

        // Largest first, for balance; a shared cursor hands them out.
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(file.tensor(&jobs[i].0).map_or(0, |t| t.n_bytes)));
        let slots: Vec<OnceLock<Result<Vec<f32>, String>>> =
            (0..jobs.len()).map(|_| OnceLock::new()).collect();
        let cursor = AtomicUsize::new(0);
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    loop {
                        let k = cursor.fetch_add(1, Ordering::Relaxed);
                        let Some(&i) = order.get(k) else { break };
                        let name = &jobs[i].0;
                        let result = match (file.tensor(name), file.tensor_bytes(name)) {
                            (Some(info), Some(bytes)) => dequantize_tensor(info.ggml_type, bytes)
                                .map_err(|e| format!("`{name}`: {e}")),
                            _ => Err(format!("`{name}` has no readable data")),
                        };
                        let _ = slots[i].set(result);
                    }
                });
            }
        });
        let mut values = slots
            .into_iter()
            .map(|s| s.into_inner().expect("every job ran"))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter();
        let mut next = || values.next().expect("one value per job");
        let patch0 = next();
        let patch1 = next();
        let pos = next();
        let pre_ln_w = next();
        let pre_ln_b = next();
        let post_ln_w = next();
        let post_ln_b = next();
        let mm0 = next();
        let mm1 = next();
        let mm2 = next();
        let layers = (0..cfg.layers)
            .map(|_| MuseVisionLayerWeights {
                ln1_w: next(),
                ln1_b: next(),
                q_w: next(),
                q_b: next(),
                k_w: next(),
                k_b: next(),
                v_w: next(),
                v_b: next(),
                o_w: next(),
                o_b: next(),
                ln2_w: next(),
                ln2_b: next(),
                up_w: next(),
                up_b: next(),
                down_w: next(),
                down_b: next(),
            })
            .collect();
        Ok(Self {
            patch0,
            patch1,
            pos,
            pre_ln_w,
            pre_ln_b,
            post_ln_w,
            post_ln_b,
            layers,
            mm0,
            mm1,
            mm2,
            mm_hidden: mm_hidden as usize,
        })
    }
}

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

/// `sum_i a[i] * b[i]` in fp32 with a fixed order: eight interleaved
/// partial sums over the leading multiple of eight elements, combined
/// pairwise, plus the remaining elements in order. The same on every
/// machine and at every thread count; not ggml's order.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot of unequal lengths");
    let mut lanes = [0.0f32; 8];
    let (ab, at) = a.as_chunks::<8>();
    let (bb, bt) = b.as_chunks::<8>();
    for (x, y) in ab.iter().zip(bb) {
        for l in 0..8 {
            lanes[l] += x[l] * y[l];
        }
    }
    combine(&lanes, at, bt)
}

fn combine(l: &[f32; 8], at: &[f32], bt: &[f32]) -> f32 {
    let tail: f32 = at.iter().zip(bt).map(|(x, y)| x * y).sum();
    (((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7]))) + tail
}

/// Four [`dot`]s against one shared `x`, bit-identical to four calls.
fn dot4(w: [&[f32]; 4], x: &[f32]) -> [f32; 4] {
    let mut acc = [[0.0f32; 8]; 4];
    let (xb, xt) = x.as_chunks::<8>();
    let wb = w.map(|r| r.as_chunks::<8>().0);
    for (i, xc) in xb.iter().enumerate() {
        for (a, wr) in acc.iter_mut().zip(&wb) {
            let wc = &wr[i];
            for l in 0..8 {
                a[l] += wc[l] * xc[l];
            }
        }
    }
    let mut out = [0.0f32; 4];
    for k in 0..4 {
        out[k] = combine(&acc[k], &w[k][xb.len() * 8..], xt);
    }
    out
}

/// Fill `rows` rows of `width` values, each from its own index, on every
/// available thread. Rows are independent, so the result does not depend
/// on the thread count.
fn par_rows(rows: usize, width: usize, fill: impl Fn(usize, &mut [f32]) + Sync) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * width];
    if out.is_empty() {
        return out;
    }
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let per = rows.div_ceil(threads).max(1);
    let fill = &fill;
    std::thread::scope(|scope| {
        for (chunk, block) in out.chunks_mut(per * width).enumerate() {
            scope.spawn(move || {
                for (i, row) in block.chunks_mut(width).enumerate() {
                    fill(chunk * per + i, row);
                }
            });
        }
    });
    out
}

/// `y = W x + b` for every `n_in`-wide row of `x`; `w` is `[out][in]`.
/// Returns `[rows][out]`. Each output is one [`dot`].
///
/// Parallel over blocks of output columns, so each thread streams its
/// part of `W` once per 64 rows of `x`.
pub fn linear(x: &[f32], n_in: usize, w: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    assert!(n_in > 0, "empty input width");
    assert!(
        x.len().is_multiple_of(n_in) && w.len().is_multiple_of(n_in),
        "operand sizes do not divide by the input width"
    );
    let rows = x.len() / n_in;
    let n_out = w.len() / n_in;
    if let Some(b) = bias {
        assert_eq!(b.len(), n_out, "bias length");
    }
    if rows == 0 || n_out == 0 {
        return vec![0.0; rows * n_out];
    }
    const ROW_BLOCK: usize = 64;
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    // Column blocks, a multiple of four, about four per thread.
    let cols = n_out.div_ceil(threads * 4).next_multiple_of(4).max(4);
    let n_blocks = n_out.div_ceil(cols);
    let parts: Vec<OnceLock<Vec<f32>>> = (0..n_blocks).map(|_| OnceLock::new()).collect();
    let cursor = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads.min(n_blocks) {
            s.spawn(|| {
                loop {
                    let blk = cursor.fetch_add(1, Ordering::Relaxed);
                    if blk >= n_blocks {
                        break;
                    }
                    let c0 = blk * cols;
                    let c1 = (c0 + cols).min(n_out);
                    let nc = c1 - c0;
                    let mut part = vec![0.0f32; rows * nc];
                    let wrow = |o: usize| &w[o * n_in..(o + 1) * n_in];
                    for r0 in (0..rows).step_by(ROW_BLOCK) {
                        let r1 = (r0 + ROW_BLOCK).min(rows);
                        let mut o = c0;
                        while o + 4 <= c1 {
                            let ws = [wrow(o), wrow(o + 1), wrow(o + 2), wrow(o + 3)];
                            for r in r0..r1 {
                                let y = dot4(ws, &x[r * n_in..(r + 1) * n_in]);
                                part[r * nc + o - c0..][..4].copy_from_slice(&y);
                            }
                            o += 4;
                        }
                        for o in o..c1 {
                            for r in r0..r1 {
                                part[r * nc + o - c0] = dot(wrow(o), &x[r * n_in..(r + 1) * n_in]);
                            }
                        }
                    }
                    let _ = parts[blk].set(part);
                }
            });
        }
    });
    let mut out = vec![0.0f32; rows * n_out];
    for (blk, part) in parts.into_iter().enumerate() {
        let part = part.into_inner().expect("every block ran");
        let c0 = blk * cols;
        let nc = part.len() / rows;
        for r in 0..rows {
            out[r * n_out + c0..][..nc].copy_from_slice(&part[r * nc..][..nc]);
        }
    }
    if let Some(b) = bias {
        for row in out.chunks_exact_mut(n_out) {
            for (y, &b) in row.iter_mut().zip(b) {
                *y += b;
            }
        }
    }
    out
}

/// LayerNorm over each of `rows` rows of `n`: `ggml_norm` (mean and
/// biased variance summed in f64, `eps` inside the square root, the
/// centred values scaled in fp32), then `* w`, then `+ b`, as three fp32
/// operations like the graph's.
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], rows: usize, n: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), rows * n, "LayerNorm input size");
    assert!(w.len() == n && b.len() == n, "LayerNorm parameter size");
    par_rows(rows, n, |r, y| {
        let row = &x[r * n..(r + 1) * n];
        let sum: f64 = row.iter().map(|&v| f64::from(v)).sum();
        let mean = (sum / n as f64) as f32;
        let mut sum2 = 0.0f64;
        for (y, &v) in y.iter_mut().zip(row) {
            let d = v - mean;
            *y = d;
            sum2 += f64::from(d * d);
        }
        let variance = (sum2 / n as f64) as f32;
        let scale = 1.0 / (variance + eps).sqrt();
        for ((y, &w), &b) in y.iter_mut().zip(w).zip(b) {
            *y = *y * scale * w + b;
        }
    })
}

/// The error function, f64.
pub fn erf(x: f64) -> f64 {
    crate::inkling_vision::erf(x)
}

/// The exact GELU, `x/2 * (1 + erf(x / sqrt(2)))`: ggml's `GELU_ERF`, not
/// the tanh approximation. Evaluated in f64 and rounded once.
pub fn gelu_erf(x: f32) -> f32 {
    crate::inkling_vision::gelu_erf(x)
}

fn gelu_erf_all(x: &mut [f32]) {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let per = x.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for chunk in x.chunks_mut(per) {
            s.spawn(move || {
                for v in chunk {
                    *v = gelu_erf(*v);
                }
            });
        }
    });
}

// ---------------------------------------------------------------------------
// Stages
// ---------------------------------------------------------------------------

/// Patch embedding (spec §2): the still image through both temporal
/// slices of the kt = 2 Conv3d, `conv(W0, img) + conv(W1, img)`, each a
/// bias-free GEMM over [`patches`] and the two summed in fp32 — the
/// `n_batch == 1` branch of `build_inp_temporal_merge`. Returns
/// `[n][width]`, raster order.
pub fn patch_embed(patches: &[f32], patch0: &[f32], patch1: &[f32], patch_len: usize) -> Vec<f32> {
    let a = linear(patches, patch_len, patch0, None);
    let b = linear(patches, patch_len, patch1, None);
    a.iter().zip(&b).map(|(a, b)| a + b).collect()
}

/// The learned `side × side` position table (spec §3.1) resized to the
/// `wp × hp` patch grid, `[hp * wp][width]` in raster order.
///
/// Bilinear, half-pixel centres, edges clamped, no antialiasing, in fp32
/// and ggml's operation order (`ggml_compute_forward_upscale_f32`,
/// `GGML_SCALE_MODE_BILINEAR`): per axis `sf = out / in`,
/// `s = (i + 0.5) / sf - 0.5`. llama.cpp always runs it; at
/// `side × side` it is the identity.
pub fn position_embed(table: &[f32], wp: usize, hp: usize, width: usize) -> Vec<f32> {
    assert!(width > 0 && table.len().is_multiple_of(width));
    let rows = table.len() / width;
    let side = rows.isqrt();
    assert_eq!(side * side, rows, "position table is not square");
    let axis = |i: usize, out: usize| {
        let sf = out as f32 / side as f32;
        let s = (i as f32 + 0.5) / sf - 0.5;
        let last = side as i64 - 1;
        let i0 = s.floor() as i64;
        let (i0, i1) = (i0.clamp(0, last), (i0 + 1).clamp(0, last));
        let d = (s - i0 as f32).clamp(0.0, 1.0);
        (i0 as usize, i1 as usize, d)
    };
    let at = |gy: usize, gx: usize| &table[(gy * side + gx) * width..][..width];
    let mut out = Vec::with_capacity(wp * hp * width);
    for y in 0..hp {
        let (y0, y1, dy) = axis(y, hp);
        for x in 0..wp {
            let (x0, x1, dx) = axis(x, wp);
            let (a, b, c, d) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
            for ch in 0..width {
                out.push(
                    a[ch] * (1.0 - dx) * (1.0 - dy)
                        + b[ch] * dx * (1.0 - dy)
                        + c[ch] * (1.0 - dx) * dy
                        + d[ch] * dx * dy,
                );
            }
        }
    }
    out
}

/// 2D rotary embedding of `[wp * hp][heads * head_dim]` queries or keys
/// in place (spec §3.2). Row `t` sits at the one-indexed position
/// `(t % wp + 1, t / wp + 1)`.
///
/// Per head, dims `[0, head_dim / 2)` rotate by the x position and
/// `[head_dim / 2, head_dim)` by the y position, each half in ggml's NORM
/// pairing of adjacent dims `(2j, 2j + 1)`:
/// `x0' = x0 cos - x1 sin`, `x1' = x0 sin + x1 cos`, angle
/// `pos * theta^(-2j / (head_dim / 2))`. As `ggml_rope_cache_init` builds
/// it: fp32, `theta_scale = powf(theta, -2 / n_dims)`, the angle
/// multiplied by it once per pair.
pub fn rope_2d(x: &mut [f32], wp: usize, hp: usize, heads: usize, head_dim: usize, theta: f32) {
    let width = heads * head_dim;
    assert_eq!(x.len(), wp * hp * width, "RoPE input size");
    assert!(
        head_dim.is_multiple_of(4),
        "head must split into two halves of pairs"
    );
    let n_dims = head_dim / 2;
    let pairs = n_dims / 2;
    let theta_scale = theta.powf(-2.0 / n_dims as f32);
    let table = |len: usize| -> Vec<Vec<(f32, f32)>> {
        (1..=len)
            .map(|p| {
                let mut th = p as f32;
                (0..pairs)
                    .map(|_| {
                        let cs = (th.cos(), th.sin());
                        th *= theta_scale;
                        cs
                    })
                    .collect()
            })
            .collect()
    };
    let (tx, ty) = (table(wp), table(hp));
    for (t, row) in x.chunks_exact_mut(width).enumerate() {
        let (cx, cy) = (&tx[t % wp], &ty[t / wp]);
        for head in row.chunks_exact_mut(head_dim) {
            for (offset, cs) in [(0, cx), (n_dims, cy)] {
                for (j, &(cos, sin)) in cs.iter().enumerate() {
                    let at = offset + 2 * j;
                    let (x0, x1) = (head[at], head[at + 1]);
                    head[at] = x0 * cos - x1 * sin;
                    head[at + 1] = x0 * sin + x1 * cos;
                }
            }
        }
    }
}

/// The attention window of raster patch `t` on a `wp`-wide grid, numbered
/// in raster order over `window × window` windows anchored at (0, 0):
/// `(y / window) * ceil(wp / window) + x / window`. Edge windows are
/// partial.
pub fn window_of(t: usize, wp: usize, window: usize) -> usize {
    let (x, y) = (t % wp, t / wp);
    (y / window) * wp.div_ceil(window) + x / window
}

/// Bidirectional multi-head attention, `softmax(Q K^T / sqrt(head_dim)) V`
/// per head, over `[n][heads * head_dim]` rows in raster order on a
/// `wp`-wide grid. With `window = Some(w)` a query sees only keys in its
/// own [`window_of`] (the block-diagonal mask of the windowed blocks);
/// with `None` it sees every key (the global blocks).
///
/// Returns `[n][heads * head_dim]` before the output projection. Scores
/// and the weighted sum are fp32; the normalizer is summed in f64, as
/// `ggml_soft_max` sums it.
pub fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    head_dim: usize,
    wp: usize,
    window: Option<usize>,
) -> Vec<f32> {
    let width = heads * head_dim;
    let n = q.len() / width;
    assert!(q.len() == n * width && k.len() == q.len() && v.len() == q.len());
    let scale = 1.0 / (head_dim as f32).sqrt();
    let win: Vec<usize> = (0..n)
        .map(|t| window.map_or(0, |w| window_of(t, wp, w)))
        .collect();
    par_rows(n, width, |i, out| {
        let keys: Vec<usize> = (0..n).filter(|&j| win[j] == win[i]).collect();
        let mut probs = vec![0.0f32; keys.len()];
        for h in 0..heads {
            let span = h * head_dim..(h + 1) * head_dim;
            let qh = &q[i * width..][span.clone()];
            for (p, &j) in probs.iter_mut().zip(&keys) {
                *p = dot(qh, &k[j * width..][span.clone()]) * scale;
            }
            let max = probs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.0f64;
            for p in probs.iter_mut() {
                *p = (*p - max).exp();
                total += f64::from(*p);
            }
            let inv = (1.0 / total) as f32;
            let o = &mut out[span.clone()];
            for (&p, &j) in probs.iter().zip(&keys) {
                let weight = p * inv;
                for (o, &val) in o.iter_mut().zip(&v[j * width..][span.clone()]) {
                    *o += weight * val;
                }
            }
        }
    })
}

/// Which arithmetic [`encode_with`] reproduces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseVisionNumerics {
    /// fp32 from the normalized pixels on, on the dequantized weights: the
    /// graph with no rounding step of its own.
    Fp32,
    /// llama.cpp's CPU backend running a Q8_0 mmproj with flash attention
    /// on (its default): the pixels and the patch kernels rounded to F16
    /// (`ggml_conv_2d` builds an F16 `im2col` and the CPU multiplies it in
    /// F16), every activation entering a Q8_0 matmul quantized to Q8_0 in
    /// blocks of 32 (the CPU's `vec_dot_type` for Q8_0), and the rotated
    /// keys and the values rounded to F16 (`build_attn` casts them for
    /// `ggml_flash_attn_ext`; the tiled CPU kernel keeps Q in f32).
    ///
    /// Only meaningful for an mmproj whose matrices are all Q8_0. Each
    /// rounding is emulated by a round trip; ggml's summation order is not.
    LlamaCppQ8Cpu,
}

impl MuseVisionNumerics {
    /// The activation `x` as the matmul against a Q8_0 weight sees it.
    fn matmul_input(self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::Fp32 => x.to_vec(),
            Self::LlamaCppQ8Cpu => round_q8_0(x),
        }
    }

    /// A key or value as flash attention stores it.
    fn kv(self, x: Vec<f32>) -> Vec<f32> {
        match self {
            Self::Fp32 => x,
            Self::LlamaCppQ8Cpu => x.into_iter().map(round_through_f16).collect(),
        }
    }

    /// A patch-embedding operand (pixels or kernel) as `ggml_conv_2d` sees it.
    fn conv(self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::Fp32 => x.to_vec(),
            Self::LlamaCppQ8Cpu => x.iter().map(|&v| round_through_f16(v)).collect(),
        }
    }
}

/// `x` quantized to Q8_0 in blocks of 32 and dequantized again.
///
/// # Panics
///
/// If the length is not a multiple of 32.
pub fn round_q8_0(x: &[f32]) -> Vec<f32> {
    assert!(x.len().is_multiple_of(QK8_0), "Q8_0 rows are whole blocks");
    let mut out = x.to_vec();
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let per = (x.len() / QK8_0).div_ceil(threads).max(1) * QK8_0;
    std::thread::scope(|s| {
        for chunk in out.chunks_mut(per) {
            s.spawn(move || {
                for b in chunk.as_chunks_mut::<QK8_0>().0 {
                    *b = dequantize_q8_0(&quantize_q8_0(b));
                }
            });
        }
    });
    out
}

/// One block over `[wp * hp][width]` in raster order (spec §4.1):
/// pre-LN attention with biased Q/K/V, 2D RoPE on Q and K, the window mask
/// unless `global`, the output projection and a residual; then a pre-LN
/// erf-GELU MLP (`up`, GELU, `down`, both biased) and a residual. fp32
/// ([`MuseVisionNumerics::Fp32`]).
pub fn block(
    x: &[f32],
    layer: &MuseVisionLayerWeights,
    wp: usize,
    hp: usize,
    cfg: &MuseVisionConfig,
    global: bool,
) -> Vec<f32> {
    block_with(x, layer, wp, hp, cfg, global, MuseVisionNumerics::Fp32)
}

/// [`block`] under the given numerics.
pub fn block_with(
    x: &[f32],
    layer: &MuseVisionLayerWeights,
    wp: usize,
    hp: usize,
    cfg: &MuseVisionConfig,
    global: bool,
    numerics: MuseVisionNumerics,
) -> Vec<f32> {
    let (c, n) = (cfg.width, wp * hp);
    assert_eq!(x.len(), n * c, "block input size");
    let h = layer_norm(x, &layer.ln1_w, &layer.ln1_b, n, c, cfg.eps);
    let h = numerics.matmul_input(&h);
    let mut q = linear(&h, c, &layer.q_w, Some(&layer.q_b));
    let mut k = linear(&h, c, &layer.k_w, Some(&layer.k_b));
    let v = linear(&h, c, &layer.v_w, Some(&layer.v_b));
    rope_2d(&mut q, wp, hp, cfg.heads, cfg.head_dim(), cfg.rope_theta);
    rope_2d(&mut k, wp, hp, cfg.heads, cfg.head_dim(), cfg.rope_theta);
    let (k, v) = (numerics.kv(k), numerics.kv(v));
    let window = (!global).then_some(cfg.window);
    let a = attention(&q, &k, &v, cfg.heads, cfg.head_dim(), wp, window);
    let a = linear(&numerics.matmul_input(&a), c, &layer.o_w, Some(&layer.o_b));
    let x: Vec<f32> = x.iter().zip(&a).map(|(x, a)| x + a).collect();
    let h = layer_norm(&x, &layer.ln2_w, &layer.ln2_b, n, c, cfg.eps);
    let h = numerics.matmul_input(&h);
    let mut up = linear(&h, c, &layer.up_w, Some(&layer.up_b));
    gelu_erf_all(&mut up);
    let up = numerics.matmul_input(&up);
    let down = linear(&up, cfg.ffn, &layer.down_w, Some(&layer.down_b));
    x.iter().zip(&down).map(|(x, d)| x + d).collect()
}

/// The 2×2 pixel shuffle (spec §5.2): `[wp * hp][width]` raster rows to
/// `[(wp / 2) * (hp / 2)][4 * width]`, output `o = oy * (wp / 2) + ox`,
/// channel-major interleaved: `row[c * 4 + ry * 2 + rx]` is channel `c`
/// of patch `(2 ox + rx, 2 oy + ry)`.
pub fn merge(x: &[f32], wp: usize, hp: usize, width: usize) -> Vec<f32> {
    assert_eq!(x.len(), wp * hp * width, "merge input size");
    assert!(
        wp.is_multiple_of(MERGE) && hp.is_multiple_of(MERGE),
        "grid is not a multiple of the merge"
    );
    let s = MERGE * MERGE;
    let mut out = vec![0.0f32; x.len()];
    for oy in 0..hp / MERGE {
        for ox in 0..wp / MERGE {
            let o = oy * (wp / MERGE) + ox;
            let row = &mut out[o * s * width..][..s * width];
            for ry in 0..MERGE {
                for rx in 0..MERGE {
                    let t = (oy * MERGE + ry) * wp + ox * MERGE + rx;
                    let src = &x[t * width..][..width];
                    for (ch, &val) in src.iter().enumerate() {
                        row[ch * s + ry * MERGE + rx] = val;
                    }
                }
            }
        }
    }
    out
}

/// The projector (spec §5.3) over merged rows `[N][4 * width]`: `mm.0`,
/// erf-GELU, `mm.1`, erf-GELU, `mm.2`, no biases, no norms. Returns
/// `[N][out]`. fp32.
pub fn project(rows: &[f32], w: &MuseVisionWeights) -> Vec<f32> {
    project_with(rows, w, MuseVisionNumerics::Fp32)
}

/// [`project`] under the given numerics.
pub fn project_with(rows: &[f32], w: &MuseVisionWeights, numerics: MuseVisionNumerics) -> Vec<f32> {
    let merged = w.mm0.len() / w.mm_hidden;
    let mut y = linear(&numerics.matmul_input(rows), merged, &w.mm0, None);
    gelu_erf_all(&mut y);
    let mut y = linear(&numerics.matmul_input(&y), w.mm_hidden, &w.mm1, None);
    gelu_erf_all(&mut y);
    linear(&numerics.matmul_input(&y), w.mm_hidden, &w.mm2, None)
}

/// Names an intermediate of [`encode_with`] and its value,
/// `[rows][channels]`.
pub type MuseVisionTap<'a> = &'a mut dyn FnMut(&str, &[f32]);

/// Encode one preprocessed image: `[N][out]`, `N = (Wp / 2) * (Hp / 2)`
/// rows in raster order over the merged grid — the projector output, before
/// the language model's weightless embedding RMSNorm. fp32
/// ([`MuseVisionNumerics::Fp32`]).
pub fn encode(pre: &MusePreprocessed, w: &MuseVisionWeights, cfg: &MuseVisionConfig) -> Vec<f32> {
    encode_with(pre, w, cfg, MuseVisionNumerics::Fp32, &mut |_, _| {})
}

/// [`encode`] under the given numerics, reporting intermediates to `tap`
/// (all in raster order): `patch_embd`, `after_posemb` (llama.cpp's name),
/// `pre_ln`, `layer_out-N` per block, `post_ln`, `encoder_out` (merged) and
/// `projected`.
pub fn encode_with(
    pre: &MusePreprocessed,
    w: &MuseVisionWeights,
    cfg: &MuseVisionConfig,
    numerics: MuseVisionNumerics,
    tap: MuseVisionTap<'_>,
) -> Vec<f32> {
    let (wp, hp) = pre.grid(cfg.patch);
    let (c, n) = (cfg.width, wp * hp);
    let p = numerics.conv(&patches(pre, cfg.patch));
    let x = patch_embed(
        &p,
        &numerics.conv(&w.patch0),
        &numerics.conv(&w.patch1),
        cfg.patch_len(),
    );
    tap("patch_embd", &x);
    let pos = position_embed(&w.pos, wp, hp, c);
    let x: Vec<f32> = x.iter().zip(&pos).map(|(a, b)| a + b).collect();
    tap("after_posemb", &x);
    let mut x = layer_norm(&x, &w.pre_ln_w, &w.pre_ln_b, n, c, cfg.eps);
    tap("pre_ln", &x);
    for (il, layer) in w.layers.iter().enumerate() {
        x = block_with(&x, layer, wp, hp, cfg, cfg.is_global(il), numerics);
        tap(&format!("layer_out-{il}"), &x);
    }
    let x = layer_norm(&x, &w.post_ln_w, &w.post_ln_b, n, c, cfg.eps);
    tap("post_ln", &x);
    let rows = merge(&x, wp, hp, c);
    tap("encoder_out", &rows);
    let y = project_with(&rows, w, numerics);
    tap("projected", &y);
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The byte generator of the Pillow cases: a 64-bit LCG, top byte, per
    /// channel in raster order; `smooth` adds it (±16) to a gradient.
    fn gen_image(w: u32, h: u32, seed: u64, smooth: bool) -> Vec<u8> {
        let mut s = seed;
        let mut out = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3u32 {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let r = (s >> 56) as u32;
                    let v = if smooth {
                        let base =
                            (x * 255 / (w - 1).max(1) + y * 97 / (h - 1).max(1) + c * 60) % 256;
                        (base + r % 32 + 256 - 16) % 256
                    } else {
                        r
                    };
                    out.push(v as u8);
                }
            }
        }
        out
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    /// `(w, h, tw, th, seed, smooth, FNV-1a of Pillow's output)`, produced
    /// by Pillow 12.3 `Image.frombytes("RGB", (w, h), src).resize((tw,
    /// th), Image.LANCZOS)` over [`gen_image`]'s bytes.
    const PILLOW_CASES: [(u32, u32, u32, u32, u64, bool, u64); 8] = [
        (37, 23, 50, 31, 1, false, 0x0ecf1b2b1c381649),
        (64, 48, 20, 13, 2, true, 0xf18ab698a3af3a3d),
        (45, 30, 45, 17, 3, false, 0xcc3b9b9076cb7289),
        (30, 40, 71, 40, 4, true, 0xd6e79f52b901f559),
        (100, 7, 28, 28, 5, false, 0xd8440c3e9604cc1a),
        (470, 170, 476, 168, 6, true, 0x3e3a49d41978dffe),
        (300, 200, 28, 56, 7, true, 0x62681aac3359ee4d),
        (5, 4, 3, 2, 8, false, 0x7e73afb4d4998784),
    ];

    #[test]
    fn lanczos_matches_pillow() {
        for (w, h, tw, th, seed, smooth, want) in PILLOW_CASES {
            let out = resize_lanczos(&gen_image(w, h, seed, smooth), w, h, tw, th);
            assert_eq!(out.len(), (tw * th * 3) as usize);
            assert_eq!(fnv1a(&out), want, "{w}x{h} -> {tw}x{th}");
        }
        // The smallest case in full, as Pillow printed it.
        assert_eq!(
            resize_lanczos(&gen_image(5, 4, 8, false), 5, 4, 3, 2),
            [
                128, 165, 146, 148, 85, 114, 161, 113, 178, 110, 224, 190, 136, 114, 107, 138, 143,
                85
            ]
        );
        let flat = vec![77u8; 9 * 4 * 3];
        assert_eq!(resize_lanczos(&flat, 9, 4, 9, 4), flat);
        assert_eq!(resize_lanczos(&flat, 9, 4, 30, 2), vec![77u8; 30 * 2 * 3]);
    }

    #[test]
    fn grid_size_worked_examples() {
        // Spec §1.2: capped at 1024 cells, 24 x 42 cells.
        assert_eq!(grid_size(1920, 1080, 1024), (1176, 672));
        // 3.57 cells a side: 3x3 and 4x4 tie at d = 0, more tokens wins.
        assert_eq!(grid_size(100, 100, 1024), (112, 112));
        // The golden image: 16.8 x 6.1 cells, 17 x 6 is the closest ratio.
        assert_eq!(grid_size(470, 170, 1024), (476, 168));
        // Exact multiples are kept.
        assert_eq!(grid_size(476, 168, 1024), (476, 168));
        // Tiny: one cell.
        assert_eq!(grid_size(10, 10, 1024), (28, 28));
        // Nothing fits under a zero cap: the rounded fallback, clamped to 1.
        assert_eq!(grid_size(84, 84, 0), (28, 28));
        let (w, h) = grid_size(4000, 3000, 1024);
        assert!((w / CELL) * (h / CELL) <= 1024);
    }

    /// The server preprocesses with [`super::super::preprocess_image`] for
    /// either backend's tower: the same grid and the same bits.
    #[test]
    fn preprocessing_is_the_other_reference_s() {
        let cfg = llmcuda_model::MuseVisionConfig::muse_glimmer_1_5();
        for (w, h, max) in [
            (470, 170, 1024),
            (64, 48, 1024),
            (1300, 900, 256),
            (56, 28, 1024),
        ] {
            let rgb = gen_image(w, h, 17, true);
            let here = preprocess(&rgb, w, h, max as usize);
            let there = super::super::preprocess_image(&cfg, &rgb, w, h, max).expect("an image");
            assert_eq!(
                (there.grid_w as usize, there.grid_h as usize),
                here.grid(PATCH)
            );
            let patches = patches(&here, PATCH);
            assert_eq!(patches.len(), there.patches.len());
            assert!(
                patches
                    .iter()
                    .zip(&there.patches)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{w}x{h} at {max}"
            );
        }
    }

    #[test]
    fn preprocess_normalizes_and_patches_in_conv_order() {
        let (w, h) = (56u32, 28u32);
        let mut rgb = Vec::new();
        for y in 0..h {
            for x in 0..w {
                rgb.extend([x as u8 * 4, y as u8 * 9, 255 - x as u8]);
            }
        }
        let pre = preprocess(&rgb, w, h, 1024);
        assert_eq!((pre.width, pre.height), (56, 28));
        assert_eq!(pre.tokens(), 2);
        let norm = |b: u8| (f32::from(b) / 255.0 - 0.5) / 0.5;
        assert_eq!(norm(255), 1.0);
        assert_eq!(norm(0), -1.0);
        let p = patches(&pre, PATCH);
        assert_eq!(p.len(), 8 * 588);
        // Patch (px = 3, py = 1), channel 1, (ky = 5, kx = 9).
        let (x, y) = (3 * 14 + 9, 14 + 5);
        assert_eq!(p[(4 + 3) * 588 + 196 + 5 * 14 + 9], norm(y as u8 * 9));
        assert_eq!(p[(4 + 3) * 588 + 5 * 14 + 9], norm(x as u8 * 4));
    }

    #[test]
    fn global_layers_follow_the_sparse_factor() {
        let cfg = MuseVisionConfig {
            patch: 14,
            merge: 2,
            width: 1536,
            heads: 16,
            layers: 50,
            ffn: 8960,
            eps: 1e-5,
            out: 6656,
            pos_side: 32,
            window: 32,
            global_every: 4,
            rope_theta: 1e4,
            max_tokens: 1024,
        };
        let global: Vec<usize> = (0..50).filter(|&l| cfg.is_global(l)).collect();
        assert_eq!(global, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 49]);
        assert_eq!(cfg.head_dim(), 96);
    }

    #[test]
    fn dot4_is_four_dots() {
        let mut rng = crate::rng::Xorshift64Star::new(7);
        for n in [1usize, 7, 8, 9, 63, 588, 1536] {
            let x: Vec<f32> = (0..n).map(|_| rng.next_f32() - 0.5).collect();
            let w: Vec<Vec<f32>> = (0..4)
                .map(|_| (0..n).map(|_| rng.next_f32() - 0.5).collect())
                .collect();
            let got = dot4([&w[0], &w[1], &w[2], &w[3]], &x);
            for k in 0..4 {
                assert_eq!(got[k].to_bits(), dot(&w[k], &x).to_bits());
            }
        }
        // linear agrees with per-element dots, including a ragged column
        // tail and a bias.
        let (rows, n_in, n_out) = (70, 13, 11);
        let x: Vec<f32> = (0..rows * n_in).map(|_| rng.next_f32()).collect();
        let w: Vec<f32> = (0..n_out * n_in).map(|_| rng.next_f32()).collect();
        let b: Vec<f32> = (0..n_out).map(|_| rng.next_f32()).collect();
        let y = linear(&x, n_in, &w, Some(&b));
        for r in 0..rows {
            for o in 0..n_out {
                let want = dot(&w[o * n_in..][..n_in], &x[r * n_in..][..n_in]) + b[o];
                assert_eq!(y[r * n_out + o].to_bits(), want.to_bits());
            }
        }
    }

    #[test]
    fn position_embed_is_identity_on_its_own_grid() {
        let mut rng = crate::rng::Xorshift64Star::new(3);
        let width = 5;
        let table: Vec<f32> = (0..32 * 32 * width).map(|_| rng.next_f32()).collect();
        assert_eq!(position_embed(&table, 32, 32, width), table);
        // Shrinking 32 -> 16 averages neighbour pairs exactly (s = 2i + 0.5).
        let out = position_embed(&table, 16, 1, width);
        let gy = 15; // s = (0 + 0.5) * 32 - 0.5 = 15.5, rows 15 and 16
        for ch in 0..width {
            let at = |y: usize, x: usize| table[(y * 32 + x) * width + ch];
            let want = (at(gy, 0) * 0.5 + at(gy, 1) * 0.5) * 0.5
                + (at(gy + 1, 0) * 0.5 + at(gy + 1, 1) * 0.5) * 0.5;
            assert!((out[ch] - want).abs() < 1e-6);
        }
    }

    #[test]
    fn merge_interleaves_channels_major() {
        let (wp, hp, width) = (4, 2, 3);
        let x: Vec<f32> = (0..wp * hp)
            .flat_map(|t| (0..width).map(move |c| (t * 10 + c) as f32))
            .collect();
        let m = merge(&x, wp, hp, width);
        // Output 0 holds patches 0, 1 (top) and 4, 5 (bottom).
        assert_eq!(
            &m[..12],
            &[0., 10., 40., 50., 1., 11., 41., 51., 2., 12., 42., 52.]
        );
        // Output 1 holds patches 2, 3, 6, 7.
        assert_eq!(m[12..16], [20., 30., 60., 70.]);
    }

    #[test]
    fn rope_2d_matches_the_direct_formula() {
        let (wp, hp, heads, hd) = (5, 3, 2, 96);
        let mut rng = crate::rng::Xorshift64Star::new(11);
        let x: Vec<f32> = (0..wp * hp * heads * hd)
            .map(|_| rng.next_f32() - 0.5)
            .collect();
        let mut y = x.clone();
        rope_2d(&mut y, wp, hp, heads, hd, 1e4);
        for t in 0..wp * hp {
            let pos = [(t % wp + 1) as f64, (t / wp + 1) as f64];
            for h in 0..heads {
                for (half, p) in pos.iter().enumerate() {
                    for j in 0..24 {
                        let i = (t * heads + h) * hd + half * 48 + 2 * j;
                        let ang = p * 1e4f64.powf(-2.0 * j as f64 / 48.0);
                        let (s, c) = ang.sin_cos();
                        let (x0, x1) = (f64::from(x[i]), f64::from(x[i + 1]));
                        assert!((f64::from(y[i]) - (x0 * c - x1 * s)).abs() < 2e-5);
                        assert!((f64::from(y[i + 1]) - (x0 * s + x1 * c)).abs() < 2e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn windowed_attention_stays_in_its_window() {
        // 34 x 2 patches: columns 0..32 are window 0, 32..34 window 1.
        let (wp, hp, heads, hd) = (34, 2, 2, 8);
        let n = wp * hp;
        assert_eq!(window_of(31, wp, 32), 0);
        assert_eq!(window_of(32, wp, 32), 1);
        assert_eq!(window_of(34 + 33, wp, 32), 1);
        assert_eq!(window_of(5, 70, 32), 0);
        assert_eq!(window_of(70 * 32 + 65, 70, 32), 5);
        let mut rng = crate::rng::Xorshift64Star::new(5);
        let mut r = |len: usize| -> Vec<f32> { (0..len).map(|_| rng.next_f32() - 0.5).collect() };
        let (q, k, v) = (r(n * heads * hd), r(n * heads * hd), r(n * heads * hd));
        let base_w = attention(&q, &k, &v, heads, hd, wp, Some(32));
        let base_g = attention(&q, &k, &v, heads, hd, wp, None);
        // Perturb the value of patch (33, 0), in window 1.
        let mut v2 = v.clone();
        for x in &mut v2[33 * heads * hd..34 * heads * hd] {
            *x += 1.0;
        }
        let w2 = attention(&q, &k, &v2, heads, hd, wp, Some(32));
        let g2 = attention(&q, &k, &v2, heads, hd, wp, None);
        let row = |a: &[f32], t: usize| a[t * heads * hd..(t + 1) * heads * hd].to_vec();
        // Patch (0, 1) is in window 0: windowed output unchanged, global moves.
        assert_eq!(row(&w2, 34), row(&base_w, 34));
        assert_ne!(row(&g2, 34), row(&base_g, 34));
        // Patch (32, 1) is in window 1: both move.
        assert_ne!(row(&w2, 34 + 32), row(&base_w, 34 + 32));
        // Equal keys: the output is the mean of the window's values.
        let k0 = vec![0.25f32; n * heads * hd];
        let out = attention(&q, &k0, &v, heads, hd, wp, Some(32));
        let members = [32usize, 33, 66, 67];
        for d in 0..heads * hd {
            let mean: f32 = members.iter().map(|&t| v[t * heads * hd + d]).sum::<f32>() / 4.0;
            assert!((out[66 * heads * hd + d] - mean).abs() < 1e-6);
        }
    }
}
