//! An image through the tower.

use super::config::{MERGE, MuseVisionConfig};
use super::image::{MusePreprocessed, patches};
use super::ops::{
    attention, gelu_erf_all, layer_norm, linear, patch_embed, position_embed, rope_2d,
};
use super::weights::{MuseVisionLayerWeights, MuseVisionWeights};
use crate::f16::round_through_f16;
use crate::quant::{QK8_0, dequantize_q8_0, quantize_q8_0};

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
