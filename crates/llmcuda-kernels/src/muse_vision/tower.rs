//! The encoder and adapter of Muse Glimmer 1.5, on the CPU.
//!
//! Ported from llama.cpp at 79513e8: `mtmd_graph_muse_glimmer::build` in
//! `tools/mtmd/models/muse-glimmer.cpp`, the generic `mtmd_graph::build_vit`,
//! `build_attn`, `build_rope_2d` and `build_inp_temporal_merge` in
//! `tools/mtmd/mtmd-graph.cpp`, and the `PROJECTOR_TYPE_MUSE_GLIMMER_1_5` arm
//! of `mtmd_subcontext::set_input` (window grouping, positions, shuffle
//! order).
//!
//! The graph, in its own order:
//!
//! 1. Each frame's patches through its temporal convolution, summed (an
//!    image's one frame through both), plus the position grid resized to
//!    the patches (`after_posemb`, raster order).
//! 2. The rows regrouped window by window, raster within a window
//!    (`after_sp_perm`): a window's rows are then contiguous, and a windowed
//!    layer's block-diagonal mask is attention within each run of rows.
//! 3. Pre-LN, the blocks, post-LN; then raster order again
//!    (`after_inv_perm`).
//! 4. A frame pair's grid average-pooled 2×2 (`after_video_pool`).
//! 5. Each 2×2 cell's four rows into one, channel-outer: element
//!    `c * 4 + s` is cell row `s`'s channel `c` (`encoder_out`).
//! 6. The adapter: `mm.0`, erf-GELU, `mm.1`, erf-GELU, `mm.2` (`projected`).

use half::{bf16, f16};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::MuseVisionConfig;
use llmcuda_model::muse_vision::MuseVisionWeightSchema;

use super::preprocess::PreprocessedMuseImage;
use crate::inkling_vision::{
    attention, gelu_erf, layer_norm_rows, linear, resized_position_embedding, rope_2d,
};

/// One block's tensors, widened to fp32. Matrices are `[out][in]`.
#[derive(Debug, Clone)]
pub struct MuseVisionBlockWeights {
    /// `ln1.weight`, `[hidden]`.
    pub ln1_w: Vec<f32>,
    /// `ln1.bias`.
    pub ln1_b: Vec<f32>,
    /// `attn_q.weight`, `[hidden][hidden]`.
    pub q_w: Vec<f32>,
    /// `attn_q.bias`.
    pub q_b: Vec<f32>,
    /// `attn_k.weight`.
    pub k_w: Vec<f32>,
    /// `attn_k.bias`.
    pub k_b: Vec<f32>,
    /// `attn_v.weight`.
    pub v_w: Vec<f32>,
    /// `attn_v.bias`.
    pub v_b: Vec<f32>,
    /// `attn_out.weight`.
    pub out_w: Vec<f32>,
    /// `attn_out.bias`.
    pub out_b: Vec<f32>,
    /// `ln2.weight`.
    pub ln2_w: Vec<f32>,
    /// `ln2.bias`.
    pub ln2_b: Vec<f32>,
    /// `ffn_up.weight`, `[ffn][hidden]`.
    pub up_w: Vec<f32>,
    /// `ffn_up.bias`.
    pub up_b: Vec<f32>,
    /// `ffn_down.weight`, `[hidden][ffn]`.
    pub down_w: Vec<f32>,
    /// `ffn_down.bias`.
    pub down_b: Vec<f32>,
}

/// Every tensor of a `muse-glimmer-1.5` mmproj, widened to fp32.
#[derive(Debug, Clone)]
pub struct MuseVisionWeights {
    /// `v.patch_embd.weight`, the first frame's convolution,
    /// `[hidden][3 * patch * patch]`, rows `c * patch² + ky * patch + kx`.
    pub patch0: Vec<f32>,
    /// `v.patch_embd.weight.1`, the second frame's.
    pub patch1: Vec<f32>,
    /// `v.position_embd.weight`, `[edge * edge][hidden]`, row-major.
    pub pos_embed: Vec<f32>,
    /// `v.pre_ln.weight`.
    pub pre_ln_w: Vec<f32>,
    /// `v.pre_ln.bias`.
    pub pre_ln_b: Vec<f32>,
    /// The blocks, in order.
    pub blocks: Vec<MuseVisionBlockWeights>,
    /// `v.post_ln.weight`.
    pub post_ln_w: Vec<f32>,
    /// `v.post_ln.bias`.
    pub post_ln_b: Vec<f32>,
    /// `mm.0.weight`, `[adapter][4 * hidden]`. No bias.
    pub mm0_w: Vec<f32>,
    /// `mm.1.weight`, `[adapter][adapter]`.
    pub mm1_w: Vec<f32>,
    /// `mm.2.weight`, `[projection_dim][adapter]`.
    pub mm2_w: Vec<f32>,
    /// Whether the block matrices are stored as BF16, which llama.cpp's CPU
    /// backend multiplies against BF16-rounded activations
    /// ([`MuseVisionNumerics::LlamaCppCpu`]).
    pub bf16_matrices: bool,
}

/// Why an mmproj file could not be loaded as a `muse-glimmer-1.5` encoder.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MuseVisionLoadError {
    /// Tensors are missing or misshapen, or the file is another projector.
    #[error("mmproj does not match the muse-glimmer-1.5 schema: {}", .0.join("; "))]
    Schema(Vec<String>),
    /// The file has tensors the reference would ignore but llama.cpp's
    /// graph would use.
    #[error("mmproj holds tensors the muse-glimmer-1.5 reference does not implement: {}", .0.join(", "))]
    Unclaimed(Vec<String>),
    /// A tensor is none of F32, F16 and BF16.
    #[error("tensor `{name}` has type {found:?}; only F32, F16 and BF16 are read")]
    TensorType {
        /// The tensor.
        name: String,
        /// Its stored type.
        found: GgmlType,
    },
    /// The file ends before a tensor's data does.
    #[error("tensor `{0}` has no readable data")]
    Truncated(String),
}

/// One tensor widened to fp32, with its stored type.
pub fn tensor_f32(
    file: &GgufFile,
    name: &str,
) -> Result<(Vec<f32>, GgmlType), MuseVisionLoadError> {
    let truncated = || MuseVisionLoadError::Truncated(name.to_string());
    let info = file.tensor(name).ok_or_else(truncated)?;
    let bytes = file.tensor_bytes(name).ok_or_else(truncated)?;
    let values = match info.ggml_type {
        GgmlType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        GgmlType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect(),
        GgmlType::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect(),
        found => {
            return Err(MuseVisionLoadError::TensorType {
                name: name.to_string(),
                found,
            });
        }
    };
    Ok((values, info.ggml_type))
}

impl MuseVisionWeights {
    /// Load every tensor, widened to fp32, after checking the file against
    /// [`MuseVisionWeightSchema`] both ways.
    pub fn from_gguf(file: &GgufFile, cfg: &MuseVisionConfig) -> Result<Self, MuseVisionLoadError> {
        let schema = MuseVisionWeightSchema::new(cfg);
        schema.resolve(file).map_err(|errors| {
            MuseVisionLoadError::Schema(errors.iter().map(ToString::to_string).collect())
        })?;
        let unclaimed = schema.unclaimed(file);
        if !unclaimed.is_empty() {
            return Err(MuseVisionLoadError::Unclaimed(
                unclaimed.into_iter().map(String::from).collect(),
            ));
        }
        let load = |name: &str| tensor_f32(file, name).map(|(v, _)| v);
        let blocks = (0..cfg.num_layers)
            .map(|l| {
                let t = |s: &str| load(&format!("v.blk.{l}.{s}"));
                Ok(MuseVisionBlockWeights {
                    ln1_w: t("ln1.weight")?,
                    ln1_b: t("ln1.bias")?,
                    q_w: t("attn_q.weight")?,
                    q_b: t("attn_q.bias")?,
                    k_w: t("attn_k.weight")?,
                    k_b: t("attn_k.bias")?,
                    v_w: t("attn_v.weight")?,
                    v_b: t("attn_v.bias")?,
                    out_w: t("attn_out.weight")?,
                    out_b: t("attn_out.bias")?,
                    ln2_w: t("ln2.weight")?,
                    ln2_b: t("ln2.bias")?,
                    up_w: t("ffn_up.weight")?,
                    up_b: t("ffn_up.bias")?,
                    down_w: t("ffn_down.weight")?,
                    down_b: t("ffn_down.bias")?,
                })
            })
            .collect::<Result<Vec<_>, MuseVisionLoadError>>()?;
        let bf16_matrices = file
            .tensor("v.blk.0.attn_q.weight")
            .is_some_and(|t| t.ggml_type == GgmlType::Bf16);
        Ok(Self {
            patch0: load("v.patch_embd.weight")?,
            patch1: load("v.patch_embd.weight.1")?,
            pos_embed: load("v.position_embd.weight")?,
            pre_ln_w: load("v.pre_ln.weight")?,
            pre_ln_b: load("v.pre_ln.bias")?,
            blocks,
            post_ln_w: load("v.post_ln.weight")?,
            post_ln_b: load("v.post_ln.bias")?,
            mm0_w: load("mm.0.weight")?,
            mm1_w: load("mm.1.weight")?,
            mm2_w: load("mm.2.weight")?,
            bf16_matrices,
        })
    }
}

/// Which arithmetic [`encode_tapped`] reproduces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseVisionNumerics {
    /// fp32 from the normalized pixels on.
    Fp32,
    /// The graph as llama.cpp's CPU backend runs it with flash attention
    /// off. Three roundings differ from [`Self::Fp32`]:
    ///
    /// - `ggml_conv_2d` builds its `im2col` in F16 for a kernel that is
    ///   not BF16, so the pixels are rounded to F16; and the CPU backend's
    ///   product of that F16 matrix converts the F32 kernel to F16 too.
    /// - A BF16 matrix is multiplied against activations converted to BF16
    ///   (its `vec_dot_type`), so the input of every block product is
    ///   rounded to BF16 when the file stores BF16.
    LlamaCppCpu,
    /// [`Self::LlamaCppCpu`] with flash attention on: the rotated keys and
    /// the values are cast to F16.
    LlamaCppCpuFlashAttn,
}

impl MuseVisionNumerics {
    fn llama(self) -> bool {
        self != Self::Fp32
    }
}

/// Names a tap: the llama.cpp graph node and its value, `[rows][channels]`.
pub type MuseVisionTap<'a> = &'a mut dyn FnMut(&str, &[f32]);

fn round_f16(v: f32) -> f32 {
    f16::from_f32(v).to_f32()
}

fn round_bf16(v: f32) -> f32 {
    bf16::from_f32(v).to_f32()
}

/// The order rows take inside the blocks, as raster indices: window by
/// window in raster order of windows, and raster inside each window
/// (`muse_glimmer_sp_perm`), with each window's length.
pub fn window_order(grid_w: u32, grid_h: u32, window: u32) -> (Vec<u32>, Vec<usize>) {
    let mut order = Vec::with_capacity((grid_w * grid_h) as usize);
    let mut lens = Vec::new();
    for wy in 0..grid_h.div_ceil(window) {
        for wx in 0..grid_w.div_ceil(window) {
            let before = order.len();
            for hh in 0..window {
                for ww in 0..window {
                    let (gy, gx) = (wy * window + hh, wx * window + ww);
                    if gy < grid_h && gx < grid_w {
                        order.push(gy * grid_w + gx);
                    }
                }
            }
            if order.len() > before {
                lens.push(order.len() - before);
            }
        }
    }
    (order, lens)
}

/// The patch embedding of every frame, summed: `[patches][hidden]` raster.
pub fn patch_embed(
    cfg: &MuseVisionConfig,
    w: &MuseVisionWeights,
    image: &PreprocessedMuseImage,
    numerics: MuseVisionNumerics,
) -> Vec<f32> {
    let elems = cfg.patch_elems() as usize;
    let round = |v: &[f32]| -> Vec<f32> {
        if numerics.llama() {
            v.iter().map(|&x| round_f16(x)).collect()
        } else {
            v.to_vec()
        }
    };
    let a = linear(
        &round(&w.patch0),
        None,
        elems,
        &round(image.frame(0, elems)),
    );
    let b = linear(
        &round(&w.patch1),
        None,
        elems,
        &round(image.frame(1, elems)),
    );
    a.iter().zip(&b).map(|(a, b)| a + b).collect()
}

/// A block's product: `linear`, with the input rounded to BF16 when
/// llama.cpp's CPU backend would.
fn product(
    w: &MuseVisionWeights,
    numerics: MuseVisionNumerics,
    m: &[f32],
    bias: Option<&[f32]>,
    n_in: usize,
    x: &[f32],
) -> Vec<f32> {
    if numerics.llama() && w.bf16_matrices {
        let x: Vec<f32> = x.iter().map(|&v| round_bf16(v)).collect();
        linear(m, bias, n_in, &x)
    } else {
        linear(m, bias, n_in, x)
    }
}

/// Rows `[rows][hidden]` in window order, each head rotated by its
/// patch's one-indexed `(x + 1, y + 1)`.
fn rope_window_rows(
    x: &[f32],
    hidden: usize,
    heads: usize,
    order: &[u32],
    grid_w: u32,
    theta: f32,
) -> Vec<f32> {
    let d_head = hidden / heads;
    let mut out = x.to_vec();
    for (row, &raster) in out.chunks_exact_mut(hidden).zip(order) {
        let (px, py) = (raster % grid_w + 1, raster / grid_w + 1);
        for head in row.chunks_exact_mut(d_head) {
            rope_2d(head, px, py, theta);
        }
    }
    out
}

/// Attention within each run of `lens` rows, or over all rows when
/// `lens` is `None`.
fn windowed_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: usize,
    d_head: usize,
    lens: Option<&[usize]>,
) -> Vec<f32> {
    let hidden = heads * d_head;
    let rows = q.len() / hidden;
    let Some(lens) = lens else {
        return attention(q, k, v, heads, d_head);
    };
    let mut out = Vec::with_capacity(q.len());
    let mut at = 0;
    for &len in lens {
        let r = at * hidden..(at + len) * hidden;
        out.extend(attention(
            &q[r.clone()],
            &k[r.clone()],
            &v[r],
            heads,
            d_head,
        ));
        at += len;
    }
    assert_eq!(at, rows, "windows cover every row");
    out
}

/// One block over the whole sequence in window order.
///
/// `lens` is `None` for a global block. `il` only labels the taps.
#[allow(clippy::too_many_arguments)]
pub fn block(
    cfg: &MuseVisionConfig,
    w: &MuseVisionWeights,
    b: &MuseVisionBlockWeights,
    x: &[f32],
    order: &[u32],
    grid_w: u32,
    lens: Option<&[usize]>,
    numerics: MuseVisionNumerics,
    il: usize,
    tap: MuseVisionTap<'_>,
) -> Vec<f32> {
    let hidden = cfg.hidden_size as usize;
    let heads = cfg.num_heads as usize;
    let mut tap = |name: &str, value: &[f32]| tap(&format!("{name}-{il}"), value);
    let added =
        |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| a + b).collect() };

    let normed = layer_norm_rows(x, hidden, &b.ln1_w, &b.ln1_b, cfg.ln_eps);
    tap("layer_inp_normed", &normed);
    let q = product(w, numerics, &b.q_w, Some(&b.q_b), hidden, &normed);
    let k = product(w, numerics, &b.k_w, Some(&b.k_b), hidden, &normed);
    let mut v = product(w, numerics, &b.v_w, Some(&b.v_b), hidden, &normed);
    tap("Qcur", &q);
    tap("Kcur", &k);
    tap("Vcur", &v);
    let q = rope_window_rows(&q, hidden, heads, order, grid_w, cfg.rope_theta);
    let mut k = rope_window_rows(&k, hidden, heads, order, grid_w, cfg.rope_theta);
    tap("Qcur_pos", &q);
    tap("Kcur_pos", &k);
    if numerics == MuseVisionNumerics::LlamaCppCpuFlashAttn {
        for value in k.iter_mut().chain(v.iter_mut()) {
            *value = round_f16(*value);
        }
    }
    let mixed = windowed_attention(&q, &k, &v, heads, cfg.head_dim() as usize, lens);
    tap("kqv_out", &mixed);
    let attn = product(w, numerics, &b.out_w, Some(&b.out_b), hidden, &mixed);
    tap("attn_out", &attn);
    let x = added(&attn, x);
    tap("ffn_inp", &x);

    let normed = layer_norm_rows(&x, hidden, &b.ln2_w, &b.ln2_b, cfg.ln_eps);
    tap("ffn_inp_normed", &normed);
    let up = product(w, numerics, &b.up_w, Some(&b.up_b), hidden, &normed);
    let act: Vec<f32> = up.iter().map(|&v| gelu_erf(v)).collect();
    let down = product(
        w,
        numerics,
        &b.down_w,
        Some(&b.down_b),
        cfg.ffn_size as usize,
        &act,
    );
    tap("ffn_out", &down);
    let x = added(&x, &down);
    tap("layer_out", &x);
    x
}

/// Average-pool a raster `[grid_h][grid_w][hidden]` grid `pool × pool`:
/// `ggml_pool_2d` with `GGML_OP_POOL_AVG`, each window summed in raster
/// order and divided by its size.
pub fn average_pool(x: &[f32], hidden: usize, grid_w: u32, grid_h: u32, pool: u32) -> Vec<f32> {
    let (gw, gh, p) = (grid_w as usize, grid_h as usize, pool as usize);
    let (ow, oh) = (gw / p, gh / p);
    let mut out = vec![0.0f32; ow * oh * hidden];
    let scale = (p * p) as f32;
    for oy in 0..oh {
        for ox in 0..ow {
            let dst = &mut out[(oy * ow + ox) * hidden..][..hidden];
            for ky in 0..p {
                for kx in 0..p {
                    let src = &x[((oy * p + ky) * gw + ox * p + kx) * hidden..][..hidden];
                    for (d, s) in dst.iter_mut().zip(src) {
                        *d += s;
                    }
                }
            }
            for d in dst.iter_mut() {
                *d /= scale;
            }
        }
    }
    out
}

/// The pixel shuffle: each `merge × merge` cell of a raster grid into one
/// row of `merge² * hidden`, channel-outer: element `c * merge² + s` is the
/// cell's row `s` (raster inside the cell) at channel `c`.
pub fn pixel_shuffle(x: &[f32], hidden: usize, grid_w: u32, grid_h: u32, merge: u32) -> Vec<f32> {
    let (gw, gh, m) = (grid_w as usize, grid_h as usize, merge as usize);
    let cell = m * m;
    let mut out = vec![0.0f32; gw * gh * hidden];
    let mut o = 0;
    for oy in 0..gh / m {
        for ox in 0..gw / m {
            let dst = &mut out[o * cell * hidden..][..cell * hidden];
            for ry in 0..m {
                for rx in 0..m {
                    let s = ry * m + rx;
                    let src = &x[((oy * m + ry) * gw + ox * m + rx) * hidden..][..hidden];
                    for (c, &v) in src.iter().enumerate() {
                        dst[c * cell + s] = v;
                    }
                }
            }
            o += 1;
        }
    }
    out
}

/// The adapter over shuffled rows: `mm.0`, erf-GELU, `mm.1`, erf-GELU,
/// `mm.2`, no biases.
pub fn adapt(
    cfg: &MuseVisionConfig,
    w: &MuseVisionWeights,
    shuffled: &[f32],
    numerics: MuseVisionNumerics,
) -> Vec<f32> {
    let adapter = cfg.adapter_size as usize;
    let gelu = |x: Vec<f32>| -> Vec<f32> { x.into_iter().map(gelu_erf).collect() };
    let h = gelu(product(
        w,
        numerics,
        &w.mm0_w,
        None,
        cfg.adapter_input_dim() as usize,
        shuffled,
    ));
    let h = gelu(product(w, numerics, &w.mm1_w, None, adapter, &h));
    product(w, numerics, &w.mm2_w, None, adapter, &h)
}

/// The tail after the last block: post-LN, raster order, a pair's pool,
/// the shuffle and the adapter. `x` is in window order.
#[allow(clippy::too_many_arguments)]
pub fn finish(
    cfg: &MuseVisionConfig,
    w: &MuseVisionWeights,
    x: &[f32],
    order: &[u32],
    grid_w: u32,
    grid_h: u32,
    video: bool,
    numerics: MuseVisionNumerics,
    tap: MuseVisionTap<'_>,
) -> Vec<f32> {
    let hidden = cfg.hidden_size as usize;
    let x = layer_norm_rows(x, hidden, &w.post_ln_w, &w.post_ln_b, cfg.ln_eps);
    let mut raster = vec![0.0f32; x.len()];
    for (row, &r) in x.chunks_exact(hidden).zip(order) {
        raster[r as usize * hidden..][..hidden].copy_from_slice(row);
    }
    tap("after_inv_perm", &raster);
    let (mut gw, mut gh) = (grid_w, grid_h);
    if video {
        raster = average_pool(&raster, hidden, gw, gh, cfg.video_pool);
        gw /= cfg.video_pool;
        gh /= cfg.video_pool;
        tap("after_video_pool", &raster);
    }
    let shuffled = pixel_shuffle(&raster, hidden, gw, gh, cfg.spatial_merge);
    tap("encoder_out", &shuffled);
    let out = adapt(cfg, w, &shuffled, numerics);
    tap("projected", &out);
    out
}

/// The sequence entering the blocks, in window order, before the pre-LN:
/// patch embeddings plus the resized position grid, regrouped.
pub fn embeddings(
    cfg: &MuseVisionConfig,
    w: &MuseVisionWeights,
    image: &PreprocessedMuseImage,
    numerics: MuseVisionNumerics,
    tap: MuseVisionTap<'_>,
) -> (Vec<f32>, Vec<u32>, Vec<usize>) {
    let hidden = cfg.hidden_size as usize;
    let (gw, gh) = (image.grid_w, image.grid_h);
    let patches = patch_embed(cfg, w, image, numerics);
    let pos = resized_position_embedding(&w.pos_embed, hidden, cfg.pos_grid as usize, gw, gh);
    let x: Vec<f32> = patches.iter().zip(&pos).map(|(a, b)| a + b).collect();
    tap("after_posemb", &x);
    let (order, lens) = window_order(gw, gh, cfg.window_edge());
    let mut grouped = Vec::with_capacity(x.len());
    for &r in &order {
        grouped.extend_from_slice(&x[r as usize * hidden..][..hidden]);
    }
    tap("after_sp_perm", &grouped);
    (grouped, order, lens)
}

/// Encode an image or a frame pair: `[tokens][projection_dim]`, tokens in
/// raster order over the output grid, what the language model takes in
/// place of token embeddings. [`MuseVisionNumerics::LlamaCppCpu`].
pub fn encode(
    cfg: &MuseVisionConfig,
    w: &MuseVisionWeights,
    image: &PreprocessedMuseImage,
) -> Vec<f32> {
    encode_tapped(
        cfg,
        w,
        image,
        MuseVisionNumerics::LlamaCppCpu,
        &mut |_, _| {},
    )
}

/// [`encode`] under a chosen arithmetic, reporting the nodes llama.cpp
/// names: `after_posemb`, `after_sp_perm`; per block `N`
/// `layer_inp_normed-N`, `Qcur-N`, `Kcur-N`, `Vcur-N`, `Qcur_pos-N`,
/// `Kcur_pos-N`, `kqv_out-N`, `attn_out-N`, `ffn_inp-N`, `ffn_inp_normed-N`,
/// `ffn_out-N`, `layer_out-N`; then `after_inv_perm`, a pair's
/// `after_video_pool`, `encoder_out` and `projected`.
///
/// # Panics
///
/// If the input's grid does not hold whole token cells, or a weight has the
/// wrong size.
pub fn encode_tapped(
    cfg: &MuseVisionConfig,
    w: &MuseVisionWeights,
    image: &PreprocessedMuseImage,
    numerics: MuseVisionNumerics,
    tap: MuseVisionTap<'_>,
) -> Vec<f32> {
    let hidden = cfg.hidden_size as usize;
    let cell = cfg.spatial_merge * if image.video { cfg.video_pool } else { 1 };
    assert!(
        image.grid_w.is_multiple_of(cell) && image.grid_h.is_multiple_of(cell),
        "the grid must hold whole token cells"
    );
    assert_eq!(w.blocks.len(), cfg.num_layers as usize, "block count");
    let (x, order, lens) = embeddings(cfg, w, image, numerics, &mut *tap);
    let mut x = layer_norm_rows(&x, hidden, &w.pre_ln_w, &w.pre_ln_b, cfg.ln_eps);
    for (il, b) in w.blocks.iter().enumerate() {
        let window = (!cfg.is_global(il as u32)).then_some(lens.as_slice());
        x = block(
            cfg,
            w,
            b,
            &x,
            &order,
            image.grid_w,
            window,
            numerics,
            il,
            &mut *tap,
        );
    }
    finish(
        cfg,
        w,
        &x,
        &order,
        image.grid_w,
        image.grid_h,
        image.video,
        numerics,
        tap,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_the_grid_once_each_in_runs() {
        let (order, lens) = window_order(70, 42, 32);
        assert_eq!(lens, [32 * 32, 32 * 32, 6 * 32, 32 * 10, 32 * 10, 6 * 10]);
        let mut seen = order.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..70 * 42).collect::<Vec<_>>());
        // The second window starts at column 32 of row 0.
        assert_eq!(order[32 * 32], 32);
    }

    #[test]
    fn the_shuffle_is_channel_outer() {
        // A 2x2 grid of one cell, hidden 3: patch s holds 10 s + c.
        let x: Vec<f32> = (0..4)
            .flat_map(|s| (0..3).map(move |c| (10 * s + c) as f32))
            .collect();
        let out = pixel_shuffle(&x, 3, 2, 2, 2);
        assert_eq!(
            out,
            [
                0.0, 10.0, 20.0, 30.0, 1.0, 11.0, 21.0, 31.0, 2.0, 12.0, 22.0, 32.0
            ]
        );
    }

    #[test]
    fn the_pool_averages_each_window() {
        let x: Vec<f32> = (0..16).map(|v| v as f32).collect();
        assert_eq!(average_pool(&x, 1, 4, 4, 2), [2.5, 4.5, 10.5, 12.5]);
    }
}
