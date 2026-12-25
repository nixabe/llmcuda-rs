//! The `pixtral` tower and its adapter, on the CPU.
//!
//! Ported from llama.cpp at 0fd7adf8e: `mtmd_graph_pixtral::build` in
//! `tools/mtmd/models/pixtral.cpp`, the generic `mtmd_graph::build_vit`,
//! `build_attn`, `build_ffn` and `build_rope_2d` in
//! `tools/mtmd/mtmd-graph.cpp`, and the `PROJECTOR_TYPE_PIXTRAL` arm of
//! `mtmd_subcontext::set_input` (positions).
//!
//! The graph, in its own order:
//!
//! 1. The patches through the convolution, then an RMS norm (`pre_ln`).
//! 2. The blocks: `x + attention(norm(x))`, then `x + ffn(norm(x))`, the
//!    feed-forward `down(silu(gate(x)) * up(x))`.
//! 3. An RMS norm, each 2×2 cell's four rows into one, channel-outer:
//!    element `c * 4 + s` is cell row `s`'s channel `c`; and the patch
//!    merger.
//! 4. The adapter: `mm.1` (`ffn_up`), GELU, `mm.2`.
//!
//! llama.cpp then appends the `[IMG_BREAK]` embedding to each row of the
//! grid but the last. Here that is the prompt's own token.

use llmcuda_gguf::GgufFile;
use llmcuda_model::PixtralConfig;
use llmcuda_model::pixtral_vision::PixtralWeightSchema;

use crate::inkling_vision::{attention, linear};
use crate::quant::dequantize_tensor;
use crate::vision::PreprocessedImage;
use crate::vision::tower::gelu;

/// One block's tensors, matrices as `[out][in]`. No biases.
#[derive(Debug, Clone)]
pub struct PixtralBlockWeights {
    /// `ln1.weight`, `[hidden]`.
    pub ln1: Vec<f32>,
    /// `attn_q.weight`, `[hidden][hidden]`.
    pub q: Vec<f32>,
    /// `attn_k.weight`.
    pub k: Vec<f32>,
    /// `attn_v.weight`.
    pub v: Vec<f32>,
    /// `attn_out.weight`.
    pub out: Vec<f32>,
    /// `ln2.weight`.
    pub ln2: Vec<f32>,
    /// `ffn_gate.weight`, `[ffn][hidden]`.
    pub gate: Vec<f32>,
    /// `ffn_up.weight`.
    pub up: Vec<f32>,
    /// `ffn_down.weight`, `[hidden][ffn]`.
    pub down: Vec<f32>,
}

/// A `pixtral` mmproj: what lies outside the blocks widened to fp32, and a
/// block at a time on request ([`Self::block`]). The whole tower in fp32 is
/// 7 GB.
pub struct PixtralWeights<'f> {
    file: &'f GgufFile,
    /// `v.patch_embd.weight`, `[hidden][3 * patch * patch]`, rows `c *
    /// patch² + ky * patch + kx`.
    pub patch: Vec<f32>,
    /// `v.pre_ln.weight`.
    pub pre_ln: Vec<f32>,
    /// `mm.input_norm.weight`, `[hidden]`.
    pub input_norm: Vec<f32>,
    /// `mm.patch_merger.weight`, `[hidden][4 * hidden]`.
    pub merger: Vec<f32>,
    /// `mm.1.weight`, `[projection][hidden]`.
    pub mm1: Vec<f32>,
    /// `mm.2.weight`, `[projection][projection]`.
    pub mm2: Vec<f32>,
}

/// Why an mmproj file could not be loaded as a `pixtral` tower.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PixtralLoadError {
    /// Tensors are missing or misshapen.
    #[error("mmproj does not match the pixtral schema: {}", .0.join("; "))]
    Schema(Vec<String>),
    /// The file has tensors nothing here runs.
    #[error("mmproj holds tensors the pixtral reference does not implement: {}", .0.join(", "))]
    Unclaimed(Vec<String>),
    /// A tensor's data is missing or not whole blocks of its type.
    #[error("tensor `{0}` has no readable data")]
    Unreadable(String),
}

fn widened(file: &GgufFile, name: &str) -> Result<Vec<f32>, PixtralLoadError> {
    let unreadable = || PixtralLoadError::Unreadable(name.to_owned());
    let stored = file.tensor(name).ok_or_else(unreadable)?.ggml_type;
    let bytes = file.tensor_bytes(name).ok_or_else(unreadable)?;
    dequantize_tensor(stored, bytes).map_err(|_| unreadable())
}

impl<'f> PixtralWeights<'f> {
    /// Check the file against [`PixtralWeightSchema`] both ways and load
    /// what lies outside the blocks.
    pub fn from_gguf(file: &'f GgufFile, cfg: &PixtralConfig) -> Result<Self, PixtralLoadError> {
        let schema = PixtralWeightSchema::new(cfg);
        schema.resolve(file).map_err(|errors| {
            PixtralLoadError::Schema(errors.iter().map(ToString::to_string).collect())
        })?;
        let unclaimed = schema.unclaimed(file);
        if !unclaimed.is_empty() {
            return Err(PixtralLoadError::Unclaimed(
                unclaimed.into_iter().map(String::from).collect(),
            ));
        }
        Ok(Self {
            file,
            patch: widened(file, "v.patch_embd.weight")?,
            pre_ln: widened(file, "v.pre_ln.weight")?,
            input_norm: widened(file, "mm.input_norm.weight")?,
            merger: widened(file, "mm.patch_merger.weight")?,
            mm1: widened(file, "mm.1.weight")?,
            mm2: widened(file, "mm.2.weight")?,
        })
    }

    /// Block `il`'s tensors, widened, a thread each.
    pub fn block(&self, il: usize) -> Result<PixtralBlockWeights, PixtralLoadError> {
        std::thread::scope(|scope| {
            let read = |s: &str| {
                let name = format!("v.blk.{il}.{s}.weight");
                scope.spawn(move || widened(self.file, &name))
            };
            let [ln1, q, k, v, out, ln2, gate, up, down] = [
                "ln1", "attn_q", "attn_k", "attn_v", "attn_out", "ln2", "ffn_gate", "ffn_up",
                "ffn_down",
            ]
            .map(read)
            .map(|thread| thread.join().expect("decoding does not panic"));
            Ok(PixtralBlockWeights {
                ln1: ln1?,
                q: q?,
                k: k?,
                v: v?,
                out: out?,
                ln2: ln2?,
                gate: gate?,
                up: up?,
                down: down?,
            })
        })
    }
}

/// Names a tap: the llama.cpp graph node and its value, `[rows][channels]`.
pub type PixtralTap<'a> = &'a mut dyn FnMut(&str, &[f32]);

/// RMS norm with a weight over each `[width]` row: `x / sqrt(mean(x²) +
/// eps) * w`, the mean in f64 as ggml's.
pub fn rms_norm_rows(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let rows = x.chunks_exact(w.len());
    rows.flat_map(|row| {
        let sum: f64 = row.iter().map(|&v| f64::from(v * v)).sum();
        let scale = 1.0 / ((sum / row.len() as f64) as f32 + eps).sqrt();
        row.iter().zip(w).map(move |(&v, &w)| v * scale * w)
    })
    .collect()
}

/// Rows `[patches][heads][d]` in raster order over `grid_w` columns, each
/// head turned: pairs of its first half by the patch's row, pairs of its
/// second by the column. Pair `i` of a half of `d / 4` pairs turns at
/// `theta^(-4i / d)`, and the second half's `theta^(-2 / d)` slower.
///
/// That is `build_rope_2d(..., interleave_freq = true)`; its positions
/// count from zero. Angles here are in f64.
pub fn rope_rows(x: &[f32], hidden: usize, d: usize, grid_w: u32, theta: f32) -> Vec<f32> {
    assert!(d.is_multiple_of(4), "halves of pairs");
    let theta = f64::from(theta);
    let mut out = x.to_vec();
    for (p, row) in out.chunks_exact_mut(hidden).enumerate() {
        let at = [p / grid_w as usize, p % grid_w as usize];
        for head in row.chunks_exact_mut(d) {
            for (half, (part, pos)) in head.chunks_exact_mut(d / 2).zip(at).enumerate() {
                for (i, pair) in part.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let step = -((4 * i + 2 * half) as f64) / d as f64;
                    let (sin, cos) = (pos as f64 * theta.powf(step)).sin_cos();
                    let (sin, cos) = (sin as f32, cos as f32);
                    let [a, b] = *pair;
                    *pair = [a * cos - b * sin, a * sin + b * cos];
                }
            }
        }
    }
    out
}

/// The patches' embeddings, `[patches][hidden]`, before any norm.
pub fn patch_embed(cfg: &PixtralConfig, w: &PixtralWeights<'_>, patches: &[f32]) -> Vec<f32> {
    linear(&w.patch, None, cfg.patch_elems() as usize, patches)
}

/// One block over the whole image. `il` only labels the taps.
#[allow(clippy::too_many_arguments)]
pub fn block(
    cfg: &PixtralConfig,
    b: &PixtralBlockWeights,
    x: &[f32],
    grid_w: u32,
    il: usize,
    tap: PixtralTap<'_>,
) -> Vec<f32> {
    let hidden = cfg.hidden_size as usize;
    let d = cfg.head_dim() as usize;
    let mut tap = |name: &str, value: &[f32]| tap(&format!("{name}-{il}"), value);
    let added =
        |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| a + b).collect() };

    let normed = rms_norm_rows(x, &b.ln1, cfg.norm_eps);
    tap("layer_inp_normed", &normed);
    let turned = |m| {
        let rows = linear(m, None, hidden, &normed);
        rope_rows(&rows, hidden, d, grid_w, cfg.rope_theta)
    };
    let (q, k) = (turned(&b.q), turned(&b.k));
    let v = linear(&b.v, None, hidden, &normed);
    tap("Qcur_pos", &q);
    tap("Kcur_pos", &k);
    tap("Vcur", &v);
    let mixed = attention(&q, &k, &v, cfg.num_heads as usize, d);
    tap("kqv_out", &mixed);
    let attn = linear(&b.out, None, hidden, &mixed);
    tap("attn_out", &attn);
    let x = added(&attn, x);
    tap("ffn_inp", &x);

    let normed = rms_norm_rows(&x, &b.ln2, cfg.norm_eps);
    let up = linear(&b.up, None, hidden, &normed);
    let mut gated = linear(&b.gate, None, hidden, &normed);
    for (g, u) in gated.iter_mut().zip(&up) {
        *g = *g / (1.0 + (-*g).exp()) * u;
    }
    let down = linear(&b.down, None, cfg.ffn_size as usize, &gated);
    tap("ffn_out", &down);
    let x = added(&x, &down);
    tap("layer_out", &x);
    x
}

/// Each 2×2 cell of a raster grid as one row of `4 * hidden`,
/// channel-outer: element `c * 4 + s` is the cell's row `s` (raster inside
/// the cell) at channel `c`.
pub fn merge_cells(x: &[f32], hidden: usize, grid_w: u32, grid_h: u32) -> Vec<f32> {
    let (gw, gh) = (grid_w as usize, grid_h as usize);
    let mut out = Vec::with_capacity(x.len());
    for y in (0..gh).step_by(2) {
        for x0 in (0..gw).step_by(2) {
            let rows = [y * gw + x0, y * gw + x0 + 1].map(|p| [p, p + gw]);
            let [[a, c], [b, d]] = rows;
            for channel in 0..hidden {
                out.extend([a, b, c, d].map(|p| x[p * hidden + channel]));
            }
        }
    }
    out
}

/// The tail after the last block: the norm, the merger and the adapter.
pub fn finish(
    cfg: &PixtralConfig,
    w: &PixtralWeights<'_>,
    x: &[f32],
    (grid_w, grid_h): (u32, u32),
    tap: PixtralTap<'_>,
) -> Vec<f32> {
    let hidden = cfg.hidden_size as usize;
    let x = rms_norm_rows(x, &w.input_norm, cfg.norm_eps);
    let cells = merge_cells(&x, hidden, grid_w, grid_h);
    let merged = linear(&w.merger, None, cfg.merger_input_dim() as usize, &cells);
    let mut h = linear(&w.mm1, None, hidden, &merged);
    tap("ffn_up", &h);
    for v in &mut h {
        *v = gelu(*v);
    }
    tap("ffn_gelu", &h);
    linear(&w.mm2, None, cfg.projection_dim as usize, &h)
}

/// Encode an image: `[cells][projection_dim]`, cells in raster order, what
/// the language model takes in place of the placeholders' embeddings. In
/// fp32 from the normalized pixels on: what the weights say.
pub fn encode(
    cfg: &PixtralConfig,
    w: &PixtralWeights<'_>,
    image: &PreprocessedImage,
) -> Result<Vec<f32>, PixtralLoadError> {
    encode_tapped(cfg, w, image, &mut |_, _| {})
}

/// [`encode`], reporting the nodes llama.cpp names: `pre_ln`; per block `N` `layer_inp_normed-N`, `Qcur_pos-N`,
/// `Kcur_pos-N`, `Vcur-N`, `kqv_out-N`, `attn_out-N`, `ffn_inp-N`,
/// `ffn_out-N`, `layer_out-N`; then the adapter's `ffn_up` and `ffn_gelu`.
///
/// # Panics
///
/// If the image's grid does not hold whole cells.
pub fn encode_tapped(
    cfg: &PixtralConfig,
    w: &PixtralWeights<'_>,
    image: &PreprocessedImage,
    tap: PixtralTap<'_>,
) -> Result<Vec<f32>, PixtralLoadError> {
    let (gw, gh) = (image.grid_w, image.grid_h);
    assert!(
        gw.is_multiple_of(2) && gh.is_multiple_of(2),
        "the grid must hold whole cells"
    );
    let patches = patch_embed(cfg, w, &image.patches);
    let mut x = rms_norm_rows(&patches, &w.pre_ln, cfg.norm_eps);
    tap("pre_ln", &x);
    for il in 0..cfg.num_layers as usize {
        x = block(cfg, &w.block(il)?, &x, gw, il, &mut *tap);
    }
    Ok(finish(cfg, w, &x, (gw, gh), tap))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_are_channel_outer_and_raster() {
        // A 4x2 grid of two cells, hidden 2: patch p holds 10 p + c.
        let x: Vec<f32> = (0..8)
            .flat_map(|p| [10.0 * p as f32, 10.0 * p as f32 + 1.0])
            .collect();
        assert_eq!(
            merge_cells(&x, 2, 4, 2),
            [
                0.0, 10.0, 40.0, 50.0, 1.0, 11.0, 41.0, 51.0, //
                20.0, 30.0, 60.0, 70.0, 21.0, 31.0, 61.0, 71.0
            ]
        );
    }

    #[test]
    fn the_rotary_turns_halves_by_row_and_column() {
        // Heads of 8: two pairs a half. Patch 5 of a 3-wide grid is row 1,
        // column 2.
        let x = [1.0f32, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0].repeat(6);
        let out = rope_rows(&x, 8, 8, 3, 10_000.0);
        assert_eq!(out[..8], x[..8]);
        let angles = [
            1.0,
            10_000f64.powf(-0.5),
            2.0 * 10_000f64.powf(-0.25),
            2.0 * 10_000f64.powf(-0.75),
        ];
        for (pair, angle) in out[40..].as_chunks::<2>().0.iter().zip(angles) {
            assert!((f64::from(pair[0]) - angle.cos()).abs() < 1e-6);
            assert!((f64::from(pair[1]) - angle.sin()).abs() < 1e-6);
        }
    }

    #[test]
    fn the_rms_norm_keeps_the_weight_s_scale() {
        let out = rms_norm_rows(&[3.0, 4.0, 0.0, 0.0], &[2.0, 1.0], 1e-5);
        let rms = 12.5f32.sqrt();
        assert!((out[0] - 6.0 / rms).abs() < 1e-5 && (out[1] - 4.0 / rms).abs() < 1e-5);
        assert_eq!(out[2..], [0.0, 0.0]);
    }
}
