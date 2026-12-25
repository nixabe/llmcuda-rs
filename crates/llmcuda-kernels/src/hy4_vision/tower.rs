//! The tower and the projector.

use half::f16;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::Hy4VisionConfig;
use llmcuda_model::hy4_vision::{Gelu, Hy4VisionWeightSchema};

use crate::inkling_vision::{attention, gelu_erf, layer_norm_rows, linear};
use crate::norm::rms_norm;
use crate::quant::{QK8_0, dequantize_row_q8_0};
use crate::vision::{VisionBlockWeights, cell_order_index};

/// Every weight, fp32, matrices as GGUF has them: a row an output.
#[derive(Debug, Clone)]
pub struct Hy4VisionWeights {
    /// `[hidden][768]`: a patch's `x + 16 * y + 256 * c`.
    pub patch_embed: Vec<f32>,
    pub patch_bias: Vec<f32>,
    /// `[128 * 128][hidden]`, row-major.
    pub pos_embed: Vec<f32>,
    /// Queries, keys and values are one matrix here, in that order.
    pub blocks: Vec<VisionBlockWeights>,
    /// The RMS norm before the projector.
    pub pre_norm: Vec<f32>,
    /// `[adapter][4 * hidden]`: the 2×2 convolution as a matrix over a
    /// cell's patches ([`cell_matrix`]).
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    /// `[out][adapter]`.
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
    /// The row that ends each row of cells.
    pub newline: Vec<f32>,
}

/// One tensor's values, whatever of the file's types it is.
fn tensor_f32(file: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let missing = || format!("{name}: missing or truncated");
    let info = file.tensor(name).ok_or_else(missing)?;
    let bytes = file.tensor_bytes(name).ok_or_else(missing)?;
    match info.ggml_type {
        GgmlType::F32 => {
            let values = bytes.as_chunks::<4>().0.iter();
            Ok(values.map(|b| f32::from_le_bytes(*b)).collect())
        }
        GgmlType::F16 => {
            let values = bytes.as_chunks::<2>().0.iter();
            Ok(values.map(|b| f16::from_le_bytes(*b).to_f32()).collect())
        }
        GgmlType::Q8_0 if info.dims[0].is_multiple_of(QK8_0 as u64) => {
            dequantize_row_q8_0(bytes).map_err(|e| format!("{name}: {e}"))
        }
        other => Err(format!("{name}: unsupported tensor type {other:?}")),
    }
}

/// A convolution of kernel and stride 2, `[outputs][hidden][2][2]`, as a
/// matrix `[outputs][4 * hidden]` over a cell's patches one after another:
/// top left, top right, bottom left, bottom right.
pub fn cell_matrix(conv: &[f32], hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0; conv.len()];
    for (out, conv) in out
        .chunks_exact_mut(4 * hidden)
        .zip(conv.chunks_exact(4 * hidden))
    {
        for (channel, taps) in conv.as_chunks::<4>().0.iter().enumerate() {
            for (patch, &tap) in taps.iter().enumerate() {
                out[patch * hidden + channel] = tap;
            }
        }
    }
    out
}

impl Hy4VisionWeights {
    /// Load every tensor, widened to fp32, from a file that has what `cfg`
    /// needs and nothing else.
    pub fn from_gguf(file: &GgufFile, cfg: &Hy4VisionConfig) -> Result<Self, String> {
        let schema = Hy4VisionWeightSchema::new(cfg);
        schema.resolve(file).map_err(|errors| {
            let shown: Vec<String> = errors.iter().take(8).map(ToString::to_string).collect();
            format!(
                "mmproj does not match the hy_v4_flash tower ({}):\n  {}",
                errors.len(),
                shown.join("\n  ")
            )
        })?;
        let more = schema.unclaimed(file);
        if !more.is_empty() {
            return Err(format!("mmproj has tensors nothing here reads: {more:?}"));
        }
        let get = |name: &str| tensor_f32(file, name);
        let block = |layer: u32| -> Result<VisionBlockWeights, String> {
            let get = |name: &str| get(&format!("v.blk.{layer}.{name}"));
            let stacked = |side: &str| -> Result<Vec<f32>, String> {
                let mut all = Vec::new();
                for part in ["attn_q", "attn_k", "attn_v"] {
                    all.extend(get(&format!("{part}.{side}"))?);
                }
                Ok(all)
            };
            Ok(VisionBlockWeights {
                ln1_w: get("ln1.weight")?,
                ln1_b: get("ln1.bias")?,
                qkv_w: stacked("weight")?,
                qkv_b: stacked("bias")?,
                out_w: get("attn_out.weight")?,
                out_b: get("attn_out.bias")?,
                ln2_w: get("ln2.weight")?,
                ln2_b: get("ln2.bias")?,
                up_w: get("ffn_up.weight")?,
                up_b: get("ffn_up.bias")?,
                down_w: get("ffn_down.weight")?,
                down_b: get("ffn_down.bias")?,
            })
        };
        let hidden = cfg.tower.hidden_size as usize;
        Ok(Self {
            patch_embed: get("v.patch_embd.weight")?,
            patch_bias: get("v.patch_embd.bias")?,
            pos_embed: get("v.position_embd.weight")?,
            blocks: (0..cfg.tower.num_layers)
                .map(block)
                .collect::<Result<_, _>>()?,
            pre_norm: get("mm.pre_norm.weight")?,
            fc1_w: cell_matrix(&get("mm.0.weight")?, hidden),
            fc1_b: get("mm.0.bias")?,
            fc2_w: get("mm.2.weight")?,
            fc2_b: get("mm.2.bias")?,
            newline: get("v.image_newline")?,
        })
    }
}

/// The tower's activation.
pub fn gelu(form: Gelu, x: f32) -> f32 {
    match form {
        Gelu::Exact => gelu_erf(x),
        Gelu::Tanh => crate::vision::tower::gelu(x),
    }
}

/// The position grid, resized bilinearly to `grid_h × grid_w` patches, in
/// cell order.
///
/// PyTorch's `F.interpolate(scale_factor = (n + 0.1) / 128, align_corners =
/// False)`, which samples with the scale it was given and not with the ratio
/// of the sizes: target `i` reads around `(i + 0.5) / scale - 0.5`, clamped
/// to the grid.
pub fn position_embedding(
    pos_embed: &[f32],
    hidden: usize,
    edge: usize,
    grid_h: u32,
    grid_w: u32,
) -> Vec<f32> {
    // A target's two sources along an axis, and the weight of the second.
    let axis = |i: u32, n: u32| {
        let scale = (n as f32 + 0.1) / edge as f32;
        let at = (i as f32 + 0.5) / scale - 0.5;
        let last = edge as i64 - 1;
        let first = at.floor() as i64;
        let (a, b) = (first.clamp(0, last), (first + 1).clamp(0, last));
        (a as usize, b as usize, (at - a as f32).clamp(0.0, 1.0))
    };
    let row = |y: usize, x: usize| &pos_embed[(y * edge + x) * hidden..][..hidden];
    let mut out = vec![0.0; (grid_h * grid_w) as usize * hidden];
    for y in 0..grid_h {
        let (y0, y1, down) = axis(y, grid_h);
        for x in 0..grid_w {
            let (x0, x1, right) = axis(x, grid_w);
            let to = &mut out[cell_order_index(x, y, grid_w) * hidden..][..hidden];
            let corners = [
                (row(y0, x0), (1.0 - down) * (1.0 - right)),
                (row(y0, x1), (1.0 - down) * right),
                (row(y1, x0), down * (1.0 - right)),
                (row(y1, x1), down * right),
            ];
            for (c, to) in to.iter_mut().enumerate() {
                *to = corners.iter().map(|(from, by)| from[c] * by).sum();
            }
        }
    }
    out
}

/// Encode one image's `patches`, in cell order, into its rows of the
/// language model's width: a cell each, and a newline's after each row of
/// them.
pub fn encode(
    cfg: &Hy4VisionConfig,
    w: &Hy4VisionWeights,
    patches: &[f32],
    grid_h: u32,
    grid_w: u32,
) -> Vec<f32> {
    let mut x = embed(cfg, w, patches, grid_h, grid_w);
    w.blocks.iter().for_each(|b| block(cfg, b, &mut x));
    project(cfg, w, &x, grid_w)
}

/// What the first block is given: a row a patch, its position added.
pub fn embed(
    cfg: &Hy4VisionConfig,
    w: &Hy4VisionWeights,
    patches: &[f32],
    grid_h: u32,
    grid_w: u32,
) -> Vec<f32> {
    let c = &cfg.tower;
    let (hidden, elements) = (c.hidden_size as usize, c.patch_elems() as usize);
    assert_eq!(
        patches.len(),
        (grid_h * grid_w) as usize * elements,
        "patch buffer size"
    );
    let edge = c.pos_grid_edge() as usize;
    let positions = position_embedding(&w.pos_embed, hidden, edge, grid_h, grid_w);
    let mut x = linear(&w.patch_embed, Some(&w.patch_bias), elements, patches);
    add(&mut x, &positions);
    x
}

/// The rows the language model reads of what the last block left, `x`.
pub fn project(cfg: &Hy4VisionConfig, w: &Hy4VisionWeights, x: &[f32], grid_w: u32) -> Vec<f32> {
    let c = &cfg.tower;
    let normed: Vec<f32> = x
        .chunks_exact(c.hidden_size as usize)
        .flat_map(|patch| rms_norm(patch, &w.pre_norm, c.ln_eps))
        .collect();
    let cell = c.merger_input_dim() as usize;
    let mut middle = linear(&w.fc1_w, Some(&w.fc1_b), cell, &normed);
    middle.iter_mut().for_each(|v| *v = gelu_erf(*v));
    let rows = linear(&w.fc2_w, Some(&w.fc2_b), cfg.adapter_size as usize, &middle);
    let line = (grid_w / c.spatial_merge) as usize * c.projection_dim as usize;
    rows.chunks_exact(line)
        .flat_map(|line| line.iter().chain(&w.newline).copied())
        .collect()
}

fn add(x: &mut [f32], more: &[f32]) {
    x.iter_mut().zip(more).for_each(|(x, more)| *x += more);
}

/// One block over every row of `x`, in place.
pub fn block(cfg: &Hy4VisionConfig, w: &VisionBlockWeights, x: &mut [f32]) {
    let c = &cfg.tower;
    let hidden = c.hidden_size as usize;
    let normed = layer_norm_rows(x, hidden, &w.ln1_w, &w.ln1_b, c.ln_eps);
    let part = |i: usize| {
        let (matrix, bias) = (hidden * hidden * i, hidden * i);
        let (matrix, bias) = (&w.qkv_w[matrix..], &w.qkv_b[bias..]);
        linear(
            &matrix[..hidden * hidden],
            Some(&bias[..hidden]),
            hidden,
            &normed,
        )
    };
    let (heads, d_head) = (c.num_heads as usize, c.head_dim() as usize);
    let read = attention(&part(0), &part(1), &part(2), heads, d_head);
    add(x, &linear(&w.out_w, Some(&w.out_b), hidden, &read));

    let normed = layer_norm_rows(x, hidden, &w.ln2_w, &w.ln2_b, c.ln_eps);
    let mut up = linear(&w.up_w, Some(&w.up_b), hidden, &normed);
    up.iter_mut().for_each(|v| *v = gelu(cfg.gelu, *v));
    let down = linear(&w.down_w, Some(&w.down_b), c.ffn_size as usize, &up);
    add(x, &down);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 2×2 convolution worked out position by position.
    #[test]
    fn the_cell_matrix_is_the_convolution() {
        let hidden = 3;
        // `[2 outputs][3 channels][2 rows][2 columns]`.
        let conv: Vec<f32> = (0..24).map(|v| v as f32).collect();
        let matrix = cell_matrix(&conv, hidden);
        let cell: [[f32; 3]; 4] = [[1., 2., 3.], [4., 5., 6.], [7., 8., 9.], [10., 11., 12.]];
        let flat: Vec<f32> = cell.iter().flatten().copied().collect();
        for o in 0..2 {
            let by_conv: f32 = (0..3)
                .flat_map(|c| (0..2).flat_map(move |dy| (0..2).map(move |dx| (c, dy, dx))))
                .map(|(c, dy, dx)| conv[o * 12 + c * 4 + dy * 2 + dx] * cell[dy * 2 + dx][c])
                .sum();
            let by_matrix: f32 = matrix[o * 12..][..12]
                .iter()
                .zip(&flat)
                .map(|(a, b)| a * b)
                .sum();
            assert_eq!(by_conv, by_matrix, "output {o}");
        }
    }

    /// Values of PyTorch's `F.interpolate` on a grid whose value is its
    /// column, so that a sample is its source column.
    #[test]
    fn positions_are_sampled_with_the_given_scale() {
        let edge = 8;
        let grid: Vec<f32> = (0..64).map(|i| (i % 8) as f32).collect();
        // 4 patches of 8: scale 4.1 / 8, not 4 / 8.
        let got = position_embedding(&grid, 1, edge, 2, 4);
        for (x, want) in (0..4).map(|x| (x, (x as f32 + 0.5) * 8.0 / 4.1 - 0.5)) {
            let at = got[cell_order_index(x, 0, 4)];
            assert!((at - want).abs() < 1e-5, "{x}: {at} for {want}");
        }
        // As many patches as the grid has: near it, held to its edges.
        let got = position_embedding(&grid, 1, edge, 8, 8);
        assert_eq!(got[cell_order_index(0, 0, 8)], 0.0);
        let want = 7.5 * 8.0 / 8.1 - 0.5;
        assert!((got[cell_order_index(7, 0, 8)] - want).abs() < 1e-5);
    }

    #[test]
    fn the_two_activations_are_close_and_not_equal() {
        let most = (-600..600)
            .map(|i| i as f32 / 100.0)
            .map(|x| (gelu(Gelu::Exact, x) - gelu(Gelu::Tanh, x)).abs())
            .fold(0.0, f32::max);
        assert!((1e-4..5e-4).contains(&most), "{most}");
    }
}
