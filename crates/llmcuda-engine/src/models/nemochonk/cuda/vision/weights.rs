//! The tower's weights: on the card, or in page-locked host memory and on
//! the card a block at a time.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use half::f16;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::quant::dequantize_tensor;
use llmcuda_model::PixtralConfig;
use llmcuda_model::pixtral_vision::PixtralWeightSchema;

use super::super::{Res, err};
use crate::cache::buffer::{Buffer, Home};

/// Bytes of a block of 32 weights in Q8_0, and in binary16.
const BLOCK_BYTES: [usize; 2] = [34, 64];

/// A matrix `[rows][k]` in a block's memory.
#[derive(Debug, Clone, Copy)]
pub(super) struct Matrix {
    /// Where it starts, in bytes.
    pub(super) at: usize,
    pub(super) bytes: usize,
    pub(super) rows: usize,
    pub(super) k: usize,
    /// Q8_0 as the file stores it; binary16 otherwise.
    pub(super) q8: bool,
}

/// A block's matrices: `[qkv, out, gate and up, down]`, the first and third
/// the file's stacked, for the products that read the same rows are one.
pub(super) type Matrices = [Matrix; 4];

/// The file's names of each of [`Matrices`]' parts.
const PARTS: [&[&str]; 4] = [
    &["attn_q", "attn_k", "attn_v"],
    &["attn_out"],
    &["ffn_gate", "ffn_up"],
    &["ffn_down"],
];

/// The shape of a block's memory, the same for every block.
pub(super) fn matrices(file: &GgufFile, cfg: &PixtralConfig) -> Res<(Matrices, usize)> {
    let (h, f) = (cfg.hidden_size as usize, cfg.ffn_size as usize);
    let shapes = [(3 * h, h), (h, h), (2 * f, h), (h, f)];
    let mut at = 0;
    let mut made = Vec::new();
    for (names, (rows, k)) in PARTS.iter().zip(shapes) {
        // One that any block stores otherwise is binary16 in all of them.
        let q8 = (0..cfg.num_layers).all(|l| {
            names.iter().all(|name| {
                let t = file.tensor(&format!("v.blk.{l}.{name}.weight"));
                t.is_some_and(|t| t.ggml_type == GgmlType::Q8_0)
            })
        });
        let bytes = rows * k / 32 * BLOCK_BYTES[usize::from(!q8)];
        made.push(Matrix {
            at,
            bytes,
            rows,
            k,
            q8,
        });
        at = (at + bytes).next_multiple_of(256);
    }
    let made = made.try_into().map_err(|_| err("four matrices a block"))?;
    Ok((made, at))
}

/// Tensor `name` in fp32.
fn floats(file: &GgufFile, name: &str) -> Res<Vec<f32>> {
    let read = || {
        let bytes = file.tensor_bytes(name)?;
        dequantize_tensor(file.tensor(name)?.ggml_type, bytes).ok()
    };
    read().ok_or_else(|| err(format!("tensor `{name}` cannot be read")))
}

/// `values` in binary16, refusing one past its range.
fn halves(name: &str, values: impl IntoIterator<Item = f32>) -> Res<Vec<u16>> {
    let half = |v: f32| {
        let h = f16::from_f32(v);
        h.is_finite().then(|| h.to_bits())
    };
    let made: Option<Vec<u16>> = values.into_iter().map(half).collect();
    made.ok_or_else(|| err(format!("a weight of `{name}` is past binary16")))
}

/// A block's weights.
pub(super) struct Block {
    /// The norms before its attention and its feed-forward.
    pub(super) norms: [CudaSlice<f32>; 2],
    /// [`Matrices`]' memory.
    pub(super) held: Buffer<Cuda, u8>,
}

/// What lies outside the blocks, always on the card, in binary16.
pub(super) struct Ends {
    /// The patch convolution, `[hidden][patch elements]`.
    pub(super) patch: CudaSlice<u16>,
    pub(super) pre_norm: CudaSlice<f32>,
    pub(super) input_norm: CudaSlice<f32>,
    /// `[hidden][4 * hidden]`, reading a cell's four rows one after another.
    pub(super) merger: CudaSlice<u16>,
    pub(super) up: CudaSlice<u16>,
    pub(super) down: CudaSlice<u16>,
}

/// The whole tower's.
pub(super) struct Weights {
    pub(super) matrices: Matrices,
    pub(super) blocks: Vec<Block>,
    pub(super) ends: Ends,
}

/// Check that `file` is the tower `cfg` describes and nothing more.
fn check(file: &GgufFile, cfg: &PixtralConfig) -> Res<()> {
    let schema = PixtralWeightSchema::new(cfg);
    schema.resolve(file).map_err(|errors| {
        let lines: Vec<_> = errors.iter().map(ToString::to_string).collect();
        err(format!(
            "the projector does not match: {}",
            lines.join("; ")
        ))
    })?;
    match schema.unclaimed(file)[..] {
        [] => Ok(()),
        ref more => Err(err(format!("the projector holds more: {more:?}"))),
    }
}

impl Weights {
    /// The tower in `file`, its blocks' matrices in `home`.
    pub(super) fn load(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        cfg: &PixtralConfig,
        home: Home,
    ) -> Res<Self> {
        check(file, cfg)?;
        let (matrices, bytes) = matrices(file, cfg)?;
        let full = |name: &str| Cuda::upload(stream, &floats(file, name)?).map_err(err);
        let half = |name: &str| {
            let made = halves(name, floats(file, name)?)?;
            Cuda::upload(stream, &made).map_err(err)
        };
        let mut block = Vec::with_capacity(bytes);
        let blocks = (0..cfg.num_layers)
            .map(|l| {
                let name = |of: &str| format!("v.blk.{l}.{of}.weight");
                block.clear();
                for (m, names) in matrices.iter().zip(PARTS) {
                    block.resize(m.at, 0);
                    for of in names {
                        let name = name(of);
                        if m.q8 {
                            let bytes = file.tensor_bytes(&name);
                            let bytes = bytes.ok_or_else(|| err(format!("no `{name}`")))?;
                            block.extend_from_slice(bytes);
                        } else {
                            let made = halves(&name, floats(file, &name)?)?;
                            block.extend(made.iter().flat_map(|v| v.to_le_bytes()));
                        }
                    }
                }
                let mut held = Buffer::<Cuda, u8>::new(stream, bytes, home).map_err(err)?;
                match &mut held {
                    Buffer::Host(host) => host[..block.len()].copy_from_slice(&block),
                    Buffer::Locked(host) => Cuda::host_slice_mut(host).map_err(err)?[..block.len()]
                        .copy_from_slice(&block),
                    Buffer::Device(device) => {
                        Cuda::copy_from_host(stream, &block, device, 0).map_err(err)?;
                    }
                }
                Ok(Block {
                    norms: [full(&name("ln1"))?, full(&name("ln2"))?],
                    held,
                })
            })
            .collect::<Res<Vec<_>>>()?;
        // The file's column of channel `c` and patch `s` of a cell is
        // `4 c + s`; here a cell's rows lie one after another.
        let hidden = cfg.hidden_size as usize;
        let wide = 4 * hidden;
        let merger = floats(file, "mm.patch_merger.weight")?;
        let merger = (0..merger.len()).map(|i| {
            let (row, k) = (i / wide, i % wide);
            merger[row * wide + 4 * (k % hidden) + k / hidden]
        });
        Ok(Self {
            matrices,
            blocks,
            ends: Ends {
                patch: half("v.patch_embd.weight")?,
                pre_norm: full("v.pre_ln.weight")?,
                input_norm: full("mm.input_norm.weight")?,
                merger: Cuda::upload(stream, &halves("mm.patch_merger.weight", merger)?)
                    .map_err(err)?,
                up: half("mm.1.weight")?,
                down: half("mm.2.weight")?,
            },
        })
    }

    /// Bytes on the card of [`Self::load`] with the blocks' matrices there,
    /// and of them alone.
    pub(super) fn bytes(file: &GgufFile, cfg: &PixtralConfig) -> Res<(usize, usize)> {
        let (h, p) = (cfg.hidden_size as usize, cfg.projection_dim as usize);
        let layers = cfg.num_layers as usize;
        let blocks = layers * matrices(file, cfg)?.1;
        let halves = h * cfg.patch_elems() as usize + 4 * h * h + (h + p) * p;
        Ok((blocks + 2 * halves + 4 * (2 * layers + 2) * h, blocks))
    }
}
