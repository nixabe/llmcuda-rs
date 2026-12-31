//! The tower's weights: on the card, or in page-locked host memory and on
//! the card a block at a time; all of them, or a card's half of every block.

use core::ops::Range;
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

/// Which part of every block a card has: all of it, or of two cards one half
/// of the heads and of the feed-forward's inner columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::models::nemochonk) struct Share {
    pub(in crate::models::nemochonk) card: usize,
    pub(in crate::models::nemochonk) of: usize,
}

impl Share {
    /// The shares of a tower on `of` cards.
    pub(in crate::models::nemochonk) fn all(of: usize) -> impl Iterator<Item = Self> {
        (0..of).map(move |card| Self { card, of })
    }

    /// Its part of `n`.
    pub(super) fn part(self, n: usize) -> Range<usize> {
        let each = n / self.of;
        self.card * each..(self.card + 1) * each
    }

    /// Whether a tower of `cfg` can be cut so.
    fn fits(self, cfg: &PixtralConfig) -> bool {
        // Whole heads, and whole blocks of weights in a row.
        let columns = (cfg.hidden_size as usize, cfg.ffn_size as usize);
        self.card < self.of
            && (cfg.num_heads as usize).is_multiple_of(self.of)
            && columns.0.is_multiple_of(32 * self.of)
            && columns.1.is_multiple_of(32 * self.of)
    }
}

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

/// The shape of a block's memory, the same for every block, of `share`.
pub(super) fn matrices(
    file: &GgufFile,
    cfg: &PixtralConfig,
    share: Share,
) -> Res<(Matrices, usize)> {
    if !share.fits(cfg) {
        return Err(err(format!("a tower cut into {} parts", share.of)));
    }
    let h = cfg.hidden_size as usize;
    let (own, f) = (h / share.of, cfg.ffn_size as usize / share.of);
    let shapes = [(3 * own, h), (h, own), (2 * f, h), (h, f)];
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

/// Append to `to` the columns `cols` of the rows `rows` of a matrix `[..][k]`
/// that is stored in blocks of 32 weights, `block` bytes each.
fn cut(
    to: &mut Vec<u8>,
    from: &[u8],
    k: usize,
    block: usize,
    rows: Range<usize>,
    cols: Range<usize>,
) {
    let row = k / 32 * block;
    let some = cols.start / 32 * block..cols.end / 32 * block;
    for whole in from.chunks_exact(row).take(rows.end).skip(rows.start) {
        to.extend_from_slice(&whole[some.clone()]);
    }
}

/// A block's weights.
pub(super) struct Block {
    /// The norms before its attention and its feed-forward.
    pub(super) norms: [CudaSlice<f32>; 2],
    /// [`Matrices`]' memory.
    pub(super) held: Buffer<Cuda, u8>,
}

/// What leads into the blocks, always on the card, on each that has some.
pub(super) struct Entry {
    /// The patch convolution, `[hidden][patch elements]`, in binary16.
    pub(super) patch: CudaSlice<u16>,
    pub(super) pre_norm: CudaSlice<f32>,
}

/// What comes after them, on the first card, its matrices in binary16.
pub(super) struct Exit {
    pub(super) input_norm: CudaSlice<f32>,
    /// `[hidden][4 * hidden]`, reading a cell's four rows one after another.
    pub(super) merger: CudaSlice<u16>,
    pub(super) up: CudaSlice<u16>,
    pub(super) down: CudaSlice<u16>,
}

/// One card's.
pub(super) struct Weights {
    pub(super) matrices: Matrices,
    pub(super) blocks: Vec<Block>,
    pub(super) entry: Entry,
    pub(super) exit: Option<Exit>,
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
    /// The `share` of the tower in `file`, its blocks' matrices in `home`.
    pub(super) fn load(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        cfg: &PixtralConfig,
        share: Share,
        home: Home,
    ) -> Res<Self> {
        check(file, cfg)?;
        let (matrices, bytes) = matrices(file, cfg, share)?;
        let (h, f) = (cfg.hidden_size as usize, cfg.ffn_size as usize);
        // Of each of a block's tensors: its columns, and this card's rows and
        // columns of it. Heads and inner columns are rows of what makes them
        // and columns of what reads them.
        let pieces = [
            (h, share.part(h), 0..h),
            (h, 0..h, share.part(h)),
            (h, share.part(f), 0..h),
            (f, 0..h, share.part(f)),
        ];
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
                for ((m, names), piece) in matrices.iter().zip(PARTS).zip(&pieces) {
                    block.resize(m.at, 0);
                    let (k, rows, cols) = piece;
                    let of_32 = BLOCK_BYTES[usize::from(!m.q8)];
                    for of in names {
                        let name = name(of);
                        let mut some = |bytes: &[u8]| {
                            cut(&mut block, bytes, *k, of_32, rows.clone(), cols.clone());
                        };
                        if m.q8 {
                            let bytes = file.tensor_bytes(&name);
                            some(bytes.ok_or_else(|| err(format!("no `{name}`")))?);
                        } else {
                            let made = halves(&name, floats(file, &name)?)?;
                            let made: Vec<u8> = made.iter().flat_map(|v| v.to_le_bytes()).collect();
                            some(&made);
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
        let entry = Entry {
            patch: half("v.patch_embd.weight")?,
            pre_norm: full("v.pre_ln.weight")?,
        };
        let exit = || {
            // The file's column of channel `c` and patch `s` of a cell is
            // `4 c + s`; here a cell's rows lie one after another.
            let wide = 4 * h;
            let merger = floats(file, "mm.patch_merger.weight")?;
            let merger = (0..merger.len()).map(|i| {
                let (row, k) = (i / wide, i % wide);
                merger[row * wide + 4 * (k % h) + k / h]
            });
            Ok::<_, super::super::NemoError>(Exit {
                input_norm: full("mm.input_norm.weight")?,
                merger: Cuda::upload(stream, &halves("mm.patch_merger.weight", merger)?)
                    .map_err(err)?,
                up: half("mm.1.weight")?,
                down: half("mm.2.weight")?,
            })
        };
        Ok(Self {
            matrices,
            blocks,
            entry,
            exit: (share.card == 0).then(exit).transpose()?,
        })
    }

    /// Bytes on the card of [`Self::load`] with the blocks' matrices there,
    /// and of them alone.
    pub(super) fn bytes(file: &GgufFile, cfg: &PixtralConfig, share: Share) -> Res<(usize, usize)> {
        let (h, p) = (cfg.hidden_size as usize, cfg.projection_dim as usize);
        let layers = cfg.num_layers as usize;
        let blocks = layers * matrices(file, cfg, share)?.1;
        let entry = 2 * h * cfg.patch_elems() as usize + 4 * h;
        let exit = match share.card {
            0 => 2 * (4 * h * h + (h + p) * p) + 4 * h,
            _ => 0,
        };
        Ok((blocks + entry + exit + 4 * 2 * layers * h, blocks))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_shares_of_a_matrix_are_all_of_it() {
        // Four rows of 128 weights in blocks of 32, a byte a block.
        let from: Vec<u8> = (0..16).collect();
        let shares: Vec<_> = Share::all(2).collect();
        let (mut rows, mut cols) = (Vec::new(), [Vec::new(), Vec::new()]);
        for (share, cols) in shares.iter().zip(&mut cols) {
            cut(&mut rows, &from, 128, 1, share.part(4), 0..128);
            cut(cols, &from, 128, 1, 0..4, share.part(128));
        }
        assert_eq!(rows, from);
        assert_eq!(cols[0], [0, 1, 4, 5, 8, 9, 12, 13]);
        assert_eq!(cols[1], [2, 3, 6, 7, 10, 11, 14, 15]);
    }
}
