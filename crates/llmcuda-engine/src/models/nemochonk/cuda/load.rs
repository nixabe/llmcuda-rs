//! From the file onto a device, a tensor or a layer at a time.

use core::ops::Range;
use std::borrow::Cow;
use std::slice::from_ref;
use std::sync::{Arc, OnceLock};

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Element};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hgemm::{IQ4_XS_BYTES, LowBit, bf16_half_exponent, iq4xs_sequential};
use llmcuda_cuda::kernels::moe_low::{LowFormat, LowFormats, LowMatrix, LowShape};
use llmcuda_cuda::kernels::nemo::{
    DELTA_KEY, DELTA_RECORD, DELTA_STEPS, DELTA_VALUE, HEAD_DIM, INDEX_DIM, INDEX_HEADS, Q_HEADS,
    StreamWrite,
};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_kernels::quant::dequantize_tensor;
use llmcuda_model::{ModelConfig, NemoConfig, NemoFfn};

use smallvec::{SmallVec, smallvec};

use super::dims::Dims;
use super::lent;
use super::model::{Attention, Experts, FeedForward, Layer, LayerNorm, Mixer, Read, Recurrent};
use super::weights::{Format, Matrix};
use super::{Res, err};

/// Where a weight's elements on the device come from. [`Upload`] is what
/// serves; a tool can keep one load for several processes with another.
pub trait Place {
    /// `len` elements named `name`, which `host` makes from the file: the
    /// loader reads nothing larger than a bf16 matrix but through it.
    fn place<T: Element>(
        &mut self,
        stream: &Arc<CudaStream>,
        name: &str,
        len: usize,
        host: impl FnOnce() -> Vec<T>,
    ) -> Result<CudaSlice<T>, <Cuda as Backend>::Error>;

    /// A table that stays in host memory.
    fn table(&mut self, name: &str, bytes: &[u8]) -> Box<dyn AsRef<[u8]> + Send + Sync>;
}

/// Reads every weight and copies it to memory of its own.
pub struct Upload;

impl Place for Upload {
    fn place<T: Element>(
        &mut self,
        stream: &Arc<CudaStream>,
        _name: &str,
        _len: usize,
        host: impl FnOnce() -> Vec<T>,
    ) -> Result<CudaSlice<T>, <Cuda as Backend>::Error> {
        Cuda::upload(stream, &host())
    }

    fn table(&mut self, _name: &str, bytes: &[u8]) -> Box<dyn AsRef<[u8]> + Send + Sync> {
        Box::new(bytes.to_vec())
    }
}

/// The codes of Q8_0 blocks as the file stores them.
fn q8_codes(bytes: &[u8]) -> Vec<i8> {
    let blocks = bytes.as_chunks::<34>().0.iter();
    blocks
        .flat_map(|b| b[2..].iter().map(|c| *c as i8))
        .collect()
}

/// Their binary16 scales.
fn q8_scales(bytes: &[u8]) -> Vec<u16> {
    let blocks = bytes.as_chunks::<34>().0.iter();
    blocks.map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
}

fn fp32(bytes: &[u8]) -> Vec<f32> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|&b| f32::from_le_bytes(b)).collect()
}

/// Whether every value of an fp32 tensor is one of bf16: a checkpoint's own,
/// written wider.
fn is_bf16(bytes: &[u8]) -> bool {
    let mut words = bytes.as_chunks::<4>().0.iter();
    words.all(|word| word[..2] == [0, 0])
}

/// That no head's state grows from one token to the next: the log of its decay
/// is a positive number times its factor of `name`, and every factor is finite
/// and not above zero. `NemoKernels::delta` is only as exact as it says for
/// such a state, and a file may have no bound of its own (`ssm.decay_min`).
fn check_decays(name: &str, factors: &[f32]) -> Res<()> {
    let falls = |a: f32| a.is_finite() && a <= 0.0;
    match factors.iter().position(|&a| !falls(a)) {
        None => Ok(()),
        Some(head) => Err(err(format!(
            "{name} is {} for head {head}: a recurrent state that grows is not supported",
            factors[head]
        ))),
    }
}

fn upper_halves(bytes: &[u8]) -> Vec<u8> {
    let words = bytes.as_chunks::<4>().0.iter();
    words.flat_map(|word| [word[2], word[3]]).collect()
}

fn low_bit(ty: GgmlType) -> Option<LowBit> {
    match ty {
        GgmlType::Iq2Xxs => Some(LowBit::Iq2Xxs),
        GgmlType::Iq2S => Some(LowBit::Iq2S),
        GgmlType::Iq3Xxs => Some(LowBit::Iq3Xxs),
        GgmlType::Iq3S => Some(LowBit::Iq3S),
        GgmlType::Q6K => Some(LowBit::Q6K),
        _ => None,
    }
}

fn expert_format(ty: GgmlType) -> Option<LowFormat> {
    match ty {
        GgmlType::Iq2Xxs => Some(LowFormat::Iq2Xxs),
        GgmlType::Iq2S => Some(LowFormat::Iq2S),
        GgmlType::Iq3Xxs => Some(LowFormat::Iq3Xxs),
        GgmlType::Iq3S => Some(LowFormat::Iq3S),
        GgmlType::Iq4Xs => Some(LowFormat::Iq4Xs),
        GgmlType::Q4K => Some(LowFormat::Q4K),
        GgmlType::Q6K => Some(LowFormat::Q6K),
        GgmlType::Mxfp4 => Some(LowFormat::Mxfp4),
        _ => None,
    }
}

/// Rows of a matrix of blocks that its products take at a time: those of a
/// stack, where every matrix is whose rows are no multiple of eight.
const ROWS_AT_ONCE: usize = 4;
/// Fewest rows of a matrix that stays in blocks. The indexer weighs its heads'
/// scores by one of four, which a wide pass would round to binary16 to save
/// some kilobytes.
const FEWEST: usize = 8;

/// The reads and the write of a block with one residual stream and not three:
/// the MTP block's, whose layer is a trunk's otherwise.
pub(super) const ALONE: [f32; 3] = [1.0, 0.0, 0.0];
const ADDS: StreamWrite = StreamWrite {
    mix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    weight: ALONE,
};

pub(super) struct Loader<'a, P> {
    pub(super) file: &'a GgufFile,
    pub(super) stream: &'a Arc<CudaStream>,
    pub(super) to: &'a mut P,
    /// Whether its layers have the one stream.
    pub(super) alone: bool,
    /// Which half of every layer to read, of two.
    pub(super) half: Option<usize>,
}

/// Some rows, or columns, of a matrix, one range behind another.
type Ranges = SmallVec<[Range<usize>; DELTA_STEPS]>;

impl<'a, P: Place> Loader<'a, P> {
    /// A tensor of `elements`: its type and bytes.
    fn tensor(&self, name: &str, elements: usize) -> Res<(GgmlType, &'a [u8])> {
        let found = self.file.tensor(name).zip(self.file.tensor_bytes(name));
        let (info, bytes) = found.ok_or_else(|| err(format!("tensor {name} missing")))?;
        if info.n_elements != elements as u64 {
            return Err(err(format!(
                "{name} has {} elements, not {elements}",
                info.n_elements
            )));
        }
        Ok((info.ggml_type, bytes))
    }

    fn place<T: Element>(
        &mut self,
        name: &str,
        len: usize,
        host: impl FnOnce() -> Vec<T>,
    ) -> Res<CudaSlice<T>> {
        let placed = self.to.place(self.stream, name, len, host).map_err(err)?;
        if placed.len() != len {
            return Err(err(format!("{name}: {} of {len} elements", placed.len())));
        }
        Ok(placed)
    }

    /// The bytes of an fp32 tensor.
    fn fp32_bytes(&self, name: &str, elements: usize) -> Res<&'a [u8]> {
        match self.tensor(name, elements)? {
            (GgmlType::F32, bytes) => Ok(bytes),
            (ty, _) => Err(err(format!("{name} is {ty:?}, not F32"))),
        }
    }

    pub(super) fn floats(&mut self, name: &str, elements: usize) -> Res<CudaSlice<f32>> {
        let bytes = self.fp32_bytes(name, elements)?;
        self.place(name, elements, || fp32(bytes))
    }

    /// A few values, in either width a file has them.
    fn array<const N: usize>(&self, name: &str) -> Res<[f32; N]> {
        let values = match self.tensor(name, N)? {
            (ty @ (GgmlType::F32 | GgmlType::F16), bytes) => dequantize_tensor(ty, bytes),
            (ty, _) => return Err(err(format!("{name} is {ty:?}, not F32 or F16"))),
        };
        Ok(values.map_err(err)?.try_into().expect("N elements"))
    }

    pub(super) fn matrix(&mut self, name: &str, rows: usize, k: usize) -> Res<Matrix> {
        self.part(name, (rows, k), from_ref(&(0..rows)), 0..k)
    }

    /// The rows of a matrix that the card with its layer leaves to another
    /// ([`lent::own`]), if it is one that is shared.
    pub(super) fn rest(&mut self, name: &str) -> Res<Option<Matrix>> {
        let info = self.file.tensor(name);
        let info = info.ok_or_else(|| err(format!("tensor {name} missing")))?;
        let rows = lent::rows_of(info);
        if !lent::has_rest(info.ggml_type, rows) {
            return Ok(None);
        }
        let k = info.n_elements as usize / rows;
        let own = lent::own(rows);
        self.part(name, (rows, k), from_ref(&(own..rows)), 0..k)
            .map(Some)
    }

    /// Of `all`, this card's half, or all.
    fn mine(&self, all: usize) -> Range<usize> {
        match self.half {
            Some(half) => half * all / 2..(half + 1) * all / 2,
            None => 0..all,
        }
    }

    /// Of `steps` times `heads` rows `width` wide each, those of this card's
    /// heads.
    fn of_heads(&self, steps: usize, heads: usize, width: usize) -> Ranges {
        let mine = self.mine(heads);
        match self.half {
            Some(_) => (0..steps)
                .map(|s| (s * heads + mine.start) * width..(s * heads + mine.end) * width)
                .collect(),
            None => smallvec![0..steps * heads * width],
        }
    }

    /// Rows `some` of the matrix `name` `[rows][k]`, of each its columns
    /// `cols`, in whole blocks.
    fn part(
        &mut self,
        name: &str,
        (all, width): (usize, usize),
        some: &[Range<usize>],
        cols: Range<usize>,
    ) -> Res<Matrix> {
        let (ty, bytes) = self.tensor(name, all * width)?;
        let (row, k) = (bytes.len() / all, cols.len());
        // Of the whole tensor and not of a card's half: what a matrix is kept
        // as decides which rows the cards send each other.
        let is_bf16 = ty == GgmlType::F32 && is_bf16(bytes);
        let at = |col: usize| row * col / width;
        let part;
        let (bytes, name) = match some {
            [whole] if whole.len() == all && k == width => (Cow::Borrowed(bytes), name),
            [rows] if k == width => {
                part = format!("{name}@{}", rows.start);
                (
                    Cow::Borrowed(&bytes[rows.start * row..rows.end * row]),
                    &*part,
                )
            }
            _ => {
                part = format!("{name}@{}:{}", some[0].start, cols.start);
                let rows = some.iter().cloned().flatten();
                let of = |r: usize| &bytes[r * row + at(cols.start)..r * row + at(cols.end)];
                (Cow::Owned(rows.flat_map(of).copied().collect()), &*part)
            }
        };
        let rows = some.iter().map(Range::len).sum::<usize>();
        let bytes = &*bytes;
        let blocks = !matches!(ty, GgmlType::F32 | GgmlType::Bf16);
        let format = match ty {
            // Too few rows for those of its format, and few enough for fp32.
            _ if blocks && (rows < FEWEST || !rows.is_multiple_of(ROWS_AT_ONCE)) => {
                let values = dequantize_tensor(ty, bytes).map_err(err)?;
                Format::F32(self.place(name, rows * k, || values)?)
            }
            GgmlType::Q8_0 => {
                let q = self.place(&format!("{name}#q"), rows * k, || q8_codes(bytes))?;
                let d = self.place(&format!("{name}#d"), rows * k / 32, || q8_scales(bytes))?;
                Format::Q8_0(q, d)
            }
            GgmlType::Q4K => Format::Q4K(self.place(name, bytes.len(), || bytes.to_vec())?),
            GgmlType::Iq4Xs => Format::Iq4Xs(self.place(name, bytes.len(), || {
                debug_assert_eq!(bytes.len() % IQ4_XS_BYTES, 0);
                let mut sequential = bytes.to_vec();
                iq4xs_sequential(&mut sequential);
                sequential
            })?),
            GgmlType::Bf16 => {
                let exponent = bf16_half_exponent(bytes);
                Format::Bf16(self.place(name, bytes.len(), || bytes.to_vec())?, exponent)
            }
            // The router: bf16 in every value, and so kept as that.
            GgmlType::F32 if rows >= FEWEST && is_bf16 && k.is_multiple_of(128) => {
                let halves = upper_halves(bytes);
                let exponent = bf16_half_exponent(&halves);
                Format::Bf16(self.place(name, rows * k * 2, || halves)?, exponent)
            }
            GgmlType::F32 => Format::F32(self.place(name, rows * k, || fp32(bytes))?),
            other => {
                let format = low_bit(other)
                    .ok_or_else(|| err(format!("{name}: no product for {other:?}")))?;
                let sorted = self.place(name, bytes.len(), || format.planes(bytes, rows, k))?;
                Format::LowBit(format, sorted)
            }
        };
        if let Some(whole) = self.file.tensor_bytes(name) {
            self.file.release_range(whole);
        }
        Ok(Matrix {
            format,
            kept: OnceLock::new(),
            rows,
            k,
        })
    }

    /// Of an fp32 tensor of rows `width` wide, those in `some`.
    fn floats_of(
        &mut self,
        name: &str,
        all: usize,
        width: usize,
        some: &[Range<usize>],
    ) -> Res<CudaSlice<f32>> {
        if self.half.is_none() {
            return self.floats(name, all * width);
        }
        let bytes = self.fp32_bytes(name, all * width)?;
        let rows = some.iter().cloned().flatten();
        let floats = rows.flat_map(|r| fp32(&bytes[4 * r * width..4 * (r + 1) * width]));
        let floats: Vec<f32> = floats.collect();
        self.place(&format!("{name}@{}", some[0].start), floats.len(), || {
            floats
        })
    }

    /// A Q8_0 matrix over two inputs of `k` end to end, as one of each.
    pub(super) fn halves(&mut self, name: &str, rows: usize, k: usize) -> Res<[Matrix; 2]> {
        let (ty, bytes) = self.tensor(name, 2 * rows * k)?;
        if ty != GgmlType::Q8_0 {
            return Err(err(format!("{name} is {ty:?}, not Q8_0")));
        }
        let mut half = |i: usize| -> Res<Matrix> {
            let part: Vec<u8> = bytes
                .chunks_exact(k / 32 * 34)
                .skip(i)
                .step_by(2)
                .flatten()
                .copied()
                .collect();
            let q = self.place(&format!("{name}#q{i}"), rows * k, || q8_codes(&part))?;
            let d = self.place(&format!("{name}#d{i}"), rows * k / 32, || q8_scales(&part))?;
            let format = Format::Q8_0(q, d);
            Ok(Matrix {
                format,
                kept: OnceLock::new(),
                rows,
                k,
            })
        };
        Ok([half(0)?, half(1)?])
    }

    /// The routed experts' stacks of one of their matrices, packed.
    fn stack(
        &mut self,
        name: &str,
        shape: &LowShape,
        matrix: LowMatrix,
    ) -> Res<(LowFormat, CudaSlice<u8>)> {
        let width = match matrix {
            LowMatrix::Down => shape.output,
            LowMatrix::Gate | LowMatrix::Up => shape.hidden,
        };
        // Of two cards each has a part of every expert's activations.
        let ff = shape.intermediate * if self.half.is_some() { 2 } else { 1 };
        let elements = shape.num_experts * ff * width;
        let (ty, bytes) = self.tensor(name, elements)?;
        let format = expert_format(ty)
            .ok_or_else(|| err(format!("{name}: no expert kernels for {ty:?}")))?;
        let first = self.mine(ff).start;
        let layout = shape.layout(matrix, format, ff, first);
        let len = layout.device_expert_bytes() * shape.num_experts;
        let packed = self.place(&format!("{name}@{first}"), len, || {
            layout.pack(bytes).expect("a whole stack, as checked above")
        })?;
        self.file.release_range(bytes);
        Ok((format, packed))
    }

    fn layer_norm(&mut self, name: &str, n: usize) -> Res<LayerNorm> {
        Ok(LayerNorm {
            weight: self.floats(&format!("{name}.weight"), n)?,
            bias: self.floats(&format!("{name}.bias"), n)?,
        })
    }

    pub(super) fn read(&mut self, weight: &str, norm: &str, n: usize) -> Res<Read> {
        Ok(Read {
            weight: match self.alone {
                true => ALONE,
                false => self.array(weight)?,
            },
            norm: self.floats(norm, n)?,
        })
    }

    /// Block `l`, whose mixer is attention if it `attends`.
    pub(super) fn layer(
        &mut self,
        c: &ModelConfig,
        nemo: &NemoConfig,
        l: usize,
        attends: bool,
        ffn: NemoFfn,
    ) -> Res<Layer> {
        let n = c.hidden_size as usize;
        let name = |s: &str| format!("blk.{l}.{s}.weight");
        let write = |this: &Self, block: &str| -> Res<StreamWrite> {
            if this.alone {
                return Ok(ADDS);
            }
            Ok(StreamWrite {
                mix: this.array(&name(&format!("hc_{block}_mix")))?,
                weight: this.array(&name(&format!("hc_{block}_write")))?,
            })
        };
        let mixer = if attends {
            let q = Q_HEADS * HEAD_DIM;
            Mixer::Attention(Box::new(Attention {
                q: self.matrix(&name("attn_q"), q, n)?,
                k: self.matrix(&name("attn_k"), HEAD_DIM, n)?,
                v: self.matrix(&name("attn_v"), HEAD_DIM, n)?,
                out: self.matrix(&name("attn_output"), n, q)?,
                index_k: self.matrix(&name("indexer.attn_k"), INDEX_DIM, n)?,
                index_k_norm: self.layer_norm(&format!("blk.{l}.indexer.k_norm"), INDEX_DIM)?,
                index_q: self.matrix(&name("indexer.attn_q_b"), INDEX_HEADS * INDEX_DIM, n)?,
                index_q_norm: self.layer_norm(&format!("blk.{l}.indexer.q_norm"), n)?,
                index_weight: self.matrix(&name("indexer.proj"), INDEX_HEADS, n)?,
            }))
        } else {
            let h = c.gdn.qk_heads as usize;
            let (keys, values) = (DELTA_STEPS * h * DELTA_KEY, DELTA_STEPS * h * DELTA_VALUE);
            let (q, k) = (
                self.of_heads(1, h, DELTA_KEY),
                self.of_heads(DELTA_STEPS, h, DELTA_KEY),
            );
            let v = self.of_heads(DELTA_STEPS, h, DELTA_VALUE);
            let gate = self.of_heads(1, h, DELTA_VALUE);
            let (heads, steps) = (self.of_heads(1, h, 1), self.of_heads(DELTA_STEPS, h, 1));
            // The convolution's channels are those three, one behind another.
            let behind = |some: &Ranges, at: usize| -> Ranges {
                some.iter().map(|r| r.start + at..r.end + at).collect()
            };
            let mut channels = q.clone();
            channels.extend(behind(&k, h * DELTA_KEY));
            channels.extend(behind(&v, h * DELTA_KEY + keys));
            let (width, all) = (h * DELTA_VALUE, h * DELTA_RECORD);
            let factors = name("ssm_a");
            check_decays(&factors, &fp32(self.fp32_bytes(&factors, h)?))?;
            Mixer::Recurrent(Box::new(Recurrent {
                q: self.part(&name("attn_q"), (h * DELTA_KEY, n), &q, 0..n)?,
                k: self.part(&name("attn_k"), (keys, n), &k, 0..n)?,
                v: self.part(&name("attn_v"), (values, n), &v, 0..n)?,
                gate: self.part(&name("attn_gate"), (width, n), &gate, 0..n)?,
                out: self.part(
                    &name("attn_output"),
                    (n, width),
                    from_ref(&(0..n)),
                    gate[0].clone(),
                )?,
                alpha: self.part(&name("ssm_alpha"), (h, n), &heads, 0..n)?,
                beta: self.part(&name("ssm_beta"), (h * DELTA_STEPS, n), &steps, 0..n)?,
                conv: self.floats_of(&name("ssm_conv1d"), all, 4, &channels)?,
                dt: self.floats_of(&format!("blk.{l}.ssm_dt.bias"), h, 1, &heads)?,
                a: self.floats_of(&factors, h, 1, &heads)?,
                norm: self.floats_of(&name("ssm_norm"), width, 1, &gate)?,
            }))
        };
        let ffn = match ffn {
            NemoFfn::None => None,
            NemoFfn::Dense => {
                let f = nemo.dense_intermediate as usize;
                let mine = self.mine(f);
                Some(FeedForward {
                    read: self.read(&name("hc_ffn_read"), &name("ffn_norm"), n)?,
                    up: self.part(&name("ffn_up"), (f, n), from_ref(&mine), 0..n)?,
                    down: self.part(&name("ffn_down"), (n, f), from_ref(&(0..n)), mine)?,
                    experts: None,
                    write: write(self, "ffn")?,
                })
            }
            NemoFfn::Moe => {
                let dims = Dims::new(c, nemo)?;
                let shared = dims.shared;
                let dims = if self.half.is_some() {
                    dims.halved()?
                } else {
                    dims
                };
                let shape = dims.experts;
                let (e, latent, mine) = (shape.num_experts, shape.hidden, self.mine(shared));
                let (up, up_exps) = self.stack(&name("ffn_up_exps"), &shape, LowMatrix::Up)?;
                let (down, down_exps) =
                    self.stack(&name("ffn_down_exps"), &shape, LowMatrix::Down)?;
                Some(FeedForward {
                    read: self.read(&name("hc_ffn_read"), &name("ffn_norm"), n)?,
                    up: self.part(&name("ffn_up_shexp"), (shared, n), from_ref(&mine), 0..n)?,
                    down: self.part(
                        &name("ffn_down_shexp"),
                        (n, shared),
                        from_ref(&(0..n)),
                        mine,
                    )?,
                    experts: Some(Experts {
                        read: self.read(&name("hc_moe_read"), &name("ffn_pre_exp_norm"), n)?,
                        router: self.matrix(&name("ffn_gate_inp"), e, n)?,
                        bias: self.floats(&format!("blk.{l}.exp_probs_b.bias"), e)?,
                        narrow: self.matrix(&name("ffn_latent_down"), latent, n)?,
                        up: up_exps,
                        down: down_exps,
                        formats: LowFormats {
                            gate: None,
                            up,
                            down,
                        },
                        norm: self.floats(&name("ffn_routed_norm"), latent)?,
                        widen: self.matrix(&name("ffn_latent_up"), n, latent)?,
                    }),
                    write: write(self, "ffn")?,
                })
            }
        };
        Ok(Layer {
            read: self.read(&name("hc_attn_read"), &name("attn_norm"), n)?,
            mixer,
            write: write(self, "attn")?,
            ffn,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_factor_that_would_make_a_state_grow_is_refused() {
        let check = |factors: &[f32]| check_decays("blk.0.ssm_a", factors);
        assert!(check(&[-2549.7, -7.4e-6, -1e-45, -0.0, 0.0, f32::MIN]).is_ok());
        assert!(check(&[]).is_ok());
        let grows = [1e-45, 7.4e-6, 1.0, f32::MAX];
        let none = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        for a in grows.into_iter().chain(none) {
            for head in 0..3 {
                let mut factors = [-1.0; 3];
                factors[head] = a;
                let refused = check(&factors).unwrap_err().to_string();
                assert!(refused.contains(&format!("blk.0.ssm_a is {a} for head {head}")));
            }
        }
    }
}
