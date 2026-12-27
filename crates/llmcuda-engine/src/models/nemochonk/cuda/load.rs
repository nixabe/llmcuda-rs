//! From the file onto a device, a tensor or a layer at a time.

use std::sync::Arc;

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

use super::dims::Dims;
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

/// Rows of a matrix of blocks that its products take at a time.
const ROWS_AT_ONCE: usize = 8;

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
}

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
        let (ty, bytes) = self.tensor(name, rows * k)?;
        let blocks = !matches!(ty, GgmlType::F32 | GgmlType::Bf16);
        let format = match ty {
            // Too few rows for those of its format, and few enough for fp32.
            _ if blocks && !rows.is_multiple_of(ROWS_AT_ONCE) => {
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
            GgmlType::F32 => Format::F32(self.floats(name, rows * k)?),
            other => {
                let format = low_bit(other)
                    .ok_or_else(|| err(format!("{name}: no product for {other:?}")))?;
                let sorted = self.place(name, bytes.len(), || format.planes(bytes, rows, k))?;
                Format::LowBit(format, sorted)
            }
        };
        self.file.release_range(bytes);
        Ok(Matrix { format, rows, k })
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
            Ok(Matrix { format, rows, k })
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
        let elements = shape.num_experts * shape.intermediate * width;
        let (ty, bytes) = self.tensor(name, elements)?;
        let format = expert_format(ty)
            .ok_or_else(|| err(format!("{name}: no expert kernels for {ty:?}")))?;
        let layout = shape.layout(matrix, format, shape.intermediate, 0);
        let packed = self.place(name, bytes.len(), || {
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
            Mixer::Recurrent(Box::new(Recurrent {
                q: self.matrix(&name("attn_q"), h * DELTA_KEY, n)?,
                k: self.matrix(&name("attn_k"), h * DELTA_STEPS * DELTA_KEY, n)?,
                v: self.matrix(&name("attn_v"), h * DELTA_STEPS * DELTA_VALUE, n)?,
                gate: self.matrix(&name("attn_gate"), h * DELTA_VALUE, n)?,
                out: self.matrix(&name("attn_output"), n, h * DELTA_VALUE)?,
                alpha: self.matrix(&name("ssm_alpha"), h, n)?,
                beta: self.matrix(&name("ssm_beta"), h * DELTA_STEPS, n)?,
                conv: self.floats(&name("ssm_conv1d"), 4 * h * DELTA_RECORD)?,
                dt: self.floats(&format!("blk.{l}.ssm_dt.bias"), h)?,
                a: self.floats(&name("ssm_a"), h)?,
                norm: self.floats(&name("ssm_norm"), h * DELTA_VALUE)?,
            }))
        };
        let ffn = match ffn {
            NemoFfn::None => None,
            NemoFfn::Dense => {
                let f = nemo.dense_intermediate as usize;
                Some(FeedForward {
                    read: self.read(&name("hc_ffn_read"), &name("ffn_norm"), n)?,
                    up: self.matrix(&name("ffn_up"), f, n)?,
                    down: self.matrix(&name("ffn_down"), n, f)?,
                    experts: None,
                    write: write(self, "ffn")?,
                })
            }
            NemoFfn::Moe => {
                let moe = c.moe().ok_or_else(|| err("no expert configuration"))?;
                let shape = Dims::new(c, nemo)?.experts;
                let (e, latent) = (shape.num_experts, shape.hidden);
                let shared = moe.shared_experts as usize * shape.intermediate;
                let (up, up_exps) = self.stack(&name("ffn_up_exps"), &shape, LowMatrix::Up)?;
                let (down, down_exps) =
                    self.stack(&name("ffn_down_exps"), &shape, LowMatrix::Down)?;
                Some(FeedForward {
                    read: self.read(&name("hc_ffn_read"), &name("ffn_norm"), n)?,
                    up: self.matrix(&name("ffn_up_shexp"), shared, n)?,
                    down: self.matrix(&name("ffn_down_shexp"), n, shared)?,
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
