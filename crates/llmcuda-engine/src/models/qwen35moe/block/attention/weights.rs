//! One layer's weights, as the file has them and repacked for the tensor cores.

use std::sync::{Arc, Mutex};

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hgemm::bf16_half_exponent;
use llmcuda_cuda::kernels::lm_head::HeadFormat;
use llmcuda_cuda::kernels::mma::MmaKernels;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::config::ModelConfig;
use llmcuda_model::weights::{Directory, Role};

use super::block::GatedAttentionBlock;
use super::error::AttentionBlockError;
use crate::models::qwen35moe::weights::DeviceWeights;

/// Shape-independent device weights for one Gated Attention layer.
///
/// The ordinary and split-layout copies are shared by every fixed-token
/// shape. `int8` is populated while a shape is built, never in a forward
/// pass, so lazy construction does not put an allocation on the hot path.
pub(crate) struct AttentionLayerWeights {
    /// `None` on `qwen4exp`, whose stream mixer hands the block an input
    /// that is already normalized.
    pub(super) w_input_norm: Option<CudaSlice<f32>>,
    pub(super) w_q_norm: CudaSlice<f32>,
    pub(super) w_k_norm: CudaSlice<f32>,
    pub(super) w_qgate: CudaSlice<u8>,
    pub(super) w_k: CudaSlice<u8>,
    pub(super) w_v: CudaSlice<u8>,
    pub(super) w_out: CudaSlice<u8>,
    pub(super) formats: ProjectionFormats,
    /// Per projection (qgate, k, v, out), the power of two a bf16 tensor is
    /// scaled by on its way to fp16 — see [`bf16_half_exponent`]. Zero for
    /// every other format.
    pub(super) bf16_exponents: [i32; 4],
    pub(super) int8: Mutex<Option<Arc<AttnInt8>>>,
}

impl AttentionLayerWeights {
    /// Whether any projection of this layer is stored in a format that reaches
    /// tensor cores only through [`AttnScratch::enable_half_gemm`] (bf16 or
    /// K-quants).
    pub(crate) fn has_non_q8_half_projection(&self) -> bool {
        let f = self.formats;
        [f.qgate, f.k, f.v, f.out].iter().any(|fmt| {
            matches!(
                fmt,
                HeadFormat::Bf16 | HeadFormat::Q6K | HeadFormat::Q5K | HeadFormat::Q4K
            )
        })
    }
}

/// How each of the four projections is stored, read from the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ProjectionFormats {
    pub(super) qgate: HeadFormat,
    pub(super) k: HeadFormat,
    pub(super) v: HeadFormat,
    pub(super) out: HeadFormat,
}

impl ProjectionFormats {
    /// Whether *any* of the four is Q8_0, which is what makes a repack worth
    /// building at all.
    ///
    /// `AttnInt8::repack` reads Q8_0 blocks and splits them into int8 quants
    /// and fp16 scales; there is nothing for it to split in a bf16 tensor,
    /// and converting one *would* be a weight requantization — a change to
    /// the model, not a change to its layout. So a bf16 projection stays on
    /// the GEMV path.
    ///
    /// What it does **not** do any more is take its neighbours with it. This
    /// predicate used to be `all`, and the difference was expensive: the
    /// `qwen35` file stores `attn_q`/`attn_k`/`attn_v` as bf16 and
    /// `attn_output` as Q8_0, so one `all` put the whole attention block on
    /// the fp32 path at prefill width. `qwen35moe` stores all four Q8_0 and
    /// is unaffected either way — every projection was on the integer path
    /// before and still is. See `docs/BENCHMARKS.md`.
    pub(super) fn any_q8_0(self) -> bool {
        if all_or_nothing_int8() {
            return [self.qgate, self.k, self.v, self.out]
                .iter()
                .all(|f| *f == HeadFormat::Q8_0);
        }
        [self.qgate, self.k, self.v, self.out].contains(&HeadFormat::Q8_0)
    }
}

/// `LLMCUDA_ATTN_INT8_ALL_OR_NOTHING=1` restores the predicate this block used
/// before per-projection gating: the integer path is taken only when all four
/// projections are Q8_0, and one bf16 tensor puts the whole layer on the GEMV.
///
/// It exists to A/B the change on a mixed-format file. On `qwen35moe`, where
/// every projection is Q8_0, the two predicates agree and the flag is a
/// no-op — which is the property this knob is there to let you verify rather
/// than assert. Read once per layer at construction, never on a forward pass.
fn all_or_nothing_int8() -> bool {
    std::env::var_os("LLMCUDA_ATTN_INT8_ALL_OR_NOTHING").is_some()
}

/// One attention layer's Q8_0 projections in the split int8 layout.
///
/// Q8_0 interleaves a 2-byte scale with every 32 quants, so a 34-byte stride
/// puts every operand load off a 4-byte boundary and the tensor-core fragment
/// load faults. Splitting the quants from the scales into two arrays is what
/// makes the load legal, and it is worth about 12x over assembling the
/// operands byte by byte in place.
///
/// Costs about 29.0 MB per layer on top of the Q8_0 the block already holds —
/// the same quants and the same fp16 scale per 32, moved into two aligned
/// arrays. The repack is a re-layout at Q8_0's own 1.0625 bytes an element,
/// not a widening; see [`MmaKernels::repack_q8_0_half`] for what widening it
/// used to cost.
pub(super) struct AttnInt8 {
    pub(super) mma: MmaKernels,
    pub(super) qgate: Option<Int8Projection>,
    pub(super) k: Option<Int8Projection>,
    pub(super) v: Option<Int8Projection>,
    pub(super) out: Option<Int8Projection>,
}

/// One projection repacked into split int8 quants and fp16 scales.
type Int8Projection = (CudaSlice<i8>, CudaSlice<u16>);

impl AttnInt8 {
    /// Whether any projection reading `normed` is on the integer path.
    ///
    /// Steps 2 and 5 share one quantization of the RMSNormed residual
    /// stream, so it is worth paying for if *any* of the three takes it and
    /// wasted if none do.
    pub(super) fn any_from_normed(&self) -> bool {
        self.qgate.is_some() || self.k.is_some() || self.v.is_some()
    }
}

impl AttnInt8 {
    /// Repack this layer's four Q8_0 projections into the split layout.
    ///
    /// Runs once, at construction. The element counts are passed rather than
    /// derived because `qgate` is `hidden x 2*q_dim` and `out` is
    /// `q_dim x hidden` — deriving them here would duplicate the shape
    /// reasoning that `new` already did against the file's directory.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn repack(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        formats: ProjectionFormats,
        w_qgate: &CudaSlice<u8>,
        w_k: &CudaSlice<u8>,
        w_v: &CudaSlice<u8>,
        w_out: &CudaSlice<u8>,
        qgate_elems: usize,
        kv_elems: usize,
        out_elems: usize,
    ) -> Result<Self, AttentionBlockError> {
        let mma = MmaKernels::new(ctx)?;
        // Per projection, not per layer. A tensor this repack cannot read
        // stays `None` and its projection runs the GEMV; the ones beside it
        // keep the tensor cores.
        let one = |format: HeadFormat,
                   src: &CudaSlice<u8>,
                   elements: usize|
         -> Result<Option<Int8Projection>, AttentionBlockError> {
            if format != HeadFormat::Q8_0 {
                return Ok(None);
            }
            let mut q = Cuda::alloc_zeros::<i8>(stream, elements)?;
            let mut sc = Cuda::alloc_zeros::<u16>(stream, elements / 32)?;
            mma.repack_q8_0_half(stream, src, &mut q, &mut sc, elements)?;
            Ok(Some((q, sc)))
        };
        Ok(Self {
            qgate: one(formats.qgate, w_qgate, qgate_elems)?,
            k: one(formats.k, w_k, kv_elems)?,
            v: one(formats.v, w_v, kv_elems)?,
            out: one(formats.out, w_out, out_elems)?,
            mma,
        })
    }
}

impl GatedAttentionBlock {
    /// The three norms come out of the arena, the four projections out of
    /// the file: `directory` must have been resolved against `file`, and
    /// the arena need not hold the projections at all.
    pub(super) fn load_weights(
        stream: &Arc<CudaStream>,
        weights: &DeviceWeights,
        file: &GgufFile,
        directory: &Directory<'_>,
        config: &ModelConfig,
        layer: u32,
        as_q8_0: bool,
    ) -> Result<AttentionLayerWeights, AttentionBlockError> {
        let a = config.attention;
        let hidden = config.hidden_size as usize;
        let head_dim = a.head_dim as usize;
        let q_heads = a.q_heads as usize;
        let kv_heads = a.kv_heads as usize;
        let q_dim = q_heads * head_dim;
        let kv_dim = kv_heads * head_dim;

        let h = hidden as u64;
        // Absent from the schema the directory was resolved against, on an
        // architecture with no layer norm.
        let w_input_norm = match directory.find(Role::InputNorm, Some(layer)) {
            Some(_) => Some(f32_weight(weights, stream, Role::InputNorm, layer, &[h])?),
            None => None,
        };
        let w_q_norm = f32_weight(weights, stream, Role::AttnQNorm, layer, &[head_dim as u64])?;
        let w_k_norm = f32_weight(weights, stream, Role::AttnKNorm, layer, &[head_dim as u64])?;
        let projection = |role: Role, dims: &[u64]| {
            projection_weight(file, directory, stream, role, layer, dims, as_q8_0)
        };
        let (w_qgate, f_qgate, e_qgate) = projection(Role::AttnQGate, &[h, 2 * q_dim as u64])?;
        let (w_k, f_k, e_k) = projection(Role::AttnK, &[h, kv_dim as u64])?;
        let (w_v, f_v, e_v) = projection(Role::AttnV, &[h, kv_dim as u64])?;
        let (w_out, f_out, e_out) = projection(Role::AttnOut, &[q_dim as u64, h])?;

        Ok(AttentionLayerWeights {
            w_input_norm,
            w_q_norm,
            w_k_norm,
            w_qgate,
            w_k,
            w_v,
            w_out,
            formats: ProjectionFormats {
                qgate: f_qgate,
                k: f_k,
                v: f_v,
                out: f_out,
            },
            bf16_exponents: [e_qgate, e_k, e_v, e_out],
            int8: Mutex::new(None),
        })
    }
}

/// Upload a projection into a typed buffer, keeping its format.
///
/// The two model files do not agree on that format: `qwen35moe` stores all
/// four projections Q8_0, while `qwen35` stores `attn_q`, `attn_k` and
/// `attn_v` as bf16 and only `attn_output` as Q8_0. Reading it out of the
/// placement rather than assuming it is what lets one block serve both — and
/// what makes a third format fail by name instead of being unpacked as
/// something it is not.
///
/// Uploaded straight from the mapped file: this is the tensor's only copy
/// on the device, so the arena is not consulted and need not hold it.
///
/// With `as_q8_0`, a tensor in any other quantized format is encoded again
/// as Q8_0 on its way up (`llmcuda_kernels::quant::requantize_q8_0`), so
/// that it takes the tensor cores at prefill width: a change to its values,
/// which only a caller that has decided to give them up asks for.
fn projection_weight(
    file: &GgufFile,
    directory: &Directory<'_>,
    stream: &Arc<CudaStream>,
    role: Role,
    layer: u32,
    dims: &[u64],
    as_q8_0: bool,
) -> Result<(CudaSlice<u8>, HeadFormat, i32), AttentionBlockError> {
    let entry = directory
        .find(role, Some(layer))
        .ok_or(AttentionBlockError::MissingWeight { role, layer })?;
    let found = entry.info.ggml_type;
    if as_q8_0 && !matches!(found, GgmlType::Q8_0 | GgmlType::Bf16 | GgmlType::F16) {
        if entry.info.dims != dims {
            return Err(AttentionBlockError::WrongShape {
                role,
                layer,
                expected: dims.to_vec(),
                found: entry.info.dims.clone(),
            });
        }
        let bytes = file
            .tensor_bytes(&entry.spec.name)
            .ok_or(AttentionBlockError::MissingWeight { role, layer })?;
        let q8 = llmcuda_kernels::quant::requantize_q8_0(found, bytes)
            .map_err(|_| AttentionBlockError::WrongQuant { role, layer, found })?;
        return Ok((Cuda::upload(stream, q8.as_slice())?, HeadFormat::Q8_0, 0));
    }
    let format = match entry.info.ggml_type {
        GgmlType::Q8_0 => HeadFormat::Q8_0,
        GgmlType::Bf16 => HeadFormat::Bf16,
        GgmlType::Q6K => HeadFormat::Q6K,
        GgmlType::F16 => HeadFormat::F16,
        // The projection kernels' fallback body reads these as it reads
        // Q6_K: in fp32 at every width, with no tensor-core form.
        GgmlType::Q4_0 => HeadFormat::Q4_0,
        GgmlType::Q4K => HeadFormat::Q4K,
        GgmlType::Q5K => HeadFormat::Q5K,
        found => {
            return Err(AttentionBlockError::WrongQuant { role, layer, found });
        }
    };
    if entry.info.dims != dims {
        return Err(AttentionBlockError::WrongShape {
            role,
            layer,
            expected: dims.to_vec(),
            found: entry.info.dims.clone(),
        });
    }
    let bytes = file
        .tensor_bytes(&entry.spec.name)
        .ok_or(AttentionBlockError::MissingWeight { role, layer })?;
    // Only the bf16 tensors take a scale on their way to fp16; reading the
    // max of every other format here would be load time for nothing.
    let exponent = if format == HeadFormat::Bf16 {
        bf16_half_exponent(bytes)
    } else {
        0
    };
    Ok((Cuda::upload(stream, bytes)?, format, exponent))
}

/// Copy a resident f32 norm vector into a typed buffer.
fn f32_weight(
    weights: &DeviceWeights,
    stream: &Arc<CudaStream>,
    role: Role,
    layer: u32,
    dims: &[u64],
) -> Result<CudaSlice<f32>, AttentionBlockError> {
    let placement = weights
        .find(role, Some(layer))
        .ok_or(AttentionBlockError::MissingWeight { role, layer })?;
    if placement.ggml_type != GgmlType::F32 {
        return Err(AttentionBlockError::WrongQuant {
            role,
            layer,
            found: placement.ggml_type,
        });
    }
    if placement.dims != dims {
        return Err(AttentionBlockError::WrongShape {
            role,
            layer,
            expected: dims.to_vec(),
            found: placement.dims.clone(),
        });
    }
    let bytes = weights.arena().read(stream, &placement.alloc)?;
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    Ok(Cuda::upload(stream, values.as_slice())?)
}

/// Layers of `config` that are this block shape.
///
/// Derived from the pattern rather than listed, so a config change cannot
/// leave a hardcoded list behind. For Qwen3.6 this is 3, 7, ... 39.
pub fn attention_layers(config: &ModelConfig) -> impl Iterator<Item = u32> + '_ {
    (0..config.num_layers).filter(move |&l| l % config.pattern_period == config.attention_offset)
}
