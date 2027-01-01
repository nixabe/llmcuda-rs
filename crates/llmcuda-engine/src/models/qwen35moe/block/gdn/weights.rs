//! One layer's weights, as the file has them and repacked for the tensor cores.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::weights::{Directory, Role};

use super::error::GdnBlockError;
use super::tiles::{ProjQuant, Projection};

/// One projection of [`GdnBlock::project_repacked`](super::block::GdnBlock::project_repacked): a repacked matrix's
/// quants and scales, where its output goes, and how many rows it has.
pub type RepackedProjection<'a> = (
    &'a CudaSlice<i8>,
    &'a CudaSlice<u16>,
    &'a mut CudaSlice<f32>,
    usize,
);

/// Map a GDN projection to the fp16 tensor-core weight view when either its
/// Q8_0 split repack is present or the raw bytes are a K-quant served by
/// `HgemmKernels`.
pub(super) fn gdn_half_weight<'a>(
    split: Option<(&'a CudaSlice<i8>, &'a CudaSlice<u16>)>,
    raw: Option<&'a CudaSlice<u8>>,
    fmt: ProjQuant,
) -> Option<llmcuda_cuda::kernels::hgemm::HalfWeight<'a>> {
    use llmcuda_cuda::kernels::hgemm::{HalfWeight, K_QUANTS};
    if let Some((q, scales)) = split {
        return Some(HalfWeight::Q8_0 { q, scales });
    }
    let bytes = raw?;
    if !K_QUANTS {
        return None;
    }
    match fmt {
        ProjQuant::Q6K => Some(HalfWeight::Q6K { bytes }),
        ProjQuant::Q5K => Some(HalfWeight::Q5K { bytes }),
        ProjQuant::Q4K => Some(HalfWeight::Q4K { bytes }),
        _ => None,
    }
}

/// One Gated DeltaNet layer's weights, resident on the device.
///
/// Held as owned allocations rather than as views into a
/// [`crate::DeviceWeights`] arena because [`LayerOpsKernels`](llmcuda_cuda::kernels::layer_ops::LayerOpsKernels) takes
/// `&CudaSlice<f32>` for its norm and convolution weights, which a byte-arena
/// view cannot satisfy. The three large matrices stay quantized exactly as the
/// file stores them; only the norm vectors, the convolution filters and the two
/// small gate projections are unpacked, and those are 660 KiB per layer.
///
/// The three projections are `Option` because a Q8_0 one need not be here
/// at all: every width the engine builds reads its split int8 repack
/// ([`GdnLayerInt8`]), so [`crate::models::qwen35moe::forward::Forward`] loads with the arena
/// not carrying the file's layout of it and repacks from a transient upload.
/// `None` with a Q8_0 tag means exactly that. Any other format has no
/// repack, so its stored bytes are the only copy and are always `Some`.
/// [`Self::upload`] fills all three, for the tests that drive the block
/// alone.
pub struct GdnLayerWeights {
    /// `attn_norm.weight`, `[hidden]`.
    /// `None` on `qwen4exp`, whose stream mixer hands the block an input
    /// that is already normalized.
    pub input_norm: Option<CudaSlice<f32>>,
    /// `attn_qkv.weight`, `[hidden, conv_dim]`, in [`Self::qkv_fmt`].
    pub qkv: Option<CudaSlice<u8>>,
    /// `attn_gate.weight`, `[hidden, value_dim]` — the output gate `z`.
    pub gate: Option<CudaSlice<u8>>,
    /// `ssm_conv1d.weight`, `[conv_kernel, conv_dim]`, i.e. `conv_dim` rows of
    /// `conv_kernel` taps, which is what [`LayerOpsKernels::conv1d`](llmcuda_cuda::kernels::layer_ops::LayerOpsKernels::conv1d) wants.
    pub conv1d: CudaSlice<f32>,
    /// `ssm_alpha.weight`, `[hidden, value_heads]`.
    pub alpha: GateProjection,
    /// `ssm_beta.weight`, `[hidden, value_heads]`.
    pub beta: GateProjection,
    /// `ssm_dt.bias`, `[value_heads]`.
    pub dt_bias: CudaSlice<f32>,
    /// `ssm_a`, `[value_heads]`, **already negated in the file**.
    pub a: CudaSlice<f32>,
    /// `ssm_norm.weight`, `[head_dim]`.
    pub ssm_norm: CudaSlice<f32>,
    /// `ssm_out.weight`, `[value_dim, hidden]`.
    pub out: Option<CudaSlice<u8>>,
    /// How `qkv`, `gate` and `out` are stored.
    ///
    /// Q8_0 in both shipped files, and a community quant may store any format
    /// [`ProjQuant`] names. The tag travels with the bytes for the same
    /// reason it does everywhere else here: `alias_q8_0` once read a format
    /// and discarded it, and a Q6_K `attn_qkv` was unpacked as Q8_0 without
    /// an error anywhere (`ea1c83d`).
    pub qkv_fmt: ProjQuant,
    /// See [`Self::qkv_fmt`].
    pub gate_fmt: ProjQuant,
    /// See [`Self::qkv_fmt`].
    pub out_fmt: ProjQuant,
}

impl GdnLayerWeights {
    /// What the projections read: the normalized input, or the input itself
    /// for a layer that has no norm of its own (`qwen4exp`'s).
    pub(super) fn normed<'a>(
        &self,
        hidden: &'a CudaSlice<f32>,
        normed: &'a CudaSlice<f32>,
    ) -> &'a CudaSlice<f32> {
        match self.input_norm {
            Some(_) => normed,
            None => hidden,
        }
    }

    /// `attn_qkv` as a [`Projection`], in whichever form it is stored.
    ///
    /// Errs with [`GdnBlockError::ProjectionNotResident`] when the tensor
    /// lives only in its int8 repack; see the type docs.
    pub fn qkv_projection(&self) -> Result<Projection<'_>, GdnBlockError> {
        Self::projection(Role::GdnQkv, self.qkv.as_ref(), self.qkv_fmt)
    }

    /// `attn_gate` as a [`Projection`]. See [`Self::qkv_projection`].
    pub fn gate_projection(&self) -> Result<Projection<'_>, GdnBlockError> {
        Self::projection(Role::GdnGate, self.gate.as_ref(), self.gate_fmt)
    }

    /// `ssm_out` as a [`Projection`]. See [`Self::qkv_projection`].
    pub fn out_projection(&self) -> Result<Projection<'_>, GdnBlockError> {
        Self::projection(Role::GdnOut, self.out.as_ref(), self.out_fmt)
    }

    /// Whether all three projections are resident in their stored format,
    /// i.e. whether the paths that do not read the int8 repack can run.
    pub fn stored_projections_resident(&self) -> bool {
        self.qkv.is_some() && self.gate.is_some() && self.out.is_some()
    }

    /// Q8_0 keeps [`Projection::Q8_0`] and with it the tiled kernels and the
    /// int8 repack; everything else takes the plain generic path. Routing
    /// Q8_0 through `Projection::Quant` would be *correct* and would cost
    /// 59.1% of a 512-token prefill, which is what the token tile bought.
    fn projection(
        role: Role,
        bytes: Option<&CudaSlice<u8>>,
        fmt: ProjQuant,
    ) -> Result<Projection<'_>, GdnBlockError> {
        let bytes = bytes.ok_or(GdnBlockError::ProjectionNotResident { role })?;
        Ok(match fmt {
            ProjQuant::Q8_0 => Projection::Q8_0(bytes),
            other => Projection::Quant(bytes, other),
        })
    }
}

/// `ssm_alpha` / `ssm_beta` in whichever format the file stores them.
///
/// `Qwen3.6-35B-A3B-UD-Q6_K_XL` has them f32 and `Qwen3.8-27B-UD-Q8_K_XL` has
/// them Q8_0; a uniform community quant of either has them Q6_K. All three are
/// `[hidden, value_heads]` — the two smallest matrices in the layer — and all
/// three reach the same fused gate kernel, which has an instantiation per
/// format and per token tile; see `GDN_GATES_Q8` and `GDN_GATES_Q6K`.
pub enum GateProjection {
    /// Stored f32, read as-is.
    F32(CudaSlice<f32>),
    /// Stored Q8_0, unpacked in the kernel's inner loop.
    Q8_0(CudaSlice<u8>),
    /// Stored Q6_K — what a uniform community quant holds these as.
    Q6K(CudaSlice<u8>),
    /// Stored bf16, widened in the kernel's inner loop.
    Bf16(CudaSlice<u8>),
}

/// Which of [`GateProjection`]'s forms a pair is in.
///
/// The gate kernel has an instantiation per format and per token tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateFormat {
    /// `gdn_alpha_beta_gates{,_t1}`.
    F32,
    /// `gdn_alpha_beta_gates_q8{,_t1}`.
    Q8_0,
    /// `gdn_alpha_beta_gates_q6k{,_t1}`.
    Q6K,
    /// `gdn_alpha_beta_gates_bf16{,_t1}`.
    Bf16,
}

impl GateProjection {
    /// Elements the tensor holds.
    pub fn elements(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Q8_0(v) => v.len() / 34 * 32,
            Self::Q6K(v) => v.len() / 210 * 256,
            Self::Bf16(v) => v.len() / 2,
        }
    }

    /// Which form this is.
    pub fn format(&self) -> GateFormat {
        match self {
            Self::F32(_) => GateFormat::F32,
            Self::Q8_0(_) => GateFormat::Q8_0,
            Self::Q6K(_) => GateFormat::Q6K,
            Self::Bf16(_) => GateFormat::Bf16,
        }
    }

    /// Borrow it as a [`Projection`], for the generic projection path.
    ///
    /// `alpha_beta_gates` does not go through this — it dispatches on the
    /// *pair* so both gates share one launch — but anything projecting a
    /// single gate does.
    pub fn as_projection(&self) -> Projection<'_> {
        match self {
            Self::F32(v) => Projection::F32(v),
            Self::Q8_0(v) => Projection::Q8_0(v),
            Self::Q6K(v) => Projection::Quant(v, ProjQuant::Q6K),
            Self::Bf16(v) => Projection::Quant(v, ProjQuant::Bf16),
        }
    }
}

/// One layer's Q8_0 projections, repacked for the integer tensor cores.
///
/// The same numbers [`GdnLayerWeights`] holds, with the scales lifted out of
/// the 34-byte blocks so every operand load in `mma_q8_0_proj_split` is
/// aligned. Reading the on-disk layout directly measured 1% of the tensor
/// cores' peak — slower than the fp32 kernel — so this repack is what makes
/// the instruction usable at all. See `docs/BENCHMARKS.md`.
///
/// Costs about 37.7 MiB per layer, 1.13 GiB over the 30 Gated DeltaNet
/// layers. Every width reads it, so the engine loads with those three
/// tensors kept out of the arena and this is their only resident form (see
/// [`GdnLayerWeights`]). Built once at construction rather than per pass.
pub struct GdnLayerInt8 {
    pub(super) qkv: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
    pub(super) gate: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
    pub(super) out: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
}

impl GdnLayerInt8 {
    /// Assemble a layer from three repacked projections, each a
    /// [`GdnBlock::repack_projection`](super::block::GdnBlock::repack_projection) result for the role named.
    pub fn from_parts(
        qkv: (CudaSlice<i8>, CudaSlice<u16>),
        gate: (CudaSlice<i8>, CudaSlice<u16>),
        out: (CudaSlice<i8>, CudaSlice<u16>),
    ) -> Self {
        Self {
            qkv: Some(qkv),
            gate: Some(gate),
            out: Some(out),
        }
    }

    /// Assemble a layer where only the Q8_0 projections were repacked.
    /// Returns `None` when none of the three is Q8_0.
    pub fn from_options(
        qkv: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
        gate: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
        out: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
    ) -> Option<Self> {
        if qkv.is_none() && gate.is_none() && out.is_none() {
            return None;
        }
        Some(Self { qkv, gate, out })
    }

    /// Device bytes held.
    pub fn bytes(&self) -> u64 {
        let one = |p: &Option<(CudaSlice<i8>, CudaSlice<u16>)>| -> usize {
            p.as_ref()
                .map_or(0, |(q, s)| q.len() + s.len() * size_of::<u16>())
        };
        (one(&self.qkv) + one(&self.gate) + one(&self.out)) as u64
    }

    /// The repacked qkv projection, if `attn_qkv` is Q8_0.
    pub fn qkv_opt(&self) -> Option<(&CudaSlice<i8>, &CudaSlice<u16>)> {
        self.qkv.as_ref().map(|(q, s)| (q, s))
    }

    /// The repacked output gate projection, if `attn_gate` is Q8_0.
    pub fn gate_opt(&self) -> Option<(&CudaSlice<i8>, &CudaSlice<u16>)> {
        self.gate.as_ref().map(|(q, s)| (q, s))
    }

    /// The repacked output projection, if `ssm_out` is Q8_0.
    pub fn out_opt(&self) -> Option<(&CudaSlice<i8>, &CudaSlice<u16>)> {
        self.out.as_ref().map(|(q, s)| (q, s))
    }

    /// The repacked qkv projection: split-layout quants and one fp16 scale
    /// per 32-element block — the file's own scale bits, moved rather than
    /// widened, so the layout costs Q8_0's 1.0625 bytes an element and not
    /// 1.125. Exposed for differential tests that need to drive
    /// [`GdnBlock::project_split_gemv`](super::block::GdnBlock::project_split_gemv) directly, outside the
    /// `run`/`run_batch_decode` dispatch that otherwise owns these buffers.
    pub fn qkv(&self) -> (&CudaSlice<i8>, &CudaSlice<u16>) {
        self.qkv_opt().expect("qkv projection is repacked as Q8_0")
    }

    /// As [`Self::qkv`], for the output gate projection.
    pub fn gate(&self) -> (&CudaSlice<i8>, &CudaSlice<u16>) {
        self.gate_opt()
            .expect("gate projection is repacked as Q8_0")
    }

    /// As [`Self::qkv`], for the output projection.
    pub fn out(&self) -> (&CudaSlice<i8>, &CudaSlice<u16>) {
        self.out_opt().expect("out projection is repacked as Q8_0")
    }
}

impl GdnLayerWeights {
    /// Upload block `layer`'s Gated DeltaNet tensors from `file`.
    ///
    /// `directory` must have been resolved against `file`. Every tensor is
    /// looked up by [`Role`] rather than by name, so this file never types a
    /// GGUF tensor name.
    pub fn upload(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        directory: &Directory<'_>,
        layer: u32,
    ) -> Result<Self, GdnBlockError> {
        let raw = |role: Role| -> Result<(&[u8], GgmlType), GdnBlockError> {
            let entry = directory
                .find(role, Some(layer))
                .ok_or(GdnBlockError::MissingWeight { role, layer })?;
            let bytes = file
                .tensor_bytes(&entry.spec.name)
                .ok_or(GdnBlockError::MissingWeight { role, layer })?;
            Ok((bytes, entry.info.ggml_type))
        };

        // Upload the bytes as the file holds them. The *caller* decides which
        // formats it can read and has already matched on the type; a second
        // check here that disagreed with that match is how the `Q6K` gate arm
        // below came to call a helper that rejected Q6_K, an arm that could
        // never succeed and that no shipped file reaches.
        let bytes_of = |role: Role| -> Result<CudaSlice<u8>, GdnBlockError> {
            let (bytes, _) = raw(role)?;
            Ok(Cuda::upload(stream, bytes)?)
        };

        // A projection weight in any format `gdn_proj_*` reads, with the tag.
        let projection = |role: Role| -> Result<(CudaSlice<u8>, ProjQuant), GdnBlockError> {
            let (bytes, ty) = raw(role)?;
            let fmt = ProjQuant::from_ggml(ty).ok_or(GdnBlockError::UnsupportedQuant {
                role,
                found: ty,
                expected: GgmlType::Q8_0,
            })?;
            Ok((Cuda::upload(stream, bytes)?, fmt))
        };

        let floats = |role: Role| -> Result<CudaSlice<f32>, GdnBlockError> {
            let (bytes, ty) = raw(role)?;
            if ty != GgmlType::F32 {
                return Err(GdnBlockError::UnsupportedQuant {
                    role,
                    found: ty,
                    expected: GgmlType::F32,
                });
            }
            let values: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            Ok(Cuda::upload(stream, &values)?)
        };

        // The per-head gate projections, in whichever format the file has.
        // `qwen35moe` stores them f32 and `qwen35` stores them Q8_0.
        let gate_proj = |role: Role| -> Result<GateProjection, GdnBlockError> {
            let (_, ty) = raw(role)?;
            match ty {
                GgmlType::F32 => Ok(GateProjection::F32(floats(role)?)),
                GgmlType::Q8_0 => Ok(GateProjection::Q8_0(bytes_of(role)?)),
                GgmlType::Q6K => Ok(GateProjection::Q6K(bytes_of(role)?)),
                GgmlType::Bf16 => Ok(GateProjection::Bf16(bytes_of(role)?)),
                found => Err(GdnBlockError::UnsupportedQuant {
                    role,
                    found,
                    expected: GgmlType::F32,
                }),
            }
        };

        let (out, out_fmt) = projection(Role::GdnOut)?;

        // `qwen4exp` stores the two projections that read the block input as
        // one matrix, `attn_qkv_gate`: the q, k and v rows, then the output
        // gate's. Likewise `ssm_beta_alpha`: the beta rows, then the alpha
        // rows. A row is whole quantization blocks in every format these
        // kernels read, so each half is a byte range of the file's tensor.
        let dims = |role: Role| -> Result<&[u64], GdnBlockError> {
            Ok(&directory
                .find(role, Some(layer))
                .ok_or(GdnBlockError::MissingWeight { role, layer })?
                .spec
                .dims)
        };
        let merged = directory.find(Role::GdnQkvGate, Some(layer)).is_some();
        let (qkv, qkv_fmt, gate, gate_fmt, alpha, beta) = if merged {
            let (bytes, ty) = raw(Role::GdnQkvGate)?;
            let fmt = ProjQuant::from_ggml(ty).ok_or(GdnBlockError::UnsupportedQuant {
                role: Role::GdnQkvGate,
                found: ty,
                expected: GgmlType::Q8_0,
            })?;
            let d = dims(Role::GdnQkvGate)?;
            let (hidden, rows) = (d[0] as usize, d[1] as usize);
            // The gate is as wide as the output projection's input.
            let gate_rows = dims(Role::GdnOut)?[0] as usize;
            let row = fmt.row_bytes(hidden);
            let split = (rows - gate_rows) * row;
            if !hidden.is_multiple_of(fmt.k_multiple()) || bytes.len() != rows * row {
                return Err(GdnBlockError::ShapeMismatch {
                    what: "attn_qkv_gate bytes",
                    expected: rows * row,
                    got: bytes.len(),
                });
            }
            let (ba, ba_ty) = raw(Role::GdnBetaAlpha)?;
            let half = ba.len() / 2;
            let gate_half = |bytes: &[u8]| -> Result<GateProjection, GdnBlockError> {
                match ba_ty {
                    GgmlType::Q8_0 => Ok(GateProjection::Q8_0(Cuda::upload(stream, bytes)?)),
                    GgmlType::Q6K => Ok(GateProjection::Q6K(Cuda::upload(stream, bytes)?)),
                    GgmlType::Bf16 => Ok(GateProjection::Bf16(Cuda::upload(stream, bytes)?)),
                    GgmlType::F32 => {
                        let values: Vec<f32> = bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(f32::from_le_bytes)
                            .collect();
                        Ok(GateProjection::F32(Cuda::upload(stream, &values)?))
                    }
                    found => Err(GdnBlockError::UnsupportedQuant {
                        role: Role::GdnBetaAlpha,
                        found,
                        expected: GgmlType::Q8_0,
                    }),
                }
            };
            (
                Cuda::upload(stream, &bytes[..split])?,
                fmt,
                Cuda::upload(stream, &bytes[split..])?,
                fmt,
                gate_half(&ba[half..])?,
                gate_half(&ba[..half])?,
            )
        } else {
            let (qkv, qkv_fmt) = projection(Role::GdnQkv)?;
            let (gate, gate_fmt) = projection(Role::GdnGate)?;
            (
                qkv,
                qkv_fmt,
                gate,
                gate_fmt,
                gate_proj(Role::GdnAlpha)?,
                gate_proj(Role::GdnBeta)?,
            )
        };

        Ok(Self {
            // Absent from the schema the directory was resolved against, on
            // an architecture with no layer norm.
            input_norm: match directory.find(Role::InputNorm, Some(layer)) {
                Some(_) => Some(floats(Role::InputNorm)?),
                None => None,
            },
            qkv: Some(qkv),
            gate: Some(gate),
            conv1d: floats(Role::GdnConv1d)?,
            alpha,
            beta,
            dt_bias: floats(Role::GdnDtBias)?,
            a: floats(Role::GdnA)?,
            ssm_norm: floats(Role::GdnNorm)?,
            out: Some(out),
            qkv_fmt,
            gate_fmt,
            out_fmt,
        })
    }
}
