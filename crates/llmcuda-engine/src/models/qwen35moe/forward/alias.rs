//! A layer's weights as views into the arena, or repacked out of it.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::lm_head::HeadFormat;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::config::{LayerKind, ModelConfig};
use llmcuda_model::weights::{Directory, Role};

use super::error::ForwardError;
use crate::models::qwen35moe::block::gdn::{
    GateProjection, GdnBlock, GdnLayerInt8, GdnLayerWeights, ProjQuant,
};
use crate::models::qwen35moe::weights::DeviceWeights;

/// Elements per Q8_0 block, and its serialized size.
pub(super) const QK8_0: usize = 32;

pub(super) const BLOCK_Q8_0_BYTES: usize = 34;

/// Elements per k-quant superblock, and Q6_K's serialized size, for sizing an
/// `output.weight` a uniform community quant stored as Q6_K.
pub(super) const QK_K: usize = 256;

pub(super) const BLOCK_Q6_K_BYTES: usize = 210;

/// Alias one resident GDN projection in whichever format the file stores it.
///
/// `attn_qkv`, `attn_gate` and `ssm_out`. Q8_0 in both shipped files and
/// anything [`ProjQuant`] names in a community quant; the tag travels with
/// the bytes to `Projection`, which routes Q8_0 to the tiled kernels and the
/// int8 repack and everything else to the plain generic ones.
///
/// The format comes from the *directory*, not the arena, because the arena
/// may not hold the tensor: a Q8_0 projection filtered out by
/// [`arena_holds_entry`] comes back as `None` with its tag, and the repack
/// (`repack_gdn_layer`) is its only resident form. A tensor absent from the
/// arena in any other format is an error, since nothing else can read it.
fn alias_gdn_proj(
    weights: &DeviceWeights,
    directory: &Directory<'_>,
    stream: &Arc<CudaStream>,
    role: Role,
    layer: u32,
) -> Result<(Option<CudaSlice<u8>>, ProjQuant), ForwardError> {
    let layer = Some(layer);
    let entry = directory
        .find(role, layer)
        .ok_or(ForwardError::MissingWeight { role, layer })?;
    let ty = entry.info.ggml_type;
    let fmt = ProjQuant::from_ggml(ty).ok_or(ForwardError::WrongQuant {
        role,
        layer,
        found: ty,
        expected: GgmlType::Q8_0,
    })?;
    let Some(alias) = weights.bytes_of(stream, role, layer) else {
        return if fmt == ProjQuant::Q8_0 {
            Ok((None, fmt))
        } else {
            Err(ForwardError::MissingWeight { role, layer })
        };
    };
    // SAFETY: identical to `alias_projection` — the result is sealed in a
    // `GdnLayerWeights` the caller stores in `Forward` and never takes out of,
    // and `Forward` outlives nothing that the `DeviceWeights` it was built
    // from does not.
    Ok((
        Some(ManuallyDrop::into_inner(ManuallyDrop::new(unsafe {
            alias.into_aliasing_slice()
        }))),
        fmt,
    ))
}

/// Build one Gated DeltaNet layer's split int8 repack, or `None` when its
/// projections are not all Q8_0 (they then have no repack and take the
/// generic kernels over their stored bytes).
///
/// Each projection is repacked from the arena alias when `w` holds one, and
/// otherwise from a transient upload of the file's bytes that is dropped
/// once the repack kernel has consumed it — the transient is on `stream`,
/// so its free is ordered after the kernel. That transient is the peak of
/// the build: one tensor at a time, 83 MiB at the dense model's widest.
pub(super) fn repack_gdn_layer(
    gdn: &GdnBlock,
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    directory: &Directory<'_>,
    w: &GdnLayerWeights,
    layer: u32,
) -> Result<Option<GdnLayerInt8>, ForwardError> {
    if [w.qkv_fmt, w.gate_fmt, w.out_fmt]
        .iter()
        .any(|&fmt| fmt != ProjQuant::Q8_0)
    {
        return Ok(None);
    }
    let one = |role: Role,
               resident: &Option<CudaSlice<u8>>,
               fmt: ProjQuant|
     -> Result<(CudaSlice<i8>, CudaSlice<u16>), ForwardError> {
        match resident {
            Some(bytes) => Ok(gdn.repack_projection(stream, role, bytes, fmt)?),
            None => {
                let layer = Some(layer);
                let entry = directory
                    .find(role, layer)
                    .ok_or(ForwardError::MissingWeight { role, layer })?;
                let bytes = file
                    .tensor_bytes(&entry.spec.name)
                    .ok_or(ForwardError::MissingWeight { role, layer })?;
                let transient = Cuda::upload(stream, bytes)?;
                Ok(gdn.repack_projection(stream, role, &transient, fmt)?)
            }
        }
    };
    Ok(Some(GdnLayerInt8::from_parts(
        one(Role::GdnQkv, &w.qkv, w.qkv_fmt)?,
        one(Role::GdnGate, &w.gate, w.gate_fmt)?,
        one(Role::GdnOut, &w.out, w.out_fmt)?,
    )))
}

/// Alias one resident Q8_0 tensor, rejecting any other stored format.
///
/// The rejection is this function's whole job. `alias_projection` accepts
/// Q8_0, bf16, Q6_K and f16, because the head GEMV has a reader for each, but
/// the caller here hands the bytes to the GDN block as
/// `GateProjection::Q8_0`. Without the check a file storing the tensor Q6_K
/// would have its 210-byte superblocks unpacked by the 34-byte Q8_0 unpacker,
/// producing fluent, wrong text rather than an error — the exact failure mode
/// `AGENTS.md` names as the highest-likelihood risk in this project.
fn alias_q8_0(
    weights: &DeviceWeights,
    stream: &Arc<CudaStream>,
    role: Role,
    layer: Option<u32>,
) -> Result<ManuallyDrop<CudaSlice<u8>>, ForwardError> {
    let placement = weights
        .find(role, layer)
        .ok_or(ForwardError::MissingWeight { role, layer })?;
    require_q8_0(role, layer, placement.ggml_type)?;
    Ok(alias_projection(weights, stream, role, layer)?.0)
}

/// The decision [`alias_q8_0`] makes, as a pure function so it can be tested
/// without a resident tensor in a format no shipped file stores.
pub(super) fn require_q8_0(
    role: Role,
    layer: Option<u32>,
    found: GgmlType,
) -> Result<(), ForwardError> {
    if found == GgmlType::Q8_0 {
        return Ok(());
    }
    Err(ForwardError::WrongQuant {
        role,
        layer,
        found,
        expected: GgmlType::Q8_0,
    })
}

/// Alias one resident projection, keeping the format the file stored it in.
///
/// `output.weight` is Q8_0 in `Qwen3.6-35B-A3B-UD-Q6_K_XL` and bf16 in
/// `Qwen3.8-27B-UD-Q8_K_XL`, and it is the single most bandwidth-expensive
/// tensor in either model — 540 MB or 2.54 GiB per pass. Widening the bf16
/// one on the host would double that read *and* need 5.1 GiB on the card, so
/// the format travels to the kernel instead.
pub(super) fn alias_projection(
    weights: &DeviceWeights,
    stream: &Arc<CudaStream>,
    role: Role,
    layer: Option<u32>,
) -> Result<(ManuallyDrop<CudaSlice<u8>>, HeadFormat), ForwardError> {
    let placement = weights
        .find(role, layer)
        .ok_or(ForwardError::MissingWeight { role, layer })?;
    let format = match placement.ggml_type {
        GgmlType::Q8_0 => HeadFormat::Q8_0,
        GgmlType::Bf16 => HeadFormat::Bf16,
        GgmlType::Q6K => HeadFormat::Q6K,
        GgmlType::Q4K => HeadFormat::Q4K,
        GgmlType::F16 => HeadFormat::F16,
        found => {
            return Err(ForwardError::WrongQuant {
                role,
                layer,
                found,
                expected: GgmlType::Q8_0,
            });
        }
    };
    let alias = weights
        .bytes_of(stream, role, layer)
        .ok_or(ForwardError::MissingWeight { role, layer })?;
    // SAFETY: the result is sealed in a `ManuallyDrop` that the caller stores
    // in `Forward` and never takes out of, and `Forward` is used only while
    // the `DeviceWeights` it was built from is alive.
    Ok((
        ManuallyDrop::new(unsafe { alias.into_aliasing_slice() }),
        format,
    ))
}

/// Alias one resident f32 tensor, rejecting any other stored format.
fn alias_f32(
    weights: &DeviceWeights,
    stream: &Arc<CudaStream>,
    role: Role,
    layer: u32,
) -> Result<CudaSlice<f32>, ForwardError> {
    let placement = weights
        .find(role, Some(layer))
        .ok_or(ForwardError::MissingWeight {
            role,
            layer: Some(layer),
        })?;
    if placement.ggml_type != GgmlType::F32 {
        return Err(ForwardError::WrongQuant {
            role,
            layer: Some(layer),
            found: placement.ggml_type,
            expected: GgmlType::F32,
        });
    }
    let alias = weights
        .f32_of(stream, role, Some(layer))
        .ok_or(ForwardError::MissingWeight {
            role,
            layer: Some(layer),
        })?;
    // SAFETY: every caller stores the result inside a `GdnLayerWeights` held
    // in a `ManuallyDrop` for the life of the `Forward`.
    Ok(unsafe { alias.into_aliasing_slice() })
}

/// One Gated DeltaNet layer's weights, entirely by alias.
///
/// The mirror image of [`GdnLayerWeights::upload`], which reads the same ten
/// roles out of the mapped file and copies each one onto the device. Nothing
/// is copied here: the fields are the arena's own bytes, and a Q8_0
/// projection the arena does not carry is `None` (see `alias_gdn_proj`).
pub(super) fn alias_gdn_layer(
    weights: &DeviceWeights,
    directory: &Directory<'_>,
    stream: &Arc<CudaStream>,
    layer: u32,
) -> Result<GdnLayerWeights, ForwardError> {
    let (qkv, qkv_fmt) = alias_gdn_proj(weights, directory, stream, Role::GdnQkv, layer)?;
    let (gate, gate_fmt) = alias_gdn_proj(weights, directory, stream, Role::GdnGate, layer)?;
    let (out, out_fmt) = alias_gdn_proj(weights, directory, stream, Role::GdnOut, layer)?;
    Ok(GdnLayerWeights {
        input_norm: Some(alias_f32(weights, stream, Role::InputNorm, layer)?),
        qkv,
        gate,
        conv1d: alias_f32(weights, stream, Role::GdnConv1d, layer)?,
        alpha: alias_gate_proj(weights, stream, Role::GdnAlpha, layer)?,
        beta: alias_gate_proj(weights, stream, Role::GdnBeta, layer)?,
        dt_bias: alias_f32(weights, stream, Role::GdnDtBias, layer)?,
        a: alias_f32(weights, stream, Role::GdnA, layer)?,
        ssm_norm: alias_f32(weights, stream, Role::GdnNorm, layer)?,
        out,
        qkv_fmt,
        gate_fmt,
        out_fmt,
    })
}

/// Alias one resident `ssm_alpha` / `ssm_beta` in its stored format.
///
/// f32 on `qwen35moe`, Q8_0 on `qwen35`, Q6_K on a uniform community quant
/// of either. `expected` on the error names f32 only because the variant
/// carries one type; all three above are accepted. Each stays an alias into
/// the arena rather than a widened copy: `GdnLayerWeights` is held in a
/// `ManuallyDrop` precisely because nothing in it owns its bytes, and an
/// owned buffer in there would leak once per pass shape.
fn alias_gate_proj(
    weights: &DeviceWeights,
    stream: &Arc<CudaStream>,
    role: Role,
    layer: u32,
) -> Result<GateProjection, ForwardError> {
    let placement = weights
        .find(role, Some(layer))
        .ok_or(ForwardError::MissingWeight {
            role,
            layer: Some(layer),
        })?;
    match placement.ggml_type {
        GgmlType::F32 => Ok(GateProjection::F32(alias_f32(
            weights, stream, role, layer,
        )?)),
        GgmlType::Q8_0 => Ok(GateProjection::Q8_0(ManuallyDrop::into_inner(alias_q8_0(
            weights,
            stream,
            role,
            Some(layer),
        )?))),
        // A uniform community quant stores the gates Q6_K. The fused gate
        // kernel has its own entry point for that; see `GDN_GATES_Q6K`.
        GgmlType::Q6K => Ok(GateProjection::Q6K(ManuallyDrop::into_inner(
            alias_projection(weights, stream, role, Some(layer))?.0,
        ))),
        GgmlType::Bf16 => Ok(GateProjection::Bf16(ManuallyDrop::into_inner(
            alias_projection(weights, stream, role, Some(layer))?.0,
        ))),
        found => Err(ForwardError::WrongQuant {
            role,
            layer: Some(layer),
            found,
            expected: GgmlType::F32,
        }),
    }
}

/// Bytes the Gated Attention blocks hold on top of the arena's own copy.
///
/// Summed from the placements rather than from the geometry, so it reports
/// what is really there: `GatedAttentionBlock::new` copies these seven roles
/// per layer, and the four projections among them count only when the arena
/// holds them too — under the engine's own filter ([`arena_holds_entry`]) it
/// does not, and the block's upload from the file is their only copy, which
/// leaves the three norm vectors, 60 KiB a layer.
pub(super) fn attention_bytes(weights: &DeviceWeights, config: &ModelConfig) -> u64 {
    const COPIED: [Role; 7] = [
        Role::InputNorm,
        Role::AttnQNorm,
        Role::AttnKNorm,
        Role::AttnQGate,
        Role::AttnK,
        Role::AttnV,
        Role::AttnOut,
    ];
    (0..config.num_layers)
        .filter(|&l| config.layer_kind(l) == LayerKind::GatedAttention)
        .flat_map(|l| COPIED.iter().map(move |&r| (r, l)))
        .filter_map(|(role, layer)| weights.find(role, Some(layer)))
        .map(|p| p.alloc.len as u64)
        .sum()
}
