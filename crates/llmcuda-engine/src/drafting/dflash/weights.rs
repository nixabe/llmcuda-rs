//! The drafter's weights.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::dflash::{DFlashConfig, DFlashRole, DFlashWeightSchema};

use super::error::DFlashError;

/// One drafter block's resident tensors.
pub(super) struct DFlashLayer {
    pub(super) attn_norm: CudaSlice<f32>,
    pub(super) wq: CudaSlice<u8>,
    pub(super) wk: CudaSlice<u8>,
    pub(super) wv: CudaSlice<u8>,
    pub(super) wo: CudaSlice<u8>,
    pub(super) q_norm: CudaSlice<f32>,
    pub(super) k_norm: CudaSlice<f32>,
    pub(super) ffn_norm: CudaSlice<f32>,
    pub(super) w_gate: CudaSlice<u8>,
    pub(super) w_up: CudaSlice<u8>,
    pub(super) w_down: CudaSlice<u8>,
}

/// The drafter GGUF's tensors, resident on one device.
pub struct DFlashWeights {
    pub config: DFlashConfig,
    pub(super) fc: CudaSlice<u8>,
    pub(super) enc_norm: CudaSlice<f32>,
    pub(super) output_norm: CudaSlice<f32>,
    pub(super) layers: Vec<DFlashLayer>,
    /// Total resident bytes, for the engine's VRAM accounting.
    pub bytes: usize,
}

/// Upload every drafter tensor. `file` must match `config`'s schema — the
/// resolve error carries every mismatch, not the first.
pub fn load_dflash_weights(
    stream: &Arc<CudaStream>,
    file: &GgufFile,
    config: &DFlashConfig,
) -> Result<DFlashWeights, DFlashError> {
    let schema = DFlashWeightSchema::new(config);
    if let Err(errors) = schema.resolve(config, file) {
        let mut msg = format!("{} mismatches:", errors.len());
        for e in errors.iter().take(8) {
            msg.push_str(&format!("\n  {e}"));
        }
        return Err(DFlashError::Schema(msg));
    }

    let mut bytes = 0usize;
    let q8 = |stream: &Arc<CudaStream>, bytes: &mut usize, role, layer| {
        let spec = schema.find(role, layer).expect("schema covers its roles");
        let info = file.tensor(&spec.name).expect("resolve checked existence");
        if info.ggml_type != GgmlType::Q8_0 {
            return Err(DFlashError::WrongQuant {
                name: spec.name.clone(),
                found: info.ggml_type,
            });
        }
        let raw = file.tensor_bytes(&spec.name).expect("resolve checked");
        *bytes += raw.len();
        Ok(Cuda::upload(stream, raw)?)
    };
    let f32t = |stream: &Arc<CudaStream>, bytes: &mut usize, role, layer| {
        let spec = schema.find(role, layer).expect("schema covers its roles");
        let info = file.tensor(&spec.name).expect("resolve checked existence");
        if info.ggml_type != GgmlType::F32 {
            return Err(DFlashError::WrongQuant {
                name: spec.name.clone(),
                found: info.ggml_type,
            });
        }
        let raw = file.tensor_bytes(&spec.name).expect("resolve checked");
        *bytes += raw.len();
        let host: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        Ok::<_, DFlashError>(Cuda::upload(stream, &host)?)
    };

    use DFlashRole::*;
    let fc = q8(stream, &mut bytes, Fc, None)?;
    let enc_norm = f32t(stream, &mut bytes, EncNorm, None)?;
    let output_norm = f32t(stream, &mut bytes, OutputNorm, None)?;
    let mut layers = Vec::with_capacity(config.num_layers as usize);
    for i in 0..config.num_layers {
        let l = Some(i);
        layers.push(DFlashLayer {
            attn_norm: f32t(stream, &mut bytes, AttnNorm, l)?,
            wq: q8(stream, &mut bytes, AttnQ, l)?,
            wk: q8(stream, &mut bytes, AttnK, l)?,
            wv: q8(stream, &mut bytes, AttnV, l)?,
            wo: q8(stream, &mut bytes, AttnOut, l)?,
            q_norm: f32t(stream, &mut bytes, AttnQNorm, l)?,
            k_norm: f32t(stream, &mut bytes, AttnKNorm, l)?,
            ffn_norm: f32t(stream, &mut bytes, FfnNorm, l)?,
            w_gate: q8(stream, &mut bytes, FfnGate, l)?,
            w_up: q8(stream, &mut bytes, FfnUp, l)?,
            w_down: q8(stream, &mut bytes, FfnDown, l)?,
        });
    }
    Ok(DFlashWeights {
        config: config.clone(),
        fc,
        enc_norm,
        output_norm,
        layers,
        bytes,
    })
}
