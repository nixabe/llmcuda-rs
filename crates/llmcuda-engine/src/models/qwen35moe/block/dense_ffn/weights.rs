//! One layer's weights.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::moe::{
    ExpertQuant, MoeGeometry, QuantTensor, SharedExpertInt8, to_device_layout,
};
use llmcuda_gguf::GgufFile;
use llmcuda_model::weights::{Directory, Role};

use crate::models::qwen35moe::block::moe::{MoeBlockError, dense_tensor, quantized_tensor};

/// One layer's dense FFN weights, resident on the device.
///
/// The three matrices are Q8_0 throughout `Qwen3.8-27B-UD-Q8_K_XL`, but the
/// format is still read per tensor out of the file's own directory rather
/// than assumed: the MoE model taught this lesson the expensive way (block 39
/// stores gate and up as Q8_0 where every other block uses Q6_K), and a
/// future quant recipe for this file has no reason to be more uniform.
pub struct DenseFfnLayerWeights {
    pub(super) layer: u32,
    pub(super) post_norm: CudaSlice<f32>,
    pub(super) matrices: DenseFfnMatrices,
}

/// The three matrices, in exactly one residency. See [`DENSE_REPACK_INT8`].
pub(super) enum DenseFfnMatrices {
    /// As the file stores them, for the fp32 kernels.
    Quantized {
        gate: CudaSlice<u8>,
        up: CudaSlice<u8>,
        down: CudaSlice<u8>,
        gate_quant: ExpertQuant,
        up_quant: ExpertQuant,
        down_quant: ExpertQuant,
    },
    /// Repacked for the integer tensor cores. The Q8_0 upload it was built
    /// from is dropped, which is what keeps this a replacement rather than an
    /// addition.
    Int8(SharedExpertInt8),
}

impl DenseFfnLayerWeights {
    /// Upload every tensor block `layer`'s dense FFN needs.
    ///
    /// `directory` must have been resolved against `file`.
    /// `repack_int8` asks for the integer tensor-core layout *instead of* the
    /// Q8_0 one. The serving path passes [`DENSE_REPACK_INT8`](super::half::DENSE_REPACK_INT8) when the
    /// device has integer tensor cores; the differential test drives both
    /// values so both residencies stay gated.
    pub fn upload(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        directory: &Directory<'_>,
        layer: u32,
        geometry: &MoeGeometry,
        repack_int8: bool,
    ) -> Result<Self, MoeBlockError> {
        let hidden = geometry.hidden;
        let one_matrix = geometry.intermediate * hidden;

        let (post_norm, _) = dense_tensor(file, directory, Role::PostMixerNorm, layer, hidden)?;
        let (gate_bytes, gate_quant) =
            quantized_tensor(file, directory, Role::FfnGate, layer, one_matrix)?;
        let (up_bytes, up_quant) =
            quantized_tensor(file, directory, Role::FfnUp, layer, one_matrix)?;
        let (down_bytes, down_quant) =
            quantized_tensor(file, directory, Role::FfnDown, layer, one_matrix)?;

        let gate = Cuda::upload(stream, &to_device_layout(gate_quant, gate_bytes))?;
        let up = Cuda::upload(stream, &to_device_layout(up_quant, up_bytes))?;
        let down = Cuda::upload(stream, &to_device_layout(down_quant, down_bytes))?;

        // At upload, not lazily on the first pass: AGENTS.md rule 6 forbids
        // allocating mid-forward, and a lazy repack would also poison the
        // first timed repetition of every benchmark.
        //
        // The Q8_0 upload is the repack's *input*, so both exist for the
        // duration of this call — 558 MiB for one layer — and only the
        // repacked form survives it. Doing this per layer rather than after a
        // loop is what keeps that transient at one layer's worth.
        let all_q8_0 = [gate_quant, up_quant, down_quant]
            .iter()
            .all(|q| *q == ExpertQuant::Q8_0);
        let repacked = if repack_int8 && all_q8_0 {
            SharedExpertInt8::repack(
                Cuda::stream_device(stream),
                stream,
                QuantTensor {
                    bytes: &gate,
                    quant: gate_quant,
                },
                QuantTensor {
                    bytes: &up,
                    quant: up_quant,
                },
                QuantTensor {
                    bytes: &down,
                    quant: down_quant,
                },
                one_matrix,
            )
            .ok()
        } else {
            None
        };

        let matrices = match repacked {
            Some(int8) => {
                drop((gate, up, down));
                DenseFfnMatrices::Int8(int8)
            }
            None => DenseFfnMatrices::Quantized {
                gate,
                up,
                down,
                gate_quant,
                up_quant,
                down_quant,
            },
        };

        Ok(Self {
            layer,
            post_norm: Cuda::upload(stream, &post_norm)?,
            matrices,
        })
    }

    /// Which block these weights came from.
    pub fn layer(&self) -> u32 {
        self.layer
    }

    /// Storage format of the three matrices, in gate/up/down order, or `None`
    /// when they are resident as the integer repack instead.
    pub fn quants(&self) -> Option<[ExpertQuant; 3]> {
        match &self.matrices {
            DenseFfnMatrices::Quantized {
                gate_quant,
                up_quant,
                down_quant,
                ..
            } => Some([*gate_quant, *up_quant, *down_quant]),
            DenseFfnMatrices::Int8(_) => None,
        }
    }

    /// Whether this layer is resident as the integer tensor-core repack.
    pub fn has_int8(&self) -> bool {
        matches!(self.matrices, DenseFfnMatrices::Int8(_))
    }

    /// Total device bytes held.
    pub fn bytes(&self) -> usize {
        let matrices = match &self.matrices {
            DenseFfnMatrices::Quantized { gate, up, down, .. } => {
                gate.len() + up.len() + down.len()
            }
            DenseFfnMatrices::Int8(w) => w.bytes(),
        };
        self.post_norm.len() * size_of::<f32>() + matrices
    }
}
