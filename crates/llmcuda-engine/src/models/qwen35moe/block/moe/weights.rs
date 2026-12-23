//! One layer's weights.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::moe::{
    ExpertQuant, MoeGeometry, QuantTensor, SharedExpertInt8, to_device_layout,
};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::weights::{Directory, Role};

use super::block::SHARED_MMA_MIN_TOKENS;
use super::error::MoeBlockError;

/// One layer's MoE weights, resident on the device.
///
/// Uploaded per layer rather than taken out of [`crate::DeviceWeights`]; see
/// the module docs for why. The quantization format of each expert stack is
/// read out of the file's own tensor directory and kept next to the bytes,
/// because this model's is **not uniform** — not even within one layer, and
/// not even across layers for one role.
pub struct MoeLayerWeights {
    pub(super) layer: u32,
    /// `None` on `qwen4exp`, whose stream mixer hands the block an input
    /// that is already normalized.
    pub(super) post_norm: Option<CudaSlice<f32>>,
    pub(super) router: CudaSlice<f32>,
    pub(super) gate_exps: CudaSlice<u8>,
    pub(super) up_exps: CudaSlice<u8>,
    pub(super) down_exps: CudaSlice<u8>,
    pub(super) gate_quant: ExpertQuant,
    pub(super) up_quant: ExpertQuant,
    pub(super) down_quant: ExpertQuant,
    pub(super) shared_gate_inp: CudaSlice<f32>,
    pub(super) shared_gate: CudaSlice<u8>,
    pub(super) shared_up: CudaSlice<u8>,
    pub(super) shared_down: CudaSlice<u8>,
    pub(super) shared_gate_quant: ExpertQuant,
    pub(super) shared_up_quant: ExpertQuant,
    pub(super) shared_down_quant: ExpertQuant,
    /// The shared expert repacked for the integer tensor cores, when its three
    /// matrices are Q8_0 and the pass is wide enough to want them. About
    /// 3.5 MB per layer.
    pub(super) shared_int8: Option<SharedExpertInt8>,
    /// How the router and the shared-expert gate were stored in the file.
    router_type: GgmlType,
    shared_gate_inp_type: GgmlType,
}

impl MoeLayerWeights {
    /// Upload every tensor block `layer`'s MoE needs.
    ///
    /// `directory` must have been resolved against `file`.
    pub fn upload(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        directory: &Directory<'_>,
        layer: u32,
        geometry: &MoeGeometry,
    ) -> Result<Self, MoeBlockError> {
        let hidden = geometry.hidden;
        let one_expert = geometry.intermediate * hidden;
        let stack = geometry.stack_elements();

        // An architecture whose schema has no post-mixer norm has no norm to
        // apply: the directory was resolved against that schema, so absence
        // here is the architecture's, not a missing tensor.
        let post_norm = match directory.find(Role::PostMixerNorm, Some(layer)) {
            Some(_) => Some(dense_tensor(file, directory, Role::PostMixerNorm, layer, hidden)?.0),
            None => None,
        };
        let (router, router_type) = dense_tensor(
            file,
            directory,
            Role::MoeRouter,
            layer,
            geometry.num_experts * hidden,
        )?;
        let (shared_gate_inp, shared_gate_inp_type) =
            dense_tensor(file, directory, Role::MoeSharedGateInp, layer, hidden)?;

        let (gate_bytes, gate_quant) =
            quantized_tensor(file, directory, Role::MoeGateExps, layer, stack)?;
        let (up_bytes, up_quant) =
            quantized_tensor(file, directory, Role::MoeUpExps, layer, stack)?;
        let (down_bytes, down_quant) =
            quantized_tensor(file, directory, Role::MoeDownExps, layer, stack)?;

        let (sgate_bytes, shared_gate_quant) =
            quantized_tensor(file, directory, Role::MoeSharedGate, layer, one_expert)?;
        let (sup_bytes, shared_up_quant) =
            quantized_tensor(file, directory, Role::MoeSharedUp, layer, one_expert)?;
        let (sdown_bytes, shared_down_quant) =
            quantized_tensor(file, directory, Role::MoeSharedDown, layer, one_expert)?;

        let shared_gate = Cuda::upload(stream, &to_device_layout(shared_gate_quant, sgate_bytes))?;
        let shared_up = Cuda::upload(stream, &to_device_layout(shared_up_quant, sup_bytes))?;
        let shared_down = Cuda::upload(stream, &to_device_layout(shared_down_quant, sdown_bytes))?;
        // Repacked here, at upload, rather than lazily on the first pass:
        // `AGENTS.md` rule 6 forbids allocating mid-forward, and a lazy repack
        // would also poison the first timed repetition of every benchmark.
        let shared_int8 = if geometry.max_tokens >= SHARED_MMA_MIN_TOKENS
            && [shared_gate_quant, shared_up_quant, shared_down_quant]
                .iter()
                .all(|q| *q == ExpertQuant::Q8_0)
        {
            SharedExpertInt8::repack(
                Cuda::stream_device(stream),
                stream,
                QuantTensor {
                    bytes: &shared_gate,
                    quant: shared_gate_quant,
                },
                QuantTensor {
                    bytes: &shared_up,
                    quant: shared_up_quant,
                },
                QuantTensor {
                    bytes: &shared_down,
                    quant: shared_down_quant,
                },
                one_expert,
            )
            .ok()
        } else {
            None
        };

        Ok(Self {
            layer,
            post_norm: match &post_norm {
                Some(values) => Some(Cuda::upload(stream, values)?),
                None => None,
            },
            router: Cuda::upload(stream, &router)?,
            // Re-strided on the way in: the kernels index superblocks by
            // `ExpertQuant::block_bytes`, which is not what the file uses.
            gate_exps: Cuda::upload(stream, &to_device_layout(gate_quant, gate_bytes))?,
            up_exps: Cuda::upload(stream, &to_device_layout(up_quant, up_bytes))?,
            down_exps: Cuda::upload(stream, &to_device_layout(down_quant, down_bytes))?,
            gate_quant,
            up_quant,
            down_quant,
            shared_gate_inp: Cuda::upload(stream, &shared_gate_inp)?,
            shared_gate,
            shared_up,
            shared_down,
            shared_gate_quant,
            shared_up_quant,
            shared_down_quant,
            shared_int8,
            router_type,
            shared_gate_inp_type,
        })
    }

    /// Which block these weights came from.
    pub fn layer(&self) -> u32 {
        self.layer
    }

    /// Storage format of each routed expert stack, in gate/up/down order.
    ///
    /// Exposed so a caller — or a test — can assert what it actually got
    /// rather than what it expected. On this model the answer is not the same
    /// for every layer.
    pub fn expert_quants(&self) -> [ExpertQuant; 3] {
        [self.gate_quant, self.up_quant, self.down_quant]
    }

    /// Storage format of the shared expert's three matrices.
    pub fn shared_quants(&self) -> [ExpertQuant; 3] {
        [
            self.shared_gate_quant,
            self.shared_up_quant,
            self.shared_down_quant,
        ]
    }

    /// How the file stored this layer's two router tensors.
    ///
    /// `(ffn_gate_inp, ffn_gate_inp_shexp)`. `f32` everywhere except block 40,
    /// where both are `bf16` and nothing else in the file is.
    pub fn router_types(&self) -> (GgmlType, GgmlType) {
        (self.router_type, self.shared_gate_inp_type)
    }

    /// Total device bytes held.
    pub fn bytes(&self) -> usize {
        (self.post_norm.as_ref().map_or(0, |n| n.len())
            + self.router.len()
            + self.shared_gate_inp.len())
            * size_of::<f32>()
            + self.gate_exps.len()
            + self.up_exps.len()
            + self.down_exps.len()
            + self.shared_gate.len()
            + self.shared_up.len()
            + self.shared_down.len()
            + self.shared_int8.as_ref().map_or(0, SharedExpertInt8::bytes)
    }
}

/// Look up one tensor's bytes and stored type.
fn raw<'f>(
    file: &'f GgufFile,
    directory: &Directory<'_>,
    role: Role,
    layer: u32,
) -> Result<(&'f [u8], GgmlType, String), MoeBlockError> {
    let entry = directory
        .find(role, Some(layer))
        .ok_or(MoeBlockError::MissingTensor { role, layer })?;
    let name = entry.spec.name.clone();
    let bytes = file
        .tensor_bytes(&name)
        .ok_or_else(|| MoeBlockError::UnreadableTensor { name: name.clone() })?;
    Ok((bytes, entry.info.ggml_type, name))
}

/// An unquantized tensor, widened to f32 on the host.
///
/// `bf16` is a truncated `f32`, so the widening is exact — a shift, not a
/// conversion. Any other dense type is rejected by name.
pub(crate) fn dense_tensor(
    file: &GgufFile,
    directory: &Directory<'_>,
    role: Role,
    layer: u32,
    expected: usize,
) -> Result<(Vec<f32>, GgmlType), MoeBlockError> {
    let (bytes, ty, name) = raw(file, directory, role, layer)?;
    let values: Vec<f32> = match ty {
        GgmlType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect(),
        GgmlType::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
            .collect(),
        found => return Err(MoeBlockError::UnsupportedDenseType { name, found }),
    };
    if values.len() != expected {
        return Err(MoeBlockError::ShapeMismatch {
            name,
            expected,
            found: values.len(),
        });
    }
    Ok((values, ty))
}

/// A quantized weight stack, left in its serialized form.
///
/// Nothing is dequantized on the host: one layer's routed experts are 268 M
/// elements per projection, which is 3.1 GiB in fp32 against 725 MiB packed.
/// The GEMM unpacks the element it is about to multiply.
pub(crate) fn quantized_tensor<'f>(
    file: &'f GgufFile,
    directory: &Directory<'_>,
    role: Role,
    layer: u32,
    expected: usize,
) -> Result<(&'f [u8], ExpertQuant), MoeBlockError> {
    let (bytes, ty, name) = raw(file, directory, role, layer)?;
    let quant = match ty {
        GgmlType::Q6K => ExpertQuant::Q6K,
        GgmlType::Q8_0 => ExpertQuant::Q8_0,
        // `Q4_K_M` -- the ordinary community build -- stores `ffn_*_exps` as
        // a mixture of Q4_K, Q5_K and Q6_K by layer. These three read through
        // the `*_community` kernels rather than the tuned families, which are
        // compiled per shipped format; see `ExpertQuant::is_community`.
        GgmlType::Q4_0 => ExpertQuant::Q4_0,
        GgmlType::Q4K => ExpertQuant::Q4K,
        GgmlType::Q5K => ExpertQuant::Q5K,
        GgmlType::Iq4Xs => ExpertQuant::Iq4Xs,
        found => return Err(MoeBlockError::UnsupportedExpertType { name, found }),
    };
    // The *file's* stride, not the device's: this is validating GGUF bytes.
    let found = bytes.len() / quant.file_block_bytes() * quant.block_elements();
    if !bytes.len().is_multiple_of(quant.file_block_bytes()) || found != expected {
        return Err(MoeBlockError::ShapeMismatch {
            name,
            expected,
            found,
        });
    }
    Ok((bytes, quant))
}
