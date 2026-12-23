//! The feed-forward on the fp16 tensor cores.

use std::sync::Arc;

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream};
use llmcuda_cuda::kernels::hgemm::{HalfWeight, HgemmError, HgemmKernels};
use llmcuda_cuda::kernels::moe::{MoeGeometry, SharedExpertInt8};

use super::block::swiglu_narrow;
use crate::models::qwen35moe::block::moe::MoeBlockError;

/// Whether a prefill-width pass runs its projections on the fp16 tensor
/// cores ([`HgemmKernels`]) rather than `shared_expert_mma`'s int8 ones.
///
/// Same weights either way — the split int8 layout, dequantized to the
/// correctly rounded fp16 of `q * d` once per staged tile — so this changes
/// the activation operand (fp16 rather than int8 against a block absmax,
/// strictly the more accurate of the two) and the kernel, not the model.
/// `LLMCUDA_HALF_GEMM=0` restores the integer path, for A/B and as the
/// escape hatch — the same switch the mixer blocks read, so one variable
/// moves the whole pass. Read once, at construction.
pub(super) fn dense_half_gemm() -> bool {
    crate::models::qwen35moe::block::half::enabled_for(true)
}

/// The dense FFN's weight residency, and the one real design decision in this
/// module.
///
/// [`crate::models::qwen35moe::block::moe`] holds Q8_0 *and* a tensor-core repack, because there
/// the repack covers the shared expert alone — 3.5 MB against that layer's
/// 725 MB of routed experts, noise. Here the repack would cover the whole
/// feed-forward block, and holding both does not fit: one layer's three
/// matrices are 267 M elements, which is 271 MiB either way — the split
/// layout keeps the file's own fp16 scale, so it is a re-layout at the same
/// 1.0625 bytes an element and not a widening — and across 64 layers that is
/// 16.9 GiB twice over on a 47.27 GiB card already carrying 11.8 GiB of
/// arena. The engine's first attempt at the dense model died on exactly that
/// `CUDA_ERROR_OUT_OF_MEMORY`.
///
/// The scale width was not always free. Holding it as fp32 cost 1.125 bytes
/// an element, which is 1.01 GiB of every decoded token on a model whose
/// decode step is a streaming problem; narrowing it to the fp16 the file
/// already stores was worth 4.2% of the block at one token and 1.4 GiB of
/// resident VRAM. See `MmaKernels::repack_q8_0_half`.
///
/// So it is still one or the other — the two layouts are the same size, and
/// two copies of 16.9 GiB do not fit beside the arena either. With Q8_0 only,
/// every pass runs the fp32 `moe_shared_ffn` tile and prefill 512 measures
/// **76.2 tok/s** against llama.cpp's 691.2 on the same card — 9.1x slower,
/// which is the whole cost of not reaching the integer tensor cores on a
/// model whose FFN is 85% of its arithmetic. With int8 only, prefill reaches
/// **317.5 tok/s** for no extra byte at all.
///
/// It does *not* follow that every pass should then run `shared_expert_mma`.
/// Making the residency exclusive means the residency can no longer select
/// the kernel, so the width must: that GEMM stages a 64-token tile and at one
/// token discards 63/64 of it, measuring 109.0 ms per decode step against a
/// GEMV's 63.5 on identical weight traffic. Hence the `SplitGemv` path, a
/// copy of `GdnBlock`'s split-layout projection GEMV — the same layout, the
/// same widths — taken at `<= SPLIT_GEMV_MAX_TOKENS`.
///
/// The int8 layout is not an approximation of the Q8_0 one. Q8_0 is an int8
/// quant and an fp16 scale per 32; the split layout is the same quants and
/// the same fp16 scale, moved into two aligned arrays. Nothing is
/// requantized, and the tensor core multiplies the quants exactly. What *does* change is that the activations
/// are quantized to int8 — about 1/254 of each 32-element block's largest
/// magnitude — on the decode path as well as the prefill one. That is
/// measured against the CPU reference in `tests/dense_ffn_differential.rs`
/// (cosine 0.999997, max_abs 6.45e-2 on a tensor whose own scale is 82.3) and
/// end to end against llama.cpp's greedy output in `docs/BENCHMARKS.md`.
///
/// A dense model on a device without integer tensor cores falls back to Q8_0
/// and the fp32 kernels; correctness is unaffected, speed is not.
pub const DENSE_REPACK_INT8: bool = true;

/// The prefill-width MLP on [`HgemmKernels`] and its `[max_tokens]`-row
/// scratch: the norm and SwiGLU emit the fp16 operands the next projection
/// reads, exactly as the split GEMV's do.
pub(super) struct HalfGemm {
    pub(super) kernels: HgemmKernels,
    pub(super) rms_norm_narrow: CudaFunction,
    pub(super) swiglu_narrow: CudaFunction,
    pub(super) gate_out: CudaSlice<f32>,
    pub(super) up_out: CudaSlice<f32>,
    pub(super) normed_h: CudaSlice<u16>,
    pub(super) activated_h: CudaSlice<u16>,
    /// Split-K partials for whichever of the three projections plans a split
    /// at this width — at 512 tokens, the 5,120-row down projection.
    pub(super) workspace: Option<CudaSlice<f32>>,
}

impl HalfGemm {
    /// `ffn_out = down(silu(gate . normed) * (up . normed))` over the first
    /// `tokens` rows, reading `normed_h`, which the norm wrote.
    ///
    /// Sized by the host's `tokens`, not the device count the other paths
    /// gate on: this path runs only at prefill widths, which are never
    /// captured into a graph, and a pass shorter than its buffers
    /// (`Forward::run_prefix`) should not pay for the rows it does not have.
    pub(super) fn mlp(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &SharedExpertInt8,
        g: MoeGeometry,
        tokens: usize,
        ffn_out: &mut CudaSlice<f32>,
    ) -> Result<(), MoeBlockError> {
        let t = tokens;
        let (gate_q, gate_s) = w.gate();
        let (up_q, up_s) = w.up();
        let (down_q, down_s) = w.down();
        let (k, n) = (g.hidden, g.intermediate);
        let q8 = |q, scales| HalfWeight::Q8_0 { q, scales };
        self.kernels.gemm(
            stream,
            q8(gate_q, gate_s),
            &self.normed_h,
            &mut self.gate_out,
            self.workspace.as_mut(),
            t,
            n,
            k,
            n,
            false,
        )?;
        self.kernels.gemm(
            stream,
            q8(up_q, up_s),
            &self.normed_h,
            &mut self.up_out,
            self.workspace.as_mut(),
            t,
            n,
            k,
            n,
            false,
        )?;
        swiglu_narrow(
            stream,
            &self.swiglu_narrow,
            &self.gate_out,
            &self.up_out,
            &mut self.activated_h,
            t * n,
        )?;
        self.kernels.gemm(
            stream,
            q8(down_q, down_s),
            &self.activated_h,
            ffn_out,
            self.workspace.as_mut(),
            t,
            k,
            n,
            k,
            false,
        )?;
        Ok(())
    }
}

impl From<HgemmError> for MoeBlockError {
    fn from(e: HgemmError) -> Self {
        match e {
            HgemmError::Compile(e) => Self::Compile(e),
            HgemmError::Driver(e) => Self::Driver(e),
            other => Self::Compile(other.to_string()),
        }
    }
}
