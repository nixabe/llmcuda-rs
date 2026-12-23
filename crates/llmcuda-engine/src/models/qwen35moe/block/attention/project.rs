//! The four projections and the norm before them.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hgemm::HalfWeight;
use llmcuda_cuda::kernels::lm_head::{HeadFormat, HeadTensor};
use llmcuda_cuda::kernels::mma::MmaKernels;

use super::block::{AttentionKernelSet, GatedAttentionBlock};
use super::error::AttentionBlockError;
use super::scratch::{AttnScratch, ScratchPick};

/// One of the block's four projections, for [`GatedAttentionBlock::project_one`].
#[derive(Clone, Copy)]
pub(super) enum Proj {
    /// hidden -> `2 * q_dim`, the packed query+gate.
    QGate,
    /// hidden -> `kv_dim`.
    K,
    /// hidden -> `kv_dim`.
    V,
    /// `q_dim` -> hidden.
    Out,
}

impl GatedAttentionBlock {
    /// This layer's repacked `w_qgate`, if that tensor is Q8_0 and this shape
    /// wants the tensor cores. `None` puts step 2 on the GEMV without
    /// touching the projections beside it.
    fn int8_qgate(&self) -> Option<(&MmaKernels, &CudaSlice<i8>, &CudaSlice<u16>)> {
        let i8w = self.int8.as_ref()?;
        let (q, s) = i8w.qgate.as_ref()?;
        Some((&i8w.mma, q, s))
    }

    /// This layer's repacked `w_k`. See [`Self::int8_qgate`].
    fn int8_k(&self) -> Option<(&MmaKernels, &CudaSlice<i8>, &CudaSlice<u16>)> {
        let i8w = self.int8.as_ref()?;
        let (q, s) = i8w.k.as_ref()?;
        Some((&i8w.mma, q, s))
    }

    /// This layer's repacked `w_v`. See [`Self::int8_qgate`].
    fn int8_v(&self) -> Option<(&MmaKernels, &CudaSlice<i8>, &CudaSlice<u16>)> {
        let i8w = self.int8.as_ref()?;
        let (q, s) = i8w.v.as_ref()?;
        Some((&i8w.mma, q, s))
    }

    /// This layer's repacked `w_out`. See [`Self::int8_qgate`].
    fn int8_out(&self) -> Option<(&MmaKernels, &CudaSlice<i8>, &CudaSlice<u16>)> {
        let i8w = self.int8.as_ref()?;
        let (q, s) = i8w.out.as_ref()?;
        Some((&i8w.mma, q, s))
    }

    /// Whether quantizing `normed` will be read by anything.
    ///
    /// Steps 2 and 5 share one quantization, so it is paid when any of
    /// qgate/k/v is on the integer path and skipped — along with its `xq`
    /// allocation — when none is.
    fn quantizes_normed(&self) -> bool {
        self.int8.as_ref().is_some_and(|i8w| i8w.any_from_normed())
    }

    /// Whether quantizing `gated` will be read by anything: step 11 alone.
    fn quantizes_gated(&self) -> bool {
        self.int8.as_ref().is_some_and(|i8w| i8w.out.is_some())
    }

    /// Whether this pass stages fp16 operands rather than int8 ones: a
    /// tensor-core shape whose scratch carries the half stage and whose tensor
    /// cores have not been disabled.
    fn half_active(&self, sc: &AttnScratch) -> bool {
        !self.no_tensor_cores && Self::uses_tensor_cores(self.tokens) && sc.half.is_some()
    }

    /// Whether steps 2 and 5 need `normed` staged. On the half path every
    /// projection reads the staged operand, bf16 ones included.
    pub(super) fn stages_normed(&self, sc: &AttnScratch) -> bool {
        self.half_active(sc) || self.quantizes_normed()
    }

    /// Whether step 11 needs `gated` staged. See [`Self::stages_normed`].
    pub(super) fn stages_gated(&self, sc: &AttnScratch) -> bool {
        self.half_active(sc) || self.quantizes_gated()
    }

    /// Stage one scratch buffer as the tensor-core operand: rounded to fp16
    /// on the half path, quantized to int8 on the integer one.
    pub(super) fn stage_activations(
        &self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        pick: ScratchPick,
        tokens: usize,
        k_dim: usize,
    ) -> Result<(), AttentionBlockError> {
        if !self.half_active(sc) {
            return self.quantize_activations(stream, sc, pick, tokens, k_dim);
        }
        let src = match pick {
            ScratchPick::Normed => &sc.normed,
            ScratchPick::Gated => &sc.gated,
        };
        let half = sc.half.as_mut().expect("half_active checked");
        half.stage(stream, src, tokens * k_dim)?;
        Ok(())
    }

    /// One of the four projections into `out`, by whichever path this shape
    /// and this tensor take: the fp16 tensor cores when the half stage is
    /// active (Q8_0 through its split repack, bf16 directly), else the
    /// integer tensor cores for a repacked Q8_0 tensor, else the GEMV over
    /// the stored format reading `src` in fp32.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_one(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        half: Option<&mut crate::models::qwen35moe::block::half::HalfStage>,
        xq: Option<&(CudaSlice<i8>, CudaSlice<f32>)>,
        src: &CudaSlice<f32>,
        which: Proj,
        out: &mut CudaSlice<f32>,
        t: usize,
    ) -> Result<(), AttentionBlockError> {
        let q_dim = self.q_heads * self.head_dim;
        let kv_dim = self.kv_heads * self.head_dim;
        let w = &self.weights;
        let (k_dim, n_rows, bytes, format, exponent, int8, head) = match which {
            Proj::QGate => (
                self.hidden,
                2 * q_dim,
                &w.w_qgate,
                w.formats.qgate,
                w.bf16_exponents[0],
                self.int8_qgate(),
                &k.qgate,
            ),
            Proj::K => (
                self.hidden,
                kv_dim,
                &w.w_k,
                w.formats.k,
                w.bf16_exponents[1],
                self.int8_k(),
                &k.kv,
            ),
            Proj::V => (
                self.hidden,
                kv_dim,
                &w.w_v,
                w.formats.v,
                w.bf16_exponents[2],
                self.int8_v(),
                &k.kv,
            ),
            Proj::Out => (
                q_dim,
                self.hidden,
                &w.w_out,
                w.formats.out,
                w.bf16_exponents[3],
                self.int8_out(),
                &k.out,
            ),
        };
        if let Some(h) =
            half.filter(|_| !self.no_tensor_cores && Self::uses_tensor_cores(self.tokens))
        {
            let hw = match (int8, format) {
                (Some((_, q, scales)), _) => Some(HalfWeight::Q8_0 { q, scales }),
                (None, HeadFormat::Bf16) => Some(HalfWeight::Bf16 { bytes, exponent }),
                (None, HeadFormat::Q6K) if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                    Some(HalfWeight::Q6K { bytes })
                }
                (None, HeadFormat::Q5K) if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                    Some(HalfWeight::Q5K { bytes })
                }
                (None, HeadFormat::Q4K) if llmcuda_cuda::kernels::hgemm::K_QUANTS => {
                    Some(HalfWeight::Q4K { bytes })
                }
                _ => None,
            };
            if let Some(hw) = hw {
                h.project(stream, hw, out, k_dim, n_rows, t)?;
                return Ok(());
            }
        }
        if let Some((mma, wq, ws)) = int8 {
            let (xq, xs) = xq.expect("quantized before the first projection");
            mma.q8_0_proj_split_half(stream, wq, ws, xq, xs, out, k_dim, n_rows, t)?;
            return Ok(());
        }
        head.forward(stream, HeadTensor { bytes, format }, src, t, out)?;
        Ok(())
    }

    /// Quantize one scratch buffer to int8 for the projections that read it.
    ///
    /// Called twice per pass: once over `normed` for the three projections
    /// that contract over `hidden`, once over `gated` for the output
    /// projection that contracts over `q_dim`. The buffer is allocated once at
    /// the wider of the two so the second call cannot reallocate mid-pass,
    /// which `AGENTS.md` rule 6 forbids.
    fn quantize_activations(
        &self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        pick: ScratchPick,
        tokens: usize,
        k_dim: usize,
    ) -> Result<(), AttentionBlockError> {
        let widest = tokens * self.hidden.max(self.q_heads * self.head_dim);
        let need = tokens * k_dim;
        debug_assert!(need <= widest);
        if !sc.xq.as_ref().is_some_and(|(q, _)| q.len() >= need) {
            sc.xq = Some((
                Cuda::alloc_zeros::<i8>(stream, widest)?,
                Cuda::alloc_zeros::<f32>(stream, widest / 32)?,
            ));
        }
        let src = match pick {
            ScratchPick::Normed => &sc.normed,
            ScratchPick::Gated => &sc.gated,
        };
        let i8w = self.int8.as_ref().expect("caller checked");
        let (q, sc) = sc.xq.as_mut().expect("just allocated");
        i8w.mma.quantize_rows(stream, src, q, sc, tokens, k_dim)?;
        Ok(())
    }

    /// Step 1 of every pass: RMSNorm over the block input, or a copy of it
    /// where the architecture has no input norm.
    pub(super) fn normalize_input(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        input: &CudaSlice<f32>,
        normed: &mut CudaSlice<f32>,
        t: usize,
    ) -> Result<(), AttentionBlockError> {
        match &self.weights.w_input_norm {
            Some(w) => k
                .ops
                .rms_norm(stream, input, w, normed, t, self.hidden, self.rms_eps)?,
            None => Cuda::copy(stream, input, 0, normed, 0, t * self.hidden)?,
        }
        Ok(())
    }
}
