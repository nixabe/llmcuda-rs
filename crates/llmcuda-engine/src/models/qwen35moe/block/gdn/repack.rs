//! The projections on the fp16 tensor cores: repacking weights, staging activations.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::mma::MMA_SPLIT_TOKENS;
use llmcuda_cuda::kernels::qwen4_wide::{GATED_ROW, Qwen4WideKernels};
use llmcuda_gguf::GgmlType;
use llmcuda_model::weights::Role;

use super::block::{GdnBlock, check_len};
use super::error::GdnBlockError;
use super::tiles::ProjQuant;
use super::weights::{GdnLayerInt8, GdnLayerWeights, RepackedProjection};

impl GdnBlock {
    /// Run the prefill-width projections on the fp16 tensor cores instead of
    /// the integer ones. Same weights, an fp16 activation operand instead of
    /// an int8 one; see [`crate::models::qwen35moe::block::half`].
    pub fn enable_half_gemm(&mut self, ctx: &Arc<CudaContext>) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let stream = Cuda::default_stream(ctx);
        let mut half = crate::models::qwen35moe::block::half::HalfStage::new(ctx)
            .map_err(GdnBlockError::Half)?;
        for (n, k) in [
            (g.conv_dim(), g.hidden),
            (g.value_dim(), g.hidden),
            (g.hidden, g.value_dim()),
        ] {
            half.reserve(&stream, g.max_tokens, n, k)
                .map_err(GdnBlockError::Half)?;
        }
        self.half = Some(half);
        if g.sigmoid_gate && g.head_dim == GATED_ROW {
            self.sigmoid_half = Some(Qwen4WideKernels::new(ctx).map_err(GdnBlockError::Qwen4)?);
        }
        Ok(())
    }

    /// Whether the prefill-width projections run on the fp16 tensor cores
    /// ([`Self::enable_half_gemm`]).
    pub fn half_gemm_enabled(&self) -> bool {
        self.half.is_some()
    }

    /// Grow the fp16 path's buffers for a projection that is not one of the
    /// block's own ([`Self::project_repacked`]): `n_rows x k` over up to
    /// `max_tokens` tokens. Nothing to do on the integer path.
    pub fn reserve_half(
        &mut self,
        stream: &Arc<CudaStream>,
        max_tokens: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), GdnBlockError> {
        match self.half.as_mut() {
            Some(h) => h
                .reserve(stream, max_tokens, n_rows, k)
                .map_err(GdnBlockError::Half),
            None => Ok(()),
        }
    }

    /// Stage `x` (`tokens x k_dim`) as the activation operand of the
    /// tensor-core projections that follow: rounded to fp16 on the half path,
    /// quantized to int8 on the integer one.
    fn stage_activations(
        &mut self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        tokens: usize,
        k_dim: usize,
    ) -> Result<(), GdnBlockError> {
        match self.half.as_mut() {
            Some(h) => h
                .stage(stream, x, tokens * k_dim)
                .map_err(GdnBlockError::Half),
            None => self.quantize_activations(stream, x, tokens, k_dim),
        }
    }

    /// One tensor-core projection of the activations [`Self::stage_activations`]
    /// staged: `out[t][n] = sum_k x[t][k] * dequant(wq, ws)[n][k]`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_staged(
        &mut self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        match self.half.as_mut() {
            Some(h) => h
                .project(
                    stream,
                    llmcuda_cuda::kernels::hgemm::HalfWeight::Q8_0 { q: wq, scales: ws },
                    out,
                    k_dim,
                    n_rows,
                    tokens,
                )
                .map_err(GdnBlockError::Half),
            None => {
                let (xq, xs) = self.xq.as_ref().expect("quantized above");
                self.mma
                    .q8_0_proj_split_half(stream, wq, ws, xq, xs, out, k_dim, n_rows, tokens)
                    .map_err(GdnBlockError::Mma)
            }
        }
    }

    /// Repack one layer's Q8_0 projections for the integer tensor cores, from
    /// the copies `w` holds.
    ///
    /// See [`GdnLayerInt8`] for what it costs and why it is worth it. The
    /// engine repacks from transient uploads instead
    /// ([`Self::repack_projection`]) so the file's layout never has to be
    /// resident; this form serves the tests that upload a layer whole.
    /// Errs with [`GdnBlockError::UnsupportedQuant`] on a projection that is
    /// not Q8_0 — the repacker reads 34-byte blocks and would turn any other
    /// format into finite, wrong int8 — and
    /// [`GdnBlockError::ProjectionNotResident`] on one `w` does not hold.
    pub fn repack(
        &self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
    ) -> Result<GdnLayerInt8, GdnBlockError> {
        fn resident(
            role: Role,
            bytes: &Option<CudaSlice<u8>>,
        ) -> Result<&CudaSlice<u8>, GdnBlockError> {
            bytes
                .as_ref()
                .ok_or(GdnBlockError::ProjectionNotResident { role })
        }
        Ok(GdnLayerInt8::from_parts(
            self.repack_projection(
                stream,
                Role::GdnQkv,
                resident(Role::GdnQkv, &w.qkv)?,
                w.qkv_fmt,
            )?,
            self.repack_projection(
                stream,
                Role::GdnGate,
                resident(Role::GdnGate, &w.gate)?,
                w.gate_fmt,
            )?,
            self.repack_projection(
                stream,
                Role::GdnOut,
                resident(Role::GdnOut, &w.out)?,
                w.out_fmt,
            )?,
        ))
    }

    /// Repack one Q8_0 projection — `role` names which of the three, and
    /// with it the element count — into the split int8 layout.
    ///
    /// `src` is the tensor exactly as the file stores it and may be a
    /// transient upload: nothing here keeps a reference to it. Any `fmt` but
    /// Q8_0 is refused rather than misread.
    pub fn repack_projection(
        &self,
        stream: &Arc<CudaStream>,
        role: Role,
        src: &CudaSlice<u8>,
        fmt: ProjQuant,
    ) -> Result<(CudaSlice<i8>, CudaSlice<u16>), GdnBlockError> {
        if fmt != ProjQuant::Q8_0 {
            return Err(GdnBlockError::UnsupportedQuant {
                role,
                found: fmt.ggml_type(),
                expected: GgmlType::Q8_0,
            });
        }
        let g = self.geometry;
        let elements = match role {
            Role::GdnQkv => g.hidden * g.conv_dim(),
            Role::GdnGate => g.hidden * g.value_dim(),
            Role::GdnOut => g.value_dim() * g.hidden,
            other => {
                return Err(GdnBlockError::MissingWeight {
                    role: other,
                    layer: 0,
                });
            }
        };
        let expected_bytes = elements / 32 * 34;
        if src.len() != expected_bytes {
            return Err(GdnBlockError::ShapeMismatch {
                what: "Q8_0 projection bytes",
                expected: expected_bytes,
                got: src.len(),
            });
        }
        let mut q = Cuda::alloc_zeros::<i8>(stream, elements)?;
        let mut sc = Cuda::alloc_zeros::<u16>(stream, elements / 32)?;
        self.mma
            .repack_q8_0_half(stream, src, &mut q, &mut sc, elements)
            .map_err(GdnBlockError::Mma)?;
        Ok((q, sc))
    }

    /// Keep this block's projections in fp32 at every width: a wide pass
    /// then takes the split tile a narrow one does instead of quantizing its
    /// activations, so any cut of a prompt into passes computes the same
    /// products. The repacked weights are still what is read.
    pub fn disable_tensor_cores(&mut self) {
        self.no_tensor_cores = true;
    }

    /// Whether a pass of `tokens` quantizes its activations for the integer
    /// tensor cores: [`Self::uses_tensor_cores`], unless turned off.
    pub fn takes_tensor_cores(&self, tokens: usize) -> bool {
        !self.no_tensor_cores && Self::uses_tensor_cores(tokens)
    }

    /// Repack a Q8_0 matrix of `elements` weights into the split int8 layout
    /// [`Self::project_repacked`] reads. `src` is the tensor as the file
    /// stores it and may be a transient upload.
    pub fn repack_q8_0(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<u8>,
        elements: usize,
    ) -> Result<(CudaSlice<i8>, CudaSlice<u16>), GdnBlockError> {
        let expected = elements / 32 * 34;
        if !elements.is_multiple_of(32) || src.len() != expected {
            return Err(GdnBlockError::ShapeMismatch {
                what: "Q8_0 matrix bytes",
                expected,
                got: src.len(),
            });
        }
        let mut q = Cuda::alloc_zeros::<i8>(stream, elements)?;
        let mut sc = Cuda::alloc_zeros::<u16>(stream, elements / 32)?;
        self.mma
            .repack_q8_0_half(stream, src, &mut q, &mut sc, elements)
            .map_err(GdnBlockError::Mma)?;
        Ok((q, sc))
    }

    /// Several projections of one activation `x` (`[tokens][k_dim]`) over
    /// repacked Q8_0 matrices, each `(quants, scales, out, n_rows)`.
    ///
    /// The dispatch is this block's own for its three projections: the
    /// integer tensor cores at [`Self::takes_tensor_cores`] widths, with the
    /// activation quantized once for all of them; the split GEMV at one
    /// token and its token tile between. Below the tensor-core width
    /// `k_dim` must be a multiple of 512 and every `n_rows` of 4.
    pub fn project_repacked(
        &mut self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        k_dim: usize,
        tokens: usize,
        outs: &mut [RepackedProjection<'_>],
    ) -> Result<(), GdnBlockError> {
        // `x` may be a wider pass's buffer holding `tokens` rows of it.
        if x.len() < tokens * k_dim {
            check_len("project repacked x", tokens * k_dim, x.len())?;
        }
        if self.takes_tensor_cores(tokens) {
            self.stage_activations(stream, x, tokens, k_dim)?;
            for (wq, ws, out, n_rows) in outs.iter_mut() {
                self.project_staged(stream, wq, ws, out, k_dim, *n_rows, tokens)?;
            }
        } else {
            for (wq, ws, out, n_rows) in outs.iter_mut() {
                self.launch_split_proj(stream, wq, ws, x, None, out, k_dim, *n_rows, tokens)?;
            }
        }
        Ok(())
    }

    /// Several projections of one activation `x` (`[tokens][k_dim]`) on the
    /// fp16 tensor cores, staging `x` once for all of them.
    ///
    /// Requires [`Self::enable_half_gemm`] to have been called and every shape
    /// reserved through [`Self::reserve_half`].
    pub fn project_half(
        &mut self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        k_dim: usize,
        tokens: usize,
        outs: &mut [(
            llmcuda_cuda::kernels::hgemm::HalfWeight<'_>,
            &mut CudaSlice<f32>,
            usize,
        )],
    ) -> Result<(), GdnBlockError> {
        if x.len() < tokens * k_dim {
            check_len("project half x", tokens * k_dim, x.len())?;
        }
        let half = self.half.as_mut().ok_or(GdnBlockError::ShapeMismatch {
            what: "project_half called without half GEMM enabled",
            expected: 1,
            got: 0,
        })?;
        half.stage(stream, x, tokens * k_dim)
            .map_err(GdnBlockError::Half)?;
        for (weight, out, n_rows) in outs.iter_mut() {
            half.project(stream, *weight, out, k_dim, *n_rows, tokens)
                .map_err(GdnBlockError::Half)?;
        }
        Ok(())
    }

    /// Length of the fp16 activation staging buffer, or 0 if half GEMM is off.
    pub fn half_stage_buf_len(&self) -> usize {
        self.half.as_ref().map_or(
            0,
            crate::models::qwen35moe::block::half::HalfStage::staged_len,
        )
    }

    /// Mutable access to the fp16 activation staging buffer for fused producers.
    pub fn half_stage_buf_mut(&mut self) -> Option<&mut CudaSlice<u16>> {
        self.half
            .as_mut()
            .and_then(crate::models::qwen35moe::block::half::HalfStage::staged_mut)
    }

    /// Disjoint borrow of `projected()` and the fp16 activation staging buffer.
    pub fn projected_and_half_stage_buf_mut(
        &mut self,
    ) -> Option<(&CudaSlice<f32>, &mut CudaSlice<u16>)> {
        let proj = self.scratch.as_ref().map(|s| &s.projected)?;
        let half = self
            .half
            .as_mut()
            .and_then(crate::models::qwen35moe::block::half::HalfStage::staged_mut)?;
        Some((proj, half))
    }

    /// Like [`Self::project_repacked`], assuming `half` is enabled and its
    /// fp16 activation buffer was already populated for `tokens * k_dim`.
    pub fn project_repacked_prestaged(
        &mut self,
        stream: &Arc<CudaStream>,
        k_dim: usize,
        tokens: usize,
        outs: &mut [RepackedProjection<'_>],
    ) -> Result<(), GdnBlockError> {
        for (wq, ws, out, n_rows) in outs.iter_mut() {
            self.project_staged(stream, wq, ws, out, k_dim, *n_rows, tokens)?;
        }
        Ok(())
    }

    /// Like [`Self::project_half`], assuming `half`'s fp16 activation buffer
    /// was already populated for `tokens * k_dim`.
    pub fn project_half_prestaged(
        &mut self,
        stream: &Arc<CudaStream>,
        k_dim: usize,
        tokens: usize,
        outs: &mut [(
            llmcuda_cuda::kernels::hgemm::HalfWeight<'_>,
            &mut CudaSlice<f32>,
            usize,
        )],
    ) -> Result<(), GdnBlockError> {
        let half = self.half.as_mut().ok_or(GdnBlockError::ShapeMismatch {
            what: "project_half_prestaged called without half GEMM enabled",
            expected: 1,
            got: 0,
        })?;
        for (weight, out, n_rows) in outs.iter_mut() {
            half.project(stream, *weight, out, k_dim, *n_rows, tokens)
                .map_err(GdnBlockError::Half)?;
        }
        Ok(())
    }

    /// Whether a batch of `tokens` should take the integer tensor-core path.
    ///
    /// Below a full token tile the MMA kernel runs its guarded path and the
    /// tensor cores are starved of arithmetic intensity, so the fp32 kernel —
    /// which has its own tile specialization for small batches — wins. Decode
    /// is one token and never comes near this.
    pub fn uses_tensor_cores(tokens: usize) -> bool {
        tokens >= MMA_SPLIT_TOKENS
    }
}
