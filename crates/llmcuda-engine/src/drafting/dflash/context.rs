//! The target's hidden states into the drafter's caches.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::lm_head::HeadTensor;

use super::draft::EMBED_THREADS;
use super::error::DFlashError;
use super::forward::{DFlashDraftCache, DFlashForward};
use crate::device::cuda::viewslice::subslice;

impl DFlashForward {
    /// Stage one target-layer tap into the concatenated feature rows.
    ///
    /// `src` is the target's residual stream, `[rows][hidden]` — the buffer
    /// its `Moe` waypoint hands out after layer `target_layers[tap] - 1`
    /// (the stream entering layer `target_layers[tap]`, which is the tap
    /// llama.cpp's `t_layer_inp` captures). Call once per tap per target
    /// pass; [`Self::inject_context`] then consumes any row range of the
    /// staged block.
    pub fn stage_tap(
        &mut self,
        stream: &Arc<CudaStream>,
        tap: usize,
        src: &CudaSlice<f32>,
        rows: usize,
    ) -> Result<(), DFlashError> {
        let taps = self.config.target_layers.len();
        let hidden = self.config.hidden_size as usize;
        if tap >= taps || rows * taps * hidden > self.aux.len() {
            return Err(DFlashError::Shape {
                what: "tap staging",
                expected: self.aux.len() / (taps * hidden),
                got: rows,
            });
        }
        debug_assert!(rows > 0);
        let cfg = LaunchDims {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (EMBED_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let hidden_i = hidden as i32;
        let taps_i = taps as i32;
        let tap_i = tap as i32;
        let rows_i = rows as i32;
        let mut builder = Cuda::launch(stream, &self.tap_fn);
        builder
            .arg(src)
            .arg(&mut self.aux)
            .arg(&hidden_i)
            .arg(&taps_i)
            .arg(&tap_i)
            .arg(&rows_i);
        // SAFETY: the grid covers exactly `rows` rows; the destination index
        // `(row * taps + tap) * hidden + j` is bounded by the length check
        // above, and `src` is the caller's `[rows][hidden]` waypoint buffer.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Project `c` positions of staged target features into `cache`,
    /// starting at absolute position `start`, reading staged rows
    /// `aux_row..aux_row + c`.
    ///
    /// The staged rows are the target's residual stream at each configured
    /// tap, concatenated in tap order (what [`Self::stage_tap`] builds).
    /// This is the only writer of *real* context into the draft cache; the
    /// query pass's own K/V at these slots (from an earlier,
    /// partially-rejected block) are overwritten here.
    pub fn inject_context(
        &mut self,
        stream: &Arc<CudaStream>,
        aux_row: usize,
        c: usize,
        cache: &mut DFlashDraftCache,
        start: usize,
    ) -> Result<(), DFlashError> {
        if c == 0 {
            return Ok(());
        }
        let taps = self.config.target_layers.len();
        let hidden = self.config.hidden_size as usize;
        let fc_in = taps * hidden;
        if (aux_row + c) * fc_in > self.aux.len() {
            return Err(DFlashError::Shape {
                what: "injection chunk",
                expected: self.aux.len() / fc_in,
                got: aux_row + c,
            });
        }
        // Capacity-length view from the row offset — the GEMM checks its
        // input at full capacity and reads only `c` rows of it; the slack
        // rows allocated past `big` keep this in bounds for every verify
        // offset.
        let cap = self.ctx_g.len() / self.config.hidden_size as usize;
        if (aux_row + cap) * fc_in > self.aux.len() {
            return Err(DFlashError::Shape {
                what: "injection offset",
                expected: self.aux.len() / fc_in - cap,
                got: aux_row,
            });
        }
        let fused = unsafe { subslice(stream, &self.aux, aux_row * fc_in, cap * fc_in) };
        let kv_dim = self.config.kv_dim() as usize;
        let kv_heads = self.config.num_kv_heads as usize;
        let head_dim = self.config.head_dim as usize;
        let eps = self.config.rms_eps;

        // fc, then the post-fc RMSNorm (llama.cpp's `output_norm_enc`).
        self.fc_proj.forward(
            stream,
            HeadTensor::q8_0(&self.weights.fc),
            &fused,
            c,
            &mut self.ctx_g,
        )?;
        {
            let src = unsafe { subslice(stream, &self.ctx_g, 0, c * hidden) };
            let mut dst = unsafe { subslice(stream, &self.ctx_g_normed, 0, c * hidden) };
            self.ops.rms_norm(
                stream,
                &src,
                &self.weights.enc_norm,
                &mut dst,
                c,
                hidden,
                eps,
            )?;
        }

        Cuda::copy_from_host(stream, &[start as i32], &mut self.positions, 0)?;
        let pos0 = unsafe { subslice(stream, &self.positions, 0, 1) };

        for l in 0..self.weights.layers.len() {
            let layer = &self.weights.layers[l];
            self.kv_proj_ctx.forward(
                stream,
                HeadTensor::q8_0(&layer.wk),
                &self.ctx_g_normed,
                c,
                &mut self.ctx_k,
            )?;
            self.kv_proj_ctx.forward(
                stream,
                HeadTensor::q8_0(&layer.wv),
                &self.ctx_g_normed,
                c,
                &mut self.ctx_v,
            )?;
            {
                let src = unsafe { subslice(stream, &self.ctx_k, 0, c * kv_dim) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_normed, 0, c * kv_dim) };
                self.ops.rms_norm(
                    stream,
                    &src,
                    &layer.k_norm,
                    &mut dst,
                    c * kv_heads,
                    head_dim,
                    eps,
                )?;
            }
            {
                let src = unsafe { subslice(stream, &self.ctx_k_normed, 0, c * kv_dim) };
                let mut dst = unsafe { subslice(stream, &self.ctx_k_roped, 0, c * kv_dim) };
                self.attn.rope(
                    stream,
                    &src,
                    &mut dst,
                    c,
                    kv_heads,
                    head_dim,
                    &pos0,
                    self.config.rope_theta,
                )?;
            }
            let k = unsafe { subslice(stream, &self.ctx_k_roped, 0, c * kv_dim) };
            let v = unsafe { subslice(stream, &self.ctx_v, 0, c * kv_dim) };
            let max_seq = cache.layers[l].max_seq();
            let (kc, vc) = cache.layers[l].kv_mut();
            self.attn
                .append_kv(stream, &k, &v, kc, vc, c, max_seq, &pos0)?;
        }
        Ok(())
    }
}
