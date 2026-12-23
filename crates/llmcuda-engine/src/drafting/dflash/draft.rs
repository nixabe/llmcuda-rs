//! A block of drafts.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::lm_head::{ARGMAX_BLOCKS, HeadTensor};

use super::error::DFlashError;
use super::forward::{DFlashDraftCache, DFlashForward};
use crate::device::cuda::viewslice::subslice;

pub(super) const EMBED_THREADS: u32 = 256;

impl DFlashForward {
    /// One query pass: draft `n` tokens for a sequence whose context is
    /// injected through position `position - 1`, with `id_last` (the last
    /// committed/emitted token) at `position`.
    ///
    /// `p_min > 0` truncates the block at the first drafted position whose
    /// softmax probability (under the drafter's own head) falls below it —
    /// llama.cpp's greedy confidence gate. Zero skips the probability
    /// reduction entirely.
    ///
    /// Returns the drafted ids. Proposals only, for the target's batched
    /// verify — nothing here can change what is emitted.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        stream: &Arc<CudaStream>,
        id_last: i32,
        n: usize,
        cache: &mut DFlashDraftCache,
        position: usize,
        p_min: f32,
    ) -> Result<Vec<i32>, DFlashError> {
        let t = n + 1;
        if n == 0 || t > self.q_tokens {
            return Err(DFlashError::Shape {
                what: "draft block",
                expected: self.q_tokens - 1,
                got: n,
            });
        }
        let hidden = self.config.hidden_size as usize;
        let q_dim = self.config.q_dim() as usize;
        let kv_dim = self.config.kv_dim() as usize;
        let heads = self.config.num_q_heads as usize;
        let kv_heads = self.config.num_kv_heads as usize;
        let head_dim = self.config.head_dim as usize;
        let ffn = self.config.ffn_size as usize;
        let eps = self.config.rms_eps;
        let window = self.config.sliding_window as usize;

        // Base position, then one deepest-key scalar per query row. All
        // rows see through the block's end (non-causal); a sliding layer
        // additionally starts its K/V view at the row's window start, and
        // its scalar is relative to that base.
        let end = position + t; // one past the block's last position
        self.pos_host[0] = position as i32;
        for j in 0..t {
            let p = position + j;
            let swa_start = (p + 1).saturating_sub(window);
            self.pos_host[1 + j] = (end - 1 - swa_start) as i32;
        }
        // Full (non-sliding) layers share one deepest-key scalar at base 0.
        self.pos_host[1 + t] = (end - 1) as i32;
        Cuda::copy_from_host(stream, &self.pos_host[..2 + t], &mut self.positions, 0)?;
        let pos0 = unsafe { subslice(stream, &self.positions, 0, 1) };

        // Token rows: [id_last, MASK × n].
        let mut ids = vec![self.config.mask_token_id as i32; t];
        ids[0] = id_last;
        Cuda::copy_from_host(stream, &ids, &mut self.d_tokens, 0)?;
        {
            let cfg = LaunchDims {
                grid_dim: (t as u32, 1, 1),
                block_dim: (EMBED_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            let hidden_i = hidden as i32;
            let t_i = t as i32;
            let mut builder = Cuda::launch(stream, &self.embed_fn);
            builder
                .arg(&*self.w_token_embd)
                .arg(&self.d_tokens)
                .arg(&mut self.x)
                .arg(&hidden_i)
                .arg(&t_i);
            // SAFETY: grid covers exactly `t` rows; `d_tokens` and `x` hold
            // at least `t` ids / `t * hidden` floats by construction, and
            // the token table was checked resident Q8_0.
            unsafe { builder.launch(cfg) }?;
        }

        for l in 0..self.weights.layers.len() {
            let layer = &self.weights.layers[l];
            let sliding = self.config.swa_pattern[l];

            {
                let x = unsafe { subslice(stream, &self.x, 0, t * hidden) };
                let mut normed = unsafe { subslice(stream, &self.normed, 0, t * hidden) };
                self.ops
                    .rms_norm(stream, &x, &layer.attn_norm, &mut normed, t, hidden, eps)?;
            }

            self.q_proj.forward(
                stream,
                HeadTensor::q8_0(&layer.wq),
                &self.normed,
                t,
                &mut self.q_buf,
            )?;
            self.kv_proj_q.forward(
                stream,
                HeadTensor::q8_0(&layer.wk),
                &self.normed,
                t,
                &mut self.k_buf,
            )?;
            self.kv_proj_q.forward(
                stream,
                HeadTensor::q8_0(&layer.wv),
                &self.normed,
                t,
                &mut self.v_buf,
            )?;

            {
                let src = unsafe { subslice(stream, &self.q_buf, 0, t * q_dim) };
                let mut dst = unsafe { subslice(stream, &self.q_normed, 0, t * q_dim) };
                self.ops.rms_norm(
                    stream,
                    &src,
                    &layer.q_norm,
                    &mut dst,
                    t * heads,
                    head_dim,
                    eps,
                )?;
            }
            {
                let src = unsafe { subslice(stream, &self.k_buf, 0, t * kv_dim) };
                let mut dst = unsafe { subslice(stream, &self.k_normed, 0, t * kv_dim) };
                self.ops.rms_norm(
                    stream,
                    &src,
                    &layer.k_norm,
                    &mut dst,
                    t * kv_heads,
                    head_dim,
                    eps,
                )?;
            }
            {
                let src = unsafe { subslice(stream, &self.q_normed, 0, t * q_dim) };
                let mut dst = unsafe { subslice(stream, &self.q_roped, 0, t * q_dim) };
                self.attn.rope(
                    stream,
                    &src,
                    &mut dst,
                    t,
                    heads,
                    head_dim,
                    &pos0,
                    self.config.rope_theta,
                )?;
            }
            {
                let src = unsafe { subslice(stream, &self.k_normed, 0, t * kv_dim) };
                let mut dst = unsafe { subslice(stream, &self.k_roped, 0, t * kv_dim) };
                self.attn.rope(
                    stream,
                    &src,
                    &mut dst,
                    t,
                    kv_heads,
                    head_dim,
                    &pos0,
                    self.config.rope_theta,
                )?;
            }

            // The query block's own K/V join the cache at its positions so
            // rows can attend to each other; the next injection overwrites
            // these slots with real context.
            {
                let k = unsafe { subslice(stream, &self.k_roped, 0, t * kv_dim) };
                let v = unsafe { subslice(stream, &self.v_buf, 0, t * kv_dim) };
                let max_seq = cache.layers[l].max_seq();
                let (kc, vc) = cache.layers[l].kv_mut();
                self.attn
                    .append_kv(stream, &k, &v, kc, vc, t, max_seq, &pos0)?;
            }

            // Per-row non-causal attention over `[window start, block end)`.
            // A sliding layer offsets the K/V base to the row's window
            // start and uses the row's own depth scalar (relative to that
            // base); a full layer starts at 0 and every row shares the
            // block-end scalar.
            for j in 0..t {
                let p = position + j;
                let swa_start = if sliding {
                    (p + 1).saturating_sub(window)
                } else {
                    0
                };
                let max_seq = cache.layers[l].max_seq();
                let q = unsafe { subslice(stream, &self.q_roped, j * q_dim, q_dim) };
                let mut out = unsafe { subslice(stream, &self.attn_out, j * q_dim, q_dim) };
                let k = unsafe {
                    subslice(
                        stream,
                        cache.layers[l].keys(),
                        swa_start * kv_dim,
                        (max_seq - swa_start) * kv_dim,
                    )
                };
                let v = unsafe {
                    subslice(
                        stream,
                        cache.layers[l].values(),
                        swa_start * kv_dim,
                        (max_seq - swa_start) * kv_dim,
                    )
                };
                let depth_index = if sliding { 1 + j } else { 1 + t };
                let depth = unsafe { subslice(stream, &self.positions, depth_index, 1) };
                self.attn.forward(
                    stream,
                    &mut self.dec,
                    &q,
                    &k,
                    &v,
                    &mut out,
                    1,
                    max_seq - swa_start,
                    end - swa_start,
                    &depth,
                )?;
            }

            // Output projection, residual add.
            {
                self.o_proj.forward(
                    stream,
                    HeadTensor::q8_0(&layer.wo),
                    &self.attn_out,
                    t,
                    &mut self.proj_out,
                )?;
                let o = unsafe { subslice(stream, &self.proj_out, 0, t * hidden) };
                let xa = unsafe { subslice(stream, &self.x, 0, t * hidden) };
                let mut xb = unsafe { subslice(stream, &self.x, 0, t * hidden) };
                self.ops.add(stream, &o, &xa, &mut xb, t * hidden)?;
            }

            // SwiGLU FFN, residual add.
            {
                let x = unsafe { subslice(stream, &self.x, 0, t * hidden) };
                let mut normed = unsafe { subslice(stream, &self.normed, 0, t * hidden) };
                self.ops
                    .rms_norm(stream, &x, &layer.ffn_norm, &mut normed, t, hidden, eps)?;
            }
            {
                self.gu_proj.forward(
                    stream,
                    HeadTensor::q8_0(&layer.w_gate),
                    &self.normed,
                    t,
                    &mut self.gate,
                )?;
                self.gu_proj.forward(
                    stream,
                    HeadTensor::q8_0(&layer.w_up),
                    &self.normed,
                    t,
                    &mut self.up,
                )?;
                let g = unsafe { subslice(stream, &self.gate, 0, t * ffn) };
                let u = unsafe { subslice(stream, &self.up, 0, t * ffn) };
                let mut act = unsafe { subslice(stream, &self.act, 0, t * ffn) };
                self.ops.swiglu(stream, &g, &u, &mut act, t * ffn)?;
            }
            {
                self.down_proj.forward(
                    stream,
                    HeadTensor::q8_0(&layer.w_down),
                    &self.act,
                    t,
                    &mut self.proj_out,
                )?;
                let d = unsafe { subslice(stream, &self.proj_out, 0, t * hidden) };
                let xa = unsafe { subslice(stream, &self.x, 0, t * hidden) };
                let mut xb = unsafe { subslice(stream, &self.x, 0, t * hidden) };
                self.ops.add(stream, &d, &xa, &mut xb, t * hidden)?;
            }
        }

        // Final norm, then the (target's) LM head and one argmax per
        // drafted position.
        {
            let x = unsafe { subslice(stream, &self.x, 0, t * hidden) };
            let mut normed = unsafe { subslice(stream, &self.normed, 0, t * hidden) };
            self.ops.rms_norm(
                stream,
                &x,
                &self.weights.output_norm,
                &mut normed,
                t,
                hidden,
                eps,
            )?;
        }
        // All `t` rows through the head (the row tile makes n vs n+1 the
        // same number of weight passes); the drafted ids are the argmaxes of
        // the mask rows `1..=n`. Row 0's prediction is unused.
        let vocab = self.lm_head.geometry().vocab;
        self.lm_head.forward(
            stream,
            HeadTensor::q8_0(&self.w_lm_head),
            &self.normed,
            t,
            &mut self.logits,
        )?;
        for i in 0..n {
            let row = unsafe { subslice(stream, &self.logits, (1 + i) * vocab, vocab) };
            let mut values = unsafe {
                subslice(
                    stream,
                    &self.argmax_values,
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut indices = unsafe {
                subslice(
                    stream,
                    &self.argmax_indices,
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut out_one = unsafe { subslice(stream, &self.argmax_out, i, 1) };
            self.lm_head
                .argmax(stream, &row, vocab, &mut values, &mut indices, &mut out_one)?;
            if p_min > 0.0 {
                let mut prob = unsafe { subslice(stream, &self.argmax_probs, i, 1) };
                self.lm_head.argmax_prob(stream, &row, vocab, &mut prob)?;
            }
        }
        let host = Cuda::download(stream, &self.argmax_out)?;
        let mut ids = host[..n].to_vec();
        if p_min > 0.0 {
            let probs = Cuda::download(stream, &self.argmax_probs)?;
            Cuda::synchronize(stream)?;
            if let Some(cut) = probs[..n].iter().position(|&p| p < p_min) {
                ids.truncate(cut);
            }
        } else {
            Cuda::synchronize(stream)?;
        }
        Ok(ids)
    }
}
