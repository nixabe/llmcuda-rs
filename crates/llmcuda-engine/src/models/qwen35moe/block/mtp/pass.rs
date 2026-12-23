//! A draft step.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::lm_head::{ARGMAX_BLOCKS, HeadTensor};

use super::block::MtpBlock;
use super::error::MtpBlockError;
use crate::models::qwen35moe::block::attention::KvCache;

const EMBED_THREADS: u32 = 256;

impl MtpBlock {
    /// One MTP forward pass: `token_ids` and `h` in, `h_nextn` (and, if this
    /// instance was built with a LM head, one sampled id per position) out.
    ///
    /// `h` is `[tokens][hidden]` — the target's own `h_nextn` for the first
    /// draft position after a verify, or this block's own previous
    /// [`Self::h_nextn`] for every later position in the chain. `cache` is
    /// this draft head's own key/value cache, entirely separate from the
    /// target model's; `pos_offset` is the absolute position of `token_ids[0]`
    /// in *that* cache.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        stream: &Arc<CudaStream>,
        token_ids: &[i32],
        h: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
    ) -> Result<Option<Vec<i32>>, MtpBlockError> {
        self.embed_tokens(stream, token_ids)?;
        self.finish_forward(stream, h, cache, pos_offset, positions)
    }

    /// One MTP step for `caches.len()` independent decoding sequences at
    /// once — one drafted token per sequence, each against its own draft
    /// KV cache and position scalar. The row layout matches the target's
    /// batch decode: row `i` belongs to sequence `i` everywhere.
    ///
    /// The weight-bound projections (`eh_proj`, the attention projections,
    /// the MoE, the LM head) batch across sequences; only rope, the cache
    /// append and the attention mix loop per sequence — the same split
    /// [`GatedAttentionBlock::forward_batch_decode`](super::super::attention::GatedAttentionBlock::forward_batch_decode) makes for the target.
    /// `positions` serves as both the cache-slot scalar and the rope
    /// position, matching the single-sequence path's `RopeSource::Scalar`
    /// (the draft head never applies an M-RoPE delta; see
    /// `finish_forward` on why that cannot affect exactness).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        token_ids: &[i32],
        h: &CudaSlice<f32>,
        caches: &mut [&mut KvCache],
        pos_offsets: &[usize],
        positions: &[&CudaSlice<i32>],
    ) -> Result<Option<Vec<i32>>, MtpBlockError> {
        self.embed_tokens(stream, token_ids)?;
        self.mix_input(stream, h)?;

        // No side lanes: at draft widths (≤ the worker's max batch) the
        // per-sequence loop is a handful of tiny launches, and a fork/join
        // would cost more than it hides. `batch_fork` satisfies the
        // signature and is never recorded when the lane list is empty.
        let (attn, attn_scratch, eh_out, attn_out) = (
            &mut self.attn,
            &mut self.attn_scratch,
            &self.eh_out,
            &mut self.attn_out,
        );
        attn.forward_batch_decode(
            stream,
            &[],
            &self.batch_fork,
            &[],
            attn_scratch,
            eh_out,
            caches,
            pos_offsets,
            positions,
            positions,
            attn_out,
        )?;

        self.finish_output(stream)
    }

    /// Steps 1-2: upload `token_ids`, embed, `enorm` — filling
    /// `self.e_norm` for [`Self::mix_input`].
    fn embed_tokens(
        &mut self,
        stream: &Arc<CudaStream>,
        token_ids: &[i32],
    ) -> Result<(), MtpBlockError> {
        let t = self.tokens;
        if token_ids.len() != t {
            return Err(MtpBlockError::WrongTokenCount {
                expected: t,
                got: token_ids.len(),
            });
        }
        Cuda::copy_from_host(stream, token_ids, &mut self.d_tokens, 0)?;

        // 1. `model.input_embed`, one row per drafted/prompt token.
        let cfg = LaunchDims {
            grid_dim: (t as u32, 1, 1),
            block_dim: (EMBED_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let hidden_i32 = self.hidden as i32;
        let tokens_i32 = t as i32;
        let mut builder = Cuda::launch(stream, &self.embed_fn);
        builder
            .arg(&*self.w_token_embd)
            .arg(&self.d_tokens)
            .arg(&mut self.tok_embd)
            .arg(&hidden_i32)
            .arg(&tokens_i32);
        if self.embed_code >= 0 {
            builder.arg(&self.embed_code);
        }
        // SAFETY: grid covers exactly `t` rows, `d_tokens` and `tok_embd` are
        // both sized `t` (elements / `hidden`) by construction, and the token
        // embedding table was checked resident at construction, in the format
        // `embed_fn` reads.
        unsafe { builder.launch(cfg) }?;

        // 2. `mtp_enorm`.
        self.layer_ops.rms_norm(
            stream,
            &self.tok_embd,
            &self.w_enorm,
            &mut self.e_norm,
            t,
            self.hidden,
            self.rms_eps,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_forward(
        &mut self,
        stream: &Arc<CudaStream>,
        h: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
    ) -> Result<Option<Vec<i32>>, MtpBlockError> {
        self.mix_input(stream, h)?;

        // 5. block 40's dense-attention mixer, over its own KV cache.
        // The draft head rotates by the slot scalar. For image-bearing
        // sequences this ignores the M-RoPE delta, which can only cost
        // draft acceptance rate — the target pass re-scores every draft
        // token with the correct rotary positions, so exactness is
        // unaffected. Text-only sequences have delta 0 and are identical.
        let (attn, attn_scratch, eh_out, attn_out) = (
            &mut self.attn,
            &mut self.attn_scratch,
            &self.eh_out,
            &mut self.attn_out,
        );
        attn.forward(
            stream,
            attn_scratch,
            eh_out,
            cache,
            pos_offset,
            positions,
            crate::models::qwen35moe::block::attention::RopeSource::Scalar(positions),
            attn_out,
        )?;

        self.finish_output(stream)
    }

    /// Steps 2h-4 of the head: `hnorm(h)`, the e/h concat and `eh_proj`,
    /// leaving the attention input in `self.eh_out`. `self.e_norm` must
    /// already hold the embedded, normalized token rows.
    fn mix_input(
        &mut self,
        stream: &Arc<CudaStream>,
        h: &CudaSlice<f32>,
    ) -> Result<(), MtpBlockError> {
        let t = self.tokens;
        let eps = self.rms_eps;
        self.layer_ops.rms_norm(
            stream,
            h,
            &self.w_hnorm,
            &mut self.h_norm,
            t,
            self.hidden,
            eps,
        )?;

        // 3. `mtp_concat`: e_norm first, then h_norm — `ggml_concat(dim=0)`.
        let cfg = LaunchDims {
            grid_dim: (t as u32, 1, 1),
            block_dim: (EMBED_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let hidden_i32 = self.hidden as i32;
        let tokens_i32 = t as i32;
        let mut builder = Cuda::launch(stream, &self.concat_fn);
        builder
            .arg(&self.e_norm)
            .arg(&self.h_norm)
            .arg(&mut self.concat)
            .arg(&hidden_i32)
            .arg(&tokens_i32);
        // SAFETY: `e_norm`/`h_norm` are `t * hidden`, `concat` is
        // `t * 2 * hidden`, and the grid covers exactly `t` rows.
        unsafe { builder.launch(cfg) }?;

        // 4. `mtp_eh_proj`.
        self.eh_proj.forward(
            stream,
            HeadTensor {
                bytes: &self.w_eh_proj,
                format: self.eh_proj_format,
            },
            &self.concat,
            t,
            &mut self.eh_out,
        )?;
        Ok(())
    }

    /// Steps 6-7 and the LM head: everything after the attention mixer.
    /// `self.attn_out` must hold the mixer's output for all `tokens` rows.
    fn finish_output(
        &mut self,
        stream: &Arc<CudaStream>,
    ) -> Result<Option<Vec<i32>>, MtpBlockError> {
        let t = self.tokens;
        let eps = self.rms_eps;
        // 6. block 40's MoE, residual against the attention output.
        self.moe.forward(
            stream,
            &self.moe_weights,
            &self.attn_out,
            t,
            &mut self.ffn_out,
            &mut self.post_ffn,
        )?;

        // 7. `h_nextn` = `shared_head_norm(post_ffn)` — fed to the LM head
        //    below and, by the caller, back into the next chained step.
        self.layer_ops.rms_norm(
            stream,
            &self.post_ffn,
            &self.w_shared_head_norm,
            &mut self.h_nextn,
            t,
            self.hidden,
            eps,
        )?;

        let Some(lm_head) = self.lm_head.as_ref() else {
            return Ok(None);
        };
        let logits = self.logits.as_mut().expect("built with lm_head");
        lm_head.forward(
            stream,
            HeadTensor {
                bytes: &self.w_lm_head,
                format: self.lm_head_format,
            },
            &self.h_nextn,
            t,
            logits,
        )?;

        let vocab = lm_head.geometry().vocab;
        for i in 0..t {
            let row = unsafe {
                crate::device::cuda::viewslice::subslice(stream, logits, i * vocab, vocab)
            };
            let mut values = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.argmax_values.as_ref().expect("built with lm_head"),
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut indices = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.argmax_indices.as_ref().expect("built with lm_head"),
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut out_one = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.argmax_out.as_ref().expect("built with lm_head"),
                    i,
                    1,
                )
            };
            lm_head.argmax(stream, &row, vocab, &mut values, &mut indices, &mut out_one)?;
        }
        let host = Cuda::download(
            stream,
            self.argmax_out.as_ref().expect("built with lm_head"),
        )?;
        Cuda::synchronize(stream)?;
        Ok(Some(host))
    }
}
