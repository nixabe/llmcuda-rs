//! A block of drafts.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::device::viewslice::subslice;
use super::super::device::{Device, Stream};
use super::super::{InklingModel, InklingPass, Res, bad};
use super::context::DSparkContext;
use super::drafter::DSpark;

impl DSpark {
    /// Draft `n` tokens to follow `id_last`, the token at `position`, into
    /// `out`. Leaves `out` empty when the context does not reach
    /// `position`: the head reads the row before it.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        ctx: &mut DSparkContext,
        id_last: i32,
        n_draft: usize,
        position: usize,
        out: &mut Vec<i32>,
    ) -> Res {
        out.clear();
        let t = n_draft + 1;
        let c = &self.config;
        if n_draft == 0 || t > c.block_size as usize {
            return Err(bad("a draft is between one token and the block less one"));
        }
        if position != ctx.end || ctx.end == ctx.start || ctx.rnn_end != ctx.end {
            return Ok(());
        }
        if id_last < 0 || id_last as u32 >= c.vocab_size {
            return Err(bad("the committed token is outside the vocabulary"));
        }
        let n = c.hidden_size as usize;
        let (heads, kv_heads, dim) = (
            c.num_q_heads as usize,
            c.num_kv_heads as usize,
            c.head_dim as usize,
        );
        let (qd, kv, ffn) = (c.q_dim() as usize, c.kv_dim() as usize, c.ffn_size as usize);
        let rank = c.markov_rank as usize;
        let vocab = c.vocab_size as usize;
        let window = c.sliding_window as usize;
        let eps = c.rms_eps;
        let theta = c.rope_theta;
        let cap = c.softcap;
        let end = position + t;
        let layers = self.layers.len();

        // Where each layer's block rows go, where its keys start, and its
        // deepest key from there. Every row of a block reads the window of
        // the first (llama.cpp's `block_uniform` mask).
        self.host_positions[0] = position as i32;
        let mut starts = [0usize; 8];
        if layers > starts.len() {
            return Err(bad("more drafter layers than this path lays out"));
        }
        for (l, w) in ctx.layers.iter_mut().enumerate() {
            w.make_room(stream, position, t, kv)?;
            let mut start = ctx.start.max(w.base);
            if w.sliding {
                start = start.max((position + 1).saturating_sub(window));
            }
            starts[l] = start;
            self.host_positions[1 + l] = (position - w.base) as i32;
            self.host_positions[1 + layers + l] = (end - 1 - start) as i32;
        }
        Device::copy_from_host(stream, &self.host_positions, &mut self.positions, 0)?;
        // SAFETY (every view below): a prefix, a row or an element of a
        // buffer this struct owns, sized at construction for a whole block.
        let at = unsafe { subslice(stream, &self.positions, 0, 1) };

        // The committed token's normalized embedding, then the mask rows.
        Device::copy_from_host(stream, &[id_last], &mut self.d_id, 0)?;
        model.embed(
            stream,
            &[id_last],
            &self.d_id,
            &mut self.anchor,
            &mut self.host_embd,
        )?;
        {
            let mut first = unsafe { subslice(stream, &self.x, 0, n) };
            model
                .ops
                .rms_norm(stream, &self.anchor, &self.tok_norm, &mut first, 1, n, eps)?;
            let masks = unsafe { subslice(stream, &self.mask_embd, 0, n_draft * n) };
            let mut rest = unsafe { subslice(stream, &self.x, n, n_draft * n) };
            Device::copy_all(stream, &*masks, &mut *rest)?;
        }

        for (l, layer) in self.layers.iter().enumerate() {
            {
                let x = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
                model
                    .ops
                    .rms_norm(stream, &x, &layer.attn_norm, &mut normed, t, n, eps)?;
            }
            model
                .hg
                .to_half(stream, &self.normed, &mut self.half, t * n)?;
            InklingPass::gemm(model, stream, &layer.wq, &self.half, &mut self.q, t)?;
            InklingPass::gemm(model, stream, &layer.wk, &self.half, &mut self.k, t)?;
            InklingPass::gemm(model, stream, &layer.wv, &self.half, &mut self.v, t)?;
            {
                let src = unsafe { subslice(stream, &self.q, 0, t * qd) };
                let mut dst = unsafe { subslice(stream, &self.q_normed, 0, t * qd) };
                model
                    .ops
                    .rms_norm(stream, &src, &layer.q_norm, &mut dst, t * heads, dim, eps)?;
                let src = unsafe { subslice(stream, &self.k, 0, t * kv) };
                let mut dst = unsafe { subslice(stream, &self.k_normed, 0, t * kv) };
                model.ops.rms_norm(
                    stream,
                    &src,
                    &layer.k_norm,
                    &mut dst,
                    t * kv_heads,
                    dim,
                    eps,
                )?;
            }
            {
                let src = unsafe { subslice(stream, &self.q_normed, 0, t * qd) };
                let mut dst = unsafe { subslice(stream, &self.q_roped, 0, t * qd) };
                self.attn
                    .rope(stream, &src, &mut dst, t, heads, dim, &at, theta)
                    .map_err(|e| bad(e.to_string()))?;
                let src = unsafe { subslice(stream, &self.k_normed, 0, t * kv) };
                let mut dst = unsafe { subslice(stream, &self.k_roped, 0, t * kv) };
                self.attn
                    .rope(stream, &src, &mut dst, t, kv_heads, dim, &at, theta)
                    .map_err(|e| bad(e.to_string()))?;
            }
            // The block's own keys and values join the cache at its
            // positions, so its rows attend each other; the next injection
            // overwrites them with the context that actually followed.
            let w = &mut ctx.layers[l];
            {
                let key = unsafe { subslice(stream, &self.k_roped, 0, t * kv) };
                let value = unsafe { subslice(stream, &self.v, 0, t * kv) };
                let row = unsafe { subslice(stream, &self.positions, 1 + l, 1) };
                self.attn
                    .append_kv(stream, &key, &value, &mut w.k, &mut w.v, t, w.cap, &row)
                    .map_err(|e| bad(e.to_string()))?;
            }
            let first = starts[l] - w.base;
            let keys = unsafe { subslice(stream, &w.k, first * kv, (w.cap - first) * kv) };
            let values = unsafe { subslice(stream, &w.v, first * kv, (w.cap - first) * kv) };
            let deepest = unsafe { subslice(stream, &self.positions, 1 + layers + l, 1) };
            for j in 0..t {
                let q = unsafe { subslice(stream, &self.q_roped, j * qd, qd) };
                let mut o = unsafe { subslice(stream, &self.attn_out, j * qd, qd) };
                self.attn
                    .forward(
                        stream,
                        &mut self.dec,
                        &q,
                        &keys,
                        &values,
                        &mut o,
                        1,
                        w.cap - first,
                        end - starts[l],
                        &deepest,
                    )
                    .map_err(|e| bad(e.to_string()))?;
            }

            model
                .hg
                .to_half(stream, &self.attn_out, &mut self.half, t * qd)?;
            InklingPass::gemm(model, stream, &layer.wo, &self.half, &mut self.proj, t)?;
            {
                let o = unsafe { subslice(stream, &self.proj, 0, t * n) };
                let a = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut b = unsafe { subslice(stream, &self.x, 0, t * n) };
                model.ops.add(stream, &o, &a, &mut b, t * n)?;
            }
            {
                let x = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
                model
                    .ops
                    .rms_norm(stream, &x, &layer.ffn_norm, &mut normed, t, n, eps)?;
            }
            model
                .hg
                .to_half(stream, &self.normed, &mut self.half, t * n)?;
            InklingPass::gemm(model, stream, &layer.gate, &self.half, &mut self.gate, t)?;
            InklingPass::gemm(model, stream, &layer.up, &self.half, &mut self.up, t)?;
            {
                let g = unsafe { subslice(stream, &self.gate, 0, t * ffn) };
                let u = unsafe { subslice(stream, &self.up, 0, t * ffn) };
                let mut act = unsafe { subslice(stream, &self.act, 0, t * ffn) };
                model.ops.swiglu(stream, &g, &u, &mut act, t * ffn)?;
            }
            model
                .hg
                .to_half(stream, &self.act, &mut self.half, t * ffn)?;
            InklingPass::gemm(model, stream, &layer.down, &self.half, &mut self.proj, t)?;
            {
                let d = unsafe { subslice(stream, &self.proj, 0, t * n) };
                let a = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut b = unsafe { subslice(stream, &self.x, 0, t * n) };
                model.ops.add(stream, &d, &a, &mut b, t * n)?;
            }
        }

        // The output norm, then the target's head over the masked rows.
        {
            let x = unsafe { subslice(stream, &self.x, 0, t * n) };
            let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
            model
                .ops
                .rms_norm(stream, &x, &self.output_norm, &mut normed, t, n, eps)?;
        }
        {
            let masked = unsafe { subslice(stream, &self.normed, n, n_draft * n) };
            model
                .hg
                .to_half(stream, &masked, &mut self.half, n_draft * n)?;
        }
        InklingPass::gemm(
            model,
            stream,
            &model.head,
            &self.half,
            &mut self.logits,
            n_draft,
        )?;

        // The Markov head along the block: each slot's logits biased by a
        // state the tokens before it moved, and its token the largest.
        Device::zero(stream, &mut self.state)?;
        {
            let mut first = unsafe { subslice(stream, &self.picks, 0, 1) };
            Device::copy_from_host(stream, &[id_last], &mut *first, 0)?;
        }
        for i in 1..=n_draft {
            let prev = unsafe { subslice(stream, &self.picks, i - 1, 1) };
            let hidden = unsafe { subslice(stream, &self.normed, i * n, n) };
            self.kernels.joint(
                stream,
                &self.state,
                &self.w1,
                &prev,
                &hidden,
                &ctx.f_rnn,
                &mut self.joint_in,
                rank,
                n,
            )?;
            model
                .hg
                .to_half(stream, &self.joint_in, &mut self.half, 2 * rank + 2 * n)?;
            InklingPass::gemm(
                model,
                stream,
                &self.joint,
                &self.half,
                &mut self.projected,
                1,
            )?;
            self.kernels.gate(
                stream,
                &self.projected,
                &self.joint_bias,
                &mut self.state,
                &mut self.markov,
                rank,
            )?;
            model
                .hg
                .to_half(stream, &self.markov, &mut self.half, rank)?;
            InklingPass::gemm(model, stream, &self.w2, &self.half, &mut self.bias, 1)?;
            let base = unsafe { subslice(stream, &self.logits, (i - 1) * vocab, vocab) };
            let mut pick = unsafe { subslice(stream, &self.picks, i, 1) };
            self.kernels.pick(
                stream,
                &base,
                &self.bias,
                &self.w2_bias,
                vocab,
                cap,
                &mut pick,
            )?;
        }
        Device::copy_to_host(stream, &self.picks, 0, &mut self.host_picks)?;
        Device::synchronize(stream)?;
        out.extend_from_slice(&self.host_picks[1..=n_draft]);
        Ok(())
    }
}
