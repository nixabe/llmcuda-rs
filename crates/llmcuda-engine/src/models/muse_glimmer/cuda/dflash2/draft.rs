//! A block of drafts for each of several sequences.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::muse::MMA_MAX_ROWS;

use super::super::{MuseModel, Res, err};
use super::context::{MAX_RUNS, MuseDraftContext};
use super::load::{MuseDflash2, embedding_row, selector_row};
use crate::device::cuda::viewslice::subslice;

/// One sequence's block in [`MuseDflash2::draft_many`].
pub struct DraftBlock<'a> {
    /// The sequence's context.
    pub ctx: &'a mut MuseDraftContext,
    /// The committed token: the block's first row.
    pub id_last: i32,
    /// Its position.
    pub position: usize,
    /// Tokens to draft after it, fewer than a block; none drafts nothing.
    pub n_draft: usize,
}

impl MuseDflash2 {
    /// Draft up to `n_draft` tokens to follow `id_last`, the token at
    /// `position`, into `out`. Leaves `out` empty when the context does not
    /// reach `position`. With `p_min` above zero the block ends before the
    /// first token the selector gives less than that.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        ctx: &mut MuseDraftContext,
        id_last: i32,
        n_draft: usize,
        position: usize,
        p_min: f32,
        out: &mut Vec<i32>,
    ) -> Res<()> {
        if n_draft == 0 || n_draft >= self.config.block_size as usize {
            return Err(err("a draft is between one token and the block less one"));
        }
        let mut outs = [std::mem::take(out)];
        let drafted = self.draft_many(
            stream,
            model,
            &mut [DraftBlock {
                ctx,
                id_last,
                position,
                n_draft,
            }],
            p_min,
            &mut outs,
        );
        *out = std::mem::take(&mut outs[0]);
        drafted
    }

    /// [`Self::draft`] for several sequences in one pass: block `b`'s
    /// drafts into `outs[b]`, every matrix applied to all the blocks' rows
    /// in one product and each block's rows read its own context and one
    /// another. A block whose context does not reach its position, or that
    /// asks for nothing, drafts nothing. The blocks' rows, a token and its
    /// drafts each, are at most a block's.
    pub fn draft_many(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        blocks: &mut [DraftBlock<'_>],
        p_min: f32,
        outs: &mut [Vec<i32>],
    ) -> Res<()> {
        if outs.len() != blocks.len() {
            return Err(err("a draft output a block"));
        }
        for out in outs.iter_mut() {
            out.clear();
        }
        let c = &self.config;
        let block_size = c.block_size as usize;
        let n = c.hidden_size as usize;
        let (heads, kv_heads, dim) = (
            c.num_q_heads as usize,
            c.num_kv_heads as usize,
            c.head_dim as usize,
        );
        let (qd, kv, ffn) = (c.q_dim() as usize, c.kv_dim() as usize, c.ffn_size as usize);
        let (rank, top_k, vocab) = (
            c.selector_rank as usize,
            c.selector_top_k as usize,
            c.vocab_size as usize,
        );
        let (conv, group) = (c.conv_dim() as usize, c.conv_group as usize);
        let window = c.sliding_window as usize;
        let (eps, theta) = (c.rms_eps, c.rope_theta);

        // The blocks that draft, and their first rows.
        let mut live = [0usize; MAX_RUNS];
        let mut first = [0usize; MAX_RUNS];
        let mut lives = 0;
        let mut t = 0;
        for (b, block) in blocks.iter().enumerate() {
            if block.n_draft == 0 || !block.ctx.reaches(block.position) {
                continue;
            }
            if block.n_draft >= block_size {
                return Err(err("a draft is between one token and the block less one"));
            }
            if block.id_last < 0 || block.id_last as u32 >= c.vocab_size {
                return Err(err("the committed token is outside the vocabulary"));
            }
            if lives == MAX_RUNS || t + block.n_draft + 1 > block_size {
                return Err(err("more rows than one draft pass takes"));
            }
            live[lives] = b;
            first[lives] = t;
            lives += 1;
            t += block.n_draft + 1;
        }
        if lives == 0 {
            return Ok(());
        }
        let live = &live[..lives];
        let rows_of = |a: usize, blocks: &[DraftBlock<'_>]| blocks[live[a]].n_draft + 1;

        // Where each block's rows go, and for each row where its keys start
        // and its deepest key from there: a row reads the context its
        // window reaches and every row of its block. Positions hold a
        // block's position and write row, then a row's deepest key.
        let mut starts = [0usize; MMA_MAX_ROWS];
        let mut owner = [0usize; MMA_MAX_ROWS];
        for (a, &b) in live.iter().enumerate() {
            let block = &mut blocks[b];
            let rows = block.n_draft + 1;
            block.ctx.make_room(stream, block.position, rows, kv)?;
            self.host_positions[2 * a] = block.position as i32;
            self.host_positions[2 * a + 1] = (block.position - block.ctx.base) as i32;
            for j in 0..rows {
                let r = first[a] + j;
                starts[r] = block
                    .ctx
                    .start
                    .max(block.ctx.base)
                    .max((block.position + j + 1).saturating_sub(window));
                self.host_positions[2 * lives + r] = (block.position + rows - 1 - starts[r]) as i32;
                owner[r] = a;
            }
        }
        Cuda::copy_from_host(
            stream,
            &self.host_positions[..2 * lives + t],
            &mut self.positions,
            0,
        )
        .map_err(err)?;

        // Each block's committed token's embedding, then the mask's a slot:
        // the trunk's table, raw.
        let table = self
            .target
            .tensor_bytes("token_embd.weight")
            .ok_or_else(|| err("the trunk's token embedding is missing"))?;
        for (a, &b) in live.iter().enumerate() {
            embedding_row(table, n, blocks[b].id_last as u32, &mut self.host_embd)?;
            Cuda::copy_from_host(stream, &self.host_embd, &mut self.x, first[a] * n)
                .map_err(err)?;
            for slot in 1..rows_of(a, blocks) {
                Cuda::copy(
                    stream,
                    &self.mask_embd,
                    0,
                    &mut self.x,
                    (first[a] + slot) * n,
                    n,
                )
                .map_err(err)?;
            }
        }

        let k = &model.kernels;
        let hg = &model.hgemm;
        for (li, layer) in self.layers.iter().enumerate() {
            // --- attention, inside its convolution ------------------------
            k.norm(
                stream,
                &self.x,
                &layer.attn_norm,
                Some(&mut self.normed16),
                Some(&mut self.normed),
                t,
                n,
                eps,
            )
            .map_err(err)?;
            hg.gemm(
                stream,
                layer.attn_conv_proj.weight(),
                &self.normed16,
                &mut self.dynamic,
                Some(&mut self.hg_ws),
                t,
                conv,
                n,
                conv,
                false,
            )
            .map_err(err)?;
            // The convolution runs along a block, never across two.
            // SAFETY (every view below): a row range, a row or an element
            // of a buffer this struct owns, sized at construction for a
            // whole block; or a range of a context's caches.
            for (a, &f) in first[..lives].iter().enumerate() {
                let rows = rows_of(a, blocks);
                let x = unsafe { subslice(stream, &self.normed, f * n, rows * n) };
                let d = unsafe { subslice(stream, &self.dynamic, f * conv, rows * conv) };
                let mut o = unsafe { subslice(stream, &self.conv_in, f * n, rows * n) };
                self.glue
                    .conv(
                        stream,
                        &x,
                        &d,
                        &layer.attn_conv_base,
                        &mut o,
                        rows,
                        n,
                        group,
                        0,
                    )
                    .map_err(err)?;
            }
            k.quantize(stream, &self.conv_in, &mut self.act, t, n)
                .map_err(err)?;
            k.mma(stream, &layer.wq, &self.act, &mut self.q, t, qd, n)
                .map_err(err)?;
            k.mma(stream, &layer.wk, &self.act, &mut self.k, t, kv, n)
                .map_err(err)?;
            k.mma(stream, &layer.wv, &self.act, &mut self.v, t, kv, n)
                .map_err(err)?;
            {
                let src = unsafe { subslice(stream, &self.q, 0, t * qd) };
                let mut dst = unsafe { subslice(stream, &self.q_normed, 0, t * qd) };
                self.ops
                    .rms_norm(stream, &src, &layer.q_norm, &mut dst, t * heads, dim, eps)
                    .map_err(err)?;
                let src = unsafe { subslice(stream, &self.k, 0, t * kv) };
                let mut dst = unsafe { subslice(stream, &self.k_normed, 0, t * kv) };
                self.ops
                    .rms_norm(
                        stream,
                        &src,
                        &layer.k_norm,
                        &mut dst,
                        t * kv_heads,
                        dim,
                        eps,
                    )
                    .map_err(err)?;
            }
            // Each block's rows rotate from its own position, and its keys
            // and values join its context's cache at their positions, so
            // every row of the block reads every row; the next injection
            // overwrites them with the context that followed.
            for (a, &b) in live.iter().enumerate() {
                let rows = rows_of(a, blocks);
                let at = unsafe { subslice(stream, &self.positions, 2 * a, 1) };
                let row = unsafe { subslice(stream, &self.positions, 2 * a + 1, 1) };
                let qn = unsafe { subslice(stream, &self.q_normed, first[a] * qd, rows * qd) };
                let mut qr = unsafe { subslice(stream, &self.q_roped, first[a] * qd, rows * qd) };
                self.attn
                    .rope(stream, &qn, &mut qr, rows, heads, dim, &at, theta)
                    .map_err(err)?;
                let kn = unsafe { subslice(stream, &self.k_normed, first[a] * kv, rows * kv) };
                let mut kr = unsafe { subslice(stream, &self.k_roped, first[a] * kv, rows * kv) };
                self.attn
                    .rope(stream, &kn, &mut kr, rows, kv_heads, dim, &at, theta)
                    .map_err(err)?;
                let value = unsafe { subslice(stream, &self.v, first[a] * kv, rows * kv) };
                let ctx = &mut *blocks[b].ctx;
                let cap = ctx.cap;
                let (k_cache, v_cache) = &mut ctx.layers[li];
                self.attn
                    .append_kv(stream, &kr, &value, k_cache, v_cache, rows, cap, &row)
                    .map_err(err)?;
            }
            for (r, &start) in starts.iter().enumerate().take(t) {
                let a = owner[r];
                let block = &blocks[live[a]];
                let rows = block.n_draft + 1;
                let ctx = &*block.ctx;
                let first_key = start - ctx.base;
                let (k_cache, v_cache) = &ctx.layers[li];
                let keys = unsafe {
                    subslice(stream, k_cache, first_key * kv, (ctx.cap - first_key) * kv)
                };
                let values = unsafe {
                    subslice(stream, v_cache, first_key * kv, (ctx.cap - first_key) * kv)
                };
                let deepest = unsafe { subslice(stream, &self.positions, 2 * lives + r, 1) };
                let q = unsafe { subslice(stream, &self.q_roped, r * qd, qd) };
                let mut o = unsafe { subslice(stream, &self.attn_out, r * qd, qd) };
                self.attn
                    .forward(
                        stream,
                        &mut self.dec,
                        &q,
                        &keys,
                        &values,
                        &mut o,
                        1,
                        ctx.cap - first_key,
                        block.position + rows - start,
                        &deepest,
                    )
                    .map_err(err)?;
            }
            k.quantize(stream, &self.attn_out, &mut self.act, t, qd)
                .map_err(err)?;
            k.mma(stream, &layer.wo, &self.act, &mut self.proj, t, n, qd)
                .map_err(err)?;
            for (a, &f) in first[..lives].iter().enumerate() {
                let rows = rows_of(a, blocks);
                let x = unsafe { subslice(stream, &self.proj, f * n, rows * n) };
                let d = unsafe { subslice(stream, &self.dynamic, f * conv, rows * conv) };
                let mut o = unsafe { subslice(stream, &self.conv_out, f * n, rows * n) };
                self.glue
                    .conv(
                        stream,
                        &x,
                        &d,
                        &layer.attn_conv_base,
                        &mut o,
                        rows,
                        n,
                        group,
                        1,
                    )
                    .map_err(err)?;
            }
            {
                let o = unsafe { subslice(stream, &self.conv_out, 0, t * n) };
                let a = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut b = unsafe { subslice(stream, &self.x, 0, t * n) };
                self.ops.add(stream, &o, &a, &mut b, t * n).map_err(err)?;
            }

            // --- the feed-forward, inside its own -------------------------
            k.norm(
                stream,
                &self.x,
                &layer.ffn_norm,
                Some(&mut self.normed16),
                Some(&mut self.normed),
                t,
                n,
                eps,
            )
            .map_err(err)?;
            hg.gemm(
                stream,
                layer.ffn_conv_proj.weight(),
                &self.normed16,
                &mut self.dynamic,
                Some(&mut self.hg_ws),
                t,
                conv,
                n,
                conv,
                false,
            )
            .map_err(err)?;
            for (a, &f) in first[..lives].iter().enumerate() {
                let rows = rows_of(a, blocks);
                let x = unsafe { subslice(stream, &self.normed, f * n, rows * n) };
                let d = unsafe { subslice(stream, &self.dynamic, f * conv, rows * conv) };
                let mut o = unsafe { subslice(stream, &self.conv_in, f * n, rows * n) };
                self.glue
                    .conv(
                        stream,
                        &x,
                        &d,
                        &layer.ffn_conv_base,
                        &mut o,
                        rows,
                        n,
                        group,
                        0,
                    )
                    .map_err(err)?;
            }
            k.quantize(stream, &self.conv_in, &mut self.act, t, n)
                .map_err(err)?;
            k.mma(
                stream,
                &layer.gate_up,
                &self.act,
                &mut self.gu,
                t,
                2 * ffn,
                n,
            )
            .map_err(err)?;
            k.swiglu(stream, &self.gu, None, None, Some(&mut self.act), t, ffn)
                .map_err(err)?;
            k.mma(stream, &layer.down, &self.act, &mut self.proj, t, n, ffn)
                .map_err(err)?;
            for (a, &f) in first[..lives].iter().enumerate() {
                let rows = rows_of(a, blocks);
                let x = unsafe { subslice(stream, &self.proj, f * n, rows * n) };
                let d = unsafe { subslice(stream, &self.dynamic, f * conv, rows * conv) };
                let mut o = unsafe { subslice(stream, &self.conv_out, f * n, rows * n) };
                self.glue
                    .conv(
                        stream,
                        &x,
                        &d,
                        &layer.ffn_conv_base,
                        &mut o,
                        rows,
                        n,
                        group,
                        1,
                    )
                    .map_err(err)?;
            }
            {
                let o = unsafe { subslice(stream, &self.conv_out, 0, t * n) };
                let a = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut b = unsafe { subslice(stream, &self.x, 0, t * n) };
                self.ops.add(stream, &o, &a, &mut b, t * n).map_err(err)?;
            }
        }

        // The output norm; each block's masked rows gathered, the committed
        // tokens' left out; over them the trunk's head, raw, the selector's
        // gate and the head's largest candidates.
        k.norm(
            stream,
            &self.x,
            &self.output_norm,
            Some(&mut self.normed16),
            Some(&mut self.normed),
            t,
            n,
            eps,
        )
        .map_err(err)?;
        let mut gathered = [0usize; MAX_RUNS];
        let mut masked = 0;
        for (a, at) in gathered.iter_mut().enumerate().take(lives) {
            let rows = rows_of(a, blocks) - 1;
            let from = (first[a] + 1) * n;
            Cuda::copy(
                stream,
                &self.normed,
                from,
                &mut self.conv_out,
                masked * n,
                rows * n,
            )
            .map_err(err)?;
            Cuda::copy(
                stream,
                &self.normed16,
                from,
                &mut self.g16,
                masked * n,
                rows * n,
            )
            .map_err(err)?;
            *at = masked;
            masked += rows;
        }
        {
            let x = unsafe { subslice(stream, &self.conv_out, 0, masked * n) };
            k.quantize(stream, &x, &mut self.act, masked, n)
                .map_err(err)?;
            k.mma(
                stream,
                &model.output,
                &self.act,
                &mut self.logits,
                masked,
                vocab,
                n,
            )
            .map_err(err)?;
            hg.gemm(
                stream,
                self.selector_hidden.weight(),
                &self.g16,
                &mut self.selector_gate,
                Some(&mut self.hg_ws),
                masked,
                rank,
                n,
                rank,
                false,
            )
            .map_err(err)?;
        }
        k.top_k(
            stream,
            &self.logits,
            masked,
            vocab,
            top_k,
            &mut self.top_scratch_values,
            &mut self.top_scratch_ids,
            &mut self.top_ids,
            &mut self.top_values,
        )
        .map_err(err)?;
        Cuda::copy_to_host(stream, &self.top_ids, 0, &mut self.host_ids).map_err(err)?;
        Cuda::copy_to_host(stream, &self.top_values, 0, &mut self.host_values).map_err(err)?;
        Cuda::copy_to_host(stream, &self.selector_gate, 0, &mut self.host_gate).map_err(err)?;
        Cuda::synchronize(stream).map_err(err)?;

        // Each block's selector walk: a candidate's logit and its pairing
        // with the token chosen before it.
        let table = |name: &str| {
            self.file
                .tensor_bytes(name)
                .ok_or_else(|| err(format!("the drafter has no {name}")))
        };
        let (prev, next) = (
            table("selector_predecessor.weight")?,
            table("selector_successor.weight")?,
        );
        for (a, &b) in live.iter().enumerate() {
            let rows = blocks[b].n_draft;
            let (from, to) = (gathered[a], gathered[a] + rows);
            self.host_candidates.clear();
            self.host_candidates.extend(
                self.host_ids[from * top_k..to * top_k]
                    .iter()
                    .map(|&id| id as u32),
            );
            self.picked.clear();
            llmcuda_kernels::dflash2::select(
                blocks[b].id_last as u32,
                &self.host_candidates,
                &self.host_values[from * top_k..to * top_k],
                &self.host_gate[from * rank..to * rank],
                top_k,
                rank,
                &mut |token, into| selector_row(prev, token, into),
                &mut |token, into| selector_row(next, token, into),
                p_min,
                &mut self.picked,
            );
            outs[b].extend(self.picked.iter().map(|&token| token as i32));
        }
        Ok(())
    }
}
