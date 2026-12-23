//! A block of drafts.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_hip::kernels::gq::Span;
use llmcuda_hip::{Hip, HipStream};
use llmcuda_kernels::quant;
use llmcuda_model::weights::Role;

use super::super::{Input, Qwen4Error, Qwen4Model, err};
use super::context::Dflash2Context;
use super::load::{Dflash2, product};
use crate::device::hip::viewslice::subslice;

impl Dflash2 {
    /// Draft up to `n_draft` tokens to follow `id_last`, the token at
    /// `position`, into `out`. Leaves `out` empty when the context does not
    /// reach `position`. With `p_min` above zero the block ends before the
    /// first token the selector gives less than that.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        stream: &Arc<HipStream>,
        model: &Qwen4Model,
        ctx: &mut Dflash2Context,
        id_last: i32,
        n_draft: usize,
        position: usize,
        p_min: f32,
        out: &mut Vec<i32>,
    ) -> Result<(), Qwen4Error> {
        out.clear();
        let t = n_draft + 1;
        let c = &self.config;
        if n_draft == 0 || t > c.block_size as usize {
            return Err(err("a draft is between one token and the block less one"));
        }
        if !ctx.reaches(position) {
            return Ok(());
        }
        if id_last < 0 || id_last as u32 >= c.vocab_size {
            return Err(err("the committed token is outside the vocabulary"));
        }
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
        let group = c.conv_group as usize;
        let window = c.sliding_window as usize;
        let (eps, theta) = (c.rms_eps, c.rope_theta);

        // Where the block's rows go, and for each row where its keys start
        // and its deepest key from there: a row reads the `window`
        // positions that end with it.
        ctx.make_room(stream, position, t, kv)?;
        self.host_positions[0] = position as i32;
        self.host_positions[1] = (position - ctx.base) as i32;
        let mut starts = [0usize; 64];
        if t > starts.len() {
            return Err(err("a wider block than this path lays out"));
        }
        for (j, start) in starts.iter_mut().enumerate().take(t) {
            *start = ctx
                .start
                .max(ctx.base)
                .max((position + j + 1).saturating_sub(window));
            self.host_positions[2 + j] = (position + j - *start) as i32;
        }
        Hip::copy_from_host(
            stream,
            &self.host_positions[..2 + t],
            &mut self.positions,
            0,
        )
        .map_err(err)?;
        // SAFETY (every view below): a prefix, a row or an element of a
        // buffer this struct owns, sized at construction for a whole block.
        let at = unsafe { subslice(stream, &self.positions, 0, 1) };
        let row = unsafe { subslice(stream, &self.positions, 1, 1) };

        // The committed token's embedding, then the mask's a slot.
        let table = model
            .file
            .tensor_bytes(Role::TokenEmbedding.suffix())
            .ok_or_else(|| err("the token embedding is missing"))?;
        self.host_embd.clear();
        Qwen4Model::host_rows(
            table,
            model.embd_ty,
            n,
            &[id_last as u32],
            &mut self.host_embd,
        );
        Hip::copy_from_host(stream, &self.host_embd, &mut self.x, 0).map_err(err)?;
        for slot in 1..t {
            Hip::copy(stream, &self.mask_embd, 0, &mut self.x, slot * n, n).map_err(err)?;
        }

        let gq = &self.gq;
        let copy = Span::of(&self.copy, stream);
        for (layer, (k_cache, v_cache)) in self.layers.iter().zip(&mut ctx.layers) {
            // --- attention, inside its convolution ------------------------
            {
                let x = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
                self.ops
                    .rms_norm(stream, &x, &layer.attn_norm, &mut normed, t, n, eps)
                    .map_err(err)?;
            }
            let normed = Input::new(Span::of(&self.normed, stream), n, n, copy);
            product(
                gq,
                stream,
                &layer.attn_conv_proj,
                &normed,
                t,
                Span::of(&self.dynamic, stream),
                false,
            )?;
            self.glue
                .conv(
                    stream,
                    &self.normed,
                    &self.dynamic,
                    &layer.attn_conv_base,
                    &mut self.conv_in,
                    t,
                    n,
                    group,
                    0,
                )
                .map_err(err)?;
            let input = Input::new(Span::of(&self.conv_in, stream), n, n, copy);
            product(
                gq,
                stream,
                &layer.wq,
                &input,
                t,
                Span::of(&self.q, stream),
                false,
            )?;
            product(
                gq,
                stream,
                &layer.wk,
                &input,
                t,
                Span::of(&self.k, stream),
                false,
            )?;
            product(
                gq,
                stream,
                &layer.wv,
                &input,
                t,
                Span::of(&self.v, stream),
                false,
            )?;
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
            {
                let src = unsafe { subslice(stream, &self.q_normed, 0, t * qd) };
                let mut dst = unsafe { subslice(stream, &self.q_roped, 0, t * qd) };
                self.attn
                    .rope(stream, &src, &mut dst, t, heads, dim, &at, theta)
                    .map_err(err)?;
                let src = unsafe { subslice(stream, &self.k_normed, 0, t * kv) };
                let mut dst = unsafe { subslice(stream, &self.k_roped, 0, t * kv) };
                self.attn
                    .rope(stream, &src, &mut dst, t, kv_heads, dim, &at, theta)
                    .map_err(err)?;
            }
            // The block's own keys and values join the cache at its
            // positions, so a row attends the rows before it; the next
            // injection overwrites them with the context that followed.
            {
                let key = unsafe { subslice(stream, &self.k_roped, 0, t * kv) };
                let value = unsafe { subslice(stream, &self.v, 0, t * kv) };
                self.attn
                    .append_kv(stream, &key, &value, k_cache, v_cache, t, ctx.cap, &row)
                    .map_err(err)?;
            }
            for (j, &start) in starts.iter().enumerate().take(t) {
                let first = start - ctx.base;
                let keys = unsafe { subslice(stream, k_cache, first * kv, (ctx.cap - first) * kv) };
                let values =
                    unsafe { subslice(stream, v_cache, first * kv, (ctx.cap - first) * kv) };
                let deepest = unsafe { subslice(stream, &self.positions, 2 + j, 1) };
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
                        ctx.cap - first,
                        position + j + 1 - start,
                        &deepest,
                    )
                    .map_err(err)?;
            }
            let attended = Input::new(Span::of(&self.attn_out, stream), qd, qd, copy);
            product(
                gq,
                stream,
                &layer.wo,
                &attended,
                t,
                Span::of(&self.proj, stream),
                false,
            )?;
            self.glue
                .conv(
                    stream,
                    &self.proj,
                    &self.dynamic,
                    &layer.attn_conv_base,
                    &mut self.conv_out,
                    t,
                    n,
                    group,
                    1,
                )
                .map_err(err)?;
            {
                let o = unsafe { subslice(stream, &self.conv_out, 0, t * n) };
                let a = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut b = unsafe { subslice(stream, &self.x, 0, t * n) };
                self.ops.add(stream, &o, &a, &mut b, t * n).map_err(err)?;
            }

            // --- the feed-forward, inside its own -------------------------
            {
                let x = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
                self.ops
                    .rms_norm(stream, &x, &layer.ffn_norm, &mut normed, t, n, eps)
                    .map_err(err)?;
            }
            let normed = Input::new(Span::of(&self.normed, stream), n, n, copy);
            product(
                gq,
                stream,
                &layer.ffn_conv_proj,
                &normed,
                t,
                Span::of(&self.dynamic, stream),
                false,
            )?;
            self.glue
                .conv(
                    stream,
                    &self.normed,
                    &self.dynamic,
                    &layer.ffn_conv_base,
                    &mut self.conv_in,
                    t,
                    n,
                    group,
                    0,
                )
                .map_err(err)?;
            let input = Input::new(Span::of(&self.conv_in, stream), n, n, copy);
            product(
                gq,
                stream,
                &layer.gate,
                &input,
                t,
                Span::of(&self.gate, stream),
                false,
            )?;
            product(
                gq,
                stream,
                &layer.up,
                &input,
                t,
                Span::of(&self.up, stream),
                false,
            )?;
            gq.swiglu(
                stream,
                Span::of(&self.gate, stream),
                Span::of(&self.up, stream),
                Span::of(&self.gate, stream),
                t * ffn,
            )
            .map_err(err)?;
            let act = Input::new(Span::of(&self.gate, stream), ffn, ffn, copy);
            product(
                gq,
                stream,
                &layer.down,
                &act,
                t,
                Span::of(&self.proj, stream),
                false,
            )?;
            self.glue
                .conv(
                    stream,
                    &self.proj,
                    &self.dynamic,
                    &layer.ffn_conv_base,
                    &mut self.conv_out,
                    t,
                    n,
                    group,
                    1,
                )
                .map_err(err)?;
            {
                let o = unsafe { subslice(stream, &self.conv_out, 0, t * n) };
                let a = unsafe { subslice(stream, &self.x, 0, t * n) };
                let mut b = unsafe { subslice(stream, &self.x, 0, t * n) };
                self.ops.add(stream, &o, &a, &mut b, t * n).map_err(err)?;
            }
        }

        // The output norm, then over the masked rows the trunk's head, the
        // selector's gate and the head's largest candidates.
        {
            let x = unsafe { subslice(stream, &self.x, 0, t * n) };
            let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
            self.ops
                .rms_norm(stream, &x, &self.output_norm, &mut normed, t, n, eps)
                .map_err(err)?;
        }
        let masked = Input::new(Span::of(&self.normed, stream).skip::<f32>(n), n, n, copy);
        product(
            &model.kernels.gq,
            stream,
            &model.lm_head,
            &masked,
            n_draft,
            Span::of(&self.logits, stream),
            false,
        )?;
        let masked = Input::new(Span::of(&self.normed, stream).skip::<f32>(n), n, n, copy);
        product(
            gq,
            stream,
            &self.selector_hidden,
            &masked,
            n_draft,
            Span::of(&self.selector_gate, stream),
            false,
        )?;
        self.glue
            .top_k(
                stream,
                &self.logits,
                n_draft,
                vocab,
                top_k,
                &mut self.top_ids,
                &mut self.top_values,
            )
            .map_err(err)?;
        Hip::copy_to_host(stream, &self.top_ids, 0, &mut self.host_ids).map_err(err)?;
        Hip::copy_to_host(stream, &self.top_values, 0, &mut self.host_values).map_err(err)?;
        Hip::copy_to_host(stream, &self.selector_gate, 0, &mut self.host_gate).map_err(err)?;
        Hip::synchronize(stream).map_err(err)?;

        // The selector's walk: a candidate's logit and its pairing with the
        // token chosen before it.
        self.host_candidates.clear();
        self.host_candidates
            .extend(self.host_ids[..n_draft * top_k].iter().map(|&id| id as u32));
        let ty = self.selector_ty;
        let row_bytes = rank / ty.block_size() as usize * ty.type_size() as usize;
        let table = |name: &str| {
            self.file
                .tensor_bytes(name)
                .ok_or_else(|| err(format!("the drafter has no {name}")))
        };
        let (prev, next) = (
            table("selector_predecessor.weight")?,
            table("selector_successor.weight")?,
        );
        let read = |table: &[u8], token: u32, into: &mut [f32]| {
            let bytes = &table[token as usize * row_bytes..][..row_bytes];
            into.copy_from_slice(&quant::dequantize_tensor(ty, bytes).expect("whole blocks"));
        };
        self.picked.clear();
        llmcuda_kernels::dflash2::select(
            id_last as u32,
            &self.host_candidates,
            &self.host_values[..n_draft * top_k],
            &self.host_gate[..n_draft * rank],
            top_k,
            rank,
            &mut |token, into| read(prev, token, into),
            &mut |token, into| read(next, token, into),
            p_min,
            &mut self.picked,
        );
        out.extend(self.picked.iter().map(|&token| token as i32));
        Ok(())
    }
}
