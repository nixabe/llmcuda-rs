//! One of the drafter's layers over a block.
//!
//! SAFETY (every view here): a prefix, a row or an element of a buffer the
//! drafter owns, sized at construction for a whole block; or a range of a
//! context's caches.

use std::sync::Arc;

use llmcuda_hip::HipStream;
use llmcuda_hip::kernels::gq::Span;

use super::super::{Input, Qwen4Error, err};
use super::context::Dflash2Context;
use super::draft::MAX_ROWS;
use super::load::{Dflash2, product};
use crate::device::hip::viewslice::subslice;
use crate::drafting::dflash2::DraftSizes;

impl Dflash2 {
    /// Layer `li`'s attention over the block's `t` rows from `position`,
    /// inside its convolution. `starts` is where each row's keys start.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention(
        &mut self,
        stream: &Arc<HipStream>,
        li: usize,
        ctx: &mut Dflash2Context,
        position: usize,
        t: usize,
        starts: &[usize; MAX_ROWS],
        sizes: &DraftSizes,
    ) -> Result<(), Qwen4Error> {
        let DraftSizes {
            n,
            heads,
            kv_heads,
            dim,
            qd,
            kv,
            group,
            eps,
            theta,
            ..
        } = *sizes;
        let gq = &self.gq;
        let copy = Span::of(&self.copy, stream);
        let layer = &self.layers[li];
        let (k_cache, v_cache) = &mut ctx.layers[li];
        let at = unsafe { subslice(stream, &self.positions, 0, 1) };
        let row = unsafe { subslice(stream, &self.positions, 1, 1) };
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
            let values = unsafe { subslice(stream, v_cache, first * kv, (ctx.cap - first) * kv) };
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
        Ok(())
    }

    /// Layer `li`'s feed-forward over the block's `t` rows, inside its own
    /// convolution.
    pub(super) fn feed_forward(
        &mut self,
        stream: &Arc<HipStream>,
        li: usize,
        t: usize,
        sizes: &DraftSizes,
    ) -> Result<(), Qwen4Error> {
        let DraftSizes {
            n, ffn, group, eps, ..
        } = *sizes;
        let gq = &self.gq;
        let copy = Span::of(&self.copy, stream);
        let layer = &self.layers[li];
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
        Ok(())
    }
}
