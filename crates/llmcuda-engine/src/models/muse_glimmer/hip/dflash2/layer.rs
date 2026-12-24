//! One of the drafter's layers over a pass's blocks.
//!
//! SAFETY (every view here): a row range, a row or an element of a buffer
//! the drafter owns, sized at construction for a whole block; or a range of
//! a context's caches.

use std::sync::Arc;

use llmcuda_hip::kernels::gq::Span;
use llmcuda_hip::{HipBuffer, HipStream};

use super::super::{Copied, Input, Res, err, product};
use super::draft::DraftBlock;
use super::load::MuseDflash2;
use crate::device::hip::viewslice::subslice;
use crate::drafting::dflash2::{BlockLayout, DraftSizes, MAX_BLOCK_ROWS};

impl MuseDflash2 {
    /// Layer `li`'s attention, inside its convolution. `starts` is where each
    /// row's keys start.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention(
        &mut self,
        stream: &Arc<HipStream>,
        li: usize,
        blocks: &mut [DraftBlock<'_>],
        layout: &BlockLayout,
        starts: &[usize; MAX_BLOCK_ROWS],
        sizes: &DraftSizes,
    ) -> Res<()> {
        let DraftSizes {
            n,
            heads,
            kv_heads,
            dim,
            qd,
            kv,
            conv,
            eps,
            theta,
            ..
        } = *sizes;
        let t = layout.rows;
        let live = layout.blocks();
        let gq = &self.gq;
        let copy = Span::of(&self.copy, stream);
        let layer = &self.layers[li];
        {
            let x = unsafe { subslice(stream, &self.x, 0, t * n) };
            let mut normed = unsafe { subslice(stream, &self.normed, 0, t * n) };
            self.ops
                .rms_norm(stream, &x, &layer.attn_norm, &mut normed, t, n, eps)
                .map_err(err)?;
        }
        let normed = Input::new(Span::of(&self.normed, stream), n, copy);
        product(
            gq,
            stream,
            &layer.attn_conv_proj,
            &normed,
            t,
            Span::of(&self.dynamic, stream),
            conv,
        )?;
        self.convolve(
            stream,
            layout,
            sizes,
            &self.normed,
            &layer.attn_conv_base,
            &self.conv_in,
            0,
        )?;
        let input = Input::new(Span::of(&self.conv_in, stream), n, copy);
        for (w, out, rows) in [
            (&layer.wq, &self.q, qd),
            (&layer.wk, &self.k, kv),
            (&layer.wv, &self.v, kv),
        ] {
            product(gq, stream, w, &input, t, Span::of(out, stream), rows)?;
        }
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
        for (a, at_rows) in live.iter().enumerate() {
            let (first, rows) = (at_rows.first, at_rows.rows);
            let at = unsafe { subslice(stream, &self.positions, 2 * a, 1) };
            let row = unsafe { subslice(stream, &self.positions, 2 * a + 1, 1) };
            let qn = unsafe { subslice(stream, &self.q_normed, first * qd, rows * qd) };
            let mut qr = unsafe { subslice(stream, &self.q_roped, first * qd, rows * qd) };
            self.attn
                .rope(stream, &qn, &mut qr, rows, heads, dim, &at, theta)
                .map_err(err)?;
            let kn = unsafe { subslice(stream, &self.k_normed, first * kv, rows * kv) };
            let mut kr = unsafe { subslice(stream, &self.k_roped, first * kv, rows * kv) };
            self.attn
                .rope(stream, &kn, &mut kr, rows, kv_heads, dim, &at, theta)
                .map_err(err)?;
            let value = unsafe { subslice(stream, &self.v, first * kv, rows * kv) };
            let ctx = &mut *blocks[at_rows.index].context;
            let cap = ctx.cap;
            let (k_cache, v_cache) = &mut ctx.layers[li];
            self.attn
                .append_kv(stream, &kr, &value, k_cache, v_cache, rows, cap, &row)
                .map_err(err)?;
        }
        for block_rows in live {
            let block = &blocks[block_rows.index];
            let (first, rows) = (block_rows.first, block_rows.rows);
            let ctx = &*block.context;
            for (r, &start) in starts.iter().enumerate().skip(first).take(rows) {
                let first_key = start - ctx.held.base;
                let (k_cache, v_cache) = &ctx.layers[li];
                let keys = unsafe {
                    subslice(stream, k_cache, first_key * kv, (ctx.cap - first_key) * kv)
                };
                let values = unsafe {
                    subslice(stream, v_cache, first_key * kv, (ctx.cap - first_key) * kv)
                };
                let deepest = unsafe { subslice(stream, &self.positions, 2 * live.len() + r, 1) };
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
        }
        let attended = Input::new(Span::of(&self.attn_out, stream), qd, copy);
        product(
            gq,
            stream,
            &layer.wo,
            &attended,
            t,
            Span::of(&self.proj, stream),
            n,
        )?;
        self.convolve(
            stream,
            layout,
            sizes,
            &self.proj,
            &layer.attn_conv_base,
            &self.conv_out,
            1,
        )?;
        self.add_residual(stream, layout, sizes)?;
        Ok(())
    }

    /// Layer `li`'s feed-forward, inside its own convolution.
    pub(super) fn feed_forward(
        &mut self,
        stream: &Arc<HipStream>,
        li: usize,
        layout: &BlockLayout,
        sizes: &DraftSizes,
    ) -> Res<()> {
        let DraftSizes {
            n, ffn, conv, eps, ..
        } = *sizes;
        let t = layout.rows;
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
        let normed = Input::new(Span::of(&self.normed, stream), n, copy);
        product(
            gq,
            stream,
            &layer.ffn_conv_proj,
            &normed,
            t,
            Span::of(&self.dynamic, stream),
            conv,
        )?;
        self.convolve(
            stream,
            layout,
            sizes,
            &self.normed,
            &layer.ffn_conv_base,
            &self.conv_in,
            0,
        )?;
        let input = Input::new(Span::of(&self.conv_in, stream), n, copy);
        // As the trunk's: the gated rows' q8_1, which `down` reads, is
        // made with them.
        let gate_up = Span::of(&self.gate_up, stream);
        for (w, at) in &layer.gate_up {
            product(gq, stream, w, &input, t, gate_up.skip::<f32>(*at), 2 * ffn)?;
        }
        gq.swiglu_rows(stream, gate_up, ffn, 2 * ffn, t, Some(copy))
            .map_err(err)?;
        let act = Input::made(gate_up, 2 * ffn, ffn, copy, Copied::Q8);
        product(
            gq,
            stream,
            &layer.down,
            &act,
            t,
            Span::of(&self.proj, stream),
            n,
        )?;
        self.convolve(
            stream,
            layout,
            sizes,
            &self.proj,
            &layer.ffn_conv_base,
            &self.conv_out,
            1,
        )?;
        self.add_residual(stream, layout, sizes)?;
        Ok(())
    }

    /// A sublayer's convolution of `x` into `out`, `side` 0 for its input and
    /// 1 for its output. It runs along a block, never across two.
    #[allow(clippy::too_many_arguments)]
    fn convolve(
        &self,
        stream: &Arc<HipStream>,
        layout: &BlockLayout,
        sizes: &DraftSizes,
        x: &HipBuffer<f32>,
        base: &HipBuffer<f32>,
        out: &HipBuffer<f32>,
        side: usize,
    ) -> Res<()> {
        let DraftSizes { n, conv, group, .. } = *sizes;
        for block in layout.blocks() {
            let (f, rows) = (block.first, block.rows);
            let x = unsafe { subslice(stream, x, f * n, rows * n) };
            let d = unsafe { subslice(stream, &self.dynamic, f * conv, rows * conv) };
            let mut o = unsafe { subslice(stream, out, f * n, rows * n) };
            self.glue
                .conv(stream, &x, &d, base, &mut o, rows, n, group, side)
                .map_err(err)?;
        }
        Ok(())
    }

    /// `x += conv_out`.
    fn add_residual(
        &self,
        stream: &Arc<HipStream>,
        layout: &BlockLayout,
        sizes: &DraftSizes,
    ) -> Res<()> {
        let elements = layout.rows * sizes.n;
        let o = unsafe { subslice(stream, &self.conv_out, 0, elements) };
        let a = unsafe { subslice(stream, &self.x, 0, elements) };
        let mut b = unsafe { subslice(stream, &self.x, 0, elements) };
        self.ops.add(stream, &o, &a, &mut b, elements).map_err(err)
    }
}
