//! One of the drafter's layers over a pass's blocks.
//!
//! SAFETY (every view here): a row range, a row or an element of a buffer
//! the drafter owns, sized at construction for a whole block; or a range of
//! a context's caches.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};

use super::super::{MuseModel, Res, err};
use super::draft::DraftBlock;
use super::load::MuseDflash2;
use crate::device::cuda::viewslice::subslice;
use crate::drafting::dflash2::{BlockLayout, DraftSizes, MAX_BLOCK_ROWS};

impl MuseDflash2 {
    /// Layer `li`'s attention, inside its convolution. `starts` is where each
    /// row's keys start.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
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
        let k = &model.kernels;
        let hg = &model.hgemm;
        let layer = &self.layers[li];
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
        self.convolve(
            stream,
            layout,
            sizes,
            &self.normed,
            &layer.attn_conv_base,
            &self.conv_in,
            0,
        )?;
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
        k.quantize(stream, &self.attn_out, &mut self.act, t, qd)
            .map_err(err)?;
        k.mma(stream, &layer.wo, &self.act, &mut self.proj, t, n, qd)
            .map_err(err)?;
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
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        li: usize,
        layout: &BlockLayout,
        sizes: &DraftSizes,
    ) -> Res<()> {
        let DraftSizes {
            n, ffn, conv, eps, ..
        } = *sizes;
        let t = layout.rows;
        let k = &model.kernels;
        let hg = &model.hgemm;
        let layer = &self.layers[li];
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
        self.convolve(
            stream,
            layout,
            sizes,
            &self.normed,
            &layer.ffn_conv_base,
            &self.conv_in,
            0,
        )?;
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
        stream: &Arc<CudaStream>,
        layout: &BlockLayout,
        sizes: &DraftSizes,
        x: &CudaSlice<f32>,
        base: &CudaSlice<f32>,
        out: &CudaSlice<f32>,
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
        stream: &Arc<CudaStream>,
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
