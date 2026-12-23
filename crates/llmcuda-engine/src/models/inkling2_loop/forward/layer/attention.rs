//! A layer's attention half.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::super::device::kernels::layer_ops::GateShape;
use super::super::super::device::viewslice::subslice;
use super::super::super::device::{Device, Stream};
use super::super::error::Res;
use super::super::memory::Buf;
use super::super::model::InklingModel;
use super::super::pass::{InklingPass, Segment, rows_of};
use super::super::weights::{Layer, LoopLayer};
use super::LayerSizes;

impl InklingPass {
    /// The normalized inputs of the attention projections, into `normed_h`:
    /// how many distinct ones there are.
    pub(super) fn attention_inputs(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        layer: &Layer,
        sizes: &LayerSizes,
        looped: Option<&LoopLayer>,
        blocks_live: usize,
    ) -> Res<usize> {
        let LayerSizes {
            rows,
            n,
            plane,
            eps,
            ..
        } = *sizes;
        // The layer input joins the stack as the current state; if this
        // layer opens a block it simply stays there.
        Device::copy_all(stream, &self.h, &mut self.input)?;
        {
            let mut top = unsafe { subslice(stream, &self.blocks, blocks_live * plane, plane) };
            Device::copy_all(stream, &self.h, &mut *top)?;
        }

        // Attention inputs: how many distinct ones, and where they come from.
        let n_mixed = match &layer.attn_query {
            Some(query) => {
                let q = if layer.sliding { 1 } else { 3 };
                model.kernels.mix(
                    stream,
                    &self.blocks,
                    query,
                    &mut self.mixed,
                    n,
                    blocks_live + 1,
                    q,
                    rows,
                )?;
                q
            }
            None => 0,
        };
        let distinct = if looped.is_some() { 3 } else { n_mixed.max(1) };
        for j in 0..distinct {
            let source = match n_mixed {
                0 => unsafe { subslice(stream, &self.input, 0, plane) },
                m => unsafe { subslice(stream, &self.mixed, j.min(m - 1) * plane, plane) },
            };
            let norm = &layer.norms[j.min(layer.norms.len() - 1)];
            if let Some(lp) = looped {
                let msg = unsafe { subslice(stream, &self.messages, j * plane, plane) };
                let mut out = Buf::take_out(stream, &mut self.controlled);
                let r = self.control(stream, &lp.ctrl[j], &source, &msg, &mut out);
                self.controlled = out;
                r?;
                model.ops.rms_norm(
                    stream,
                    &self.controlled,
                    norm,
                    &mut self.normed,
                    rows,
                    n,
                    eps,
                )?;
            } else {
                model
                    .ops
                    .rms_norm(stream, &source, norm, &mut self.normed, rows, n, eps)?;
            }
            model
                .hg
                .to_half(stream, &self.normed, &mut self.normed_h[j], plane)?;
        }
        self.mark(stream, "attn inputs (mix, control, norm)")?;
        Ok(distinct)
    }

    /// Queries, keys, values and what the bias and the gate are read from.
    pub(super) fn attention_projections(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        layer: &Layer,
        sizes: &LayerSizes,
        distinct: usize,
    ) -> Res {
        let rows = sizes.rows;
        let (iq, ik, iv) = (0, 1.min(distinct - 1), 2.min(distinct - 1));

        Self::gemm(
            model,
            stream,
            &layer.q,
            &self.normed_h[iq],
            &mut self.q,
            rows,
        )?;
        Self::gemm(
            model,
            stream,
            &layer.rel,
            &self.normed_h[iq],
            &mut self.r,
            rows,
        )?;
        Self::gemm(
            model,
            stream,
            &layer.sink,
            &self.normed_h[iq],
            &mut self.sink,
            rows,
        )?;
        Self::gemm(
            model,
            stream,
            &layer.gate,
            &self.normed_h[iq],
            &mut self.gate,
            rows,
        )?;
        Self::gemm(
            model,
            stream,
            &layer.k,
            &self.normed_h[ik],
            &mut self.k_raw,
            rows,
        )?;
        Self::gemm(
            model,
            stream,
            &layer.v,
            &self.normed_h[iv],
            &mut self.v_raw,
            rows,
        )?;
        if let (Some(kp), Some(vp)) = (&layer.k_conv_proj, &layer.v_conv_proj) {
            Self::gemm(
                model,
                stream,
                kp,
                &self.normed_h[ik],
                &mut self.k_taps,
                rows,
            )?;
            Self::gemm(
                model,
                stream,
                vp,
                &self.normed_h[iv],
                &mut self.v_taps,
                rows,
            )?;
        }

        self.mark(stream, "attn projections")?;
        Ok(())
    }

    /// Key and value convolutions, each sequence over its own carry.
    pub(super) fn convolve_keys_and_values(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        layer: &Layer,
        sizes: &LayerSizes,
        segments: &mut [Segment<'_>],
        slot: usize,
    ) -> Res {
        let LayerSizes {
            kv_heads, kv, taps, ..
        } = *sizes;
        let dynamic = layer.k_conv_proj.is_some();
        let mut row0 = 0;
        for seg in segments.iter_mut() {
            let st = &mut seg.state.slots[slot];
            let r = seg.rows;
            for (raw, weight, tap_buf, carry, out) in [
                (
                    &self.k_raw,
                    &layer.k_conv,
                    &self.k_taps,
                    &mut st.k_carry,
                    &mut self.k,
                ),
                (
                    &self.v_raw,
                    &layer.v_conv,
                    &self.v_taps,
                    &mut st.v_carry,
                    &mut self.v,
                ),
            ] {
                let x = unsafe { rows_of(stream, raw, row0, r, kv) };
                let mut o = unsafe { rows_of(stream, out, row0, r, kv) };
                let t = unsafe { rows_of(stream, tap_buf, row0, r, kv_heads * taps) };
                model.kernels.conv(
                    stream,
                    &x,
                    weight,
                    dynamic.then_some((&*t, kv_heads)),
                    carry,
                    &mut o,
                    kv,
                    taps,
                    r,
                )?;
            }
            row0 += r;
        }
        Ok(())
    }

    /// Clips and the value norm; the position scale needs each segment's
    /// own base position.
    pub(super) fn clip_projections(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        layer: &Layer,
        sizes: &LayerSizes,
        segments: &mut [Segment<'_>],
    ) -> Res {
        let kc = &model.k;
        let LayerSizes {
            rows,
            heads,
            kv_heads,
            dim,
            kv,
            n_rel,
            eps,
            log,
            ..
        } = *sizes;
        model
            .kernels
            .rms_groups(stream, &mut self.v, dim, eps, rows * kv_heads)?;
        let mut row0 = 0;
        for seg in segments.iter_mut() {
            let r = seg.rows;
            let pos = &seg.state.d_position;
            let mut qv = unsafe { rows_of(stream, &self.q, row0, r, heads * dim) };
            model.kernels.clip(
                stream,
                &mut qv,
                Some(&layer.q_clip),
                pos,
                dim,
                heads,
                f32::from_bits(kc.qk_clip_bits),
                log,
                r,
            )?;
            let mut kview = unsafe { rows_of(stream, &self.k, row0, r, kv) };
            model.kernels.clip(
                stream,
                &mut kview,
                None,
                pos,
                dim,
                kv_heads,
                f32::from_bits(kc.qk_clip_bits),
                None,
                r,
            )?;
            let mut rv = unsafe { rows_of(stream, &self.r, row0, r, heads * n_rel) };
            model.kernels.clip(
                stream,
                &mut rv,
                Some(&layer.rel_clip),
                pos,
                n_rel,
                heads,
                f32::from_bits(kc.relative_clip_bits),
                log,
                r,
            )?;
            row0 += r;
        }
        Ok(())
    }

    /// The bias of every distance for every row, for the reference path to
    /// look up; the fused kernel computes what it reads.
    pub(super) fn fill_bias_table(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        layer: &Layer,
        sizes: &LayerSizes,
    ) -> Res {
        let kc = &model.k;
        let LayerSizes {
            rows,
            heads,
            n_rel,
            extent,
            ..
        } = *sizes;
        if self.table.is_none() {
            // Sized for the widest layer: sliding and full layers differ.
            let widest = kc.sliding_window.max(kc.relative_extent) as usize;
            self.table = Some(Device::alloc_zeros::<f32>(
                stream,
                self.rows * heads * (widest + 1),
            )?);
        }
        model.kernels.rel_table(
            stream,
            &layer.rel_bias,
            &self.r,
            &self.sink,
            self.table.as_mut().expect("just allocated"),
            n_rel,
            extent,
            heads,
            rows,
        )?;
        Ok(())
    }

    /// Append to each sequence's cache, then attend over it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        layer: &Layer,
        sizes: &LayerSizes,
        segments: &mut [Segment<'_>],
        slot: usize,
        fused: bool,
    ) -> Res {
        let LayerSizes {
            heads,
            kv_heads,
            dim,
            kv,
            n_rel,
            window,
            extent,
            ..
        } = *sizes;
        let mut row0 = 0;
        for seg in segments.iter_mut() {
            let r = seg.rows;
            let at = seg.state.position;
            let st = &mut seg.state.slots[slot];
            // A ring takes the rows in at most two runs: up to its end, then
            // from its start.
            let first = st.ring.map_or(r, |ring| r.min(ring - at % ring));
            for (src0, dst0, count) in [
                (row0, st.ring.map_or(at, |ring| at % ring), first),
                (row0 + first, 0, r - first),
            ] {
                if count == 0 {
                    continue;
                }
                for (from, cache) in [(&self.k, &mut st.k), (&self.v, &mut st.v)] {
                    let view = unsafe { rows_of(stream, from, src0, count, kv) };
                    if st.q8 {
                        // Round to binary16 as the binary16 cache would
                        // hold the rows, then quantize those.
                        model
                            .hg
                            .to_half(stream, &view, &mut self.kv_stage, count * kv)?;
                        model.kernels.kv_q8_rows(
                            stream,
                            &self.kv_stage,
                            0,
                            cache,
                            dst0,
                            count,
                            kv_heads,
                        )?;
                    } else {
                        let mut dst = unsafe { rows_of(stream, cache, dst0, count, kv) };
                        model.hg.to_half(stream, &view, &mut dst, count * kv)?;
                    }
                }
            }
            let qv = unsafe { rows_of(stream, &self.q, row0, r, heads * dim) };
            let mut out = unsafe { rows_of(stream, &self.attended, row0, r, heads * dim) };
            if fused {
                let rv = unsafe { rows_of(stream, &self.r, row0, r, heads * n_rel) };
                let sv = unsafe { rows_of(stream, &self.sink, row0, r, heads) };
                model.kernels.attn_fused(
                    stream,
                    &qv,
                    &st.k,
                    &st.v,
                    &rv,
                    &sv,
                    &layer.rel_bias,
                    &mut out,
                    &seg.state.d_position,
                    window,
                    extent,
                    heads,
                    kv_heads,
                    r,
                    st.ring,
                    st.q8,
                )?;
            } else {
                let table = self.table.as_ref().expect("filled above");
                let tv = unsafe { rows_of(stream, table, row0, r, heads * (extent + 1)) };
                model.kernels.attn(
                    stream,
                    &qv,
                    &st.k,
                    &st.v,
                    &tv,
                    &mut out,
                    &seg.state.d_position,
                    window,
                    extent,
                    heads,
                    kv_heads,
                    dim,
                    r,
                    st.ring,
                    st.q8,
                )?;
            }
            row0 += r;
        }

        self.mark(stream, "attention")?;
        Ok(())
    }

    /// Gate, output projection and its convolution, into `attn_out`.
    pub(super) fn attention_output(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        layer: &Layer,
        sizes: &LayerSizes,
        segments: &mut [Segment<'_>],
        slot: usize,
    ) -> Res {
        let LayerSizes {
            rows,
            n,
            heads,
            dim,
            taps,
            ..
        } = *sizes;
        model.ops.sigmoid_gate(
            stream,
            &self.attended,
            &self.gate,
            // The sigmoid, which nothing reads after: into the queries,
            // which attention has read.
            &mut self.q,
            &mut self.gated,
            rows,
            heads * dim,
            GateShape::Elementwise,
        )?;
        model
            .hg
            .to_half(stream, &self.gated, &mut self.gated_h, rows * heads * dim)?;
        Self::gemm(
            model,
            stream,
            &layer.o,
            &self.gated_h,
            &mut self.o_raw,
            rows,
        )?;
        let mut row0 = 0;
        for seg in segments.iter_mut() {
            let r = seg.rows;
            let x = unsafe { rows_of(stream, &self.o_raw, row0, r, n) };
            let mut o = unsafe { rows_of(stream, &self.attn_out, row0, r, n) };
            model.kernels.conv(
                stream,
                &x,
                &layer.attn_conv,
                None,
                &mut seg.state.slots[slot].attn_carry,
                &mut o,
                n,
                taps,
                r,
            )?;
            row0 += r;
        }
        Ok(())
    }
}
