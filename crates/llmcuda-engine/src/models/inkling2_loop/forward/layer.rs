//! One layer of a pass.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::device::kernels::hgemm::HgemmKernels;
use super::super::device::kernels::inkling::InkDispatch;
use super::super::device::kernels::layer_ops::GateShape;
use super::super::device::viewslice::subslice;
use super::super::device::{Buffer, Device, Stream};
use super::error::{Res, bad};
use super::memory::Buf;
use super::model::InklingModel;
use super::pass::{InklingPass, MoeScratch, Segment, rows_of};
use super::weights::{Controller, Experts, Matrix};

impl InklingPass {
    /// `out = m . x` for every row, through the fp16 tensor cores.
    pub(super) fn gemm(
        model: &InklingModel,
        stream: &Arc<Stream>,
        m: &Matrix,
        x: &Buffer<u16>,
        out: &mut Buffer<f32>,
        rows: usize,
    ) -> Res {
        model.hg.gemm(
            stream,
            m.half(),
            x,
            out,
            None,
            rows,
            m.rows,
            m.k,
            m.rows,
            false,
        )?;
        Ok(())
    }

    fn gemm_experts(
        model: &InklingModel,
        stream: &Arc<Stream>,
        e: &Experts,
        d: &InkDispatch,
        x: &Buffer<u16>,
        out: &mut Buffer<f32>,
        experts: usize,
    ) -> Res {
        let (w, scales) = e.half();
        let wide = HgemmKernels::grouped_wide(&w, d.tile());
        model.hg.gemm_grouped_packed(
            stream,
            w,
            experts,
            d.owners(),
            d.sorted(),
            d.pairs() as i32,
            scales,
            x,
            out,
            e.rows,
            e.k,
            wide,
        )?;
        Ok(())
    }

    /// `out = (1 - tanh(forget)) * cur + tanh(gain) * msg`, both gates read
    /// from the normalized pair. The gates are held in `o_raw` and
    /// `attn_out`, which neither of [`Self::layer`]'s two calls has live:
    /// one comes before the output projection, the other after `ffn_inp`
    /// has taken the attention output in and before the experts' sum.
    pub(super) fn control(
        &mut self,
        stream: &Arc<Stream>,
        c: &Controller,
        cur: &Buffer<f32>,
        msg: &Buffer<f32>,
        out: &mut Buffer<f32>,
    ) -> Res {
        let model = self.model.clone();
        let n = model.config.hidden_size as usize;
        let rows = self.rows;
        let rank = model.k.gate_rank as usize;
        model
            .kernels
            .ctrl_pair(stream, cur, msg, &mut self.pair_h, n, rows)?;
        Self::gemm(
            &model,
            stream,
            &c.down,
            &self.pair_h,
            &mut self.ctrl_gate,
            rows,
        )?;
        model
            .hg
            .to_half(stream, &self.ctrl_gate, &mut self.ctrl_gate_h, rows * rank)?;
        Self::gemm(
            &model,
            stream,
            &c.gain,
            &self.ctrl_gate_h,
            &mut self.o_raw,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &c.forget,
            &self.ctrl_gate_h,
            &mut self.attn_out,
            rows,
        )?;
        model
            .kernels
            .ctrl_apply(stream, cur, msg, &self.o_raw, &self.attn_out, out, rows * n)?;
        Ok(())
    }

    /// One layer application. `self.h` holds the input and takes the output;
    /// `blocks_live` is how many residual blocks the stack holds.
    #[allow(clippy::too_many_lines)]
    pub(super) fn layer(
        &mut self,
        stream: &Arc<Stream>,
        segments: &mut [Segment<'_>],
        slot: usize,
        layer_index: usize,
        blocks_live: &mut usize,
        with_messages: bool,
    ) -> Res {
        let model = self.model.clone();
        let layer = &model.layers[layer_index];
        let c = &model.config;
        let kc = &model.k;
        let n = c.hidden_size as usize;
        let rows = self.rows;
        let plane = rows * n;
        let (heads, kv_heads, dim) = (
            c.attention.q_heads as usize,
            c.attention.kv_heads as usize,
            c.attention.head_dim as usize,
        );
        let kv = kv_heads * dim;
        let n_rel = kc.relative_length as usize;
        let taps = kc.conv_taps as usize;
        let eps = f32::from_bits(kc.rms_eps_bits);
        let log = (!layer.sliding).then(|| {
            (
                f32::from_bits(kc.log_scale_alpha_bits),
                kc.log_scale_floor as f32,
            )
        });
        let (window, extent) = if layer.sliding {
            (kc.sliding_window as usize, kc.sliding_window as usize)
        } else {
            (0, kc.relative_extent as usize)
        };
        let looped = if with_messages {
            Some(
                layer
                    .looped
                    .as_ref()
                    .ok_or_else(|| bad("messages outside the loop"))?,
            )
        } else {
            None
        };

        // The layer input joins the stack as the current state; if this
        // layer opens a block it simply stays there.
        Device::copy_all(stream, &self.h, &mut self.input)?;
        {
            let mut top = unsafe { subslice(stream, &self.blocks, *blocks_live * plane, plane) };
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
                    *blocks_live + 1,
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
        let (iq, ik, iv) = (0, 1.min(distinct - 1), 2.min(distinct - 1));

        Self::gemm(
            &model,
            stream,
            &layer.q,
            &self.normed_h[iq],
            &mut self.q,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &layer.rel,
            &self.normed_h[iq],
            &mut self.r,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &layer.sink,
            &self.normed_h[iq],
            &mut self.sink,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &layer.gate,
            &self.normed_h[iq],
            &mut self.gate,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &layer.k,
            &self.normed_h[ik],
            &mut self.k_raw,
            rows,
        )?;
        Self::gemm(
            &model,
            stream,
            &layer.v,
            &self.normed_h[iv],
            &mut self.v_raw,
            rows,
        )?;
        if let (Some(kp), Some(vp)) = (&layer.k_conv_proj, &layer.v_conv_proj) {
            Self::gemm(
                &model,
                stream,
                kp,
                &self.normed_h[ik],
                &mut self.k_taps,
                rows,
            )?;
            Self::gemm(
                &model,
                stream,
                vp,
                &self.normed_h[iv],
                &mut self.v_taps,
                rows,
            )?;
        }

        self.mark(stream, "attn projections")?;
        // Key and value convolutions, each sequence over its own carry.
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

        // Clips and the value norm; the position scale needs each segment's
        // own base position.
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
        // The reference path looks the bias up in a table of every
        // distance for every row; the fused kernel computes what it reads.
        let fused = model.kernels.fuses_the_bias(dim, n_rel);
        if !fused {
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
        }

        self.mark(stream, "conv, clips, bias table")?;
        // Append to each sequence's cache, then attend over it.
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
            &model,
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

        // The first layer of a block starts a new residual stream; the one
        // before it joins the mixed blocks (it is already on the stack).
        if (layer_index as u32).is_multiple_of(kc.res_block) {
            *blocks_live += 1;
            Device::copy_all(stream, &self.attn_out, &mut self.ffn_inp)?;
        } else {
            model.ops.add(
                stream,
                &self.input,
                &self.attn_out,
                &mut self.ffn_inp,
                plane,
            )?;
        }

        self.mark(stream, "gate, output projection, conv")?;
        // Feed-forward: mix, control, norm, route, experts, convolve. Its
        // states reuse the attention half's, dead by now: the controlled
        // and normalized inputs theirs, the experts' sum the output
        // projection's and the convolved output the attention output's,
        // which `ffn_inp` has taken in.
        {
            let mut top = unsafe { subslice(stream, &self.blocks, *blocks_live * plane, plane) };
            Device::copy_all(stream, &self.ffn_inp, &mut *top)?;
        }
        model.kernels.mix(
            stream,
            &self.blocks,
            &layer.ffn_query,
            &mut self.x_mix,
            n,
            *blocks_live + 1,
            1,
            rows,
        )?;
        if let Some(lp) = looped {
            let msg = unsafe { subslice(stream, &self.messages, 3 * plane, plane) };
            let mix = Buf::take_out(stream, &mut self.x_mix);
            let mut out = Buf::take_out(stream, &mut self.controlled);
            let r = self.control(stream, &lp.ctrl[3], &mix, &msg, &mut out);
            self.x_mix = mix;
            self.controlled = out;
            r?;
            model.ops.rms_norm(
                stream,
                &self.controlled,
                &layer.ffn_norm,
                &mut self.normed,
                rows,
                n,
                eps,
            )?;
        } else {
            model.ops.rms_norm(
                stream,
                &self.x_mix,
                &layer.ffn_norm,
                &mut self.normed,
                rows,
                n,
                eps,
            )?;
        }
        let moe = c.moe().expect("routed experts");
        let (experts, topk, ff) = (
            moe.num_experts as usize,
            moe.experts_per_token as usize,
            moe.expert_intermediate as usize,
        );
        self.mark(stream, "ffn input (mix, control, norm)")?;
        model.kernels.linear(
            stream,
            &layer.router,
            &self.normed,
            &mut self.logits,
            experts,
            n,
            n,
            rows,
        )?;
        model.route.route(
            stream,
            &self.logits,
            &layer.route_bias,
            &mut self.ids,
            &mut self.route_weights,
            topk,
            f32::from_bits(kc.expert_weights_scale_bits),
        )?;
        self.mark(stream, "router logits, route")?;
        if let Some(log) = self.route_log.as_mut() {
            let ids = Device::download(stream, &self.ids)?;
            log.extend_from_slice(&ids[..rows * topk]);
        }
        model
            .kernels
            .dispatch(stream, &self.ids, &mut self.dispatch)?;
        let scratch = self.moe_scratch.clone();
        let mut scratch = scratch.lock().expect("scratch lock");
        let MoeScratch {
            xs,
            outputs,
            hidden_h,
            ..
        } = &mut *scratch;
        model
            .kernels
            .gather_half(stream, &self.normed, &mut self.dispatch, xs, n)?;
        self.mark(stream, "dispatch, gather")?;
        Self::gemm_experts(
            &model,
            stream,
            &layer.gate_up,
            &self.dispatch,
            xs,
            outputs,
            experts,
        )?;
        self.mark(stream, "expert gate/up")?;
        model.kernels.situ_half(
            stream,
            outputs,
            &self.dispatch,
            hidden_h,
            ff,
            f32::from_bits(kc.situ_beta_bits),
            f32::from_bits(kc.situ_linear_beta_bits),
        )?;
        Self::gemm_experts(
            &model,
            stream,
            &layer.down,
            &self.dispatch,
            hidden_h,
            outputs,
            experts,
        )?;
        self.mark(stream, "situ, expert down")?;
        model.kernels.moe_combine(
            stream,
            outputs,
            &self.route_weights,
            &self.dispatch,
            &mut self.o_raw,
            n,
        )?;
        let mut row0 = 0;
        for seg in segments.iter_mut() {
            let r = seg.rows;
            let x = unsafe { rows_of(stream, &self.o_raw, row0, r, n) };
            let mut o = unsafe { rows_of(stream, &self.attn_out, row0, r, n) };
            model.kernels.conv(
                stream,
                &x,
                &layer.ffn_conv,
                None,
                &mut seg.state.slots[slot].ffn_carry,
                &mut o,
                n,
                taps,
                r,
            )?;
            row0 += r;
        }
        model
            .ops
            .add(stream, &self.ffn_inp, &self.attn_out, &mut self.h, plane)?;
        self.mark(stream, "combine, conv, residual")?;
        Ok(())
    }
}
