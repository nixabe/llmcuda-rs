//! A layer's feed-forward half: mix, control, norm, route, experts, convolve.
//!
//! Its states reuse the attention half's, dead by now: the controlled and
//! normalized inputs theirs, the experts' sum the output projection's and
//! the convolved output the attention output's, which `ffn_inp` has taken
//! in.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::super::device::kernels::hgemm::HgemmKernels;
use super::super::super::device::kernels::inkling::InkDispatch;
use super::super::super::device::viewslice::subslice;
use super::super::super::device::{Buffer, Device, Stream};
use super::super::error::Res;
use super::super::memory::Buf;
use super::super::model::InklingModel;
use super::super::pass::{InklingPass, MoeScratch, Segment, rows_of};
use super::super::weights::{Experts, Layer, LoopLayer};
use super::LayerSizes;

impl InklingPass {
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

    /// The normalized input of the router and the experts, into `normed`.
    pub(super) fn ffn_input(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        layer: &Layer,
        sizes: &LayerSizes,
        looped: Option<&LoopLayer>,
        blocks_live: usize,
    ) -> Res {
        let LayerSizes {
            rows,
            n,
            plane,
            eps,
            ..
        } = *sizes;
        {
            let mut top = unsafe { subslice(stream, &self.blocks, blocks_live * plane, plane) };
            Device::copy_all(stream, &self.ffn_inp, &mut *top)?;
        }
        model.kernels.mix(
            stream,
            &self.blocks,
            &layer.ffn_query,
            &mut self.x_mix,
            n,
            blocks_live + 1,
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
        self.mark(stream, "ffn input (mix, control, norm)")?;
        Ok(())
    }

    /// Which experts each row goes to, and the tables that group them.
    pub(super) fn route_experts(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        layer: &Layer,
        sizes: &LayerSizes,
    ) -> Res {
        let kc = &model.k;
        let LayerSizes { rows, n, .. } = *sizes;
        let moe = model.config.moe().expect("routed experts");
        let (experts, topk) = (moe.num_experts as usize, moe.experts_per_token as usize);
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
        Ok(())
    }

    /// The routed experts and their weighted sum, into `o_raw`.
    pub(super) fn run_experts(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        layer: &Layer,
        sizes: &LayerSizes,
    ) -> Res {
        let kc = &model.k;
        let moe = model.config.moe().expect("routed experts");
        let (experts, ff) = (moe.num_experts as usize, moe.expert_intermediate as usize);
        let n = sizes.n;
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
            model,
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
            model,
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
        Ok(())
    }

    /// The convolution of the sum and the residual, into `h`.
    pub(super) fn ffn_output(
        &mut self,
        stream: &Arc<Stream>,
        model: &InklingModel,
        layer: &Layer,
        sizes: &LayerSizes,
        segments: &mut [Segment<'_>],
        slot: usize,
    ) -> Res {
        let LayerSizes { n, plane, taps, .. } = *sizes;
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
