//! One layer of a step.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::device::kernels::hgemm::HalfWeight;
use super::super::device::kernels::inkling::{DEC_ROW_POINTERS, DG_BLOCK_ROWS};
use super::super::device::viewslice::subslice;
use super::super::device::{Device, Stream};
use super::super::{ExpertStack, Res, bad};
use super::pack::{control, dense_half, stack_of};
use super::step::InklingDecode;

impl InklingDecode {
    #[allow(clippy::too_many_lines)]
    pub(super) fn layer(
        &mut self,
        stream: &Arc<Stream>,
        slot: usize,
        layer_index: usize,
        live: &mut usize,
        messages: Option<usize>,
    ) -> Res {
        let model = self.model.clone();
        let layer = &model.layers[layer_index];
        let d = &layer.decode;
        let c = &model.config;
        let kc = &model.k;
        let n = c.hidden_size as usize;
        let rows = self.rows;
        let (heads, kv_heads, dim) = (
            c.attention.q_heads as usize,
            c.attention.kv_heads as usize,
            c.attention.head_dim as usize,
        );
        let taps = kc.conv_taps as usize;
        let rank = kc.gate_rank as usize;
        let eps = f32::from_bits(kc.rms_eps_bits);
        let moe = c.moe().expect("routed experts");
        let (experts, topk, ff) = (
            moe.num_experts as usize,
            moe.experts_per_token as usize,
            moe.expert_intermediate as usize,
        );
        let ptrs = unsafe {
            subslice(
                stream,
                &self.ptrs,
                slot * rows * DEC_ROW_POINTERS,
                rows * DEC_ROW_POINTERS,
            )
        };
        // This layer's loop messages, `[4][rows][n]` of the pass's set.
        let msgs = messages
            .map(|g| unsafe { subslice(stream, &self.messages, g * 4 * rows * n, 4 * rows * n) });
        let (ctrl_qkv, ctrl_ffn) = if msgs.is_some() {
            let missing = || bad("messages outside the loop");
            (
                Some(d.ctrl_qkv.as_ref().ok_or_else(missing)?),
                Some(d.ctrl_ffn.as_ref().ok_or_else(missing)?),
            )
        } else {
            (None, None)
        };

        let distinct = model.dec.inputs(
            stream,
            &self.h,
            &self.blocks,
            layer
                .attn_query
                .as_ref()
                .map(|q| (q, if layer.sliding { 1 } else { 3 })),
            ctrl_qkv.and(msgs.as_deref()),
            &d.norms,
            &mut self.work,
            &mut self.inputs_h,
            &mut self.inv,
            n,
            *live,
            eps,
            rows,
        )?;
        self.mark(stream, "attn inputs: mix, norm")?;
        if let Some(w) = ctrl_qkv {
            model.dec.control(
                stream,
                &mut self.work,
                msgs.as_deref().expect("messages with the controllers"),
                control(w, rank),
                &d.norms,
                &mut self.inputs_h,
                &self.inv,
                &mut self.gate,
                n,
                3,
                eps,
                false,
                rows,
            )?;
        }
        self.mark(stream, "attn inputs: controllers")?;
        // One input: every projection reads plane 0.
        let ldo = d.offsets.ldo as usize;
        if let Some(p) = &d.q8 {
            let (b1, b2) = if distinct == 1 {
                (p.rows, p.rows)
            } else {
                (p.b1, p.b2)
            };
            model.dg.dense(
                stream,
                if p.records {
                    HalfWeight::Q8Records {
                        q: &p.q,
                        scales: &p.scales,
                    }
                } else {
                    HalfWeight::Q8_0 {
                        q: &p.q,
                        scales: &p.scales,
                    }
                },
                &self.inputs_h,
                &mut self.proj,
                p.rows,
                n,
                rows,
                ldo,
                rows,
                b1,
                b2,
            )?;
        }
        if let Some(p) = &d.bf16 {
            let (b1, b2) = if distinct == 1 {
                (p.rows, p.rows)
            } else {
                (p.b1, p.b2)
            };
            let base = d.q8.as_ref().map_or(0, |q| q.rows);
            let mut out = unsafe { subslice(stream, &self.proj, base, rows * ldo - base) };
            model.dg.dense(
                stream,
                HalfWeight::Bf16 {
                    bytes: &p.bytes,
                    exponent: p.exponent,
                },
                &self.inputs_h,
                &mut out,
                p.rows,
                n,
                rows,
                ldo,
                rows,
                b1,
                b2,
            )?;
        }

        self.mark(stream, "projection packs")?;
        // A q8_0 slot's rows are written in binary16 to the stage - row 0
        // of the place each row's write entry names, hence the one-row
        // "ring" - and quantized into the cache from there.
        let q8 = self.q8[slot];
        let ptrs_w = unsafe {
            subslice(
                stream,
                if q8 { &self.ptrs_w } else { &self.ptrs },
                slot * rows * DEC_ROW_POINTERS,
                rows * DEC_ROW_POINTERS,
            )
        };
        model.dec.kv(
            stream,
            &self.proj,
            &ptrs_w,
            &self.d_pos,
            &layer.k_conv,
            &layer.v_conv,
            d.offsets,
            kv_heads,
            dim,
            taps,
            f32::from_bits(kc.qk_clip_bits),
            eps,
            if q8 { Some(1) } else { self.rings[slot] },
            Self::window(self.windows.as_ref(), stream, slot, rows, model.kv_width()).as_ref(),
            rows,
        )?;
        if q8 {
            for (which, stage) in [&self.k_stage, &self.v_stage].into_iter().enumerate() {
                model.dec.kv_q8(
                    stream,
                    stage,
                    &ptrs,
                    &self.d_pos,
                    which,
                    kv_heads,
                    self.rings[slot],
                    rows,
                )?;
            }
        }
        self.mark(stream, "keys and values")?;
        let (window, extent) = if layer.sliding {
            (kc.sliding_window as usize, kc.sliding_window as usize)
        } else {
            (0, kc.relative_extent as usize)
        };
        model.dec.attn(
            stream,
            &self.proj,
            &ptrs,
            &self.d_pos,
            &layer.q_clip,
            &layer.rel_clip,
            &layer.rel_bias,
            &mut self.attn_part,
            &mut self.gated_h,
            d.offsets,
            heads,
            kv_heads,
            dim,
            kc.relative_length as usize,
            window,
            extent,
            f32::from_bits(kc.qk_clip_bits),
            f32::from_bits(kc.relative_clip_bits),
            (!layer.sliding).then(|| {
                (
                    f32::from_bits(kc.log_scale_alpha_bits),
                    kc.log_scale_floor as f32,
                )
            }),
            self.rings[slot],
            rows,
            q8,
            (!self.host_packs.is_empty()).then(|| (&*self.packs, self.host_packs.len() / 2)),
        )?;
        self.mark(stream, "attention")?;
        let whole = layer.o.rows.next_multiple_of(DG_BLOCK_ROWS);
        model.dg.dense(
            stream,
            dense_half(&layer.o.w),
            &self.gated_h,
            &mut self.o_raw,
            layer.o.rows,
            layer.o.k,
            rows,
            n,
            rows,
            whole,
            whole,
        )?;

        self.mark(stream, "output projection")?;
        let opens = (layer_index as u32).is_multiple_of(kc.res_block);
        let gate_up_nv = matches!(layer.gate_up.w, ExpertStack::Nvfp4 { .. });
        let down_nv = matches!(layer.down.w, ExpertStack::Nvfp4 { .. });
        let msg = ctrl_ffn
            .and(msgs.as_deref())
            .map(|m| unsafe { subslice(stream, m, 3 * rows * n, rows * n) });
        model.dec.ffn_in(
            stream,
            &self.o_raw,
            &self.h,
            &layer.attn_conv,
            &ptrs,
            &mut self.blocks,
            &layer.ffn_query,
            msg.as_deref(),
            &layer.ffn_norm,
            &mut self.ffn_inp,
            &mut self.x_work,
            &mut self.x_h,
            &mut self.inv,
            n,
            *live,
            opens,
            taps,
            gate_up_nv,
            eps,
            Self::window(self.windows.as_ref(), stream, slot, rows, model.kv_width()).as_ref(),
            rows,
        )?;
        self.mark(stream, "ffn input: conv, mix, norm")?;
        if let (Some(w), Some(msg)) = (ctrl_ffn, msg.as_deref()) {
            model.dec.control(
                stream,
                &mut self.x_work,
                msg,
                control(w, rank),
                &layer.ffn_norm,
                &mut self.x_h,
                &self.inv,
                &mut self.gate,
                n,
                1,
                eps,
                gate_up_nv,
                rows,
            )?;
        }
        self.mark(stream, "ffn input: controller")?;
        model.dec.route(
            stream,
            &self.x_work,
            &layer.router,
            &layer.route_bias,
            &mut self.route_logits,
            &mut self.ids,
            &mut self.route_weights,
            n,
            experts,
            topk,
            f32::from_bits(kc.expert_weights_scale_bits),
            rows,
        )?;
        *live += usize::from(opens);

        self.mark(stream, "routing")?;
        if let Some(log) = self.route_log.as_mut() {
            log.extend(Device::download(stream, &self.ids)?);
        }
        let pairs = rows * topk;
        let (w, escale) = stack_of(&layer.gate_up);
        model.dg.gate_up(
            stream,
            w,
            experts,
            &self.ids,
            escale,
            &self.x_h,
            &mut self.hidden_h,
            2 * ff,
            n,
            pairs,
            topk,
            down_nv,
            f32::from_bits(kc.situ_beta_bits),
            f32::from_bits(kc.situ_linear_beta_bits),
        )?;
        self.mark(stream, "expert gate/up")?;
        let (w, escale) = stack_of(&layer.down);
        model.dg.down(
            stream,
            w,
            experts,
            &self.ids,
            escale,
            &self.hidden_h,
            &self.route_weights,
            &mut self.partial,
            n,
            ff,
            pairs,
        )?;
        self.mark(stream, "expert down")?;
        model.dec.ffn_out(
            stream,
            &self.partial,
            &self.ffn_inp,
            &layer.ffn_conv,
            &ptrs,
            &mut self.h,
            n,
            topk,
            taps,
            Self::window(self.windows.as_ref(), stream, slot, rows, model.kv_width()).as_ref(),
            rows,
        )?;
        self.mark(stream, "layer tail")?;
        Ok(())
    }
}
