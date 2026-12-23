//! One layer of a pass.

mod attention;
mod ffn;

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::super::device::{Buffer, Device, Stream};
use super::error::{Res, bad};
use super::model::InklingModel;
use super::pass::{InklingPass, Segment};
use super::weights::{Controller, Layer, Matrix};

/// The sizes and constants one layer's launches take.
struct LayerSizes {
    /// Rows of the pass.
    rows: usize,
    /// Hidden width.
    n: usize,
    /// Elements of a state: `rows * n`.
    plane: usize,
    heads: usize,
    kv_heads: usize,
    /// Of one head.
    dim: usize,
    /// Of a row's keys, and of its values.
    kv: usize,
    /// Relative-position features a head.
    n_rel: usize,
    /// Of every convolution.
    taps: usize,
    /// The norms' epsilon.
    eps: f32,
    /// The logarithmic position scale and its floor, where a layer has one.
    log: Option<(f32, f32)>,
    /// Positions a sliding layer attends, zero for a full one.
    window: usize,
    /// Distances the relative bias tells apart.
    extent: usize,
}

impl LayerSizes {
    fn new(model: &InklingModel, layer: &Layer, rows: usize) -> Self {
        let c = &model.config;
        let kc = &model.k;
        let n = c.hidden_size as usize;
        let kv_heads = c.attention.kv_heads as usize;
        let dim = c.attention.head_dim as usize;
        let (window, extent) = if layer.sliding {
            (kc.sliding_window as usize, kc.sliding_window as usize)
        } else {
            (0, kc.relative_extent as usize)
        };
        Self {
            rows,
            n,
            plane: rows * n,
            heads: c.attention.q_heads as usize,
            kv_heads,
            dim,
            kv: kv_heads * dim,
            n_rel: kc.relative_length as usize,
            taps: kc.conv_taps as usize,
            eps: f32::from_bits(kc.rms_eps_bits),
            log: (!layer.sliding).then(|| {
                (
                    f32::from_bits(kc.log_scale_alpha_bits),
                    kc.log_scale_floor as f32,
                )
            }),
            window,
            extent,
        }
    }
}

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
        let model = &*model;
        let layer = &model.layers[layer_index];
        let sizes = &LayerSizes::new(model, layer, self.rows);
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

        let distinct = self.attention_inputs(stream, model, layer, sizes, looped, *blocks_live)?;
        self.attention_projections(stream, model, layer, sizes, distinct)?;
        self.convolve_keys_and_values(stream, model, layer, sizes, segments, slot)?;
        self.clip_projections(stream, model, layer, sizes, segments)?;
        let fused = model.kernels.fuses_the_bias(sizes.dim, sizes.n_rel);
        if !fused {
            self.fill_bias_table(stream, model, layer, sizes)?;
        }
        self.mark(stream, "conv, clips, bias table")?;
        self.attend(stream, model, layer, sizes, segments, slot, fused)?;
        self.attention_output(stream, model, layer, sizes, segments, slot)?;

        // The first layer of a block starts a new residual stream; the one
        // before it joins the mixed blocks (it is already on the stack).
        if (layer_index as u32).is_multiple_of(model.k.res_block) {
            *blocks_live += 1;
            Device::copy_all(stream, &self.attn_out, &mut self.ffn_inp)?;
        } else {
            model.ops.add(
                stream,
                &self.input,
                &self.attn_out,
                &mut self.ffn_inp,
                sizes.plane,
            )?;
        }
        self.mark(stream, "gate, output projection, conv")?;

        self.ffn_input(stream, model, layer, sizes, looped, *blocks_live)?;
        self.route_experts(stream, model, layer, sizes)?;
        self.run_experts(stream, model, layer, sizes)?;
        self.ffn_output(stream, model, layer, sizes, segments, slot)
    }
}
