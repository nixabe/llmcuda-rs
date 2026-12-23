//! The encoder and the scorer over a staged request.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_cuda::kernels::decision::{Attention as AttnLaunch, Gemm, RowFormat, RowNorm, Scratch};

use super::error::{DecisionHeadError, weights_err};
use super::scorer::DecisionHead;
use super::weights::{DevLayer, DevLinear};
use super::workspace::{meta_global_at, meta_options_at, meta_tokens_at};

impl DecisionHead {
    pub(super) fn split(&self) -> Scratch {
        Scratch {
            ptr: self.ws.split.ptr,
            capacity: self.ws.split_capacity,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        stream: &Arc<CudaStream>,
        x: u64,
        ldx: usize,
        w: &DevLinear,
        y: u64,
        ldy: usize,
        m: usize,
        norm: Option<RowNorm>,
        gelu: bool,
        accumulate: bool,
    ) -> Result<(), DecisionHeadError> {
        let g = Gemm {
            x,
            ldx,
            w: w.w.ptr,
            ldw: w.inp,
            bias: w.b.as_ref().map_or(0, |b| b.ptr),
            y,
            ldy,
            m,
            n: w.out,
            k: w.inp,
            norm,
            gelu,
            accumulate,
        };
        // SAFETY: every pointer is a workspace or weight buffer of this head
        // (or the caller's hidden state, validated against `positions`), each
        // sized at load for the limits `forward` validated against.
        unsafe { self.kernels.gemm(stream, &g, self.split()) }?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        stream: &Arc<CudaStream>,
        q: u64,
        ldq: usize,
        k: u64,
        v: u64,
        ldkv: usize,
        nq: usize,
        nk: usize,
    ) -> Result<(), DecisionHeadError> {
        let a = AttnLaunch {
            q,
            ldq,
            k,
            ldk: ldkv,
            v,
            ldv: ldkv,
            o: self.ws.attn.ptr,
            ldo: self.width,
            nq,
            nk,
            heads: self.heads,
            head_dim: self.width / self.heads,
        };
        let scratch = Scratch {
            ptr: self.ws.attn_part.ptr,
            capacity: self.ws.attn_capacity,
        };
        // SAFETY: as in `gemm`.
        unsafe { self.kernels.attention(stream, &a, scratch) }?;
        Ok(())
    }

    /// LayerNorm statistics of `rows` rows of `x` into `stats`.
    pub(super) fn stats(
        &self,
        stream: &Arc<CudaStream>,
        x: u64,
        rows: usize,
        cols: usize,
        stats: u64,
    ) -> Result<(), DecisionHeadError> {
        // SAFETY: as in `gemm`; no normed output is written.
        unsafe {
            self.kernels
                .layer_norm(stream, x, cols, rows, cols, self.eps, 0, 0, stats, 0, 0)
        }?;
        Ok(())
    }

    /// The feed-forward residual `x += down(gelu(up(LN(x))))` over `rows`.
    fn ffn(
        &self,
        stream: &Arc<CudaStream>,
        layer: &DevLayer,
        x: u64,
        rows: usize,
    ) -> Result<(), DecisionHeadError> {
        let (ws, width) = (&self.ws, self.width);
        self.stats(stream, x, rows, width, ws.rstats.ptr)?;
        let norm = Some(layer.ffn_norm.row(ws.rstats.ptr));
        self.gemm(
            stream,
            x,
            width,
            &layer.ffn_up,
            ws.up.ptr,
            self.ff,
            rows,
            norm,
            true,
            false,
        )?;
        self.gemm(
            stream,
            ws.up.ptr,
            self.ff,
            &layer.ffn_down,
            x,
            width,
            rows,
            None,
            false,
            true,
        )
    }

    /// Queue the whole head. Metadata is already on the device.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run(
        &self,
        stream: &Arc<CudaStream>,
        hidden_ptr: u64,
        table_ptr: u64,
        fmt: RowFormat,
        p: usize,
        nq: usize,
        no: usize,
    ) -> Result<(), DecisionHeadError> {
        let (ws, w) = (&self.ws, &self.weights);
        let (h, width, eps) = (self.hidden, self.width, self.eps);
        let l = self.limits;
        let qspans = ws.meta_ptr;
        let ospans = ws.meta_ptr + 4 * meta_options_at(l) as u64;
        let gspan = ws.meta_ptr + 4 * meta_global_at(l) as u64;
        let tokens = ws.meta_ptr + 4 * meta_tokens_at(l) as u64;
        let k = &self.kernels;

        // The hidden-state LayerNorm, as row statistics only.
        self.stats(stream, hidden_ptr, p, h, ws.hstats.ptr)?;
        let hn = w.hidden_norm.row(ws.hstats.ptr);
        // memory = proj_memory(LN(hidden)), every position.
        self.gemm(
            stream,
            hidden_ptr,
            h,
            &w.proj_memory,
            ws.memory.ptr,
            width,
            p,
            Some(hn),
            false,
            false,
        )?;
        // Span means of LN(hidden), the normed last position, and the
        // options' output-embedding means.
        // SAFETY: spans were validated against `p`, token ids against the
        // table's row count, and every output buffer is sized by the limits.
        unsafe {
            k.span_mean(stream, hidden_ptr, h, h, hn, qspans, 3, nq, ws.qmean.ptr, h)?;
            k.span_mean(
                stream,
                hidden_ptr,
                h,
                h,
                hn,
                ospans,
                3,
                no,
                ws.optin.ptr,
                2 * h,
            )?;
            k.span_mean(stream, hidden_ptr, h, h, hn, gspan, 2, 1, ws.global.ptr, h)?;
            k.lexical(
                stream,
                table_ptr,
                fmt,
                h,
                tokens,
                ospans,
                3,
                no,
                ws.optin.ptr + 4 * h as u64,
                2 * h,
            )?;
        }
        // One query per option: context and lexical projections in one GEMM,
        // plus its question's projection.
        self.gemm(
            stream,
            ws.qmean.ptr,
            h,
            &w.proj_questions,
            ws.qproj.ptr,
            2 * width,
            nq,
            None,
            false,
            false,
        )?;
        self.gemm(
            stream,
            ws.optin.ptr,
            2 * h,
            &w.proj_options,
            ws.opts.ptr,
            width,
            no,
            None,
            false,
            false,
        )?;
        // SAFETY: owners were validated `< nq`.
        unsafe {
            k.add_owner_rows(
                stream,
                ws.opts.ptr,
                width,
                ws.qproj.ptr + 4 * width as u64,
                2 * width,
                ospans,
                3,
                no,
                width,
            )?;
        }
        self.gemm(
            stream,
            ws.global.ptr,
            h,
            &w.proj_global,
            ws.gproj.ptr,
            width,
            1,
            None,
            false,
            false,
        )?;

        let kv_v = ws.kv.ptr + 4 * width as u64;
        // The options read the prompt.
        if self.routing_layers > 0 {
            self.stats(stream, ws.memory.ptr, p, width, ws.mstats.ptr)?;
        }
        for layer in &w.layers[..self.routing_layers] {
            let kv_norm = layer
                .cross_norm_kv
                .as_ref()
                .ok_or_else(|| weights_err("routing layer without a memory norm"))?;
            self.gemm(
                stream,
                ws.memory.ptr,
                width,
                &layer.cross_kv,
                ws.kv.ptr,
                2 * width,
                p,
                Some(kv_norm.row(ws.mstats.ptr)),
                false,
                false,
            )?;
            self.stats(stream, ws.opts.ptr, no, width, ws.rstats.ptr)?;
            self.gemm(
                stream,
                ws.opts.ptr,
                width,
                &layer.cross_q,
                ws.qbuf.ptr,
                width,
                no,
                Some(layer.cross_norm.row(ws.rstats.ptr)),
                false,
                false,
            )?;
            self.attend(
                stream,
                ws.qbuf.ptr,
                width,
                ws.kv.ptr,
                kv_v,
                2 * width,
                no,
                p,
            )?;
            self.gemm(
                stream,
                ws.attn.ptr,
                width,
                &layer.cross_o,
                ws.opts.ptr,
                width,
                no,
                None,
                false,
                true,
            )?;
            self.ffn(stream, layer, ws.opts.ptr, no)?;
        }

        // One vector per question: its text, a summary of its options, the
        // end of the prompt and its type.
        // SAFETY: owners `< nq`, types `< 3`, buffers sized by the limits.
        unsafe {
            k.question_fields(
                stream,
                ws.opts.ptr,
                width,
                no,
                ospans,
                3,
                ws.qproj.ptr,
                2 * width,
                ws.gproj.ptr,
                w.type_embd.ptr,
                qspans,
                3,
                nq,
                (w.option_summary_norm.w.ptr, w.option_summary_norm.b.ptr),
                eps,
                ws.weights.ptr,
                ws.fields.ptr,
                width,
                width,
            )?;
        }

        // The questions read each other and the prompt.
        for layer in &w.layers[self.routing_layers..] {
            let sa = layer
                .self_attn
                .as_ref()
                .ok_or_else(|| weights_err("joint layer without self-attention"))?;
            self.stats(stream, ws.fields.ptr, nq, width, ws.rstats.ptr)?;
            self.gemm(
                stream,
                ws.fields.ptr,
                width,
                &sa.qkv,
                ws.qbuf.ptr,
                3 * width,
                nq,
                Some(sa.norm.row(ws.rstats.ptr)),
                false,
                false,
            )?;
            self.attend(
                stream,
                ws.qbuf.ptr,
                3 * width,
                ws.qbuf.ptr + 4 * width as u64,
                ws.qbuf.ptr + 8 * width as u64,
                3 * width,
                nq,
                nq,
            )?;
            self.gemm(
                stream,
                ws.attn.ptr,
                width,
                &sa.o,
                ws.fields.ptr,
                width,
                nq,
                None,
                false,
                true,
            )?;
            self.stats(stream, ws.fields.ptr, nq, width, ws.rstats.ptr)?;
            self.gemm(
                stream,
                ws.fields.ptr,
                width,
                &layer.cross_q,
                ws.qbuf.ptr,
                width,
                nq,
                Some(layer.cross_norm.row(ws.rstats.ptr)),
                false,
                false,
            )?;
            self.gemm(
                stream,
                ws.memory.ptr,
                width,
                &layer.cross_kv,
                ws.kv.ptr,
                2 * width,
                p,
                None,
                false,
                false,
            )?;
            self.attend(
                stream,
                ws.qbuf.ptr,
                width,
                ws.kv.ptr,
                kv_v,
                2 * width,
                nq,
                p,
            )?;
            self.gemm(
                stream,
                ws.attn.ptr,
                width,
                &layer.cross_o,
                ws.fields.ptr,
                width,
                nq,
                None,
                false,
                true,
            )?;
            self.ffn(stream, layer, ws.fields.ptr, nq)?;
        }

        // Final norms, the scorer's features, prior and cosine, the scorer.
        // SAFETY: as above.
        unsafe {
            k.layer_norm(
                stream,
                ws.fields.ptr,
                width,
                nq,
                width,
                eps,
                w.field_norm.w.ptr,
                w.field_norm.b.ptr,
                0,
                ws.fieldn.ptr,
                width,
            )?;
            k.layer_norm(
                stream,
                ws.opts.ptr,
                width,
                no,
                width,
                eps,
                w.option_norm.w.ptr,
                w.option_norm.b.ptr,
                0,
                ws.optn.ptr,
                width,
            )?;
            k.features(
                stream,
                ws.fieldn.ptr,
                width,
                ws.optn.ptr,
                width,
                ospans,
                3,
                no,
                ws.qmean.ptr,
                h,
                ws.global.ptr,
                ws.optin.ptr + 4 * h as u64,
                2 * h,
                h,
                width,
                ws.up.ptr,
                4 * width,
                ws.aux.ptr,
            )?;
        }
        self.gemm(
            stream,
            ws.up.ptr,
            4 * width,
            &w.scorer,
            ws.scorer_h.ptr,
            width,
            no,
            None,
            true,
            false,
        )?;
        // SAFETY: as above.
        unsafe {
            k.final_scores(
                stream,
                ws.scorer_h.ptr,
                width,
                no,
                width,
                w.scorer_out.ptr,
                w.scorer_out_bias,
                ws.aux.ptr,
                w.scales,
                ws.scores_ptr,
            )?;
        }
        Ok(())
    }
}
