//! Every layer, over whichever rows.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_hip::kernels::gq::{MUSE_HEAD, MuseRows, Span, Spans};
use llmcuda_hip::{Hip, HipBuffer, HipStream};
use llmcuda_model::MuseConfig;

use super::super::{Res, err};
use super::model::MuseModel;
use super::pass::{MusePass, Tap};
use super::weights::{Copied, Input, MMA_MIN_COLUMNS, product};

impl MusePass {
    /// Every layer over `tokens`, a row each, the rows' segments and the
    /// table set: the body of every pass. Leaves the output norm's planes
    /// in `x` for the head.
    ///
    /// Without `logits` no head follows, and the last layer stops once its
    /// keys and values are in the caches: nothing reads the rest of it. A
    /// `tap` is shown every layer's stream, so with one every layer runs
    /// whole.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn layers(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        tokens: &[u32],
        rows: &[(usize, &[f32])],
        segments: usize,
        spans: Spans,
        logits: bool,
        mut tap: Option<Tap<'_>>,
    ) -> Res<()> {
        let n = tokens.len();
        let (hd, q, ffn) = (model.hidden, model.q_heads * MUSE_HEAD, model.ffn);
        let eps = model.muse.rms_eps();
        let post_eps = MuseConfig::POST_NORM_EPS;
        let (gq, k) = (&model.gq, &model.k);
        fn spans_of<'b>(stream: &Arc<HipStream>) -> impl Fn(&'b HipBuffer<f32>) -> Span<'b> {
            move |b| Span::of(b, stream)
        }
        let sp = spans_of(stream);

        model.embed_rows(tokens, &mut self.host_rows)?;
        // An image's rows stand in for its positions' embeddings, and are
        // normed with them (llama.cpp `muse-glimmer.cpp`: the weightless
        // norm follows `build_inp_embd`).
        for &(row, values) in rows {
            if row >= n || values.len() != hd {
                return Err(err("an input row outside the pass or not the hidden width"));
            }
            self.host_rows[row * hd..(row + 1) * hd].copy_from_slice(values);
        }
        self.mark(stream, "between passes", None)?;
        Hip::copy_from_host(stream, &self.host_rows, &mut self.h, 0).map_err(err)?;
        k.norm(stream, sp(&self.h), None, sp(&self.h), n, hd, eps)
            .map_err(err)?;
        k.norm(
            stream,
            sp(&self.h),
            Some(sp(&model.layers[0].attn_norm)),
            sp(&self.x),
            n,
            hd,
            eps,
        )
        .map_err(err)?;
        let rows = MuseRows {
            table: Span::of(&self.table, stream),
            layer: 0,
            max_segments: self.rows,
            seg: Span::of(&self.seg, stream),
            segments,
        };
        k.rope(stream, &rows, n, model.muse.rope_base(), sp(&self.rope))
            .map_err(err)?;
        self.mark(stream, "embedding", None)?;
        let stride = model.qkvg_rows();
        let (q_off, k_off, v_off) = model.qkv_offsets();
        let gate_off = model.gate_offset();
        let last = model.layers.len() - 1;
        let output_read = logits || tap.is_some();
        for (li, layer) in model.layers.iter().enumerate() {
            let caches_only = li == last && !output_read;
            let copy = Span::of(&self.copy, stream);
            // A step's products read their inputs' q8_1, which the kernel
            // an input comes from writes with it: a pass to quantize it is
            // a launch more, and at one row a launch costs its latency.
            let (q8, made) = if n < MMA_MIN_COLUMNS {
                (Some(copy), Copied::Q8)
            } else {
                (None, Copied::Nothing)
            };
            // The four input projections, one copy of their input.
            {
                // The first layer's norm is `norm`'s, which does not.
                let made = if li == 0 { Copied::Nothing } else { made };
                let input = Input::made(sp(&self.x), hd, hd, copy, made);
                let out = sp(&self.qkvg);
                for (w, at) in &layer.inputs {
                    // A gate in a matrix of its own is read by the
                    // attention alone.
                    if caches_only && *at == gate_off {
                        continue;
                    }
                    product(gq, stream, w, &input, n, out.skip::<f32>(*at), stride)?;
                    let name = if *at == gate_off {
                        "attn_gate"
                    } else {
                        "attn_qkv"
                    };
                    self.mark(stream, name, Some(w))?;
                }
            }
            let attn = model.attn(li);
            let rows = MuseRows {
                table: Span::of(&self.table, stream),
                layer: li,
                max_segments: self.rows,
                seg: Span::of(&self.seg, stream),
                segments,
            };
            let rope = model.is_sliding(li).then(|| sp(&self.rope));
            // SAFETY: the table's segments in use are the caches of the
            // states the pass was given, made for this model: a ring on a
            // sliding layer, every position below `max_seq` on a full one,
            // in the format `attn` says; every row's position was checked
            // below its state's `max_seq`.
            unsafe {
                k.qk(
                    stream,
                    sp(&self.qkvg),
                    stride,
                    (q_off, k_off, v_off),
                    sp(&layer.q_norm),
                    sp(&layer.k_norm),
                    Span::of(&self.q16, stream),
                    &rows,
                    n,
                    attn,
                    rope,
                    eps,
                )
            }
            .map_err(err)?;
            self.mark(stream, "qk", None)?;
            if caches_only {
                break;
            }
            // SAFETY: as above, and `qk` has written every row's keys.
            unsafe {
                k.attention(
                    stream,
                    Span::of(&self.q16, stream),
                    &rows,
                    sp(&self.part),
                    sp(&self.qkvg),
                    stride,
                    gate_off,
                    sp(&self.attn),
                    q8,
                    n,
                    attn,
                    spans,
                )
            }
            .map_err(err)?;
            let kind = if model.is_sliding(li) {
                "attention, sliding"
            } else {
                "attention, full"
            };
            self.mark(stream, kind, None)?;
            {
                let input = Input::made(sp(&self.attn), q, q, copy, made);
                product(gq, stream, &layer.o, &input, n, sp(&self.o), hd)?;
                self.mark(stream, "attn_output", Some(&layer.o))?;
            }
            k.post(
                stream,
                sp(&self.h),
                sp(&self.o),
                sp(&layer.post_attn_norm),
                post_eps,
                Some((sp(&layer.ffn_norm), eps)),
                sp(&self.x),
                q8,
                n,
                hd,
            )
            .map_err(err)?;
            self.mark(stream, "post", None)?;
            {
                let input = Input::made(sp(&self.x), hd, hd, copy, made);
                let out = sp(&self.gate_up);
                for (w, at) in &layer.gate_up {
                    product(gq, stream, w, &input, n, out.skip::<f32>(*at), 2 * ffn)?;
                    self.mark(stream, "ffn_gate_up", Some(w))?;
                }
            }
            gq.swiglu_rows(stream, sp(&self.gate_up), ffn, 2 * ffn, n, q8)
                .map_err(err)?;
            self.mark(stream, "swiglu", None)?;
            {
                let input = Input::made(sp(&self.gate_up), 2 * ffn, ffn, copy, made);
                product(gq, stream, &layer.ffn_down, &input, n, sp(&self.o), hd)?;
                self.mark(stream, "ffn_down", Some(&layer.ffn_down))?;
            }
            let next = if li < last {
                &model.layers[li + 1].attn_norm
            } else {
                &model.output_norm
            };
            k.post(
                stream,
                sp(&self.h),
                sp(&self.o),
                sp(&layer.post_ffw_norm),
                post_eps,
                Some((sp(next), eps)),
                sp(&self.x),
                q8,
                n,
                hd,
            )
            .map_err(err)?;
            self.mark(stream, "post", None)?;
            if let Some(tap) = tap.as_mut() {
                tap(li, &self.h)?;
            }
        }
        Ok(())
    }
}
