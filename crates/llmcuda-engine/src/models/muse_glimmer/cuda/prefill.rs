//! A piece of one prompt.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::muse::{Gate, HEAD_DIM};
use llmcuda_model::MuseConfig;

use super::super::{Res, err};
use super::model::MuseModel;
use super::pass::{EmbedRows, MusePass, Tap};
use super::state::MuseState;
use super::weights::{Product, project};

impl MusePass {
    /// Run `tokens` through `state` as one prefill piece; with `logits`, the
    /// last row's logits into [`Self::logits`]. Without, as for every piece
    /// of a prompt but its last, the state is left the same and the last
    /// layer is run only as far as its caches. `tap`, if given, sees the
    /// residual stream after each layer, the last among them.
    pub fn prefill(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        logits: bool,
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.prefill_with_rows(stream, model, state, tokens, &[], logits, tap)
    }

    /// [`Self::prefill`] with some rows' embeddings given rather than
    /// looked up: see [`EmbedRows`]. Those rows' tokens are still read, and
    /// must be inside the vocabulary.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_with_rows(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        given: &[EmbedRows<'_>],
        logits: bool,
        mut tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.begin(model)?;
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        if n > self.width {
            return Err(err(format!(
                "a piece of {n} rows in a pass of {}",
                self.width
            )));
        }
        if state.position + n > state.max_seq {
            return Err(err(format!(
                "{} positions past a sequence of {}",
                state.position + n,
                state.max_seq
            )));
        }
        let first = state.position;
        self.host_tokens.clear();
        self.host_tokens.extend(tokens.iter().map(|&t| t as i32));
        Cuda::copy_from_host(stream, &self.host_tokens, &mut self.tokens, 0).map_err(err)?;
        self.table(stream, model, &[&*state])?;
        self.host_seg.clear();
        self.host_seg.extend([0, first as i32]);
        Cuda::copy_from_host(stream, &self.host_seg, &mut self.seg, 0).map_err(err)?;

        let k = &model.kernels;
        let (hd, q, ffn) = (model.hidden, model.q_heads * HEAD_DIM, model.ffn);
        let eps = model.muse.rms_eps();
        let post_eps = MuseConfig::POST_NORM_EPS;
        let segments = self.rows;
        k.embed(stream, &model.embed, &self.tokens, &mut self.h, n, hd, eps)
            .map_err(err)?;
        for rows in given {
            if rows.row + rows.count > n || (rows.src_row + rows.count) * hd > rows.src.len() {
                return Err(err(format!(
                    "given rows {}..{} of a piece of {n}, from row {} of {}",
                    rows.row,
                    rows.row + rows.count,
                    rows.src_row,
                    rows.src.len() / hd
                )));
            }
            // SAFETY: both views lie inside their buffers, checked above,
            // and are used only by the launch below, ordered on `stream`
            // while both buffers are borrowed.
            let (src, mut dst) = unsafe {
                (
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        rows.src,
                        rows.src_row * hd,
                        rows.count * hd,
                    ),
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &self.h,
                        rows.row * hd,
                        rows.count * hd,
                    ),
                )
            };
            k.norm(
                stream,
                &src,
                &self.ones,
                None,
                Some(&mut dst),
                rows.count,
                hd,
                eps,
            )
            .map_err(err)?;
        }
        k.norm(
            stream,
            &self.h,
            &model.layers[0].attn_norm,
            Some(&mut self.x16),
            None,
            n,
            hd,
            eps,
        )
        .map_err(err)?;
        let last_layer = model.layers.len() - 1;
        let output_read = logits || tap.is_some();
        for (li, layer) in model.layers.iter().enumerate() {
            let hg = &model.hgemm;
            project(
                stream,
                hg,
                k,
                &mut self.lib,
                &mut self.hg_ws,
                (&layer.qkvg, 1),
                &self.x16,
                &mut self.qkv,
                n,
                model.qkvg_rows(),
                hd,
            )?;
            // SAFETY: the table's segment 0 is `state`'s caches, made for
            // `max_seq` positions (linear) or the ring, and every position
            // here is below `max_seq`, checked above.
            unsafe {
                k.qk(
                    stream,
                    &self.qkv,
                    model.layout(),
                    &layer.q_norm,
                    &layer.k_norm,
                    &mut self.q16,
                    &self.table,
                    li,
                    segments,
                    &self.seg,
                    1,
                    n,
                    model.qk_shape(li),
                )
            }
            .map_err(err)?;
            // The queries and the gate were projected with the keys and
            // values: a part of the matrix is another shape to the library,
            // which would sum it in another order.
            if li == last_layer && !output_read {
                break;
            }
            let (kc, vc) = &state.caches[li];
            let (ka, va) = (Cuda::address(kc, stream), Cuda::address(vc, stream));
            let shape = model.attn_shape(li);
            let runs = k.prefill_runs(n, first, shape);
            // SAFETY: `kc`/`vc` are this layer's caches, holding every
            // position up to `first + n - 1` the window reaches.
            unsafe {
                k.attn_prefill(
                    stream,
                    &self.q16,
                    ka,
                    va,
                    Some(Gate {
                        buf: &self.qkv,
                        stride: model.qkvg_rows(),
                        offset: model.gate_offset(),
                    }),
                    Some(&mut self.a16),
                    None,
                    (runs > 1).then_some((&mut self.attn_runs, runs)),
                    n,
                    first,
                    shape,
                )
            }
            .map_err(err)?;
            project(
                stream,
                hg,
                k,
                &mut self.lib,
                &mut self.hg_ws,
                (&layer.o, 1),
                &self.a16,
                &mut self.o,
                n,
                hd,
                q,
            )?;
            k.post(
                stream,
                &mut self.h,
                &self.o,
                &layer.post_attn_norm,
                post_eps,
                Some((&layer.ffn_norm, eps)),
                Some(&mut self.x16),
                None,
                n,
                hd,
            )
            .map_err(err)?;
            project(
                stream,
                hg,
                k,
                &mut self.lib,
                &mut self.hg_ws,
                (&layer.gate_up, 2),
                &self.x16,
                &mut self.gu,
                n,
                2 * ffn,
                hd,
            )?;
            k.swiglu(stream, &self.gu, Some(&mut self.act16), None, None, n, ffn)
                .map_err(err)?;
            project(
                stream,
                hg,
                k,
                &mut self.lib,
                &mut self.hg_ws,
                (&layer.down, 1),
                &self.act16,
                &mut self.o,
                n,
                hd,
                ffn,
            )?;
            if li < last_layer {
                k.post(
                    stream,
                    &mut self.h,
                    &self.o,
                    &layer.post_ffw_norm,
                    post_eps,
                    Some((&model.layers[li + 1].attn_norm, eps)),
                    Some(&mut self.x16),
                    None,
                    n,
                    hd,
                )
                .map_err(err)?;
            } else {
                // The output norm, fp32, into the projection's scratch.
                k.post(
                    stream,
                    &mut self.h,
                    &self.o,
                    &layer.post_ffw_norm,
                    post_eps,
                    Some((&model.output_norm, eps)),
                    None,
                    Some(&mut self.qkv),
                    n,
                    hd,
                )
                .map_err(err)?;
            }
            if let Some(tap) = tap.as_mut() {
                tap(li, &self.h)?;
            }
        }
        state.advance(n);
        if logits {
            Cuda::copy(stream, &self.qkv, (n - 1) * hd, &mut self.x32, 0, hd).map_err(err)?;
            model
                .kernels
                .quantize(stream, &self.x32, &mut self.act, 1, hd)
                .map_err(err)?;
            self.head(stream, model, 1, Product::Gemv)?;
        }
        Ok(())
    }
}
