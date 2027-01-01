//! Steps of several sequences, and drafted windows, as rows of one pass.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::muse::{Gate, HEAD_DIM, decode_splits};
use llmcuda_model::MuseConfig;
use smallvec::SmallVec;

use super::super::{Res, err};
use super::model::MuseModel;
use super::pass::{MAX_BATCHED_DECODES, MAX_VERIFY_ROWS, MusePass, Tap};
use super::state::MuseState;
use super::weights::Product;

impl MusePass {
    /// One decode step: `tokens[i]` is the next token of `states[i]`, each
    /// a different sequence. Leaves a row of logits a sequence.
    pub fn decode(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        states: &mut [&mut MuseState],
        tokens: &[u32],
    ) -> Res<()> {
        self.decode_tapped(stream, model, states, tokens, None)
    }

    /// [`Self::decode`], with `tap`, if given, shown the residual stream
    /// after each layer, a row a sequence: what keeps the drafters'
    /// contexts of sequences that step together without drafting.
    pub fn decode_tapped(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        states: &mut [&mut MuseState],
        tokens: &[u32],
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.begin(model)?;
        let m = tokens.len();
        if m == 0 || m != states.len() || m > MAX_BATCHED_DECODES {
            return Err(err(format!(
                "a decode step of {m} tokens for {} sequences",
                states.len()
            )));
        }
        let mut positions = [0usize; MAX_BATCHED_DECODES];
        for (s, at) in states.iter().zip(&mut positions) {
            if s.position >= s.max_seq {
                return Err(err("a sequence at its last position"));
            }
            *at = s.position;
        }
        {
            let view: SmallVec<[&MuseState; MAX_BATCHED_DECODES]> =
                states.iter().map(|s| &**s).collect();
            self.table(stream, model, &view)?;
        }
        self.rows(stream, model, tokens, &positions[..m], tap, Product::Gemv)?;
        for s in states.iter_mut() {
            s.advance(1);
        }
        self.head(stream, model, m, Product::Gemv)
    }

    /// `tokens` at `state`'s next positions, a row each, by the decode
    /// step's arithmetic: every row's logits, scaled and capped, are the
    /// bits a decode step at its position gives — the verify pass of a
    /// speculative step, whose rows are a sequence's token and the drafts
    /// after it. At most [`MAX_BATCHED_DECODES`] rows.
    ///
    /// The state advances past every row; a caller that keeps fewer takes
    /// it back with [`MuseState::rewind_in_place`], which the rows written
    /// past the kept ones are inside the rings' slack for. `tap`, if given,
    /// sees the residual stream after each layer, a row a token.
    pub fn verify(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.begin(model)?;
        let m = tokens.len();
        if m == 0 || m > MAX_BATCHED_DECODES {
            return Err(err(format!(
                "a verify pass of {m} rows; at most {MAX_BATCHED_DECODES}"
            )));
        }
        if state.position + m > state.max_seq {
            return Err(err(format!(
                "{} positions past a sequence of {}",
                state.position + m,
                state.max_seq
            )));
        }
        let mut positions = [0usize; MAX_BATCHED_DECODES];
        for (i, at) in positions.iter_mut().enumerate().take(m) {
            *at = state.position + i;
        }
        // Every row reads and writes the one sequence's caches; a row's
        // keys are written, every row's, before any row's attention reads.
        {
            let view: SmallVec<[&MuseState; MAX_BATCHED_DECODES]> =
                (0..m).map(|_| &*state).collect();
            self.table(stream, model, &view)?;
        }
        self.rows(stream, model, tokens, &positions[..m], tap, Product::Gemv)?;
        state.advance(m);
        self.head(stream, model, m, Product::Gemv)
    }

    /// Several sequences' rows in one pass on the integer tensor cores:
    /// `counts[i]` of `tokens`, in order, at `states[i]`'s next positions —
    /// the verify pass of several sequences' drafts at once. A row's
    /// logits, scaled and capped, are the bits a pass of this kind gives at
    /// its position whatever rows are beside it, and the keys it leaves are
    /// too; they are not the decode step's ([`Self::verify`]), whose
    /// products sum in another order. At most the pass's rows
    /// ([`Self::with_rows`]).
    ///
    /// Every state advances past its rows, and a caller that keeps fewer
    /// takes them back with [`MuseState::rewind_in_place`]. `tap`, if
    /// given, sees the residual stream after each layer, a row a token.
    pub fn verify_many(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        states: &mut [&mut MuseState],
        tokens: &[u32],
        counts: &[usize],
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.begin(model)?;
        let m = tokens.len();
        if m == 0
            || m > self.rows
            || counts.len() != states.len()
            || counts.contains(&0)
            || counts.iter().sum::<usize>() != m
        {
            return Err(err(format!(
                "a verify pass of {m} rows in {} runs of {counts:?}; at most {}",
                states.len(),
                self.rows
            )));
        }
        let mut positions = [0usize; MAX_VERIFY_ROWS];
        let mut row = 0;
        for (s, &c) in states.iter().zip(counts) {
            if s.position + c > s.max_seq {
                return Err(err(format!(
                    "{} positions past a sequence of {}",
                    s.position + c,
                    s.max_seq
                )));
            }
            for j in 0..c {
                positions[row] = s.position + j;
                row += 1;
            }
        }
        // A segment a row, each its sequence's caches; every row's keys are
        // written before any row's attention reads.
        {
            let view: SmallVec<[&MuseState; MAX_VERIFY_ROWS]> = states
                .iter()
                .zip(counts)
                .flat_map(|(s, &c)| std::iter::repeat_n(&**s, c))
                .collect();
            self.table(stream, model, &view)?;
        }
        self.rows(stream, model, tokens, &positions[..m], tap, Product::Mma)?;
        for (s, &c) in states.iter_mut().zip(counts) {
            s.advance(c);
        }
        self.head(stream, model, m, Product::Mma)
    }

    /// The layers over `tokens`, row `i` at `positions[i]` of the caches
    /// the table's segment `i` names, contracted on `product`: the decode
    /// step's body. Leaves the output norm's planes for the head.
    pub(super) fn rows(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        tokens: &[u32],
        positions: &[usize],
        mut tap: Option<Tap<'_>>,
        product: Product,
    ) -> Res<()> {
        let m = tokens.len();
        let most = match product {
            Product::Gemv => MAX_BATCHED_DECODES,
            Product::Mma => MAX_VERIFY_ROWS,
        };
        if m == 0 || m > most.min(self.rows) || positions.len() != m {
            return Err(err(format!(
                "{m} rows in a pass of {}",
                most.min(self.rows)
            )));
        }
        // Of every row, for the deepest is not always the one cut the finest.
        let splits = positions.iter().map(|&p| decode_splits(p + 1)).max();
        if splits.unwrap_or(1) > self.attn_splits {
            return Err(err("a sequence deeper than the pass was reserved for"));
        }
        let mut ids = [0i32; MAX_VERIFY_ROWS];
        let mut at = [0i32; MAX_VERIFY_ROWS];
        for (i, (&t, &p)) in tokens.iter().zip(positions).enumerate() {
            ids[i] = t as i32;
            at[i] = p as i32;
        }
        Cuda::copy_from_host(stream, &ids[..m], &mut self.tokens, 0).map_err(err)?;
        self.host_seg.clear();
        for (i, &p) in at[..m].iter().enumerate() {
            self.host_seg.extend([i as i32, p]);
        }
        Cuda::copy_from_host(stream, &self.host_seg, &mut self.seg, 0).map_err(err)?;
        Cuda::copy_from_host(stream, &at[..m], &mut self.positions, 0).map_err(err)?;

        let k = &model.kernels;
        let (hd, q, ffn) = (model.hidden, model.q_heads * HEAD_DIM, model.ffn);
        let eps = model.muse.rms_eps();
        let post_eps = MuseConfig::POST_NORM_EPS;
        let segments = self.rows;
        k.embed(stream, &model.embed, &self.tokens, &mut self.h, m, hd, eps)
            .map_err(err)?;
        k.norm(
            stream,
            &self.h,
            &model.layers[0].attn_norm,
            None,
            Some(&mut self.x32),
            m,
            hd,
            eps,
        )
        .map_err(err)?;
        k.quantize(stream, &self.x32, &mut self.act, m, hd)
            .map_err(err)?;
        let last_layer = model.layers.len() - 1;
        for (li, layer) in model.layers.iter().enumerate() {
            product.run(
                k,
                stream,
                &layer.qkvg,
                &self.act,
                &mut self.qkv,
                m,
                model.qkvg_rows(),
                hd,
            )?;
            // SAFETY: segment `i` of the table is the caches row `i` reads,
            // and `positions[i]` is below their `max_seq`, as the callers
            // checked.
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
                    m,
                    m,
                    model.qk_shape(li),
                )
            }
            .map_err(err)?;
            let shape = model.attn_shape(li);
            let visible = |p: usize| {
                if shape.window > 0 {
                    (p + 1).min(shape.window)
                } else {
                    p + 1
                }
            };
            let max_splits = positions
                .iter()
                .map(|&p| decode_splits(visible(p)))
                .max()
                .unwrap_or(1);
            // SAFETY: as above; `positions` holds the positions `max_splits`
            // was computed from.
            unsafe {
                k.attn_decode(
                    stream,
                    &self.q16,
                    &self.table,
                    li,
                    segments,
                    &self.positions,
                    &mut self.attn_ws,
                    max_splits,
                    Some(Gate {
                        buf: &self.qkv,
                        stride: model.qkvg_rows(),
                        offset: model.gate_offset(),
                    }),
                    None,
                    None,
                    Some(&mut self.act),
                    m,
                    shape,
                )
            }
            .map_err(err)?;
            product.run(k, stream, &layer.o, &self.act, &mut self.o, m, hd, q)?;
            k.post(
                stream,
                &mut self.h,
                &self.o,
                &layer.post_attn_norm,
                post_eps,
                Some((&layer.ffn_norm, eps)),
                None,
                Some(&mut self.x32),
                m,
                hd,
            )
            .map_err(err)?;
            k.quantize(stream, &self.x32, &mut self.act, m, hd)
                .map_err(err)?;
            product.run(
                k,
                stream,
                &layer.gate_up,
                &self.act,
                &mut self.gu,
                m,
                2 * ffn,
                hd,
            )?;
            k.swiglu(stream, &self.gu, None, None, Some(&mut self.act), m, ffn)
                .map_err(err)?;
            product.run(k, stream, &layer.down, &self.act, &mut self.o, m, hd, ffn)?;
            let next = if li < last_layer {
                &model.layers[li + 1].attn_norm
            } else {
                &model.output_norm
            };
            k.post(
                stream,
                &mut self.h,
                &self.o,
                &layer.post_ffw_norm,
                post_eps,
                Some((next, eps)),
                None,
                Some(&mut self.x32),
                m,
                hd,
            )
            .map_err(err)?;
            k.quantize(stream, &self.x32, &mut self.act, m, hd)
                .map_err(err)?;
            if let Some(tap) = tap.as_mut() {
                tap(li, &self.h)?;
            }
        }
        Ok(())
    }
}
