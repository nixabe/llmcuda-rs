//! One sequence's rows through every layer.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::lm_head::HeadTensor;
use llmcuda_cuda::kernels::qwen4_attn;
use llmcuda_gguf::GgmlType;
use llmcuda_model::config::LayerKind;

use super::super::left::Left;
use super::super::{Qwen4Error, err, recent};
use super::model::Qwen4Model;
use super::pass::{BlockOut, NO_LAYER, Qwen4Pass, Waypoint};
use super::state::Qwen4State;
use super::streams::Reader;
use super::widths::MIN_PARTIAL_ROWS;
use crate::models::qwen35moe::block::attention::{BatchRead, MaskedRead, RopeSource, SparseRead};

/// Which rows' logits a run leaves, and whether its tokens are kept.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Logits {
    /// None, of tokens that are the sequence's for good: the head is not
    /// run, nor of the last layer anything but what the sequence keeps.
    Nothing,
    /// The last row's, in [`Qwen4Pass::logits`], of tokens that are the
    /// sequence's for good.
    Last,
    /// Every row's, in [`Qwen4Pass::row_logits`], of a window whose tokens
    /// may not all be kept ([`Qwen4Pass::run_rows`]).
    EveryRow,
}

impl Qwen4Pass {
    /// The body of every run but a batched step's. Tokens that are the
    /// sequence's for good ([`Logits`]) are given to its MTP block too.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_inner(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        tokens: &[u32],
        on: Waypoint<'_>,
        fused: bool,
        logits: Logits,
    ) -> Result<(), Qwen4Error> {
        self.left = Left::Nothing;
        let t = tokens.len();
        if !self.takes(t) {
            return Err(err(format!(
                "this pass runs {} positions{}, got {t}",
                self.tokens,
                if self.tokens >= MIN_PARTIAL_ROWS {
                    format!(" or any count from {MIN_PARTIAL_ROWS}")
                } else {
                    String::new()
                },
            )));
        }
        self.rows = t;
        if state.position + t > state.max_seq {
            return Err(err(format!(
                "position {} plus {t} exceeds the sequence's {} positions",
                state.position, state.max_seq
            )));
        }
        let config = &model.config;
        let g = model.streams;
        let n = g.hidden;
        let vocab = config.vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&id| id >= vocab) {
            return Err(err(format!("token {bad} is outside the vocabulary")));
        }

        // --- inputs -------------------------------------------------------
        let ids = &mut self.host.ids;
        ids.clear();
        ids.extend(tokens.iter().map(|&id| id as i32));
        Cuda::copy_from_host(stream, ids, &mut self.d_tokens, 0).map_err(err)?;
        let pos = state.position as i32;
        Cuda::copy_from_host(stream, &[pos, pos], &mut state.d_position, 0).map_err(err)?;

        self.embed(stream, model)?;
        if let Some(images) = state.images.as_mut() {
            images.place(stream, state.position, t, model.indexer.block)?;
            images.inject(stream, &mut self.embedding, state.position, t, n)?;
        }
        on("model.input_embed", NO_LAYER, &self.embedding);
        // The residual starts as `streams` copies of the embedding: a combine
        // of the embedding into zeros at weight `2 * sigmoid(0) = 1`.
        Cuda::copy_all(stream, &self.zero_wide, &mut self.residual).map_err(err)?;
        self.combine(stream, g, BlockOut::Embedding, fused)?;

        // The mixer blocks take their row count from their input's length:
        // hand them the run's rows of the two buffers they read and write.
        // SAFETY: both views are prefixes of buffers this pass owns, are
        // never freed (`ManuallyDrop`), and do not outlive this call; no
        // other alias of `discard` is used while the view is, and `mixed` is
        // written only between the blocks' reads of its view.
        let mixed =
            unsafe { crate::device::cuda::viewslice::subslice(stream, &self.mixed, 0, t * n) };
        let mut discard =
            unsafe { crate::device::cuda::viewslice::subslice(stream, &self.discard, 0, t * n) };

        // --- the layers ---------------------------------------------------
        // The residual the last layer leaves is the head's, and a live MTP
        // block's, which is given it for every row. With neither to read it
        // an attention layer there is run for its caches alone. (A Gated
        // DeltaNet layer would run whole: its state comes out of the scan
        // its output does.)
        let catches_up = logits != Logits::EveryRow && state.mtp_live();
        let output_read = logits != Logits::Nothing || catches_up;
        let (mut gdn_slot, mut attn_slot) = (0usize, 0usize);
        for layer in 0..config.num_layers {
            let l = layer as usize;
            if let Some(e) = model.engram.as_ref().filter(|e| e.config.layer == layer) {
                self.settle(stream, g)?;
                self.engram(stream, model, e, state, tokens, l, on)?;
            }

            // 1. the token mixer, from the mixed streams.
            let kind = config.layer_kind(layer);
            let reader = match kind {
                LayerKind::GatedDeltaNet => Reader::Gdn,
                LayerKind::GatedAttention => Reader::Attention,
            };
            self.mix(stream, model, &model.mixers[l][0], l, on, fused, reader)?;
            match kind {
                LayerKind::GatedDeltaNet => {
                    self.gdn
                        .forward(
                            stream,
                            &model.gdn[gdn_slot],
                            model.gdn_int8[gdn_slot].as_ref(),
                            &mut state.gdn[gdn_slot],
                            &mixed,
                            &mut discard,
                        )
                        .map_err(err)?;
                    let out = self.gdn.projected().expect("the forward just ran");
                    on("linear_attn_out", l, out);
                    self.combine(stream, g, BlockOut::Gdn, fused)?;
                    gdn_slot += 1;
                }
                LayerKind::GatedAttention if !output_read && layer + 1 == config.num_layers => {
                    self.attention_keys(stream, model, state, attn_slot, l, &mixed)?;
                    break;
                }
                LayerKind::GatedAttention => {
                    self.attention_layer(
                        stream,
                        model,
                        state,
                        attn_slot,
                        l,
                        &mixed,
                        &mut discard,
                        on,
                        fused,
                    )?;
                    attn_slot += 1;
                }
            }
            on("hc_combine", l, &self.residual);

            // 2. the feed-forward.
            self.feed_forward(stream, model, l, on, fused)?;
        }

        // --- the head -----------------------------------------------------
        if logits == Logits::Nothing {
            // The MTP block reads the residual as the head's mixer leaves
            // it: that mixer's first launch adds the last block's output,
            // and how it rounds the sum is that launch's to say. Nothing
            // else reads it.
            if catches_up {
                self.normalize_streams(stream, model, &model.head_mixer)?;
            }
            self.pending = None;
        } else {
            let mixer = &model.head_mixer;
            self.mix(stream, model, mixer, NO_LAYER, on, fused, Reader::Head)?;
            Cuda::copy(stream, &self.mixed, 0, &mut self.final_hidden, 0, t * n).map_err(err)?;
            on("result_norm", NO_LAYER, &self.final_hidden);
        }
        let head = HeadTensor {
            bytes: &model.lm_head,
            format: model.lm_head_format,
        };
        match logits {
            Logits::Nothing => {}
            Logits::Last => {
                let last = (t - 1) * n;
                Cuda::copy(stream, &self.mixed, last, &mut self.last_hidden, 0, n).map_err(err)?;
                self.lm_head
                    .forward(stream, head, &self.last_hidden, 1, &mut self.logits)
                    .map_err(err)?;
            }
            Logits::EveryRow => {
                let rows = self
                    .batch
                    .as_mut()
                    .ok_or_else(|| err("a window's head over every row is made by run_rows"))?;
                rows.lm_head
                    .forward(stream, head, &self.mixed, t, &mut rows.logits)
                    .map_err(err)?;
            }
        }

        // --- the MTP block, given what the trunk has just kept -------------
        if catches_up {
            self.mtp_catch_up(stream, model, state)?;
        }

        // --- commit -------------------------------------------------------
        state.position += t;
        recent::advance(&mut state.recent, tokens, model.window());
        self.left = match logits {
            Logits::Nothing => Left::Nothing,
            Logits::Last => Left::Last,
            Logits::EveryRow => Left::Rows(t),
        };
        Ok(())
    }

    /// An attention layer's token mixer, from `mixed` — the run's rows of
    /// `self.mixed` — into the residual: the indexer, the attention over
    /// the cache in `slot` dense or sparse, and the combine. `discard` is
    /// the run's rows of `self.discard`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_layer(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        slot: usize,
        l: usize,
        mixed: &CudaSlice<f32>,
        discard: &mut CudaSlice<f32>,
        on: Waypoint<'_>,
        defer: bool,
    ) -> Result<(), Qwen4Error> {
        let sparse = self.index(stream, model, state, slot, l, on, true)?;
        if sparse {
            self.attention[slot]
                .forward_sparse(
                    stream,
                    &mut self.attn_scratch,
                    mixed,
                    &mut state.kv[slot],
                    state.position,
                    &state.slot_view,
                    match &state.images {
                        Some(images) => RopeSource::PerToken(&images.d_rows),
                        None => RopeSource::Scalar(&state.rope_view),
                    },
                    discard,
                    SparseRead {
                        kernels: &self.q4,
                        indexer: model.indexer,
                        blocks: &self.index_blocks,
                        last_row: &self.index_last,
                        keys: &mut self.gathered.k,
                        values: &mut self.gathered.v,
                        masked: match &self.masked {
                            Some(kernels) => Some(MaskedRead {
                                kernels,
                                mask: &mut self.index_mask,
                                words: self.mask_words,
                                walk: self.mask_walk,
                            }),
                            None => None,
                        },
                        read: match self.read.as_mut() {
                            Some((partials, shape)) if self.rows < qwen4_attn::MIN_ROWS => {
                                Some(BatchRead {
                                    kernels: &self.select,
                                    shape,
                                    partials,
                                })
                            }
                            _ => None,
                        },
                    },
                )
                .map_err(err)?;
        } else {
            self.attention[slot]
                .forward(
                    stream,
                    &mut self.attn_scratch,
                    mixed,
                    &mut state.kv[slot],
                    state.position,
                    &state.slot_view,
                    match &state.images {
                        Some(images) => RopeSource::PerToken(&images.d_rows),
                        None => RopeSource::Scalar(&state.rope_view),
                    },
                    discard,
                )
                .map_err(err)?;
        }
        let out = self.attn_scratch.projected();
        on("attn_output", l, out);
        self.combine(stream, model.streams, BlockOut::Attention, defer)
    }

    /// What [`Self::attention_layer`] leaves in the sequence's caches, and
    /// nothing else: the rows' indexer keys folded into the layer's block
    /// keys, and their keys and values appended to the cache in `slot`. No
    /// block is selected, nothing is read back and the residual is not
    /// written.
    pub(super) fn attention_keys(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        slot: usize,
        l: usize,
        mixed: &CudaSlice<f32>,
    ) -> Result<(), Qwen4Error> {
        self.index(stream, model, state, slot, l, &mut |_, _, _| {}, false)?;
        self.attention[slot]
            .write_cache(
                stream,
                &mut self.attn_scratch,
                mixed,
                &mut state.kv[slot],
                state.position,
                &state.slot_view,
                match &state.images {
                    Some(images) => RopeSource::PerToken(&images.d_rows),
                    None => RopeSource::Scalar(&state.rope_view),
                },
            )
            .map_err(err)
    }

    /// Layer `l`'s feed-forward: its mixer, its routed experts, and the
    /// combine into the residual.
    pub(super) fn feed_forward(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        l: usize,
        on: Waypoint<'_>,
        fused: bool,
    ) -> Result<(), Qwen4Error> {
        let t = self.rows;
        let mixer = &model.mixers[l][1];
        self.mix(stream, model, mixer, l, on, fused, Reader::Experts)?;
        self.moe
            .forward(
                stream,
                &model.moe[l],
                &self.mixed,
                t,
                &mut self.ffn_out,
                &mut self.discard,
            )
            .map_err(err)?;
        on("ffn_out", l, &self.ffn_out);
        self.combine(stream, model.streams, BlockOut::Ffn, fused)?;
        on("hc_combine", l, &self.residual);
        on("l_last", l, &self.residual);
        Ok(())
    }

    /// `get_rows(token_embd.weight, ids)` into `self.embedding`.
    pub(super) fn embed(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
    ) -> Result<(), Qwen4Error> {
        let cfg = LaunchDims {
            grid_dim: (self.rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (hidden, tokens) = (model.streams.hidden as i32, self.rows as i32);
        // `fwd_embed_quant`'s format codes, as its source matches on them.
        let code = match model.token_embd.ty {
            GgmlType::Q8_0 => None,
            GgmlType::Q6K => Some(0i32),
            GgmlType::Q4_0 => Some(1),
            GgmlType::Q4K => Some(2),
            GgmlType::Q5K => Some(3),
            GgmlType::F16 => Some(4),
            ty => return Err(err(format!("no embedding gather reads {}", ty.name()))),
        };
        let function = if code.is_some() {
            &self.embed_quant
        } else {
            &self.embed_q8_0
        };
        let mut builder = Cuda::launch(stream, function);
        builder
            .arg(&model.token_embd.bytes)
            .arg(&self.d_tokens)
            .arg(&mut self.embedding)
            .arg(&hidden)
            .arg(&tokens);
        if let Some(code) = &code {
            builder.arg(code);
        }
        // SAFETY: one block per position; the output holds `tokens * hidden`
        // floats, the table holds `vocab` rows in the format the code names
        // (the schema checked its shape), and every id was checked against
        // the vocabulary before the pass began.
        unsafe { builder.launch(cfg) }.map_err(err)?;
        Ok(())
    }
}
