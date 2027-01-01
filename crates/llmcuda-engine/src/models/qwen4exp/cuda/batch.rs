//! One row of each of several sequences in one pass.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::lm_head::{ARGMAX_BLOCKS, HeadTensor, LmHeadGeometry, LmHeadKernels};
use llmcuda_cuda::kernels::qwen4_attn;
use llmcuda_cuda::kernels::qwen4_step::BATCH_SLOTS;
use llmcuda_model::config::LayerKind;
use smallvec::SmallVec;

use super::super::{Qwen4Error, err};
use super::model::{EngramWeights, Qwen4Model};
use super::pass::{BlockOut, NO_LAYER, Qwen4Pass, Waypoint};
use super::state::Qwen4State;
use super::streams::Reader;
use crate::models::qwen35moe::block::attention::{BatchRead, KvCache, SparseBatch};
use crate::models::qwen35moe::block::gdn::GdnState;

/// A batched step's head: one row of logits a sequence.
pub(super) struct BatchHead {
    pub(super) lm_head: LmHeadKernels,
    /// `[tokens][vocab]`.
    pub(super) logits: CudaSlice<f32>,
    pub(super) greedy: Greedy,
}

/// The device argmax's scratch and result for `rows` rows of logits.
pub(super) struct Greedy {
    /// `[rows][ARGMAX_BLOCKS]`, a block's best value and its index.
    pub(super) values: CudaSlice<f32>,
    indices: CudaSlice<i32>,
    /// `[rows]`.
    pub(super) out: CudaSlice<i32>,
}

impl Greedy {
    pub(super) fn new(stream: &Arc<CudaStream>, rows: usize) -> Result<Self, Qwen4Error> {
        Ok(Self {
            values: Cuda::alloc_zeros::<f32>(stream, rows * ARGMAX_BLOCKS).map_err(err)?,
            indices: Cuda::alloc_zeros::<i32>(stream, rows * ARGMAX_BLOCKS).map_err(err)?,
            out: Cuda::alloc_zeros::<i32>(stream, rows).map_err(err)?,
        })
    }

    /// `host[i] = argmax(logits[i])` for the first `host.len()` rows of
    /// `[rows][vocab]`, ties to the lower id.
    pub(super) fn choose(
        &mut self,
        stream: &Arc<CudaStream>,
        kernels: &LmHeadKernels,
        logits: &CudaSlice<f32>,
        vocab: usize,
        host: &mut [i32],
    ) -> Result<(), Qwen4Error> {
        for i in 0..host.len() {
            // SAFETY: row `i` of `logits`, of the two `[rows][ARGMAX_BLOCKS]`
            // scratch arrays and of `out`, all owned by the pass and none
            // used whole while the views are.
            let row = unsafe {
                crate::device::cuda::viewslice::subslice(stream, logits, i * vocab, vocab)
            };
            let mut values = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.values,
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut indices = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.indices,
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut out =
                unsafe { crate::device::cuda::viewslice::subslice(stream, &self.out, i, 1) };
            kernels
                .argmax(stream, &row, vocab, &mut values, &mut indices, &mut out)
                .map_err(err)?;
        }
        Cuda::copy_to_host(stream, &self.out, 0, host).map_err(err)
    }
}

impl Qwen4Pass {
    /// Let this pass run as a batched decode step ([`Self::run_batch`]): a
    /// head that reads every row, and a row of logits for each. That is
    /// `tokens` times the vocabulary in floats, so it is asked for and not
    /// given to every pass — a megabyte a row is nothing to a step of three
    /// sequences and half a gibibyte to a 512-row prefill pass.
    pub fn enable_batch(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
    ) -> Result<(), Qwen4Error> {
        if self.batch.is_some() {
            return Ok(());
        }
        let vocab = model.config.vocab_size as usize;
        self.batch = Some(BatchHead {
            lm_head: LmHeadKernels::new(
                ctx,
                LmHeadGeometry {
                    hidden: model.streams.hidden,
                    vocab,
                    max_tokens: self.tokens,
                },
            )
            .map_err(err)?,
            logits: Cuda::alloc_zeros::<f32>(stream, self.tokens * vocab).map_err(err)?,
            greedy: Greedy::new(stream, self.tokens)?,
        });
        Ok(())
    }

    /// The most likely token of [`Self::logits`], ties to the lower id,
    /// chosen on the device: the token the host's argmax over the row
    /// chooses, for four bytes read back in place of the row.
    pub fn greedy(&mut self, stream: &Arc<CudaStream>) -> Result<i32, Qwen4Error> {
        let mut token = [0i32];
        let vocab = self.logits.len();
        self.greedy
            .choose(stream, &self.lm_head, &self.logits, vocab, &mut token)?;
        Ok(token[0])
    }

    /// [`Self::greedy`] for every row of [`Self::batch_logits`]: `out[i]`
    /// is the choice for the sequence [`Self::run_batch`] was given `i`-th.
    pub fn greedy_batch(
        &mut self,
        stream: &Arc<CudaStream>,
        out: &mut [i32],
    ) -> Result<(), Qwen4Error> {
        let t = self.tokens;
        let head = self
            .batch
            .as_mut()
            .ok_or_else(|| err("greedy_batch was called before enable_batch"))?;
        if out.len() != t {
            return Err(err(format!(
                "this pass steps {t} sequences, got room for {} choices",
                out.len()
            )));
        }
        let vocab = head.logits.len() / t;
        head.greedy
            .choose(stream, &head.lm_head, &head.logits, vocab, out)
    }

    /// The logits of the last batched step, `[tokens][vocab]`, row `i` the
    /// sequence [`Self::run_batch`] was given `i`-th.
    pub fn batch_logits(&self) -> Option<&CudaSlice<f32>> {
        self.batch.as_ref().map(|b| &b.logits)
    }

    /// One decode step of [`Self::tokens`] **different sequences**: row `i`
    /// is `tokens[i]`, the next position of `states[i]`. Leaves every row's
    /// logits in [`Self::batch_logits`]. Needs [`Self::enable_batch`].
    ///
    /// Every projection — the mixers, the three blocks' weights, the routed
    /// experts, the head — runs once over the rows, which is the point: a
    /// step reads the weights once however many sequences it advances. What
    /// belongs to a sequence is read and written a sequence at a time or
    /// through a pointer a sequence: the recurrent state, the key/value
    /// cache and the position, the indexer's block keys and selection, and
    /// the n-gram window and its convolution history.
    ///
    /// The rows take the arithmetic a one-row pass takes — no block
    /// quantizes its activations this narrow — so a sequence generates the
    /// tokens it generates alone (`qwen4_serve.rs`).
    pub fn run_batch(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        states: &mut [&mut Qwen4State],
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        let t = self.tokens;
        self.rows = t;
        if tokens.len() != t || states.len() != t {
            return Err(err(format!(
                "this pass steps {t} sequences, got {} tokens for {}",
                tokens.len(),
                states.len()
            )));
        }
        if self.batch.is_none() {
            return Err(err("run_batch was called before enable_batch"));
        }
        let config = &model.config;
        let g = model.streams;
        let vocab = config.vocab_size;
        if let Some(&bad) = tokens.iter().find(|&&id| id >= vocab) {
            return Err(err(format!("token {bad} is outside the vocabulary")));
        }
        if states.iter().any(|s| s.images.is_some()) {
            return Err(err(
                "a sequence with images steps alone: its rows rotate to their own positions",
            ));
        }
        if states.iter().any(|s| s.mtp_live()) {
            return Err(err(
                "a sequence the MTP block drafts for steps alone: the block is given its rows",
            ));
        }
        if let Some(full) = states.iter().find(|s| s.position >= s.max_seq) {
            return Err(err(format!(
                "a sequence is at its last position, {}",
                full.max_seq
            )));
        }
        let quiet: Waypoint<'_> = &mut |_, _, _| {};

        // --- inputs -------------------------------------------------------
        let ids: SmallVec<[i32; 8]> = tokens.iter().map(|&id| id as i32).collect();
        Cuda::copy_from_host(stream, &ids, &mut self.d_tokens, 0).map_err(err)?;
        for state in states.iter_mut() {
            let pos = state.position as i32;
            Cuda::copy_from_host(stream, &[pos, pos], &mut state.d_position, 0).map_err(err)?;
        }
        // What each sequence's attention reads this step is its position's
        // to say, the same at every layer: once a step.
        let batched = !self.batch_serial && t <= BATCH_SLOTS;
        let read_together = batched && t < qwen4_attn::MIN_ROWS && self.read.is_some();
        if read_together {
            self.upload_read_shape(stream, model.indexer, states.iter().map(|s| s.position))?;
        }
        self.embed(stream, model)?;
        Cuda::copy_all(stream, &self.zero_wide, &mut self.residual).map_err(err)?;
        self.combine(stream, g, BlockOut::Embedding, true)?;

        // --- the layers ---------------------------------------------------
        let (mut gdn_slot, mut attn_slot) = (0usize, 0usize);
        for layer in 0..config.num_layers {
            let l = layer as usize;
            if let Some(e) = model.engram.as_ref().filter(|e| e.config.layer == layer) {
                self.settle(stream, g)?;
                self.engram_batch(stream, model, e, states, tokens)?;
            }

            self.mix(
                stream,
                model,
                &model.mixers[l][0],
                l,
                quiet,
                true,
                Reader::Head,
            )?;
            match config.layer_kind(layer) {
                LayerKind::GatedDeltaNet => {
                    let mut gdn: SmallVec<[&mut GdnState; 8]> =
                        states.iter_mut().map(|s| &mut s.gdn[gdn_slot]).collect();
                    self.gdn
                        .forward_batch_decode(
                            stream,
                            &model.gdn[gdn_slot],
                            model.gdn_int8[gdn_slot].as_ref(),
                            &mut gdn,
                            &self.mixed,
                            &mut self.discard,
                        )
                        .map_err(err)?;
                    self.combine(stream, g, BlockOut::Gdn, true)?;
                    gdn_slot += 1;
                }
                LayerKind::GatedAttention => {
                    self.index_batch(stream, model, states, attn_slot)?;
                    let mut caches: SmallVec<[&mut KvCache; 8]> = SmallVec::new();
                    let mut slots: SmallVec<[&CudaSlice<i32>; 8]> = SmallVec::new();
                    let mut ropes: SmallVec<[&CudaSlice<i32>; 8]> = SmallVec::new();
                    let mut offsets: SmallVec<[usize; 8]> = SmallVec::new();
                    for state in states.iter_mut() {
                        let Qwen4State {
                            kv,
                            slot_view,
                            rope_view,
                            position,
                            ..
                        } = &mut **state;
                        caches.push(&mut kv[attn_slot]);
                        slots.push(&**slot_view);
                        ropes.push(&**rope_view);
                        offsets.push(*position);
                    }
                    self.attention[attn_slot]
                        .forward_batch_decode_sparse(
                            stream,
                            &mut self.attn_scratch,
                            &self.mixed,
                            &mut caches,
                            &offsets,
                            &slots,
                            &ropes,
                            &mut self.discard,
                            SparseBatch {
                                kernels: &self.q4,
                                indexer: model.indexer,
                                sparse: &self.batch_sparse,
                                blocks: &self.index_blocks,
                                last_row: &self.index_last,
                                keys: &mut self.gathered.k,
                                values: &mut self.gathered.v,
                                read: match self.read.as_mut().filter(|_| read_together) {
                                    Some((partials, shape)) => Some(BatchRead {
                                        kernels: &self.select,
                                        shape,
                                        partials,
                                    }),
                                    None => None,
                                },
                            },
                        )
                        .map_err(err)?;
                    self.combine(stream, g, BlockOut::Attention, true)?;
                    attn_slot += 1;
                }
            }

            self.mix(
                stream,
                model,
                &model.mixers[l][1],
                l,
                quiet,
                true,
                Reader::Head,
            )?;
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
            self.combine(stream, g, BlockOut::Ffn, true)?;
        }

        // --- the head, over every row --------------------------------------
        let mixer = &model.head_mixer;
        self.mix(stream, model, mixer, NO_LAYER, quiet, true, Reader::Head)?;
        let head = self.batch.as_mut().expect("checked above");
        head.lm_head
            .forward(
                stream,
                HeadTensor {
                    bytes: &model.lm_head,
                    format: model.lm_head_format,
                },
                &self.mixed,
                t,
                &mut head.logits,
            )
            .map_err(err)?;

        // --- commit -------------------------------------------------------
        for (state, &token) in states.iter_mut().zip(tokens) {
            state.position += 1;
            if let Some(e) = &model.engram {
                let keep = e.config.ngram as usize - 1;
                state.recent.push(token);
                let drop = state.recent.len().saturating_sub(keep);
                state.recent.drain(..drop);
            }
        }
        Ok(())
    }

    /// [`Self::engram`] for a batched step: each row hashes its own
    /// sequence's window, and convolves against and advances that
    /// sequence's history.
    fn engram_batch(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        e: &EngramWeights,
        states: &mut [&mut Qwen4State],
        tokens: &[u32],
    ) -> Result<(), Qwen4Error> {
        let (t, g) = (self.rows, model.streams);
        let (heads, wide) = (e.shape.heads, g.wide());
        let ngram = e.config.ngram as usize;
        let mut rows = vec![0u32; t * heads];
        let mut window = vec![None; ngram];
        for ((out, state), &token) in rows.chunks_mut(heads).zip(states.iter()).zip(tokens) {
            for (s, w) in window.iter_mut().enumerate() {
                *w = if s == 0 {
                    Some(token)
                } else {
                    state.recent.len().checked_sub(s).map(|at| state.recent[at])
                };
            }
            e.config.rows(&window, out);
        }
        self.engram_gated_values(stream, model, e, &rows)?;
        for (i, state) in states.iter_mut().enumerate() {
            let history = state
                .engram_history
                .as_mut()
                .expect("a state for a model with an n-gram embedding");
            // SAFETY: row `i` of five `[t][wide]` buffers this pass owns;
            // the views are dropped before the buffers are used whole again.
            let row = |b: &CudaSlice<f32>| unsafe {
                crate::device::cuda::viewslice::subslice(stream, b, i * wide, wide)
            };
            let normalized = row(&self.engram_normalized);
            let gated = row(&self.engram_gated);
            let (mut residual, mut conv) = (row(&self.residual), row(&self.engram_conv));
            self.q4
                .engram_conv(
                    stream,
                    g,
                    e.shape,
                    &normalized,
                    history,
                    &e.conv,
                    &gated,
                    &mut residual,
                    &mut conv,
                    1,
                )
                .map_err(err)?;
            self.q4
                .engram_advance(stream, g, e.shape, history, &normalized, 1)
                .map_err(err)?;
        }
        Ok(())
    }

    /// [`Self::index`] for a batched step: fold each row into its own
    /// sequence's block keys, and choose the blocks of each sequence whose
    /// query sees more than it keeps. Marks those in `self.batch_sparse`.
    fn index_batch(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        states: &mut [&mut Qwen4State],
        slot: usize,
    ) -> Result<(), Qwen4Error> {
        let (t, ix, n) = (self.rows, model.indexer, model.streams.hidden);
        let w = &model.indexers[slot];
        self.gdn
            .project(
                stream,
                w.k_proj.view()?,
                &self.mixed,
                &mut self.index_keys,
                n,
                ix.dim,
                t,
            )
            .map_err(err)?;
        self.batch_sparse.clear();
        if !self.batch_serial && t <= BATCH_SLOTS {
            return self.index_batch_together(stream, model, states, slot);
        }
        for (i, state) in states.iter_mut().enumerate() {
            let Qwen4State {
                index,
                slot_view,
                position,
                ..
            } = &mut **state;
            let (pooled, partial) = &mut index[slot];
            // SAFETY: row `i` of `[t][dim]`.
            let raw = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.index_keys,
                    i * ix.dim,
                    ix.dim,
                )
            };
            match &self.step {
                Some(step) => step.index_pool(
                    stream, ix, &raw, partial, pooled, &w.k_norm, slot_view, *position, 1,
                ),
                None => self.q4.index_pool(
                    stream, ix, &raw, partial, pooled, &w.k_norm, slot_view, *position, 1,
                ),
            }
            .map_err(err)?;
            self.batch_sparse.push(!ix.is_dense(*position));
        }
        if !self.batch_sparse.contains(&true) {
            return Ok(());
        }
        let width = ix.heads * ix.dim;
        self.gdn
            .project(
                stream,
                w.q_proj.view()?,
                &self.mixed,
                &mut self.index_queries,
                n,
                width,
                t,
            )
            .map_err(err)?;
        for (i, state) in states.iter_mut().enumerate() {
            if !self.batch_sparse[i] {
                continue;
            }
            if state.max_seq > self.max_positions {
                return Err(err(format!(
                    "this pass reserved score scratch for sequences of up to {} positions, not {}",
                    self.max_positions, state.max_seq
                )));
            }
            // SAFETY: row `i` of `[t][heads * dim]` and of `[t][keep]`.
            let mut query = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.index_queries,
                    i * width,
                    width,
                )
            };
            let mut chosen = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    &self.index_blocks,
                    i * ix.keep,
                    ix.keep,
                )
            };
            self.select
                .index_query(stream, ix, &mut query, &w.q_norm, &state.slot_view, 1)
                .map_err(err)?;
            self.select
                .index_select(
                    stream,
                    ix,
                    &query,
                    &state.index[slot].0,
                    &mut self.index_scores,
                    &mut chosen,
                    &state.slot_view,
                    state.position,
                    1,
                    self.max_positions / ix.block,
                )
                .map_err(err)?;
            self.index_last_host[i] = ix.rows_read(state.position) as i32 - 1;
        }
        Cuda::copy_from_host(stream, &self.index_last_host, &mut self.index_last, 0)
            .map_err(err)?;
        Ok(())
    }

    /// [`Self::index_batch`] after its key projection, with every
    /// sequence's pool in one launch and, where any reads sparsely, their
    /// query rotations in one, their scorings in one and their picks in
    /// one: a sequence a plane of each grid, its block keys, carry and
    /// position riding in as pointers. The same keys and the same blocks.
    fn index_batch_together(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        states: &mut [&mut Qwen4State],
        slot: usize,
    ) -> Result<(), Qwen4Error> {
        let (t, ix, n) = (self.rows, model.indexer, model.streams.hidden);
        let w = &model.indexers[slot];
        let address = |buffer: &CudaSlice<f32>| Cuda::address(buffer, stream).raw();
        type Slots = SmallVec<[u64; BATCH_SLOTS]>;
        let (mut pooled, mut partial, mut positions) = (Slots::new(), Slots::new(), Slots::new());
        let mut most_visible = 0usize;
        for state in states.iter() {
            if state.max_seq > self.max_positions {
                return Err(err(format!(
                    "this pass reserved score scratch for sequences of up to {} positions, not {}",
                    self.max_positions, state.max_seq
                )));
            }
            let (keys, carry) = &state.index[slot];
            if keys.len() < ix.visible(state.position) * ix.dim || carry.len() < ix.dim {
                return Err(err("a sequence's indexer keys are short of its position"));
            }
            pooled.push(address(keys));
            partial.push(address(carry));
            positions.push(Cuda::address(&*state.slot_view, stream).raw());
            most_visible = most_visible.max(ix.visible(state.position));
            self.batch_sparse.push(!ix.is_dense(state.position));
        }
        if self.read.is_none() {
            // A gather and a read a sequence follow, and each read is told
            // its query's place in the run gathered for it.
            for (last, state) in self.index_last_host.iter_mut().zip(states.iter()) {
                *last = ix.rows_read(state.position) as i32 - 1;
            }
            Cuda::copy_from_host(stream, &self.index_last_host, &mut self.index_last, 0)
                .map_err(err)?;
        }
        // SAFETY: each pointer is a buffer of one of `states`, which are
        // distinct sequences borrowed mutably for this call: its carry of
        // `dim` floats, its block keys through the block its position
        // completes (checked above), and its device position.
        unsafe {
            self.select.index_pool_batch_raw(
                stream,
                ix,
                &self.index_keys,
                &w.k_norm,
                &partial,
                &pooled,
                &positions,
            )
        }
        .map_err(err)?;
        if !self.batch_sparse.contains(&true) {
            return Ok(());
        }
        let width = ix.heads * ix.dim;
        self.gdn
            .project(
                stream,
                w.q_proj.view()?,
                &self.mixed,
                &mut self.index_queries,
                n,
                width,
                t,
            )
            .map_err(err)?;
        // SAFETY: as above; the scores are a row a sequence of this pass's
        // scratch, sized for the longest sequence it was reserved for.
        unsafe {
            self.select
                .index_query_batch_raw(stream, ix, &mut self.index_queries, &w.q_norm, &positions)
                .map_err(err)?;
            self.select
                .index_select_batch_raw(
                    stream,
                    ix,
                    &self.index_queries,
                    &mut self.index_scores,
                    &mut self.index_blocks,
                    self.max_positions / ix.block,
                    most_visible,
                    &pooled,
                    &positions,
                )
                .map_err(err)?;
        }
        Ok(())
    }
}
