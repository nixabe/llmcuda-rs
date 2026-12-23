//! One row of each of several sequences in one pass.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::lm_head::{ARGMAX_BLOCKS, HeadTensor, LmHeadGeometry, LmHeadKernels};
use llmcuda_model::K2Config;
use llmcuda_model::config::LayerKind;
use smallvec::SmallVec;

use super::error::ForwardError;
use super::model::Forward;
use super::profile::WaypointStage;
use crate::models::qwen35moe::block::attention::KvCache;
use crate::models::qwen35moe::block::gdn::GdnState;
use crate::models::qwen35moe::block::moe::MoeBlockError;
use crate::models::qwen35moe::state::SequenceState;

pub(super) struct BatchAttentionStreams {
    secondary: Vec<Arc<CudaStream>>,
    fork: CudaEvent,
    joins: Vec<CudaEvent>,
}

impl Forward {
    /// Allocate the extra LM head and argmax scratch [`Self::run_batch_decode`]
    /// needs, sized for this pass's `tokens` rows.
    ///
    /// Idempotent, and free the second time. Split out of
    /// `run_batch_decode` rather than done on its first call because that
    /// call allocates, and `AGENTS.md` rule 6 makes an allocation the caller's
    /// explicit decision on a hot path rather than something a forward pass
    /// does for them. This pass must have been built for the batch width
    /// (`tokens`) [`Self::run_batch_decode`] will be called with; a pass
    /// built for one token can enable this too, but then serves batches of
    /// exactly one, same as [`Self::run`].
    pub fn enable_batch_decode(
        &mut self,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
    ) -> Result<(), ForwardError> {
        if self.batch_lm_head.is_some() {
            return Ok(());
        }
        let tokens = self.tokens;
        self.batch_lm_head = Some(LmHeadKernels::new(
            ctx,
            LmHeadGeometry {
                hidden: self.hidden,
                vocab: self.vocab,
                max_tokens: tokens,
            },
        )?);
        self.batch_logits = Some(Cuda::alloc_zeros::<f32>(stream, tokens * self.vocab)?);
        self.batch_argmax_values = Some(Cuda::alloc_zeros::<f32>(stream, tokens * ARGMAX_BLOCKS)?);
        self.batch_argmax_indices = Some(Cuda::alloc_zeros::<i32>(stream, tokens * ARGMAX_BLOCKS)?);
        self.batch_argmax_out = Some(Cuda::alloc_zeros::<i32>(stream, tokens)?);
        self.batch_positions = Some(Cuda::alloc_zeros::<i32>(stream, 2 * tokens)?);
        self.batch_positions_host = vec![0i32; 2 * tokens];
        self.batch_zero_tokens = vec![0i32; tokens];
        let concurrent_attention = std::env::var_os("LLMCUDA_SERIAL_BATCH_ATTENTION").is_none();
        let lanes = if concurrent_attention {
            tokens.saturating_sub(1)
        } else {
            0
        };
        let mut secondary = Vec::with_capacity(lanes);
        let mut joins = Vec::with_capacity(tokens.saturating_sub(1));
        for _ in 0..lanes {
            secondary.push(Cuda::new_stream(ctx)?);
            joins.push(Cuda::new_event(ctx, EventKind::Marker)?);
        }
        self.batch_attention = Some(BatchAttentionStreams {
            secondary,
            fork: Cuda::new_event(ctx, EventKind::Marker)?,
            joins,
        });
        Ok(())
    }

    /// Batched decode: advance `states.len()` independent sequences by one
    /// token each, in a single pass, and return one sampled id per sequence
    /// in `states` order.
    ///
    /// # What this amortizes, and what it does not
    ///
    /// This pass (`self`) must have been built with `tokens == states.len()`
    /// — see the module docs on why a pass is a fixed width — and
    /// [`Self::enable_batch_decode`] must already have been called. Every
    /// weight-bound stage in it runs once over the whole `[states.len()]`
    /// batch: the embedding gather, [`crate::models::qwen35moe::block::gdn::GdnBlock`]'s
    /// projections (see
    /// [`GdnBlock::forward_batch_decode`](crate::models::qwen35moe::block::gdn::GdnBlock::forward_batch_decode)
    /// for why its two genuinely stateful steps still loop), the MoE
    /// dispatch, the final norm and the LM head. That is the whole win: a
    /// weight is read once for `states.len()` sequences' next token instead
    /// of once per sequence.
    ///
    /// Gated Attention batches the same way, through
    /// `GatedAttentionBlock::forward_batch_decode`: its four Q8_0
    /// projections, its norms and its output gate run once over the whole
    /// batch, and only rotary, the key/value append and the causal read loop
    /// per sequence — those three read a position or a sequence's own cache,
    /// which nothing here amortizes across sequences (see that method's
    /// docs). `self.attention` and `self.attn_scratch` are this pass's own,
    /// built for `tokens = states.len()` at construction like every other
    /// per-layer field here, so there is no second `Forward` to keep in step
    /// with this one.
    ///
    /// The per-sequence loops that remain — inside `GatedAttentionBlock` and
    /// inside `GdnBlock` — issue `states.len()` small launches rather than
    /// one, on the host. That cost is real and is not hidden by this
    /// function; [`Self::capture_batch_step`] amortizes it the same way
    /// [`Self::capture_step`] does for a single sequence.
    pub fn run_batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [SequenceState],
        token_ids: &[i32],
    ) -> Result<Vec<i32>, ForwardError> {
        self.check_batch_shape(states, token_ids)?;
        self.publish_batch_inputs(stream, states, token_ids)?;
        self.body_batch_decode(stream, states, &mut |_, _, _| {})?;
        let host = self.read_batch_sampled(stream)?;
        for state in states.iter_mut() {
            state.advance(1);
        }
        Ok(host)
    }

    /// Diagnostic-only sibling of [`Self::run_batch_decode`]: the same
    /// batched step, with `on_waypoint` called after the embedding gather
    /// ([`WaypointStage::Embed`]), after each layer's mixer
    /// ([`WaypointStage::Mixer`]) and after each layer's MoE
    /// ([`WaypointStage::Moe`]).
    ///
    /// Built for the batch-vs-single-stream divergence audit, which needs the
    /// first layer and family at which the two disagree. It drives the same
    /// `Self::body_batch_decode` the ordinary path and the graph capture do,
    /// so what it measures is what the engine runs.
    pub fn run_batch_decode_with_stage_waypoints(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [SequenceState],
        token_ids: &[i32],
        mut on_waypoint: impl FnMut(Option<u32>, WaypointStage, &CudaSlice<f32>),
    ) -> Result<Vec<i32>, ForwardError> {
        self.check_batch_shape(states, token_ids)?;
        self.publish_batch_inputs(stream, states, token_ids)?;
        self.body_batch_decode(stream, states, &mut on_waypoint)?;
        let host = self.read_batch_sampled(stream)?;
        for state in states.iter_mut() {
            state.advance(1);
        }
        Ok(host)
    }

    /// The shape checks [`Self::run_batch_decode`] and
    /// [`Self::capture_batch_step`] both make, once.
    pub(super) fn check_batch_shape(
        &self,
        states: &[SequenceState],
        token_ids: &[i32],
    ) -> Result<(), ForwardError> {
        let n = self.tokens;
        if states.len() != n {
            return Err(ForwardError::BatchWidth {
                expected: n,
                got: states.len(),
                what: "states",
            });
        }
        if token_ids.len() != n {
            return Err(ForwardError::BatchWidth {
                expected: n,
                got: token_ids.len(),
                what: "token_ids",
            });
        }
        let (gdn_layers, attn_layers) = (self.gdn_weights.len(), self.attention.len());
        for state in states {
            if state.gdn_layers() != gdn_layers || state.attention_layers() != attn_layers {
                return Err(ForwardError::StateShape {
                    expected_gdn: gdn_layers,
                    expected_attention: attn_layers,
                    got_gdn: state.gdn_layers(),
                    got_attention: state.attention_layers(),
                });
            }
            if state.position() + 1 > state.max_seq() {
                return Err(ForwardError::CacheExhausted {
                    position: state.position(),
                    tokens: 1,
                    max_seq: state.max_seq(),
                });
            }
        }
        if self.batch_lm_head.is_none() {
            return Err(ForwardError::BatchDecodeNotEnabled);
        }
        Ok(())
    }

    /// The batched decode step's host-touching half: the token ids and every
    /// sequence's own position. Split out for the same reason
    /// [`Self::publish_inputs`] is — a copy from pageable host memory cannot
    /// be recorded into a CUDA graph, so this runs before capture and again
    /// before every replay.
    ///
    /// Every sequence's position is copied in **one** call rather than
    /// `states.len()` — `SequenceState::publish_position` writes each
    /// state's own single-element device scalar, and looping that per state
    /// was `states.len()` separate host-to-device copies where one array
    /// does the same job, which measurably mattered at small batch widths
    /// where `states.len()` extra host round trips were a bigger fraction of
    /// a decode step than the compute they were standing in front of. See
    /// `docs/BENCHMARKS.md`. This writes
    /// [`Self::batch_positions`], not any state's own `d_position` — the
    /// batch-decode path never reads the latter.
    pub(super) fn publish_batch_inputs(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &[SequenceState],
        token_ids: &[i32],
    ) -> Result<(), ForwardError> {
        let n = self.tokens;
        Cuda::copy_from_host(stream, token_ids, &mut self.d_tokens, 0)?;
        self.moe.publish_tokens(stream, n)?;
        for (dst, state) in self
            .batch_positions_host
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(states)
        {
            let pos = state.position() as i32;
            dst[0] = pos;
            dst[1] = pos + state.rope_delta();
        }
        let positions = self
            .batch_positions
            .as_mut()
            .expect("checked by the caller");
        Cuda::copy_from_host(stream, &self.batch_positions_host, positions, 0)?;
        Ok(())
    }

    /// Embedding through every sequence's argmax: launches only.
    ///
    /// Nothing in here reads host memory, allocates, or synchronizes, which
    /// is what makes it capturable in [`Self::capture_batch_step`]. The
    /// per-sequence argmax launches are included, the same way
    /// [`Self::capture_step`] folds [`Self::launch_argmax`] into its captured
    /// region — only the four-byte-per-sequence read-back in
    /// [`Self::read_batch_sampled`] needs the host and stays outside.
    pub(super) fn body_batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [SequenceState],
        on_waypoint: &mut impl FnMut(Option<u32>, WaypointStage, &CudaSlice<f32>),
    ) -> Result<(), ForwardError> {
        let n = self.tokens;
        self.embed(stream)?;
        on_waypoint(None, WaypointStage::Embed, &self.hidden_state);

        let (mut gdn_slot, mut attn_slot) = (0usize, 0usize);
        for layer in 0..self.config.num_layers {
            match self.config.layer_kind(layer) {
                LayerKind::GatedDeltaNet => {
                    let mut gdn_states: SmallVec<[&mut GdnState; 3]> =
                        states.iter_mut().map(|st| st.gdn_mut(gdn_slot)).collect();
                    self.gdn
                        .forward_batch_decode(
                            stream,
                            &self.gdn_weights[gdn_slot],
                            self.gdn_int8.get(gdn_slot).and_then(Option::as_ref),
                            &mut gdn_states,
                            &self.hidden_state,
                            &mut self.mixer_out,
                        )
                        .map_err(ForwardError::Gdn)?;
                    gdn_slot += 1;
                }
                LayerKind::GatedAttention => {
                    // Every sequence's own cache, collected once so
                    // `forward_batch_decode` can batch the weight-bound
                    // steps and loop only the three that read a position or
                    // a cache. `self.attention` and `self.attn_scratch` are
                    // this pass's own -- built for `tokens = n` at
                    // construction, same as every other per-layer field
                    // here -- so there is no second `Forward` to keep in
                    // step with this one.
                    //
                    // Positions come from `self.batch_positions`, published
                    // once for all `n` sequences by `publish_batch_inputs`,
                    // not from any state's own `d_position` -- the
                    // batch-decode path never touches that field.
                    let batch_positions = self
                        .batch_positions
                        .as_ref()
                        .expect("published by publish_batch_inputs");
                    let mut caches: SmallVec<[&mut KvCache; 3]> = SmallVec::new();
                    let mut pos_offsets: SmallVec<[usize; 3]> = SmallVec::new();
                    let mut position_views: SmallVec<[_; 3]> = SmallVec::new();
                    let mut rope_views: SmallVec<[_; 3]> = SmallVec::new();
                    for (i, state) in states.iter_mut().enumerate() {
                        pos_offsets.push(state.position());
                        let (cache, _) = state.kv_and_position_mut(attn_slot);
                        caches.push(cache);
                        // SAFETY: `i < n` and `batch_positions` holds
                        // exactly `2 * n` elements — interleaved
                        // [slot, rope] pairs — allocated by
                        // `enable_batch_decode`.
                        position_views.push(unsafe {
                            crate::device::cuda::viewslice::subslice(
                                stream,
                                batch_positions,
                                2 * i,
                                1,
                            )
                        });
                        rope_views.push(unsafe {
                            crate::device::cuda::viewslice::subslice(
                                stream,
                                batch_positions,
                                2 * i + 1,
                                1,
                            )
                        });
                    }
                    let positions: SmallVec<[&CudaSlice<i32>; 3]> =
                        position_views.iter().map(|v| &**v).collect();
                    let rope_positions: SmallVec<[&CudaSlice<i32>; 3]> =
                        rope_views.iter().map(|v| &**v).collect();
                    self.attention[attn_slot]
                        .forward_batch_decode(
                            stream,
                            &self
                                .batch_attention
                                .as_ref()
                                .expect("enabled batch decode has attention streams")
                                .secondary,
                            &self
                                .batch_attention
                                .as_ref()
                                .expect("enabled batch decode has attention streams")
                                .fork,
                            &self
                                .batch_attention
                                .as_ref()
                                .expect("enabled batch decode has attention streams")
                                .joins,
                            &mut self.attn_scratch,
                            &self.hidden_state,
                            &mut caches,
                            &pos_offsets,
                            &positions,
                            &rope_positions,
                            &mut self.mixer_out,
                        )
                        .map_err(ForwardError::Attention)?;
                    attn_slot += 1;
                }
            }
            on_waypoint(Some(layer), WaypointStage::Mixer, &self.mixer_out);

            self.moe
                .forward(
                    stream,
                    &self.moe_weights[layer as usize],
                    &self.mixer_out,
                    n,
                    &mut self.ffn_out,
                    &mut self.hidden_state,
                )
                .map_err(ForwardError::Moe)?;
            on_waypoint(Some(layer), WaypointStage::Moe, &self.hidden_state);
        }

        if let Some(ops) = &self.k2_ops {
            ops.norm(
                stream,
                &self.hidden_state,
                &self.w_output_norm,
                &mut self.final_norm,
                self.hidden,
                self.config.get::<K2Config>().unwrap().norm_groups as usize,
                self.rms_eps,
            )
            .map_err(MoeBlockError::from)?;
        } else {
            self.layer_ops.rms_norm(
                stream,
                &self.hidden_state,
                &self.w_output_norm,
                &mut self.final_norm,
                n,
                self.hidden,
                self.rms_eps,
            )?;
        }

        let vocab = self.vocab;
        {
            let lm_head = self.batch_lm_head.as_ref().expect("checked by the caller");
            let logits = self.batch_logits.as_mut().expect("checked by the caller");
            lm_head
                .forward(
                    stream,
                    HeadTensor {
                        bytes: &self.w_lm_head,
                        format: self.lm_head_format,
                    },
                    &self.final_norm,
                    n,
                    logits,
                )
                .map_err(ForwardError::LmHead)?;
        }

        // The argmax kernels are geometry-free -- they take `vocab` as a
        // plain argument -- so `self.lm_head`'s copies serve a batch of any
        // width; there is nothing `batch_lm_head`-specific to build for them.
        for i in 0..n {
            // SAFETY: `i < n`; `batch_logits` is `n * vocab`,
            // `batch_argmax_values`/`indices` are `n * ARGMAX_BLOCKS`, and
            // `batch_argmax_out` is `n`, all allocated by
            // `enable_batch_decode` to exactly those widths.
            let row = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.batch_logits.as_ref().expect("checked by the caller"),
                    i * vocab,
                    vocab,
                )
            };
            let mut values = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.batch_argmax_values
                        .as_ref()
                        .expect("checked by the caller"),
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut indices = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.batch_argmax_indices
                        .as_ref()
                        .expect("checked by the caller"),
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut out_one = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.batch_argmax_out
                        .as_ref()
                        .expect("checked by the caller"),
                    i,
                    1,
                )
            };
            self.lm_head
                .argmax(stream, &row, vocab, &mut values, &mut indices, &mut out_one)?;
        }
        Ok(())
    }

    /// Read back the last `Self::body_batch_decode`'s sampled ids.
    ///
    /// Synchronizes, for the reason [`Self::read_sampled`] does: a step is
    /// not finished until the host knows what to feed back in for every
    /// sequence.
    pub(super) fn read_batch_sampled(
        &self,
        stream: &Arc<CudaStream>,
    ) -> Result<Vec<i32>, ForwardError> {
        let host = Cuda::download(
            stream,
            self.batch_argmax_out
                .as_ref()
                .expect("checked by the caller"),
        )?;
        Cuda::synchronize(stream)?;
        Ok(host)
    }

    pub(super) fn launch_batch_argmax(
        &mut self,
        stream: &Arc<CudaStream>,
        rows: usize,
    ) -> Result<(), ForwardError> {
        let vocab = self.vocab;
        for i in 0..rows {
            let row = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.batch_logits.as_ref().expect("batch output enabled"),
                    i * vocab,
                    vocab,
                )
            };
            let mut values = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.batch_argmax_values
                        .as_ref()
                        .expect("batch output enabled"),
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut indices = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.batch_argmax_indices
                        .as_ref()
                        .expect("batch output enabled"),
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut output = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.batch_argmax_out
                        .as_ref()
                        .expect("batch output enabled"),
                    i,
                    1,
                )
            };
            self.lm_head
                .argmax(stream, &row, vocab, &mut values, &mut indices, &mut output)?;
        }
        Ok(())
    }

    pub(super) fn read_batch_sampled_into(
        &self,
        stream: &Arc<CudaStream>,
        host: &mut [i32],
    ) -> Result<(), ForwardError> {
        Cuda::copy_to_host(
            stream,
            self.batch_argmax_out
                .as_ref()
                .expect("checked by the caller"),
            0,
            host,
        )?;
        Cuda::synchronize(stream)?;
        Ok(())
    }
}
