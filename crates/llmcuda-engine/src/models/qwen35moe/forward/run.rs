//! One sequence through every layer: a piece of a prompt, or a step.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::lm_head::HeadTensor;
use llmcuda_model::K2Config;
use llmcuda_model::config::LayerKind;

use super::error::ForwardError;
use super::model::Forward;
use super::profile::{Stage, WaypointStage};
use crate::models::qwen35moe::block::moe::MoeBlockError;
use crate::models::qwen35moe::state::SequenceState;

/// Threads per block for the embedding gather.
pub(super) const EMBED_THREADS: u32 = 256;

impl Forward {
    /// Run the whole pass over `token_ids`, continuing `state`.
    ///
    /// `on_waypoint` is called with `(None, embedding)` once and then with
    /// `(Some(N), l_out_N)` after each of the 40 blocks, before the buffer is
    /// reused. That is what makes a wrong pass bisectable against the capture
    /// in one run rather than 40: a block whose output diverges while its
    /// input matched is the block at fault.
    ///
    /// The callback runs on the host, so it must synchronise if it reads.
    ///
    /// # Where this pass starts
    ///
    /// At `state.position()`. The attention blocks append their keys and
    /// values there and rotate by it, and the Gated DeltaNet blocks fold into
    /// whatever matrix the state already holds. So:
    ///
    /// - A fresh state, or one that has been [`SequenceState::reset`], gives a
    ///   **cold prefill**: position 0, zeroed recurrent state. That is a pure
    ///   function of `token_ids`, and it is what the oracle captured
    ///   (`state_predelta-N` is all zeros for every captured block), so it is
    ///   what a comparison against the capture requires.
    /// - A state left where a previous call finished gives a **continuation**,
    ///   which is what decode is.
    ///
    /// The distinction is the caller's, because the whole difference between
    /// prefill and decode is which of the two they want, and a pass that
    /// always resets can only ever be the first. Forgetting to reset is not silent: a second
    /// cold prefill through a used state resumes the previous prompt's
    /// convolution taps and recurrent matrix, and produces a completely
    /// different, entirely finite result.
    pub fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut SequenceState,
        token_ids: &[i32],
        mut on_waypoint: impl FnMut(Option<u32>, &CudaSlice<f32>),
    ) -> Result<(), ForwardError> {
        // The mixer probe is [`Self::run_with_stage_waypoints`]'s alone; this
        // callback keeps the two it always had.
        self.run_tagged(stream, state, token_ids, &mut |layer, stage, buf| {
            if stage != WaypointStage::Mixer {
                on_waypoint(layer, buf);
            }
        })
    }

    /// [`Self::run`] over the first `token_ids.len()` rows of this pass: a
    /// prompt piece shorter than the width the pass was built for, run
    /// without padding and without a pass of its own.
    ///
    /// Without it a piece runs as the largest prebuilt widths that fit, so an
    /// 877-token prompt costs eight passes, each re-reading every weight. Here
    /// every launch is sized to the piece: the gather, both mixers (handed
    /// exact-length views of their activations and scratch, so each length
    /// check inside them still holds) and the feed-forward block (whose device
    /// token count gates its launches, a mixture's as well as a dense one's,
    /// and whose fp16 projections take the live rows). The state advances by the piece; [`Self::final_norm`]
    /// holds the piece's rows first, then stale ones; the logits are the
    /// piece's last row's.
    ///
    /// The piece runs with this pass's kernels. At `MMA_SPLIT_TOKENS` rows
    /// and above those are the kernels a pass of the piece's own width would
    /// take, and the result is that pass's to the bit (`tests/prefix_pass.rs`).
    /// A mixture's narrower passes round differently from its wide ones; its
    /// result is the full pass's first rows to the bit.
    /// Below it a pass built that narrow takes the small-batch GEMVs where
    /// this one takes the tensor cores: the same model at a different
    /// rounding, which is why the runtime decomposes such pieces instead.
    ///
    /// Text only: a pass with image rows staged or per-token rotary
    /// positions, or a K2-Horizon pass, is refused (those paths have not been
    /// checked at a partial width), as is an empty piece or one longer than
    /// the pass.
    pub fn run_prefix(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut SequenceState,
        token_ids: &[i32],
    ) -> Result<(), ForwardError> {
        let n = token_ids.len();
        if n == 0 || n > self.tokens {
            return Err(ForwardError::WrongTokenCount {
                expected: self.tokens,
                got: n,
            });
        }
        if !self.staged_rows.is_empty() || self.mrope_active {
            return Err(ForwardError::PrefixUnsupported(
                "image rows or per-token positions",
            ));
        }
        if !self.runs_prefixes() {
            return Err(ForwardError::PrefixUnsupported("a K2-Horizon pass"));
        }
        self.active = n;
        let result = self.run_active(stream, state, token_ids, &mut |_, _, _| {});
        self.active = self.tokens;
        result
    }

    /// Whether [`Self::run_prefix`] covers this model.
    pub fn runs_prefixes(&self) -> bool {
        self.k2_ops.is_none()
    }

    fn run_tagged(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut SequenceState,
        token_ids: &[i32],
        on_waypoint: &mut impl FnMut(Option<u32>, WaypointStage, &CudaSlice<f32>),
    ) -> Result<(), ForwardError> {
        if token_ids.len() != self.tokens {
            return Err(ForwardError::WrongTokenCount {
                expected: self.tokens,
                got: token_ids.len(),
            });
        }
        self.run_active(stream, state, token_ids, on_waypoint)
    }

    /// The pass over `self.active` rows, `token_ids` among them.
    fn run_active(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut SequenceState,
        token_ids: &[i32],
        on_waypoint: &mut impl FnMut(Option<u32>, WaypointStage, &CudaSlice<f32>),
    ) -> Result<(), ForwardError> {
        // A state built for a different model would index the wrong cache in
        // the middle of the pass, so it is checked once at the edge instead.
        let (gdn_layers, attn_layers) = (self.gdn_weights.len(), self.attention.len());
        if state.gdn_layers() != gdn_layers || state.attention_layers() != attn_layers {
            return Err(ForwardError::StateShape {
                expected_gdn: gdn_layers,
                expected_attention: attn_layers,
                got_gdn: state.gdn_layers(),
                got_attention: state.attention_layers(),
            });
        }

        if let Some(p) = &mut self.profile {
            p.begin(stream)?;
        }

        self.publish_inputs(stream, state, token_ids)?;
        self.body(stream, state, on_waypoint)?;
        // Last, and only on success: every block has now appended, so the
        // state's claim about how many positions its caches hold is true.
        // Advancing earlier would leave a failed pass claiming positions that
        // no cache was written for, and the next call would read them.
        state.advance(self.active);
        Ok(())
    }

    /// Diagnostic-only sibling of [`Self::run`]: the same pass, with
    /// `on_waypoint` also called right after each layer's mixer (Gated
    /// DeltaNet or Gated Attention), tagged [`WaypointStage::Mixer`], in
    /// addition to the post-embed and post-MoE calls `run` makes.
    ///
    /// Built for the batch-vs-single-stream divergence audit: telling "the
    /// mixer already disagreed" from "the mixer agreed and MoE introduced the
    /// disagreement" needs the buffer `run`'s callback never exposes. It runs
    /// the same `Self::body` the golden test and `capture_step` do, so an
    /// audit cannot measure a path the engine does not take.
    pub fn run_with_stage_waypoints(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut SequenceState,
        token_ids: &[i32],
        mut on_waypoint: impl FnMut(Option<u32>, WaypointStage, &CudaSlice<f32>),
    ) -> Result<(), ForwardError> {
        self.run_tagged(stream, state, token_ids, &mut on_waypoint)
    }

    /// The two per-step host inputs: the token ids and the position.
    ///
    /// Split out of `Self::body` because these are the only two operations
    /// in a pass that read host memory, and a CUDA graph capture cannot
    /// contain a copy from a pageable host pointer. They run before the graph
    /// launches instead, on the same stream, which orders them ahead of
    /// everything the graph does.
    pub(super) fn publish_inputs(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut SequenceState,
        token_ids: &[i32],
    ) -> Result<(), ForwardError> {
        Cuda::copy_from_host(stream, token_ids, &mut self.d_tokens, 0)?;
        state
            .publish_position(stream)
            .map_err(ForwardError::State)?;
        self.moe.publish_tokens(stream, self.active)?;
        Ok(())
    }

    /// Everything from the embedding gather to the LM head: launches only.
    ///
    /// Nothing in here reads host memory, allocates, or synchronizes, and
    /// nothing takes the sequence position as an argument — that is what makes
    /// it capturable as a CUDA graph and replayable at every later position.
    ///
    /// `on_waypoint` fires at all three [`WaypointStage`]s. Every caller
    /// supplies one — the graph capture a no-op, [`Forward::run`] one that
    /// drops the mixer probe — so there is one loop rather than a diagnostic
    /// copy of it that can drift from what the engine runs.
    pub(super) fn body(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut SequenceState,
        on_waypoint: &mut impl FnMut(Option<u32>, WaypointStage, &CudaSlice<f32>),
    ) -> Result<(), ForwardError> {
        self.mark(stream, Stage::Reset)?;
        self.embed(stream)?;
        // Image spans: overwrite the placeholder rows the gather just wrote
        // with the projector's embeddings. Empty on every decode step and on
        // every captured pass (asserted at capture), so the text path takes
        // no branch and records no copy.
        if !self.staged_rows.is_empty() {
            let stage = self
                .image_stage
                .as_ref()
                .expect("staged rows imply an enabled stage");
            let h = self.hidden;
            for &(dst_token, stage_row, n_rows) in &self.staged_rows {
                // SAFETY: bounds were checked when the rows were staged.
                let src = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        stage,
                        stage_row * h,
                        n_rows * h,
                    )
                };
                let mut dst = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &self.hidden_state,
                        dst_token * h,
                        n_rows * h,
                    )
                };
                Cuda::copy_all(stream, &*src, &mut *dst)?;
            }
        }
        self.mark(stream, Stage::Embed)?;
        on_waypoint(None, WaypointStage::Embed, &self.hidden_state);

        let (mut gdn_slot, mut attn_slot) = (0usize, 0usize);
        for layer in 0..self.config.num_layers {
            // 1. the mixer, into `attn_residual-N`.
            let kind = self.config.layer_kind(layer);
            match kind {
                LayerKind::GatedDeltaNet if self.active == self.tokens => {
                    self.gdn.forward(
                        stream,
                        &self.gdn_weights[gdn_slot],
                        self.gdn_int8.get(gdn_slot).and_then(Option::as_ref),
                        state.gdn_mut(gdn_slot),
                        &self.hidden_state,
                        &mut self.mixer_out,
                    )?;
                    gdn_slot += 1;
                }
                LayerKind::GatedDeltaNet => {
                    let (input, mut output) = self.active_rows(stream);
                    self.gdn.forward(
                        stream,
                        &self.gdn_weights[gdn_slot],
                        self.gdn_int8.get(gdn_slot).and_then(Option::as_ref),
                        state.gdn_mut(gdn_slot),
                        &input,
                        &mut output,
                    )?;
                    gdn_slot += 1;
                }
                LayerKind::GatedAttention => {
                    let pos_offset = state.position();
                    let (cache, positions, rope_scalar) = state.kv_and_positions_mut(attn_slot);
                    let rope = if self.mrope_active {
                        crate::models::qwen35moe::block::attention::RopeSource::PerToken(
                            &self.d_mrope,
                        )
                    } else {
                        crate::models::qwen35moe::block::attention::RopeSource::Scalar(rope_scalar)
                    };
                    if self.active == self.tokens {
                        self.attention[attn_slot].forward(
                            stream,
                            &mut self.attn_scratch,
                            &self.hidden_state,
                            cache,
                            pos_offset,
                            positions,
                            rope,
                            &mut self.mixer_out,
                        )?;
                    } else {
                        let (input, mut output) = self.active_rows(stream);
                        self.attention[attn_slot].forward(
                            stream,
                            &mut self.attn_scratch,
                            &input,
                            cache,
                            pos_offset,
                            positions,
                            rope,
                            &mut output,
                        )?;
                    }
                    attn_slot += 1;
                }
            }
            self.mark(stream, Stage::Mixer { layer, kind })?;
            on_waypoint(Some(layer), WaypointStage::Mixer, &self.mixer_out);

            // 2. the MoE, whose residual is the mixer output and whose
            //    `l_out` becomes the next block's input.
            self.moe.forward(
                stream,
                &self.moe_weights[layer as usize],
                &self.mixer_out,
                self.active,
                &mut self.ffn_out,
                &mut self.hidden_state,
            )?;
            self.mark(stream, Stage::Moe { layer })?;
            on_waypoint(Some(layer), WaypointStage::Moe, &self.hidden_state);
        }

        // 3. `h_nextn`: the final norm, all positions.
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
        } else if self.active == self.tokens {
            self.layer_ops.rms_norm(
                stream,
                &self.hidden_state,
                &self.w_output_norm,
                &mut self.final_norm,
                self.tokens,
                self.hidden,
                self.rms_eps,
            )?;
        } else {
            let rows = self.active * self.hidden;
            // SAFETY: `active < tokens` rows of two `[tokens][hidden]` buffers;
            // both views die at the end of this block.
            let (input, mut output) = unsafe {
                (
                    crate::device::cuda::viewslice::subslice(stream, &self.hidden_state, 0, rows),
                    crate::device::cuda::viewslice::subslice(stream, &self.final_norm, 0, rows),
                )
            };
            self.layer_ops.rms_norm(
                stream,
                &input,
                &self.w_output_norm,
                &mut output,
                self.active,
                self.hidden,
                self.rms_eps,
            )?;
        }
        self.mark(stream, Stage::FinalNorm)?;

        // 4. `result_output`: llama.cpp's `get_rows(cur, inp_out_ids)` keeps
        //    only the positions it was asked for, which for a prefill is the
        //    last. Selecting it here rather than running the 540 MB head over
        //    all 19 is the same arithmetic and 19x less bandwidth.
        //
        //    A decision model has no use for logits — its head reads
        //    `final_norm` — and llama.cpp's `clef` graph computes none, so the
        //    head's full read of the output matrix is skipped there.
        if !self.config.has::<llmcuda_model::DecisionConfig>() {
            let last = (self.active - 1) * self.hidden;
            Cuda::copy(
                stream,
                &self.final_norm,
                last,
                &mut self.last_hidden,
                0,
                self.hidden,
            )?;
            self.lm_head.forward(
                stream,
                HeadTensor {
                    bytes: &self.w_lm_head,
                    format: self.lm_head_format,
                },
                &self.last_hidden,
                1,
                &mut self.logits,
            )?;
        }
        self.mark(stream, Stage::LmHead)?;
        Ok(())
    }

    /// The residual stream and the mixer output, narrowed to the pass's live
    /// rows: what a mixer is handed during [`Self::run_prefix`].
    ///
    /// The views alias `hidden_state` and `mixer_out` without borrowing them,
    /// so they must be dropped before either buffer is — which, as locals of
    /// one loop iteration in [`Self::body`], they are.
    fn active_rows(
        &self,
        stream: &Arc<CudaStream>,
    ) -> (ManuallyDrop<CudaSlice<f32>>, ManuallyDrop<CudaSlice<f32>>) {
        let rows = self.active * self.hidden;
        // SAFETY: `active <= tokens`, and both buffers hold `tokens * hidden`
        // floats; the views are dropped within the layer that uses them.
        unsafe {
            (
                crate::device::cuda::viewslice::subslice(stream, &self.hidden_state, 0, rows),
                crate::device::cuda::viewslice::subslice(stream, &self.mixer_out, 0, rows),
            )
        }
    }

    /// `get_rows(token_embd.weight, ids)` into the residual stream.
    pub(super) fn embed(&mut self, stream: &Arc<CudaStream>) -> Result<(), ForwardError> {
        let cfg = LaunchDims {
            grid_dim: (self.active as u32, 1, 1),
            block_dim: (EMBED_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let hidden_i32 = self.hidden as i32;
        let tokens_i32 = self.active as i32;
        let mut builder = Cuda::launch(stream, &self.embed_fn);
        builder
            .arg(&*self.w_token_embd)
            .arg(&self.d_tokens)
            .arg(&mut self.hidden_state)
            .arg(&hidden_i32)
            .arg(&tokens_i32);
        // The Q8_0 gather is a distinct entry point with a five-argument
        // signature; every other format goes through `fwd_embed_quant`, which
        // takes the format as a sixth.
        if self.embed_code >= 0 {
            builder.arg(&self.embed_code);
        }
        // SAFETY: one block per token slot, returning above `n_tokens`; the
        // output holds `tokens * hidden` floats and the in-row loop is bounded
        // by `hidden`. `embed_fn` is the entry point for the table's own
        // format, and the table was checked at construction to hold exactly
        // `vocab * hidden` elements *in that format*, so the last byte a row
        // reaches — `(ids[t] + 1) * row_stride - 1` for either stride — is
        // inside it for any `ids[t] < vocab`. The vocabulary itself bounds
        // that, and a token id outside it is the caller's to reject.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}
