//! Decode steps captured as device graphs.

use std::sync::Arc;

use cudarc::driver::{CudaGraph, CudaStream};
use llmcuda_backend::{Backend, CaptureScope, GraphCapture};
use llmcuda_cuda::Cuda;

use super::error::ForwardError;
use super::model::Forward;
use crate::models::qwen35moe::state::SequenceState;

/// One decode step, recorded once and launched as a unit.
///
/// Built by [`Forward::capture_step`] and launched by
/// [`Forward::replay_step`]. It holds device pointers into the `Forward` and
/// the `SequenceState` it was captured from, so replaying it against a
/// *different* pass or a different state would read and write the wrong
/// buffers — which is why neither of those is a parameter of the replay and
/// why this type carries no way to reach one.
pub struct StepGraph {
    graph: CudaGraph,
}

/// One batched decode step, recorded once and launched as a unit.
///
/// Built by [`Forward::capture_batch_step`] and launched by
/// [`Forward::replay_batch_step`]. It holds device pointers into the
/// batch-width `Forward` it was captured from and every [`SequenceState`] in
/// the batch — replaying it against a different pass, a different batch
/// width, or the states in a different order would read and write the wrong
/// buffers, the same way [`StepGraph`] cannot be replayed against a
/// different pass or state.
pub struct BatchStepGraph {
    graph: CudaGraph,
}

impl Forward {
    /// Record one whole step — embedding, forty blocks, LM head, argmax — as a
    /// CUDA graph, for [`Self::replay_step`] to launch at every later position.
    ///
    /// **Why.** A one-token step issues about 1,100 device operations, and
    /// `Forward::run` spends roughly 3 ms of host time issuing them against
    /// kernels that average 8.6 us. The GPU is idle for about 0.6 us between
    /// consecutive launches, which is ~0.63 ms per step, plus a ~0.31 ms host
    /// turnaround at the step boundary. A graph is the same sequence submitted
    /// as one object.
    ///
    /// **What made it possible.** Nothing in `Self::body` may take a value
    /// that changes between steps as a host argument, because a recorded
    /// launch keeps the arguments it was recorded with. The sequence position
    /// was the last one: the rotary embedding, the causal bound and the
    /// key/value append all read it from
    /// `SequenceState::publish_position`'s device scalar now.
    ///
    /// Capture executes nothing, so the state is not advanced and the caches
    /// are not written. It does have to run on a stream of its own — capture
    /// on the legacy default stream is rejected by the driver — so build the
    /// engine with `CudaContext::new_stream`.
    ///
    /// The bounds check that `GatedAttentionBlock::forward` makes against
    /// `max_seq` happens here, at the captured position, and cannot happen
    /// again inside a replay. [`Self::replay_step`] makes it itself.
    pub fn capture_step(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut SequenceState,
    ) -> Result<StepGraph, ForwardError> {
        if self.profile.is_some() {
            return Err(ForwardError::CaptureWhileProfiling);
        }
        // A captured pass must bind the scalar rotary path: the graph
        // replays whatever kernel and buffer it recorded, and decode never
        // uses per-token rotary positions.
        assert!(
            !self.mrope_active,
            "capture with mrope active would bake the per-token rotary path into a decode graph"
        );
        assert!(
            self.staged_rows.is_empty(),
            "capture with staged image rows would bake an injection into a decode graph"
        );
        // The capture must be told about the position and the token count
        // before it starts, or the calls that publish them are recorded --
        // and a copy from pageable host memory is not something a graph may
        // contain.
        self.publish_inputs(stream, state, &vec![0i32; self.tokens])?;
        // Single-stream decode wants one block per split: at N=1 the
        // splits are already one thin wave and fewer blocks just halve the
        // memory parallelism (measured -13% at 32K). Reset here so a batch
        // capture that ran earlier on these shared kernels cannot leak its
        // narrower launch into this capture. Bit-identical either way.
        for block in &mut self.attention {
            block.set_decode_mma_blocks(0);
        }
        // Workers capture concurrently on three dedicated runtime threads.
        // Global mode lets unrelated CUDA work in either sibling thread
        // invalidate this stream's capture; thread-local mode scopes that
        // restriction to the worker that owns this context and stream.
        Cuda::begin_capture(stream, CaptureScope::ThreadLocal)?;
        // Whatever happens, the capture has to be closed before the error is
        // returned, or the stream stays in capture mode and every later launch
        // on it fails.
        let recorded = self
            .body(stream, state, &mut |_, _, _| {})
            .and_then(|()| self.launch_argmax(stream));
        let graph = Cuda::end_capture(stream);
        recorded?;
        let graph = graph?.ok_or(ForwardError::EmptyCapture)?;
        Cuda::prepare_graph(&graph)?;
        Ok(StepGraph { graph })
    }

    /// Launch a captured step at the state's current position and return the
    /// sampled token id.
    ///
    /// The host work is three things: two small copies in, one graph launch,
    /// four bytes out.
    pub fn replay_step(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut SequenceState,
        graph: &StepGraph,
        token_ids: &[i32],
    ) -> Result<i32, ForwardError> {
        if token_ids.len() != self.tokens {
            return Err(ForwardError::WrongTokenCount {
                expected: self.tokens,
                got: token_ids.len(),
            });
        }
        // The check `GatedAttentionBlock::forward` makes on every ordinary
        // pass. A replay never enters that function, so this is the only thing
        // standing between a too-long sequence and a cache overrun.
        if state.position() + self.tokens > state.max_seq() {
            return Err(ForwardError::CacheExhausted {
                position: state.position(),
                tokens: self.tokens,
                max_seq: state.max_seq(),
            });
        }
        self.publish_inputs(stream, state, token_ids)?;
        Cuda::launch_graph(&graph.graph)?;
        let id = self.read_sampled(stream)?;
        state.advance(self.tokens);
        Ok(id)
    }

    /// Record one batched decode step — embedding, forty blocks (Gated
    /// DeltaNet batched, Gated Attention looped per sequence), the LM head
    /// and every sequence's argmax — as a CUDA graph, for
    /// [`Self::replay_batch_step`] to launch at every later step.
    ///
    /// This is [`Self::capture_step`]'s reasoning, one level up: batched
    /// decode issues `states.len()` small launches per layer for the two
    /// steps `GdnBlock::forward_batch_decode` cannot batch and for the three
    /// steps `GatedAttentionBlock::forward_batch_decode` cannot, on top of
    /// the calls that are already batched. `bench_decode_batch` shows what
    /// that costs uncaptured. A graph is the same sequence of launches
    /// submitted as one object, the same trade `capture_step` already makes
    /// for a single sequence's ~1,100 operations, at `states.len()` times the
    /// operation count.
    ///
    /// The same constraints apply, for the same reasons: nothing in
    /// `Self::body_batch_decode` may take a value that changes between
    /// steps as a host argument, which is why every sequence's position lives
    /// in that [`SequenceState`]'s own device scalar and is read from there,
    /// not passed in. `self` and `states` must be the exact objects passed to
    /// every later [`Self::replay_batch_step`] — the graph holds their device
    /// pointers, not a description of the computation.
    pub fn capture_batch_step(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [SequenceState],
    ) -> Result<BatchStepGraph, ForwardError> {
        if self.profile.is_some() {
            return Err(ForwardError::CaptureWhileProfiling);
        }
        // A captured pass must bind the scalar rotary path: the graph
        // replays whatever kernel and buffer it recorded, and decode never
        // uses per-token rotary positions.
        assert!(
            !self.mrope_active,
            "capture with mrope active would bake the per-token rotary path into a decode graph"
        );
        assert!(
            self.staged_rows.is_empty(),
            "capture with staged image rows would bake an injection into a decode graph"
        );
        let n = self.tokens;
        self.check_batch_shape(states, &self.batch_zero_tokens)?;
        // As `capture_step`: the capture must already know about the token
        // ids and every sequence's position before it starts, or the copies
        // that publish them would be recorded into the graph, and a copy
        // from pageable host memory cannot be.
        Cuda::copy_from_host(stream, &self.batch_zero_tokens, &mut self.d_tokens, 0)?;
        self.moe.publish_tokens(stream, n)?;
        for (dst, state) in self
            .batch_positions_host
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(states.iter())
        {
            let pos = state.position() as i32;
            dst[0] = pos;
            dst[1] = pos + state.rope_delta();
        }
        Cuda::copy_from_host(
            stream,
            &self.batch_positions_host,
            self.batch_positions
                .as_mut()
                .expect("enabled batch decode has positions"),
            0,
        )?;
        // Each worker owns its stream on a dedicated OS thread, and all three
        // workers may lazily capture a new batch width at the same time.
        // Three or more concurrent sequence-local decode-attention calls
        // overflow the 288 resident-block budget at one block per split, so
        // the batch capture bakes 48 blocks per call: at the 96 logical
        // splits the kernels default to, each block computes exactly two
        // splits, the three calls' 288 blocks fill one wave, and the
        // partials are bit-identical at any block count — the block choice
        // is scheduling, not numerics (the split count is numerics, gated
        // separately; see MMA_DECODE_SPLITS, which carries the
        // measurement). Below three sequences the default already fits one
        // wave and stays.
        let batch_blocks = if n >= 3 { 48 } else { 0 };
        for block in &mut self.attention {
            block.set_decode_mma_blocks(batch_blocks);
        }
        // Global capture mode makes those independent contexts interfere.
        Cuda::begin_capture(stream, CaptureScope::ThreadLocal)?;
        let recorded = self.body_batch_decode(stream, states, &mut |_, _, _| {});
        let graph = Cuda::end_capture(stream);
        recorded?;
        let graph = graph?.ok_or(ForwardError::EmptyCapture)?;
        Cuda::prepare_graph(&graph)?;
        Ok(BatchStepGraph { graph })
    }

    /// Launch a captured batched step and return one sampled id per sequence,
    /// in `states` order.
    ///
    /// `states` must be the exact states [`Self::capture_batch_step`] was
    /// called with, in the same order; see [`BatchStepGraph`].
    pub fn replay_batch_step(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [SequenceState],
        graph: &BatchStepGraph,
        token_ids: &[i32],
    ) -> Result<Vec<i32>, ForwardError> {
        let mut output = Vec::with_capacity(self.tokens);
        self.replay_batch_step_into(stream, states, graph, token_ids, &mut output)?;
        Ok(output)
    }

    /// Allocation-free sibling of [`Self::replay_batch_step`].
    ///
    /// `output` must already have room for the fixed batch width. Serving
    /// runtimes reserve it at startup and reuse it across decode rounds.
    pub fn replay_batch_step_into(
        &mut self,
        stream: &Arc<CudaStream>,
        states: &mut [SequenceState],
        graph: &BatchStepGraph,
        token_ids: &[i32],
        output: &mut Vec<i32>,
    ) -> Result<(), ForwardError> {
        let n = self.tokens;
        if token_ids.len() != n {
            return Err(ForwardError::BatchWidth {
                expected: n,
                got: token_ids.len(),
                what: "token_ids",
            });
        }
        for state in states.iter() {
            if state.position() + 1 > state.max_seq() {
                return Err(ForwardError::CacheExhausted {
                    position: state.position(),
                    tokens: 1,
                    max_seq: state.max_seq(),
                });
            }
        }
        self.publish_batch_inputs(stream, states, token_ids)?;
        Cuda::launch_graph(&graph.graph)?;
        if output.capacity() < n {
            return Err(ForwardError::BatchWidth {
                expected: n,
                got: output.capacity(),
                what: "sample output capacity",
            });
        }
        output.resize(n, 0);
        self.read_batch_sampled_into(stream, output)?;
        for state in states.iter_mut() {
            state.advance(1);
        }
        Ok(())
    }
}
