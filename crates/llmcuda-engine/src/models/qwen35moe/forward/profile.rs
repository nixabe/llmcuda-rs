//! Device time by stage, and the names of what a trace taps.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaStream};
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_model::config::LayerKind;

use super::error::ForwardError;
use super::model::Forward;

/// One timed span inside [`Forward::run`].
///
/// The spans partition the pass exactly: they are consecutive, none overlaps,
/// and their sum is the pass. That is what makes a percentage column
/// meaningful rather than merely suggestive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Zeroing the 30 Gated DeltaNet states and uploading the token ids.
    Reset,
    /// The `get_rows` embedding gather.
    Embed,
    /// One block's mixer — Gated DeltaNet or Gated Attention.
    Mixer { layer: u32, kind: LayerKind },
    /// One block's MoE: post-mixer norm, router, dispatch, grouped GEMM,
    /// shared expert, combine, residual add.
    Moe { layer: u32 },
    /// The final RMSNorm over all positions.
    FinalNorm,
    /// The last-position row copy and the LM head GEMV.
    LmHead,
}

/// Which point inside one layer a diagnostic waypoint was read at.
///
/// Every pass tags its waypoints this way; the ordinary entry points pass a
/// callback that ignores the tag, and the `*_with_stage_waypoints` siblings
/// are the ones that read it — the batch-vs-single-stream divergence audit's
/// instrumentation. `Stage` above exists for GPU-time profiling of the same
/// pass and is a different axis: this one names *what buffer* a callback is
/// looking at, not how long it took to produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaypointStage {
    /// Right after the embedding gather, before any layer runs.
    Embed,
    /// Right after the layer's mixer (Gated DeltaNet or Gated Attention),
    /// before the MoE block folds it into the residual stream. This is the
    /// buffer a divergence audit needs to tell "the mixer introduced this"
    /// from "the MoE block introduced this". [`Forward::run`]'s own callback
    /// filters this stage out, so the buffer stays private to the audit.
    Mixer,
    /// Right after the layer's MoE block, once its residual add has landed
    /// in the hidden state that feeds the next layer.
    Moe,
}

impl std::fmt::Display for Stage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Reset => write!(f, "reset"),
            Self::Embed => write!(f, "embed"),
            Self::Mixer { layer, kind } => {
                let k = match kind {
                    LayerKind::GatedDeltaNet => "gdn",
                    LayerKind::GatedAttention => "attn",
                };
                write!(f, "mixer[{layer}:{k}]")
            }
            Self::Moe { layer } => write!(f, "moe[{layer}]"),
            Self::FinalNorm => write!(f, "final_norm"),
            Self::LmHead => write!(f, "lm_head"),
        }
    }
}

/// A per-stage GPU timeline for one pass, recorded with CUDA events.
///
/// # Why events and not `Instant`
///
/// Every launch in this pass is asynchronous, so a host clock read between two
/// stages measures *launch* time, not work. Getting wall clock out of an
/// `Instant` would need a `cuStreamSynchronize` per stage — 84 of them — which
/// drains the pipeline 84 times and inflates the total by far more than the
/// thing being measured. `cuEventRecord` is a stream-ordered marker: it costs
/// one enqueue at record time and the host reads the timeline once, after the
/// pass, from `cuEventElapsedTime`.
///
/// The events are created once, at [`Forward::enable_profiling`], and reused
/// every pass — `AGENTS.md` rule 6 forbids allocating on this path, and that
/// applies to the instrumentation as much as to the pass.
///
/// The residual overhead is real but small, and it is measured rather than
/// assumed: run `bench_forward` with and without `LLMCUDA_PROFILE` and the
/// difference is the instrumentation. See `docs/BENCHMARKS.md`.
pub struct StageProfile {
    events: Vec<CudaEvent>,
    stages: Vec<Stage>,
    cursor: usize,
}

impl StageProfile {
    /// `spans` timed spans need `spans + 1` boundary markers.
    pub(super) fn new(ctx: &Arc<CudaContext>, spans: usize) -> Result<Self, ForwardError> {
        let mut events = Vec::with_capacity(spans + 1);
        for _ in 0..=spans {
            // The default flag keeps timing enabled; `new_event(None)` would
            // create the event with `CU_EVENT_DISABLE_TIMING` and
            // `elapsed_ms` would then fail.
            events.push(Cuda::new_event(ctx, EventKind::Timing)?);
        }
        Ok(Self {
            events,
            stages: Vec::with_capacity(spans),
            cursor: 0,
        })
    }

    /// Record the opening marker and forget the previous pass.
    pub(super) fn begin(&mut self, stream: &Arc<CudaStream>) -> Result<(), ForwardError> {
        self.stages.clear();
        self.cursor = 0;
        Cuda::record_event(&self.events[0], stream)?;
        self.cursor = 1;
        Ok(())
    }

    /// Close the span named `stage` at the stream's current position.
    pub(super) fn mark(
        &mut self,
        stream: &Arc<CudaStream>,
        stage: Stage,
    ) -> Result<(), ForwardError> {
        Cuda::record_event(&self.events[self.cursor], stream)?;
        self.cursor += 1;
        self.stages.push(stage);
        Ok(())
    }

    /// The last pass's timeline, in milliseconds of GPU time per span.
    ///
    /// Synchronizes on the events it reads, so it is safe to call immediately
    /// after `run` returns.
    pub fn spans(&self) -> Result<Vec<(Stage, f64)>, ForwardError> {
        let mut out = Vec::with_capacity(self.stages.len());
        for (i, &stage) in self.stages.iter().enumerate() {
            let ms = Cuda::elapsed_ms(&self.events[i], &self.events[i + 1])?;
            out.push((stage, ms as f64));
        }
        Ok(out)
    }
}

impl Forward {
    /// Start recording a per-stage GPU timeline on every subsequent [`Self::run`].
    ///
    /// Off by default: `bench_forward`'s figure must stay the uninstrumented
    /// one. The events are allocated here, once, so enabling this does not
    /// allocate on the pass itself.
    pub fn enable_profiling(&mut self, ctx: &Arc<CudaContext>) -> Result<(), ForwardError> {
        // Reset, embed, a mixer and a MoE per block, the final norm, the head.
        let spans = 2 * self.config.num_layers as usize + 4;
        self.profile = Some(StageProfile::new(ctx, spans)?);
        Ok(())
    }

    /// Stop recording, and release the events.
    pub fn disable_profiling(&mut self) {
        self.profile = None;
    }

    /// The last pass's per-stage timeline, if [`Self::enable_profiling`] was called.
    pub fn profile(&self) -> Option<&StageProfile> {
        self.profile.as_ref()
    }

    /// Close a timed span, when profiling is on.
    #[inline]
    pub(super) fn mark(
        &mut self,
        stream: &Arc<CudaStream>,
        stage: Stage,
    ) -> Result<(), ForwardError> {
        match &mut self.profile {
            Some(p) => p.mark(stream, stage),
            None => Ok(()),
        }
    }
}
