//! What the runtime keeps of a sequence, and of the drafters.

use llmcuda_grammar::ToolConstraint;
use llmcuda_model::ModelConfig;
use llmcuda_sched::spec::SelfSpeculator;

use crate::SequenceState;
use crate::cache::trail::Trail;
use crate::drafting::dflash::{DFlashDraftCache, DFlashForward};
use crate::image::ImagePlacement;
use crate::models::qwen35moe::block::attention::KvCache;
use crate::models::qwen35moe::block::mtp::MtpBlock;
use crate::sampling::Sampler;
use crate::sampling::picker::argmax;
use crate::serving::decision::DecisionSpans;

/// One sequence's half of the MTP draft head: its own key/value cache and
/// the seed hidden state for the next draft chain.
pub(super) struct MtpSequence {
    /// The draft head's own KV cache — entirely separate from the target's.
    /// Sized `full_seq_len + drafts` so a chain drafted right at the output
    /// cap still has slots to write into (its tail is truncated, not run).
    pub(super) cache: KvCache,
    /// The target's `final_norm` row at the last computed position — the
    /// producer of `next_token`. During prefill this doubles as the
    /// cross-chunk carry for the shifted-right catch-up input; after a
    /// verify step it is refreshed from the row that produced the last
    /// emitted token. Zero before any position is computed, which is the
    /// defined seed for position 0.
    pub(super) pending_h: cudarc::driver::CudaSlice<f32>,
}

/// The runtime's half of the MTP draft head: one set of weights, one block
/// per prefill/draft shape, and the step scratch the drafting chain reuses
/// (AGENTS.md rule 6: nothing here allocates per step).
pub(super) struct MtpRuntime {
    /// `(tokens, block)` per shape. Prefill shapes (chunk, retention
    /// interval, tails) are built without the LM head; widths
    /// `1..=max_batch` carry it, because they both draft and serve as the
    /// narrow catch-up remainder shapes. All share one upload of the
    /// block-40 MoE expert weights.
    pub(super) shapes: Vec<(usize, MtpBlock)>,
    /// Shifted-`h` staging for catch-up and the chained draft `h`:
    /// `[largest shape][hidden]`.
    pub(super) h: cudarc::driver::CudaSlice<f32>,
    /// Per-sequence absolute-position scalars, `[max_batch]`; catch-up
    /// borrows element 0.
    pub(super) positions: cudarc::driver::CudaSlice<i32>,
    /// Host staging for `positions`.
    pub(super) pos_host: Vec<i32>,
    /// Tokens drafted per step (the verify window is this plus one).
    pub(super) drafts: usize,
    pub(super) hidden: usize,
    /// For sizing per-sequence draft caches at admission.
    pub(super) config: ModelConfig,
}

/// The runtime's half of the DFlash drafter: the forward (kernels, staged
/// feature rows, step scratch) and the tap map the target's waypoints key
/// into.
pub(super) struct DFlashRuntime {
    pub(super) fwd: DFlashForward,
    /// Tokens drafted per step.
    pub(super) drafts: usize,
    /// `tap_at[l] = Some(k)` when the target's `Moe` waypoint at layer `l`
    /// is tap `k` — i.e. `l + 1` is `target_layers[k]`, the layer whose
    /// *input* the drafter's `fc` consumes.
    pub(super) tap_at: Vec<Option<usize>>,
}

pub(super) struct RuntimeSequence {
    pub(super) state: Option<SequenceState>,
    pub(super) prompt: Vec<i32>,
    pub(super) prefilled: usize,
    pub(super) next_token: Option<i32>,
    pub(super) spec: Option<SelfSpeculator>,
    /// The MTP draft head's per-sequence state, when MTP serving is on and
    /// the sequence is eligible (text-only, not restored from a snapshot —
    /// a restored prefix was never caught up in the draft cache, and
    /// drafting over a hole would propose from garbage attention).
    pub(super) mtp: Option<MtpSequence>,
    /// The DFlash drafter's per-sequence caches, same eligibility rules.
    pub(super) dflash: Option<DFlashDraftCache>,
    pub(super) draft: Vec<i32>,
    pub(super) emitted: u32,
    pub(super) max_output: u32,
    pub(super) trail: Trail,
    /// `None` is greedy argmax, decided entirely on the device. `Some` pays a
    /// host round-trip per emitted token, only for this sequence.
    pub(super) sampler: Option<Sampler>,
    /// The request's tool-call grammar, if it offered tools. Idle — and free
    /// — until a `<tool_call>` or `<function=…>` trigger appears in the
    /// output; from there it masks every step, which costs this sequence the
    /// same host round-trip a sampler does.
    pub(super) constraint: Option<Box<ToolConstraint>>,
    /// The prompt's image spans, sorted. Empty for text-only requests.
    pub(super) images: Vec<ImagePlacement>,
    /// Projected image embeddings, all images concatenated in placement
    /// order, `sum(tokens) * hidden` f32. Encoded once at admission.
    pub(super) image_embeds: Option<cudarc::driver::CudaSlice<f32>>,
    /// Present for a decision request: its spans and the final hidden state
    /// of every prompt position, collected chunk by chunk.
    pub(super) decision: Option<DecisionSequence>,
}

/// A decision request's device-side state: the spans its head reads and
/// `[prompt][hidden]` f32 of final RMS-normed hidden states. Allocated at
/// admission like image embeddings — never on the per-step path.
pub(super) struct DecisionSequence {
    pub(super) spans: DecisionSpans,
    pub(super) hidden: cudarc::driver::CudaSlice<f32>,
}

impl RuntimeSequence {
    /// Whether this sequence's next token has to be picked on the host
    /// rather than taken from the device argmax: because it is sampled,
    /// because the grammar has to mask first, or because a constraint is
    /// still watching for its trigger and must not be handed a token it did
    /// not get to constrain first.
    pub(super) fn chooses_on_the_host(&self) -> bool {
        self.sampler.is_some() || self.constraint.is_some()
    }

    /// Pick one token from a logits row already on the host, with the
    /// grammar applied first.
    pub(super) fn choose(&mut self, logits: &mut [f32], scratch: &mut Vec<(f32, u32)>) -> i32 {
        if let Some(constraint) = self.constraint.as_mut() {
            constraint.mask(logits);
        }
        match self.sampler.as_mut() {
            Some(sampler) => sampler.sample(logits, scratch),
            None => argmax(logits),
        }
    }

    /// Advance the grammar over a token that was actually emitted.
    pub(super) fn observe(&mut self, token: i32) {
        if let Some(constraint) = self.constraint.as_mut() {
            constraint.observe(token);
        }
    }

    /// Whether the grammar is masking right now, which is what decides
    /// whether a drafted window may be chosen a token at a time.
    pub(super) fn is_masking(&self) -> bool {
        self.constraint
            .as_ref()
            .is_some_and(|constraint| constraint.is_masking())
    }
}
