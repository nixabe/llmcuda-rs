//! CUDA execution owned by one scheduler worker.
//!
//! This is deliberately separate from the host-only construction path used
//! by routing tests. [`crate::worker::Worker::bind_device`] installs one of
//! these after admission/cache geometry has been validated.

#[cfg(feature = "qwen")]
use llmcuda_backend::Backend;
#[cfg(feature = "qwen")]
use llmcuda_cuda::Cuda;
#[cfg(feature = "qwen")]
use std::collections::HashMap;
#[cfg(feature = "qwen")]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread::JoinHandle;
#[cfg(feature = "qwen")]
use std::time::Instant;

use cudarc::driver::DriverError;
#[cfg(feature = "qwen")]
use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_gguf::GgufError;
#[cfg(feature = "qwen")]
use llmcuda_gguf::GgufFile;
use llmcuda_model::ModelConfig;
#[cfg(feature = "qwen")]
use llmcuda_model::weights::WeightSchema;
use llmcuda_sched::ngram::NgramConfigError;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use llmcuda_sched::spec::SelfSpecConfig;
#[cfg(feature = "qwen")]
use llmcuda_sched::spec::{SelfSpecFactory, SelfSpeculator};
use smallvec::SmallVec;
#[cfg(feature = "qwen")]
use tracing::debug;

use crate::StateError;
#[cfg(feature = "qwen")]
use crate::block::attention::KvCache;
#[cfg(feature = "qwen")]
use crate::block::gdn_verify::GdnSnapshotRing;
#[cfg(feature = "qwen")]
use crate::block::mtp::{MtpBlock, MtpBlockError};
use crate::decision::DecisionSpans;
#[cfg(feature = "qwen")]
use crate::dflash::{DFlashDraftCache, DFlashError, DFlashForward, load_dflash_weights};
#[cfg(feature = "qwen")]
use crate::forward::{
    BatchStepGraph, Forward, ForwardError, WaypointStage, arena_holds_model_entry, host_holds,
};
use crate::image::SequenceImage;
#[cfg(feature = "qwen")]
use crate::image::{
    ImagePlacement, chunk_overlaps_images, fill_mrope_triples, rope_delta_at, validate_placements,
};
#[cfg(feature = "qwen")]
use crate::sampling::Sampler;
use crate::sampling::SamplingParams;
#[cfg(feature = "qwen")]
use crate::state::SnapshotArena;
use crate::state::{SequenceSnapshot, SnapshotSlots};
#[cfg(feature = "qwen")]
use crate::vision::VisionForward;
#[cfg(feature = "qwen")]
use crate::{DeviceWeights, LoadError, SequenceState};
use llmcuda_grammar::ToolConstraint;

/// Pinned snapshot capacity per worker when no budget is given: this many
/// attention intervals and a recurrent state for each. One such pair at the
/// default retention interval is 102.8125 MiB, so 24 consume 2.41 GiB per
/// worker and 7.23 GiB process-wide.
/// This stays below the host's locked-memory limit while covering eight
/// simultaneous retention points for each of the three serving sequences.
/// `--cache-ram` overrides it; see `docs/CLI.md`.
pub const DEFAULT_SNAPSHOT_SLOTS_PER_WORKER: usize = 24;

/// Default patch budget for the vision tower: 4096 patches = 1024
/// language-model tokens ≈ a one-megapixel image. Bounds the score
/// workspace at 4 heads × 4096² f16 = 128 MiB; `--image-max-tokens`
/// raises it.
pub const DEFAULT_MAX_IMAGE_PATCHES: usize = 4096;

/// Longest prompt a decision request may carry when the caller does not say:
/// Cloudflare's `encode_record` default `max_length`.
pub const DEFAULT_DECISION_MAX_POSITIONS: usize = 16_384;

/// Everything a device runtime needs beyond the model itself.
///
/// A struct rather than eight positional arguments because two of these are
/// `usize` counts that mean entirely different things, and swapping them
/// would compile.
#[derive(Debug, Clone)]
pub struct RuntimeConfig {
    /// Tokens per chunked-prefill step.
    pub prefill_chunk: usize,
    /// Widest decode batch this worker will be asked to run.
    pub max_batch: usize,
    /// Self-speculative (model-free) drafting, or `None` for none at all.
    pub spec: Option<SelfSpecConfig>,
    /// Tokens the trained MTP head drafts per step, or zero for no MTP.
    /// Mutually exclusive with `spec`; `crate::worker` enforces that by
    /// construction from the single `Speculation` enum.
    pub mtp_drafts: usize,
    /// DFlash drafter serving, or `None`. Mutually exclusive with the
    /// other drafters, enforced the same way.
    pub dflash: Option<DFlashServing>,
    /// Drop any draft shorter than this after truncation — a window too
    /// short to be worth a verify pass. Zero (the default) keeps every
    /// draft. llama.cpp's `--spec-draft-n-min`.
    pub draft_n_min: usize,
    /// Greedy confidence gate: the MTP and DFlash drafters stop drafting at
    /// the first token whose softmax probability under their own head falls
    /// below this. Zero (the default) skips the probability reduction
    /// entirely. llama.cpp's `--spec-draft-p-min`. The n-gram drafter has
    /// no distribution and ignores it.
    pub draft_p_min: f32,
    /// Tokens between retained GDN snapshots.
    pub retention_interval: usize,
    /// The pinned host snapshot arena. No intervals disables retention, and
    /// with it prefix sharing: a sequence that cannot check one out simply
    /// stops snapshotting and serves normally.
    ///
    /// qwen4exp publishes no snapshots and reads `states` alone: how many
    /// checkpoints of a sequence's recurrent state it keeps in host memory
    /// (`qwen4::serve`), none disabling its resumption.
    pub snapshot_slots: crate::state::SnapshotArenaSize,
    /// Most positions a slot's sequence may reserve: its share of the
    /// context. qwen4exp makes a sequence it will keep for this many.
    pub sequence_ceiling: usize,
    /// Whether the end-of-turn token ends a sequence. A fixed-width
    /// throughput benchmark sets this false so its measurement cannot
    /// silently shrink.
    pub stop_on_eos: bool,
    /// Vision tower (mmproj) GGUF to load, or `None` for text-only serving —
    /// in which case nothing vision-related is allocated and every request
    /// carrying images is refused.
    pub mmproj: Option<PathBuf>,
    /// qwen4exp: a GGUF holding the n-gram table to serve in place of the
    /// model file's own (one of the tables published beside a quant in
    /// another format), or `None` for the model's.
    pub engram_table: Option<PathBuf>,
    /// qwen4exp: how many layers, from the first, keep their routed experts
    /// in host memory for the device to read across the bus. 0 holds every
    /// one on the device.
    pub host_expert_layers: usize,
    /// qwen4exp: experts each of those layers keeps on the device, the
    /// ones its decode steps selected last. 0 keeps none.
    pub host_expert_cache: usize,
    /// Patch budget the vision tower is pre-allocated for (4 patches per
    /// language-model token). Ignored without `mmproj`.
    pub max_image_patches: usize,
    /// Longest prompt a decision request may carry; sizes the decision
    /// head's workspace. Ignored for a model without a decision head.
    pub decision_max_positions: usize,
}

/// What `Speculation::DFlash` needs beyond the draft count.
#[derive(Debug, Clone)]
pub struct DFlashServing {
    /// The drafter checkpoint.
    pub gguf: PathBuf,
    /// Tokens drafted per step (the scheduler's count, bounded by the
    /// drafter's trained block).
    pub drafts: usize,
    /// `muse-glimmer` only: every decoding sequence drafts, verified
    /// together on the integer tensor cores
    /// ([`crate::ServingConfig::dflash_batched`]).
    pub batched: bool,
}

#[derive(Debug)]
pub enum RuntimeError {
    Driver(DriverError),
    Gguf(GgufError),
    Schema(String),
    #[cfg(feature = "qwen")]
    Load(LoadError),
    #[cfg(feature = "qwen")]
    Forward(ForwardError),
    State(StateError),
    ZeroPrefillChunk,
    ZeroBatchWidth,
    DuplicateRequest(RequestId),
    UnknownRequest(RequestId),
    PromptLength {
        declared: u32,
        actual: usize,
    },
    TokenOutOfRange {
        token: i32,
        vocab: u32,
    },
    BatchTooWide {
        requested: usize,
        maximum: usize,
    },
    SnapshotPrefix {
        snapshot: usize,
        prompt: usize,
    },
    Speculation(NgramConfigError),
    /// Building or running the MTP draft head failed.
    #[cfg(feature = "qwen")]
    Mtp(MtpBlockError),
    /// Building or running the DFlash drafter failed.
    #[cfg(feature = "qwen")]
    DFlash(DFlashError),
    RuntimeStopped,
    /// The request carries images but this runtime loaded no mmproj.
    VisionNotEnabled,
    /// The vision tower failed to load or encode.
    Vision(String),
    /// A request's image placements are inconsistent with its prompt.
    ImagePlacement(String),
    /// A decision request is malformed, or the decision head failed.
    Decision(String),
    /// The `inkling2_loop` runtime refused a request or its forward failed.
    Inkling(String),
    /// The `qwen4exp` runtime refused a request or its forward failed.
    Qwen4(String),
    /// The `muse-glimmer` runtime refused a request or its forward failed.
    Muse(String),
}

impl core::fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::VisionNotEnabled => {
                write!(f, "request carries images but no --mmproj was loaded")
            }
            Self::Vision(e) => write!(f, "vision tower: {e}"),
            Self::ImagePlacement(e) => write!(f, "image placement: {e}"),
            Self::Decision(e) => write!(f, "decision: {e}"),
            Self::Gguf(e) => write!(f, "GGUF error: {e}"),
            Self::Schema(e) => write!(f, "model schema mismatch: {e}"),
            Self::Inkling(e) => write!(f, "inkling2_loop: {e}"),
            Self::Qwen4(e) => write!(f, "qwen4exp: {e}"),
            Self::Muse(e) => write!(f, "muse-glimmer: {e}"),
            #[cfg(feature = "qwen")]
            Self::Load(e) => write!(f, "weight load failed: {e}"),
            #[cfg(feature = "qwen")]
            Self::Forward(e) => write!(f, "forward pass failed: {e}"),
            Self::State(e) => write!(f, "sequence state failed: {e}"),
            Self::Speculation(e) => write!(f, "speculative decoding: {e}"),
            #[cfg(feature = "qwen")]
            Self::Mtp(e) => write!(f, "MTP draft head: {e}"),
            #[cfg(feature = "qwen")]
            Self::DFlash(e) => write!(f, "DFlash drafter: {e}"),
            Self::ZeroPrefillChunk => write!(f, "prefill chunk must be non-zero"),
            Self::ZeroBatchWidth => write!(f, "maximum decode batch must be non-zero"),
            Self::DuplicateRequest(id) => write!(f, "request {} is already resident", id.0),
            Self::UnknownRequest(id) => write!(f, "request {} has no device state", id.0),
            Self::PromptLength { declared, actual } => write!(
                f,
                "request declares {declared} prompt tokens but supplied {actual} ids"
            ),
            Self::TokenOutOfRange { token, vocab } => {
                write!(f, "token id {token} is outside vocabulary 0..{vocab}")
            }
            Self::BatchTooWide { requested, maximum } => write!(
                f,
                "scheduled decode batch {requested} exceeds prebuilt maximum {maximum}"
            ),
            Self::SnapshotPrefix { snapshot, prompt } => write!(
                f,
                "snapshot covers {snapshot} tokens but prompt contains {prompt}"
            ),
            Self::RuntimeStopped => write!(f, "device runtime thread stopped"),
        }
    }
}

impl core::error::Error for RuntimeError {}

impl From<DriverError> for RuntimeError {
    fn from(value: DriverError) -> Self {
        Self::Driver(value)
    }
}

#[cfg(feature = "qwen")]
impl From<MtpBlockError> for RuntimeError {
    fn from(value: MtpBlockError) -> Self {
        Self::Mtp(value)
    }
}

#[cfg(feature = "qwen")]
impl From<DFlashError> for RuntimeError {
    fn from(value: DFlashError) -> Self {
        Self::DFlash(value)
    }
}

impl From<GgufError> for RuntimeError {
    fn from(value: GgufError) -> Self {
        Self::Gguf(value)
    }
}

#[cfg(feature = "qwen")]
impl From<LoadError> for RuntimeError {
    fn from(value: LoadError) -> Self {
        Self::Load(value)
    }
}

#[cfg(feature = "qwen")]
impl From<ForwardError> for RuntimeError {
    fn from(value: ForwardError) -> Self {
        Self::Forward(value)
    }
}

impl From<StateError> for RuntimeError {
    fn from(value: StateError) -> Self {
        Self::State(value)
    }
}

/// One sequence's half of the MTP draft head: its own key/value cache and
/// the seed hidden state for the next draft chain.
#[cfg(feature = "qwen")]
struct MtpSequence {
    /// The draft head's own KV cache — entirely separate from the target's.
    /// Sized `full_seq_len + drafts` so a chain drafted right at the output
    /// cap still has slots to write into (its tail is truncated, not run).
    cache: KvCache,
    /// The target's `final_norm` row at the last computed position — the
    /// producer of `next_token`. During prefill this doubles as the
    /// cross-chunk carry for the shifted-right catch-up input; after a
    /// verify step it is refreshed from the row that produced the last
    /// emitted token. Zero before any position is computed, which is the
    /// defined seed for position 0.
    pending_h: cudarc::driver::CudaSlice<f32>,
}

/// The runtime's half of the MTP draft head: one set of weights, one block
/// per prefill/draft shape, and the step scratch the drafting chain reuses
/// (AGENTS.md rule 6: nothing here allocates per step).
#[cfg(feature = "qwen")]
struct MtpRuntime {
    /// `(tokens, block)` per shape. Prefill shapes (chunk, retention
    /// interval, tails) are built without the LM head; widths
    /// `1..=max_batch` carry it, because they both draft and serve as the
    /// narrow catch-up remainder shapes. All share one upload of the
    /// block-40 MoE expert weights.
    shapes: Vec<(usize, MtpBlock)>,
    /// Shifted-`h` staging for catch-up and the chained draft `h`:
    /// `[largest shape][hidden]`.
    h: cudarc::driver::CudaSlice<f32>,
    /// Per-sequence absolute-position scalars, `[max_batch]`; catch-up
    /// borrows element 0.
    positions: cudarc::driver::CudaSlice<i32>,
    /// Host staging for `positions`.
    pos_host: Vec<i32>,
    /// Tokens drafted per step (the verify window is this plus one).
    drafts: usize,
    hidden: usize,
    /// For sizing per-sequence draft caches at admission.
    config: ModelConfig,
}

/// The runtime's half of the DFlash drafter: the forward (kernels, staged
/// feature rows, step scratch) and the tap map the target's waypoints key
/// into.
#[cfg(feature = "qwen")]
struct DFlashRuntime {
    fwd: DFlashForward,
    /// Tokens drafted per step.
    drafts: usize,
    /// `tap_at[l] = Some(k)` when the target's `Moe` waypoint at layer `l`
    /// is tap `k` — i.e. `l + 1` is `target_layers[k]`, the layer whose
    /// *input* the drafter's `fc` consumes.
    tap_at: Vec<Option<usize>>,
}

#[cfg(feature = "qwen")]
struct RuntimeSequence {
    state: Option<SequenceState>,
    prompt: Vec<i32>,
    prefilled: usize,
    next_token: Option<i32>,
    spec: Option<SelfSpeculator>,
    /// The MTP draft head's per-sequence state, when MTP serving is on and
    /// the sequence is eligible (text-only, not restored from a snapshot —
    /// a restored prefix was never caught up in the draft cache, and
    /// drafting over a hole would propose from garbage attention).
    mtp: Option<MtpSequence>,
    /// The DFlash drafter's per-sequence caches, same eligibility rules.
    dflash: Option<DFlashDraftCache>,
    draft: Vec<i32>,
    emitted: u32,
    max_output: u32,
    last_snapshot_position: usize,
    last_snapshot: Option<Arc<SequenceSnapshot>>,
    /// Whether `last_snapshot` was taken by this sequence, rather than being
    /// the one it resumed from — which belongs to whoever published it.
    last_snapshot_own: bool,
    retention_disabled: bool,
    /// `None` is greedy argmax, decided entirely on the device. `Some` pays a
    /// host round-trip per emitted token, only for this sequence.
    sampler: Option<Sampler>,
    /// The request's tool-call grammar, if it offered tools. Idle — and free
    /// — until a `<tool_call>` or `<function=…>` trigger appears in the
    /// output; from there it masks every step, which costs this sequence the
    /// same host round-trip a sampler does.
    constraint: Option<Box<ToolConstraint>>,
    /// The prompt's image spans, sorted. Empty for text-only requests.
    images: Vec<ImagePlacement>,
    /// Projected image embeddings, all images concatenated in placement
    /// order, `sum(tokens) * hidden` f32. Encoded once at admission.
    image_embeds: Option<cudarc::driver::CudaSlice<f32>>,
    /// Present for a decision request: its spans and the final hidden state
    /// of every prompt position, collected chunk by chunk.
    decision: Option<DecisionSequence>,
}

/// The fields [`RuntimeSequence::retain`] moves, borrowed apart from the
/// rest of the sequence so the prefill loop can retain while it still reads
/// the prompt.
#[cfg(feature = "qwen")]
struct Retention<'a> {
    prompt_len: usize,
    position: &'a mut usize,
    newest: &'a mut Option<Arc<SequenceSnapshot>>,
    own: &'a mut bool,
}

#[cfg(feature = "qwen")]
impl Retention<'_> {
    fn advance(self, snapshot: &Arc<SequenceSnapshot>, interval: usize) {
        if *self.own
            && let Some(previous) = self.newest.as_ref()
        {
            let interval = interval.max(1);
            let prompt_tail = self.prompt_len / interval * interval;
            if previous.position() != prompt_tail {
                previous.yield_state();
            }
        }
        *self.position = snapshot.position();
        *self.newest = Some(Arc::clone(snapshot));
        *self.own = true;
    }
}

/// A decision request's device-side state: the spans its head reads and
/// `[prompt][hidden]` f32 of final RMS-normed hidden states. Allocated at
/// admission like image embeddings — never on the per-step path.
#[cfg(feature = "qwen")]
struct DecisionSequence {
    spans: DecisionSpans,
    hidden: cudarc::driver::CudaSlice<f32>,
}

#[cfg(feature = "qwen")]
impl RuntimeSequence {
    /// Make `snapshot` this sequence's newest, and let the one before it
    /// give up its recurrent state when the arena needs one.
    ///
    /// Restoring reads the recurrent state of the snapshot resumed from and
    /// of no other, so the state behind this sequence's newest is only ever
    /// read by a request that diverges from it before the next boundary.
    /// That is likely at one place — the last boundary inside the prompt,
    /// where the conversation's next turn forks, because the chat template
    /// re-renders the reply (`docs/CACHE.md`) — and that state is kept. A
    /// state passed during decode, or deeper inside the prompt, is yielded:
    /// still resumable while it lasts, first to go when the pool is empty.
    /// (The engine holds one more, where the prompt left a cached prefix.)
    fn retain(&mut self, snapshot: &Arc<SequenceSnapshot>, interval: usize) {
        Retention {
            prompt_len: self.prompt.len(),
            position: &mut self.last_snapshot_position,
            newest: &mut self.last_snapshot,
            own: &mut self.last_snapshot_own,
        }
        .advance(snapshot, interval);
    }

    /// Whether this sequence's next token has to be picked on the host
    /// rather than taken from the device argmax: because it is sampled,
    /// because the grammar has to mask first, or because a constraint is
    /// still watching for its trigger and must not be handed a token it did
    /// not get to constrain first.
    fn chooses_on_the_host(&self) -> bool {
        self.sampler.is_some() || self.constraint.is_some()
    }

    /// Pick one token from a logits row already on the host, with the
    /// grammar applied first.
    fn choose(&mut self, logits: &mut [f32], scratch: &mut Vec<(f32, u32)>) -> i32 {
        if let Some(constraint) = self.constraint.as_mut() {
            constraint.mask(logits);
        }
        match self.sampler.as_mut() {
            Some(sampler) => sampler.sample(logits, scratch),
            None => argmax(logits),
        }
    }

    /// Advance the grammar over a token that was actually emitted.
    fn observe(&mut self, token: i32) {
        if let Some(constraint) = self.constraint.as_mut() {
            constraint.observe(token);
        }
    }

    /// Whether the grammar is masking right now, which is what decides
    /// whether a drafted window may be chosen a token at a time.
    fn is_masking(&self) -> bool {
        self.constraint
            .as_ref()
            .is_some_and(|constraint| constraint.is_masking())
    }
}

/// The most likely token in a logits row.
///
/// The device kernel's verdict for an unconstrained sequence; this is the
/// host copy, for a row the grammar has just masked. Non-finite logits lose
/// to everything, which is exactly how a masked-out token should behave.
pub(crate) fn argmax(logits: &[f32]) -> i32 {
    let mut best = 0usize;
    let mut best_logit = f32::NEG_INFINITY;
    for (index, &logit) in logits.iter().enumerate() {
        if logit > best_logit {
            best_logit = logit;
            best = index;
        }
    }
    best as i32
}

#[cfg(feature = "qwen")]
fn choose_prefill_width(
    position: usize,
    remaining: usize,
    prefill_chunk: usize,
    retention_interval: usize,
    tail_widths: impl DoubleEndedIterator<Item = usize>,
    max_batch: usize,
) -> usize {
    let to_boundary = if retention_interval == 0 {
        usize::MAX
    } else {
        retention_interval - position % retention_interval
    };
    if remaining >= prefill_chunk && prefill_chunk <= to_boundary {
        return prefill_chunk;
    }
    if retention_interval > 0
        && remaining >= retention_interval
        && position.is_multiple_of(retention_interval)
    {
        return retention_interval;
    }
    tail_widths
        .rev()
        .find(|&width| width <= remaining && width <= to_boundary)
        .unwrap_or_else(|| remaining.min(to_boundary).min(max_batch).max(1))
}

/// The widest prefill pass a worker can issue, which is the width its
/// prefill shape is built at.
///
/// [`choose_prefill_width`] never lets a piece straddle a retention boundary,
/// so above the interval a configured chunk is a shape nothing runs: on
/// K2-Horizon Q6_K the 4096-token default held 2.2 GiB of activations beside
/// the 2048-token pass that did the work. A decision prompt keeps no
/// snapshots and runs whole, so a decision model keeps its chunk.
#[cfg(feature = "qwen")]
fn widest_prefill_pass(prefill_chunk: usize, retention_interval: usize, decisions: bool) -> usize {
    if decisions || retention_interval == 0 {
        prefill_chunk
    } else {
        prefill_chunk.min(retention_interval)
    }
}

/// The prebuilt pass for a `width`-token prefill piece — over split borrows
/// so a caller can hold other runtime fields (the MTP scratch, a sequence's
/// draft cache) at the same time. [`DeviceRuntime::prefill_pass`] is the
/// whole-`self` convenience over this.
#[cfg(feature = "qwen")]
fn prefill_pass_in<'a>(
    prefill: &'a mut Forward,
    retention_prefill: &'a mut Option<Forward>,
    prefill_tails: &'a mut [(usize, Forward)],
    decode: &'a mut [Option<Forward>],
    prefill_chunk: usize,
    retention_interval: usize,
    width: usize,
) -> &'a mut Forward {
    if width == prefill_chunk {
        prefill
    } else if width == retention_interval && width != 1 {
        retention_prefill
            .as_mut()
            .expect("distinct retention shape was prebuilt")
    } else if let Some(index) = prefill_tails
        .iter()
        .position(|(tail_width, _)| *tail_width == width)
    {
        &mut prefill_tails[index].1
    } else {
        decode[width]
            .as_mut()
            .expect("narrow prefill width was prebuilt")
    }
}

/// Tokens emitted by one scheduler/device step.
pub struct DeviceStep {
    pub decode_items: usize,
    pub prefill_items: usize,
    pub generated: SmallVec<[(RequestId, i32); 16]>,
    pub completed: SmallVec<[RequestId; 3]>,
    pub stopped: SmallVec<[RequestId; 3]>,
    pub retained: SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>,
    /// Decision requests that finished this step, with one score per option
    /// in the order of their [`DecisionSpans::options`]. Each is also in
    /// `completed`.
    pub decisions: SmallVec<[(RequestId, Vec<f32>); 2]>,
}

pub(crate) struct RuntimeStep {
    pub scheduled: BatchDescription,
    pub generated: SmallVec<[(RequestId, i32); 16]>,
    pub completed: SmallVec<[RequestId; 3]>,
    pub stopped: SmallVec<[RequestId; 3]>,
    pub retained: SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>,
    pub decisions: SmallVec<[(RequestId, Vec<f32>); 2]>,
}

/// One card's context, stream, weights, prebuilt shapes, and sequence states.
#[cfg(feature = "qwen")]
pub struct DeviceRuntime {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    prefill: Forward,
    retention_prefill: Option<Forward>,
    prefill_tails: Vec<(usize, Forward)>,
    decode: Vec<Option<Forward>>,
    graphs: Vec<Option<(SmallVec<[RequestId; 3]>, BatchStepGraph)>>,
    /// Speculative verify passes, indexed by decode width like `decode`.
    /// Empty `None`s when drafting is off (or `LLMCUDA_NGRAM_GATED` forces
    /// the round-gated fallback), so the non-speculative baseline allocates
    /// and runs nothing new.
    verify: Vec<Option<Forward>>,
    /// One reusable set of per-layer GDN snapshot rings per decode slot.
    /// Rings are step-scratch, not sequence state: a verify step borrows
    /// `[..width]` and every ring is dead again once the step commits.
    verify_rings: Vec<Vec<GdnSnapshotRing>>,
    /// Verify window width: `1 + draft_tokens`. Zero when drafting is off.
    window: usize,
    /// The MTP draft head, present when requested and its tensors exist — the
    /// non-speculative baseline allocates and runs none of this.
    mtp: Option<MtpRuntime>,
    /// The DFlash drafter, present iff one was configured. Same rule: off
    /// means nothing allocated, nothing run.
    dflash: Option<DFlashRuntime>,
    /// See [`RuntimeConfig::draft_n_min`] / [`RuntimeConfig::draft_p_min`].
    draft_n_min: usize,
    draft_p_min: f32,
    weights: DeviceWeights,
    sequences: HashMap<RequestId, RuntimeSequence>,
    prefill_chunk: usize,
    max_batch: usize,
    vocab: u32,
    spec: Option<SelfSpecFactory>,
    retention_interval: usize,
    snapshot_arena: SnapshotArena,
    sampled: Vec<i32>,
    /// One logits row copied back for host-side sampling, and the candidate
    /// scratch the sampler filters in. Both are pre-sized at load so the
    /// sampling path allocates nothing per token (AGENTS.md rule 6).
    host_logits: crate::forward::HostLogits,
    sample_scratch: Vec<(f32, u32)>,
    eos_tokens: SmallVec<[i32; 2]>,
    /// The vision tower, present iff an mmproj was configured.
    vision: Option<VisionForward>,
    /// Reused host buffer for per-chunk `(t, h, w)` rotary triples
    /// (AGENTS.md rule 6: no per-chunk allocation).
    mrope_host: Vec<i32>,
    /// Residual stream width.
    hidden: usize,
    /// The decision head, present iff the model declares one (`clef`).
    decision_head: Option<crate::block::decision::DecisionHead>,
}

/// Questions a decision request may carry.
#[cfg(feature = "qwen")]
pub const DECISION_MAX_QUESTIONS: usize = 256;
/// Options across all questions of a decision request.
#[cfg(feature = "qwen")]
pub const DECISION_MAX_OPTIONS: usize = 4096;

enum RuntimeCommand {
    Admit {
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        snapshot: Option<Arc<SequenceSnapshot>>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
        decision: Option<DecisionSpans>,
        /// How many of the prompt's tokens the runtime already had computed:
        /// zero, but for qwen4exp resuming a sequence it kept.
        reply: SyncSender<Result<u32, RuntimeError>>,
    },
    Remove {
        id: RequestId,
        reply: SyncSender<bool>,
    },
    Execute {
        batch: BatchDescription,
        reply: SyncSender<Result<RuntimeStep, RuntimeError>>,
    },
    Snapshot {
        // Read by the Qwen-family runtime alone; inkling2_loop refuses.
        #[cfg_attr(not(feature = "qwen"), expect(dead_code))]
        id: RequestId,
        reply: SyncSender<Result<Arc<SequenceSnapshot>, RuntimeError>>,
    },
    Stop,
}

/// Bounded command handle for a permanently thread-owned CUDA runtime.
pub struct DeviceRuntimeHandle {
    commands: SyncSender<RuntimeCommand>,
    thread: Option<JoinHandle<()>>,
    slots: SnapshotSlots,
}

impl DeviceRuntimeHandle {
    /// [`Self::spawn`] in a build without the Qwen-family runtime: it serves
    /// `inkling2_loop`, and `qwen4exp` and `muse-glimmer` where the HIP build
    /// carries them, and refuses any other model.
    #[cfg(not(feature = "qwen"))]
    pub fn spawn(
        device_ordinal: usize,
        model_path: PathBuf,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        if config.inkling.is_some() {
            return Self::spawn_inkling(device_ordinal, model_path, config, runtime);
        }
        #[cfg(feature = "qwen4-hip")]
        if config.qwen4.is_some() {
            return Self::spawn_qwen4(device_ordinal, model_path, config, runtime);
        }
        #[cfg(feature = "muse-hip")]
        if config.muse.is_some() {
            return Self::spawn_muse(device_ordinal, model_path, config, runtime);
        }
        let also: &[&str] = &[
            #[cfg(feature = "qwen4-hip")]
            "qwen4exp",
            #[cfg(feature = "muse-hip")]
            "muse-glimmer",
        ];
        Err(RuntimeError::Schema(format!(
            "this build of the engine serves inkling2_loop{} only, and the model is `{}`",
            also.iter().map(|a| format!(" and {a}")).collect::<String>(),
            config.architecture
        )))
    }

    #[cfg(feature = "qwen")]
    pub fn spawn(
        device_ordinal: usize,
        model_path: PathBuf,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        if config.inkling.is_some() {
            return Self::spawn_inkling(device_ordinal, model_path, config, runtime);
        }
        if config.qwen4.is_some() {
            return Self::spawn_qwen4(device_ordinal, model_path, config, runtime);
        }
        if config.muse.is_some() {
            return Self::spawn_muse(device_ordinal, model_path, config, runtime);
        }
        let (commands, receiver) = sync_channel::<RuntimeCommand>(1);
        let (ready_tx, ready_rx) = sync_channel::<Result<SnapshotSlots, RuntimeError>>(0);
        let thread = std::thread::Builder::new()
            .name(format!("llmcuda-gpu-{device_ordinal}"))
            .spawn(move || {
                let runtime = DeviceRuntime::load(device_ordinal, &model_path, config, runtime);
                match runtime {
                    Ok(mut runtime) => {
                        if ready_tx.send(Ok(runtime.snapshot_arena.slots())).is_err() {
                            return;
                        }
                        while let Ok(command) = receiver.recv() {
                            match command {
                                RuntimeCommand::Admit {
                                    req,
                                    prompt,
                                    images,
                                    snapshot,
                                    sampling,
                                    constraint,
                                    decision,
                                    reply,
                                } => {
                                    let result = match (snapshot, decision) {
                                        (_, Some(spans)) => {
                                            runtime.admit_decision(req, prompt, images, spans)
                                        }
                                        (Some(snapshot), None) => runtime.admit_restored(
                                            req, prompt, images, snapshot, sampling, constraint,
                                        ),
                                        (None, None) => {
                                            runtime.admit(req, prompt, images, sampling, constraint)
                                        }
                                    };
                                    let _ = reply.send(result.map(|()| 0));
                                }
                                RuntimeCommand::Remove { id, reply } => {
                                    let _ = reply.send(runtime.remove(id));
                                }
                                RuntimeCommand::Execute { batch, reply } => {
                                    let _ = reply.send(runtime.execute(batch));
                                }
                                RuntimeCommand::Snapshot { id, reply } => {
                                    let _ = reply.send(runtime.snapshot(id));
                                }
                                RuntimeCommand::Stop => break,
                            }
                        }
                    }
                    Err(error) => {
                        let _ = ready_tx.send(Err(error));
                    }
                }
            })
            .map_err(|_| RuntimeError::RuntimeStopped)?;
        let slots = ready_rx
            .recv()
            .map_err(|_| RuntimeError::RuntimeStopped)??;
        Ok(Self {
            commands,
            thread: Some(thread),
            slots,
        })
    }

    /// [`Self::spawn`] for `inkling2_loop`: the same thread, channel and
    /// commands over [`crate::inkling::serve::InklingRuntime`]. That runtime
    /// keeps no snapshots, so a resume, a decision and a snapshot request
    /// are answered with an error rather than run.
    fn spawn_inkling(
        device_ordinal: usize,
        model_path: PathBuf,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        use crate::inkling::serve::InklingRuntime;
        let refuse =
            |what: &str| RuntimeError::Inkling(format!("inkling2_loop does not serve {what}"));
        let (commands, receiver) = sync_channel::<RuntimeCommand>(1);
        let (ready_tx, ready_rx) = sync_channel::<Result<SnapshotSlots, RuntimeError>>(0);
        let thread = std::thread::Builder::new()
            .name(format!("llmcuda-gpu-{device_ordinal}"))
            .spawn(move || {
                let mut runtime =
                    match InklingRuntime::load(device_ordinal, &model_path, config, runtime) {
                        Ok(runtime) => runtime,
                        Err(error) => {
                            let _ = ready_tx.send(Err(error));
                            return;
                        }
                    };
                if ready_tx.send(Ok(runtime.slots())).is_err() {
                    return;
                }
                while let Ok(command) = receiver.recv() {
                    match command {
                        RuntimeCommand::Admit {
                            req,
                            prompt,
                            images,
                            snapshot,
                            sampling,
                            constraint,
                            decision,
                            reply,
                        } => {
                            let result = if decision.is_some() {
                                Err(refuse("decision requests"))
                            } else if let Some(snapshot) = snapshot {
                                runtime.admit_restored(
                                    req, prompt, images, snapshot, sampling, constraint,
                                )
                            } else {
                                runtime.admit(req, prompt, images, sampling, constraint)
                            };
                            let _ = reply.send(result.map(|()| 0));
                        }
                        RuntimeCommand::Remove { id, reply } => {
                            let _ = reply.send(runtime.remove(id));
                        }
                        RuntimeCommand::Execute { batch, reply } => {
                            let _ = reply.send(runtime.execute(batch));
                        }
                        RuntimeCommand::Snapshot { reply, .. } => {
                            // Nothing in the engine asks for a snapshot
                            // off a boundary; the runtime retains its own.
                            let _ = reply.send(Err(refuse("snapshots on request")));
                        }
                        RuntimeCommand::Stop => break,
                    }
                }
            })
            .map_err(|_| RuntimeError::RuntimeStopped)?;
        let slots = ready_rx
            .recv()
            .map_err(|_| RuntimeError::RuntimeStopped)??;
        Ok(Self {
            commands,
            thread: Some(thread),
            slots,
        })
    }

    /// [`Self::spawn`] for `qwen4exp`: the same thread, channel and commands
    /// over [`crate::qwen4::serve::Qwen4Runtime`]. That runtime publishes no
    /// snapshots, so a resume from one, a decision and a snapshot request
    /// are answered with an error rather than run; what it resumes is a
    /// sequence it kept itself, and its admission says how far.
    #[cfg(any(feature = "qwen", feature = "qwen4-hip"))]
    fn spawn_qwen4(
        device_ordinal: usize,
        model_path: PathBuf,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        use crate::qwen4::serve::Qwen4Runtime;
        let refuse = |what: &str| RuntimeError::Qwen4(format!("qwen4exp does not serve {what}"));
        let (commands, receiver) = sync_channel::<RuntimeCommand>(1);
        let (ready_tx, ready_rx) = sync_channel::<Result<SnapshotSlots, RuntimeError>>(0);
        let thread = std::thread::Builder::new()
            .name(format!("llmcuda-gpu-{device_ordinal}"))
            .spawn(move || {
                let mut runtime =
                    match Qwen4Runtime::load(device_ordinal, &model_path, config, runtime) {
                        Ok(runtime) => runtime,
                        Err(error) => {
                            let _ = ready_tx.send(Err(error));
                            return;
                        }
                    };
                if ready_tx.send(Ok(runtime.slots())).is_err() {
                    return;
                }
                while let Ok(command) = receiver.recv() {
                    match command {
                        RuntimeCommand::Admit {
                            req,
                            prompt,
                            images,
                            snapshot,
                            sampling,
                            constraint,
                            decision,
                            reply,
                        } => {
                            let result = if decision.is_some() {
                                Err(refuse("decision requests"))
                            } else if snapshot.is_some() {
                                Err(refuse("resuming from a snapshot"))
                            } else {
                                runtime.admit(req, prompt, images, sampling, constraint)
                            };
                            let _ = reply.send(result);
                        }
                        RuntimeCommand::Remove { id, reply } => {
                            let _ = reply.send(runtime.remove(id));
                        }
                        RuntimeCommand::Execute { batch, reply } => {
                            let _ = reply.send(runtime.execute(batch));
                        }
                        RuntimeCommand::Snapshot { reply, .. } => {
                            let _ = reply.send(Err(refuse("snapshots")));
                        }
                        RuntimeCommand::Stop => break,
                    }
                }
            })
            .map_err(|_| RuntimeError::RuntimeStopped)?;
        let slots = ready_rx
            .recv()
            .map_err(|_| RuntimeError::RuntimeStopped)??;
        Ok(Self {
            commands,
            thread: Some(thread),
            slots,
        })
    }

    /// [`Self::spawn`] for `muse-glimmer`: the same thread, channel and
    /// commands over [`crate::muse::serve::MuseRuntime`]. Like `qwen4exp`'s
    /// it publishes no snapshots and resumes only sequences it kept itself,
    /// so a resume from a snapshot, a decision and a snapshot request are
    /// answered with an error rather than run.
    #[cfg(any(feature = "qwen", feature = "muse-hip"))]
    fn spawn_muse(
        device_ordinal: usize,
        model_path: PathBuf,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        use crate::muse::serve::MuseRuntime;
        let refuse = |what: &str| RuntimeError::Muse(format!("muse-glimmer does not serve {what}"));
        let (commands, receiver) = sync_channel::<RuntimeCommand>(1);
        let (ready_tx, ready_rx) = sync_channel::<Result<SnapshotSlots, RuntimeError>>(0);
        let thread = std::thread::Builder::new()
            .name(format!("llmcuda-gpu-{device_ordinal}"))
            .spawn(move || {
                let mut runtime =
                    match MuseRuntime::load(device_ordinal, &model_path, config, runtime) {
                        Ok(runtime) => runtime,
                        Err(error) => {
                            let _ = ready_tx.send(Err(error));
                            return;
                        }
                    };
                if ready_tx.send(Ok(runtime.slots())).is_err() {
                    return;
                }
                while let Ok(command) = receiver.recv() {
                    match command {
                        RuntimeCommand::Admit {
                            req,
                            prompt,
                            images,
                            snapshot,
                            sampling,
                            constraint,
                            decision,
                            reply,
                        } => {
                            let result = if decision.is_some() {
                                Err(refuse("decision requests"))
                            } else if snapshot.is_some() {
                                Err(refuse("resuming from a snapshot"))
                            } else {
                                runtime.admit(req, prompt, images, sampling, constraint)
                            };
                            let _ = reply.send(result);
                        }
                        RuntimeCommand::Remove { id, reply } => {
                            let _ = reply.send(runtime.remove(id));
                        }
                        RuntimeCommand::Execute { batch, reply } => {
                            let _ = reply.send(runtime.execute(batch));
                        }
                        RuntimeCommand::Snapshot { reply, .. } => {
                            let _ = reply.send(Err(refuse("snapshots")));
                        }
                        RuntimeCommand::Stop => break,
                    }
                }
            })
            .map_err(|_| RuntimeError::RuntimeStopped)?;
        let slots = ready_rx
            .recv()
            .map_err(|_| RuntimeError::RuntimeStopped)??;
        Ok(Self {
            commands,
            thread: Some(thread),
            slots,
        })
    }

    /// How much room this device's pinned snapshot arena has left.
    pub fn snapshot_slots(&self) -> &SnapshotSlots {
        &self.slots
    }

    fn request<T>(
        &self,
        build: impl FnOnce(SyncSender<T>) -> RuntimeCommand,
    ) -> Result<T, RuntimeError> {
        let (reply, receive) = sync_channel(0);
        self.commands
            .send(build(reply))
            .map_err(|_| RuntimeError::RuntimeStopped)?;
        receive.recv().map_err(|_| RuntimeError::RuntimeStopped)
    }

    /// Admit a sequence. The count returned is how many of its prompt's
    /// tokens the runtime already had computed and will not run again.
    pub fn admit(
        &self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<u32, RuntimeError> {
        self.request(|reply| RuntimeCommand::Admit {
            req,
            prompt,
            images,
            snapshot: None,
            sampling,
            constraint,
            decision: None,
            reply,
        })?
    }

    /// Admit a decision request: prefill only, scored by the decision head.
    pub fn admit_decision(
        &self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        spans: DecisionSpans,
    ) -> Result<(), RuntimeError> {
        self.request(|reply| RuntimeCommand::Admit {
            req,
            prompt,
            images,
            snapshot: None,
            sampling: SamplingParams::GREEDY,
            constraint: None,
            decision: Some(spans),
            reply,
        })?
        .map(|_| ())
    }

    pub fn admit_restored(
        &self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        snapshot: Arc<SequenceSnapshot>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<(), RuntimeError> {
        self.request(|reply| RuntimeCommand::Admit {
            req,
            prompt,
            images,
            snapshot: Some(snapshot),
            sampling,
            constraint,
            decision: None,
            reply,
        })?
        .map(|_| ())
    }

    pub fn remove(&self, id: RequestId) -> Result<bool, RuntimeError> {
        self.request(|reply| RuntimeCommand::Remove { id, reply })
    }

    pub(crate) fn execute(&self, batch: BatchDescription) -> Result<RuntimeStep, RuntimeError> {
        self.request(|reply| RuntimeCommand::Execute { batch, reply })?
    }

    pub fn snapshot(&self, id: RequestId) -> Result<Arc<SequenceSnapshot>, RuntimeError> {
        self.request(|reply| RuntimeCommand::Snapshot { id, reply })?
    }
}

impl Drop for DeviceRuntimeHandle {
    fn drop(&mut self) {
        let _ = self.commands.send(RuntimeCommand::Stop);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(feature = "qwen")]
impl DeviceRuntime {
    // An unoptimized build of this function keeps every pass, cache and
    // drafter it constructs in its own frame slot before moving it into
    // `Self`, about 0.8 MB in all. It runs once, on the thread that starts
    // the device, and the engine is built and tested in release, where the
    // moves are elided. `unknown_lints` because the lint is newer than some
    // nightlies this workspace is still built with.
    #[allow(unknown_lints, clippy::large_unopt_stack_frames)]
    pub fn load(
        device_ordinal: usize,
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let RuntimeConfig {
            prefill_chunk,
            max_batch,
            spec,
            mtp_drafts,
            dflash: dflash_serving,
            draft_n_min,
            draft_p_min,
            retention_interval,
            snapshot_slots,
            sequence_ceiling: _,
            stop_on_eos,
            mmproj,
            engram_table: _,
            host_expert_layers: _,
            host_expert_cache: _,
            max_image_patches,
            decision_max_positions,
        } = runtime;
        let load_started = Instant::now();
        if prefill_chunk == 0 {
            return Err(RuntimeError::ZeroPrefillChunk);
        }
        if max_batch == 0 {
            return Err(RuntimeError::ZeroBatchWidth);
        }
        let prefill_chunk =
            widest_prefill_pass(prefill_chunk, retention_interval, config.decision.is_some());
        // An opened device orders work by stream submission and nothing
        // else, which graph capture needs: an ordering event the backend
        // inserted for itself would be recorded into the graph.
        let ctx = Cuda::open(device_ordinal)?;
        let stream = Cuda::new_stream(&ctx)?;

        let snapshot_arena =
            SnapshotArena::new(&ctx, &config, retention_interval.max(1), snapshot_slots)?;
        debug!(
            device = device_ordinal,
            intervals = snapshot_arena.capacity(),
            bytes_per_interval = snapshot_arena.bytes_per_interval(),
            states = snapshot_arena.state_capacity(),
            bytes_per_state = snapshot_arena.bytes_per_state(),
            "worker pinned snapshot arena ready"
        );

        let file = GgufFile::open(model_path)?;
        // Recheck at worker bind as well: callers can bypass server preflight,
        // and the model file can change between preflight and binding.
        let mtp_drafts = if mtp_drafts > 0 && !config.mtp_available(&file) {
            tracing::warn!("MTP disabled: GGUF is missing required MTP tensors");
            0
        } else {
            mtp_drafts
        };
        let mut eos_tokens: SmallVec<[i32; 2]> = SmallVec::new();
        if stop_on_eos {
            if let Some(token) = file.get_u32("tokenizer.ggml.eos_token_id") {
                eos_tokens.push(token as i32);
            }
            if config.k2.is_some()
                && let Some(tokens) = file.get_string_array("tokenizer.ggml.tokens")
                && let Some(id) = tokens.iter().position(|t| t == "<|ifm|im_end|>")
            {
                let id = id as i32;
                if !eos_tokens.contains(&id) {
                    eos_tokens.push(id);
                }
            }
        }
        // MTP serving needs the last block's tensors in the directory; its
        // feed-forward weights stay out of the arena either way
        // (`arena_holds_for`) and are uploaded exactly once by the first
        // `MtpBlock` below.
        let schema = if mtp_drafts > 0 {
            WeightSchema::with_mtp(&config)
        } else {
            WeightSchema::new(&config)
        };
        let directory = schema
            .resolve(&file)
            .map_err(|errors| RuntimeError::Schema(format!("{errors:?}")))?;
        let (weights, _) = DeviceWeights::load_placed(
            &ctx,
            &stream,
            &file,
            &directory,
            |role, ty| arena_holds_model_entry(&config, role, ty),
            |role| host_holds(&config, role),
        )?;
        debug!(
            device = device_ordinal,
            elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
            "worker weights resident"
        );
        let prefill = Forward::new(
            &ctx,
            &stream,
            &file,
            &directory,
            &weights,
            config.clone(),
            prefill_chunk,
        )?;
        debug!(
            device = device_ordinal,
            elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
            tokens = prefill_chunk,
            "worker prefill shape ready"
        );
        let retention_prefill = if retention_interval > 0 && retention_interval != prefill_chunk {
            Some(prefill.reshape(
                &ctx,
                &stream,
                &file,
                &directory,
                &weights,
                retention_interval,
            )?)
        } else {
            None
        };
        let tail_ceiling = prefill_chunk.min(retention_interval.max(1)).min(256);
        let mut prefill_tails = Vec::new();
        let mut tail = 2usize;
        while tail <= tail_ceiling {
            if tail > max_batch && tail != prefill_chunk && tail != retention_interval {
                prefill_tails.push((
                    tail,
                    prefill.reshape(&ctx, &stream, &file, &directory, &weights, tail)?,
                ));
            }
            tail *= 2;
        }
        debug!(
            device = device_ordinal,
            elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
            tail_shapes = prefill_tails.len(),
            "worker prefill tail shapes ready"
        );

        // Index by batch width. Every serving width is built at startup, so
        // switching N=1/N=2/N=3 never allocates on the decode hot path.
        let mut decode = Vec::with_capacity(max_batch + 1);
        decode.push(None);
        for width in 1..=max_batch {
            let mut pass = prefill.reshape(&ctx, &stream, &file, &directory, &weights, width)?;
            pass.enable_batch_decode(&ctx, &stream)?;
            decode.push(Some(pass));
        }
        debug!(
            device = device_ordinal,
            elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
            decode_shapes = max_batch,
            "worker decode shapes ready"
        );
        let graphs = (0..=max_batch).map(|_| None).collect();

        // Speculative verify shapes: one pass per decode width at
        // `width * (1 + draft_tokens)` tokens, plus one reusable ring set
        // per decode slot. Only when drafting is configured — the
        // non-speculative baseline must not pay a byte or a branch for
        // this — and `LLMCUDA_NGRAM_GATED` keeps the old round-gated
        // behavior for A/B measurement.
        let window = if mtp_drafts > 0 {
            mtp_drafts + 1
        } else if let Some(serving) = &dflash_serving {
            serving.drafts + 1
        } else {
            spec.map_or(0, |config| config.max_draft_tokens() + 1)
        };
        // The gating env is the legacy n-gram A/B lever only: the other
        // drafters have no round-gated fallback (`ngram-mod`/`ngram-map-*`
        // additionally need the verify path's accept feedback), so they
        // always verify batched.
        let gated = matches!(spec, Some(SelfSpecConfig::Ngram(_)))
            && mtp_drafts == 0
            && dflash_serving.is_none()
            && std::env::var_os("LLMCUDA_NGRAM_GATED").is_some();
        let mut verify: Vec<Option<Forward>> = Vec::with_capacity(max_batch + 1);
        verify.push(None);
        let mut verify_rings = Vec::new();
        if window >= 2 && !gated {
            for width in 1..=max_batch {
                let mut pass =
                    prefill.reshape(&ctx, &stream, &file, &directory, &weights, width * window)?;
                pass.enable_batch_decode(&ctx, &stream)?;
                pass.enable_verify(&stream)?;
                verify.push(Some(pass));
            }
            for _ in 0..max_batch {
                verify_rings.push(prefill.new_verify_rings(&stream, window)?);
            }
            debug!(
                device = device_ordinal,
                window,
                ring_bytes = verify_rings
                    .iter()
                    .flatten()
                    .map(GdnSnapshotRing::bytes)
                    .sum::<u64>(),
                "speculative verify shapes ready"
            );
        } else {
            verify.extend((1..=max_batch).map(|_| None));
        }

        // The MTP draft head: one block per shape the serving loop can ask
        // for. Prefill shapes catch the draft cache up chunk by chunk;
        // widths `1..=max_batch` run the chained batch draft (and the
        // narrow catch-up remainders, which is why they exist even though
        // drafting itself only ever uses the scheduled decode width).
        let mtp = if mtp_drafts > 0 {
            let eps_key = config.hparam_key(crate::forward::RMS_EPS_SUFFIX);
            let rope_key = config.hparam_key(crate::forward::ROPE_FREQ_BASE_SUFFIX);
            let rms_eps = file
                .get_f32(&eps_key)
                .ok_or_else(|| RuntimeError::Schema(eps_key.clone()))?;
            let rope_theta = file
                .get_f32(&rope_key)
                .ok_or_else(|| RuntimeError::Schema(rope_key.clone()))?;
            // Width shapes first, with the LM head — drafting needs it.
            // Prefill shapes follow without one; a duplicate token count
            // (e.g. a prefill remainder equal to a draft width) keeps the
            // LM-head variant, whose extra argmax on a catch-up call is
            // harmless. All reshapes share the first block's one upload of
            // the block-40 expert weights.
            let first = MtpBlock::new(
                &ctx, &stream, &file, &directory, &weights, &config, 1, rms_eps, rope_theta, true,
            )?;
            let mut shapes = vec![(1usize, first)];
            let want = |tokens: usize,
                        lm_head: bool,
                        shapes: &mut Vec<(usize, MtpBlock)>|
             -> Result<(), RuntimeError> {
                if shapes.iter().all(|(t, _)| *t != tokens) {
                    let block = shapes[0].1.reshape(
                        &ctx, &stream, &file, &directory, &weights, &config, tokens, rms_eps,
                        rope_theta, lm_head,
                    )?;
                    shapes.push((tokens, block));
                }
                Ok(())
            };
            for width in 2..=max_batch {
                want(width, true, &mut shapes)?;
            }
            want(prefill_chunk, false, &mut shapes)?;
            if retention_interval > 0 {
                want(retention_interval, false, &mut shapes)?;
            }
            let tail_ceiling = prefill_chunk.min(retention_interval.max(1)).min(256);
            let mut tail = 2usize;
            while tail <= tail_ceiling {
                if tail > max_batch {
                    want(tail, false, &mut shapes)?;
                }
                tail *= 2;
            }
            let hidden = config.hidden_size as usize;
            let max_shape = shapes
                .iter()
                .map(|(t, _)| *t)
                .max()
                .expect("at least the chunk shape exists");
            debug!(
                device = device_ordinal,
                elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
                shapes = shapes.len(),
                drafts = mtp_drafts,
                "MTP draft head resident"
            );
            Some(MtpRuntime {
                shapes,
                h: Cuda::alloc_zeros::<f32>(&stream, max_shape * hidden)?,
                positions: Cuda::alloc_zeros::<i32>(&stream, max_batch)?,
                pos_host: vec![0; max_batch],
                drafts: mtp_drafts,
                hidden,
                config: config.clone(),
            })
        } else {
            None
        };

        // The DFlash drafter: its own small GGUF, resident next to the
        // target, sharing the target's embedding table and LM head by
        // alias. The trained block bounds the draft count — a count the
        // drafter cannot fill would silently draft garbage tails, so it is
        // refused here where the message can name both numbers.
        let dflash = match &dflash_serving {
            Some(serving) => {
                let dfile = GgufFile::open(&serving.gguf)?;
                let dconfig = llmcuda_model::DFlashConfig::from_gguf(&dfile, &config)
                    .map_err(|e| RuntimeError::Schema(e.to_string()))?;
                if serving.drafts > dconfig.max_draft_tokens() as usize {
                    return Err(RuntimeError::Schema(format!(
                        "draft count {} exceeds the drafter's trained block ({} drafts max)",
                        serving.drafts,
                        dconfig.max_draft_tokens(),
                    )));
                }
                let dweights = load_dflash_weights(&stream, &dfile, &dconfig)?;
                let drafter_bytes = dweights.bytes;
                let ctx_tokens = prefill_chunk
                    .max(retention_interval)
                    .max(max_batch * window);
                let fwd = DFlashForward::new(
                    &ctx,
                    &stream,
                    &weights,
                    dweights,
                    ctx_tokens,
                    // Verify injection reads from row `s * window`; the last
                    // sequence's offset is the slack the aux buffer needs.
                    max_batch.saturating_sub(1) * window,
                    config.vocab_size as usize,
                )?;
                let mut tap_at = vec![None; config.num_layers as usize];
                for (k, &t) in dconfig.target_layers.iter().enumerate() {
                    // Tap k is the residual stream *entering* layer t: the
                    // `Moe` waypoint of layer t - 1 (t >= 2 by checkpoint).
                    tap_at[t as usize - 1] = Some(k);
                }
                debug!(
                    device = device_ordinal,
                    elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
                    drafter_bytes,
                    drafts = serving.drafts,
                    "DFlash drafter resident"
                );
                Some(DFlashRuntime {
                    fwd,
                    drafts: serving.drafts,
                    tap_at,
                })
            }
            None => None,
        };

        // Vision tower: opt-in via --mmproj. Loading enables image-row
        // staging on every prefill-capable shape; text-only serving skips
        // all of it, which is what keeps the baseline untouched by
        // construction.
        let vision = match &mmproj {
            Some(path) => {
                let vision_file = GgufFile::open(path)?;
                let vision_cfg = llmcuda_model::VisionConfig::from_gguf(&vision_file, &config)
                    .map_err(|e| RuntimeError::Vision(e.to_string()))?;
                let vision_weights = crate::vision::load_vision_weights(&vision_file, &vision_cfg)
                    .map_err(RuntimeError::Vision)?;
                let tower = VisionForward::new(
                    &ctx,
                    Arc::clone(&stream),
                    &vision_cfg,
                    &vision_weights,
                    max_image_patches.max(vision_cfg.merge_factor() as usize),
                )
                .map_err(|e| RuntimeError::Vision(e.to_string()))?;
                debug!(
                    device = device_ordinal,
                    elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
                    max_image_patches,
                    "vision tower resident"
                );
                Some(tower)
            }
            None => None,
        };

        let decision_head = if config.decision.is_some() {
            let head = crate::block::decision::DecisionHead::load(
                &ctx,
                &stream,
                &file,
                &config,
                crate::block::decision::DecisionLimits {
                    max_positions: decision_max_positions,
                    max_questions: DECISION_MAX_QUESTIONS,
                    max_options: DECISION_MAX_OPTIONS,
                },
            )
            .map_err(|e| RuntimeError::Decision(e.to_string()))?;
            debug!(
                device = device_ordinal,
                elapsed_ms = load_started.elapsed().as_secs_f64() * 1e3,
                max_positions = decision_max_positions,
                "decision head resident"
            );
            Some(head)
        } else {
            None
        };

        let host_logits = crate::forward::HostLogits::new(&stream, config.vocab_size as usize)?;
        let mut this = Self {
            ctx,
            stream,
            prefill,
            retention_prefill,
            prefill_tails,
            decode,
            graphs,
            verify,
            verify_rings,
            window,
            mtp,
            dflash,
            draft_n_min,
            draft_p_min,
            weights,
            sequences: HashMap::with_capacity(max_batch),
            prefill_chunk,
            max_batch,
            vocab: config.vocab_size,
            spec: spec.map(SelfSpecFactory::new),
            retention_interval,
            snapshot_arena,
            sampled: Vec::with_capacity(max_batch),
            host_logits,
            sample_scratch: Vec::with_capacity(config.vocab_size as usize),
            eos_tokens,
            vision,
            mrope_host: Vec::new(),
            hidden: config.hidden_size as usize,
            decision_head,
        };
        if this.vision.is_some() {
            let stream = Arc::clone(&this.stream);
            this.prefill.enable_image_injection(&stream)?;
            if let Some(fwd) = this.retention_prefill.as_mut() {
                fwd.enable_image_injection(&stream)?;
            }
            for (_, fwd) in this.prefill_tails.iter_mut() {
                fwd.enable_image_injection(&stream)?;
            }
            for fwd in this.decode.iter_mut().flatten() {
                fwd.enable_image_injection(&stream)?;
            }
        }
        Ok(this)
    }

    pub fn device_ordinal(&self) -> usize {
        self.ctx.ordinal()
    }

    pub fn resident_weight_bytes(&self) -> usize {
        self.weights.arena().used()
    }

    pub fn admit(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<(), RuntimeError> {
        if self.sequences.contains_key(&req.id) {
            return Err(RuntimeError::DuplicateRequest(req.id));
        }
        if prompt.len() != req.prompt_tokens as usize {
            return Err(RuntimeError::PromptLength {
                declared: req.prompt_tokens,
                actual: prompt.len(),
            });
        }
        if let Some(&token) = prompt
            .iter()
            .find(|&&token| token < 0 || token as u32 >= self.vocab)
        {
            return Err(RuntimeError::TokenOutOfRange {
                token,
                vocab: self.vocab,
            });
        }
        let placements: Vec<ImagePlacement> = images.iter().map(|i| i.placement).collect();
        validate_placements(&placements, prompt.len()).map_err(RuntimeError::ImagePlacement)?;
        let image_embeds = self.encode_images(&images)?;
        // The batched verify writes its whole fixed window of K/V rows
        // before acceptance decides anything, so a drafting engine needs
        // scratch slots past the last real token: a sequence one emission
        // short of its output cap still runs a full-window verify. Without
        // this slack that last verify is a CacheExhausted error.
        let verify_slack = self.window.saturating_sub(1);
        let state = self
            .prefill
            .new_state(&self.stream, req.full_seq_len() as usize + verify_slack)?;
        let draft = Vec::with_capacity(self.window.saturating_sub(1));
        let spec = self.spec.as_ref().map(SelfSpecFactory::new_speculator);
        // The draft head's per-sequence state: its own KV cache and seed
        // hidden state. Admission-time allocation, like image embeddings —
        // never on the per-step path rule 6 governs. Image-bearing
        // sequences are excluded: the draft head embeds prompt token ids,
        // and image spans have no token ids to embed, only injected rows.
        let mtp = match &self.mtp {
            Some(rt) if images.is_empty() => Some(MtpSequence {
                cache: KvCache::new(
                    &self.stream,
                    &rt.config,
                    req.full_seq_len() as usize + rt.drafts,
                )
                .map_err(|e| RuntimeError::Mtp(MtpBlockError::Attention(e)))?,
                pending_h: Cuda::alloc_zeros::<f32>(&self.stream, rt.hidden)?,
            }),
            _ => None,
        };
        // Same admission-time allocation for the DFlash drafter's caches;
        // headroom for one full query block past the output cap, whose tail
        // is truncated rather than run out of slots.
        let dflash = match &self.dflash {
            Some(rt) if images.is_empty() => Some(
                rt.fwd
                    .new_cache(&self.stream, req.full_seq_len() as usize + rt.drafts + 1)?,
            ),
            _ => None,
        };
        self.sequences.insert(
            req.id,
            RuntimeSequence {
                state: Some(state),
                prompt,
                prefilled: 0,
                next_token: None,
                spec,
                mtp,
                dflash,
                draft,
                emitted: 0,
                max_output: req.max_output_tokens,
                last_snapshot_position: 0,
                last_snapshot: None,
                last_snapshot_own: false,
                retention_disabled: false,
                sampler: (!sampling.is_greedy()).then(|| Sampler::new(sampling)),
                constraint,
                images: placements,
                image_embeds,
                decision: None,
            },
        );
        Ok(())
    }

    /// Admit a decision request: the prompt is prefilled with retention off,
    /// every position's final hidden state is kept, and the decision head
    /// scores the spans once the last chunk lands. Never decodes.
    ///
    /// `images` take the generation path's route — encoded here, injected
    /// and rotated per token in prefill — and their positions' hidden states
    /// enter the head's memory like any other; the reference reads every
    /// unmasked position (`ClefModel.forward` in `joint_schema_model.py`).
    pub fn admit_decision(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        spans: DecisionSpans,
    ) -> Result<(), RuntimeError> {
        if req.max_output_tokens != 0 {
            return Err(RuntimeError::Decision(
                "a decision request generates no tokens".into(),
            ));
        }
        if self.decision_head.is_none() {
            return Err(RuntimeError::Decision(
                "this model has no decision head".into(),
            ));
        }
        spans
            .validate(prompt.len())
            .map_err(RuntimeError::Decision)?;
        let hidden = Cuda::alloc_zeros::<f32>(&self.stream, prompt.len() * self.hidden)?;
        self.admit(req, prompt, images, SamplingParams::GREEDY, None)?;
        let seq = self
            .sequences
            .get_mut(&req.id)
            .expect("admit inserted the request");
        seq.retention_disabled = true;
        // Neither drafter has anything to draft for a sequence that never
        // decodes, and both would cost a catch-up pass per chunk.
        seq.mtp = None;
        seq.dflash = None;
        seq.spec = None;
        seq.decision = Some(DecisionSequence { spans, hidden });
        Ok(())
    }

    /// Encode a request's images through the vision tower into one device
    /// buffer, embeddings concatenated in placement order.
    ///
    /// This is the only per-request device allocation in the engine, and it
    /// happens at admission — never on the per-step path rule 6 governs.
    fn encode_images(
        &mut self,
        images: &[SequenceImage],
    ) -> Result<Option<cudarc::driver::CudaSlice<f32>>, RuntimeError> {
        if images.is_empty() {
            return Ok(None);
        }
        let vision = self.vision.as_mut().ok_or(RuntimeError::VisionNotEnabled)?;
        let merge = vision.config().spatial_merge;
        let hidden = vision.config().projection_dim as usize;
        let total: usize = images.iter().map(|i| i.placement.tokens()).sum();
        let embeds =
            Cuda::alloc_zeros::<f32>(&self.stream, total * hidden).map_err(RuntimeError::Driver)?;
        let mut row = 0usize;
        for img in images {
            let (mh, mw) = (img.image.grid_h / merge, img.image.grid_w / merge);
            if (img.placement.grid_h, img.placement.grid_w) != (mh, mw) {
                return Err(RuntimeError::ImagePlacement(format!(
                    "placement grid {}x{} does not match the preprocessed {}x{}",
                    img.placement.grid_h, img.placement.grid_w, mh, mw
                )));
            }
            let out = vision
                .encode(&img.image)
                .map_err(|e| RuntimeError::Vision(e.to_string()))?;
            let n = img.placement.tokens() * hidden;
            // SAFETY: `out` holds at least `n` floats (the tower checked the
            // patch budget) and `embeds` was sized to the placement total.
            let src = unsafe { crate::viewslice::subslice(&self.stream, out, 0, n) };
            let mut dst =
                unsafe { crate::viewslice::subslice(&self.stream, &embeds, row * hidden, n) };
            Cuda::copy_all(&self.stream, &*src, &mut *dst).map_err(RuntimeError::Driver)?;
            row += img.placement.tokens();
        }
        Ok(Some(embeds))
    }

    /// Admit with a prefix restored from pinned host memory.
    ///
    /// A snapshot covering the *entire* prompt hands the sequence its first
    /// output token via [`SequenceSnapshot::next_token`], which is only valid
    /// for a greedy consumer inheriting from a greedy producer; the engine's
    /// placement path is what guarantees a sampling request never gets here
    /// with such a snapshot.
    pub fn admit_restored(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        snapshot: Arc<SequenceSnapshot>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<(), RuntimeError> {
        let prefix = snapshot.position();
        if prefix > prompt.len() {
            return Err(RuntimeError::SnapshotPrefix {
                snapshot: prefix,
                prompt: prompt.len(),
            });
        }
        self.admit(req, prompt, images, sampling, constraint)?;
        let seq = self
            .sequences
            .get_mut(&req.id)
            .expect("admit inserted the request");
        seq.state
            .as_mut()
            .expect("resident request has state")
            .restore(&self.stream, &snapshot)?;
        seq.prefilled = prefix;
        // The restored prefix may cover image spans; the rotary base for
        // whatever runs next lags the slot position by their accumulated
        // delta. (The prefill loop re-derives this per chunk; this covers
        // the full-restore case that goes straight to decode.)
        let delta = rope_delta_at(&seq.images, prefix);
        seq.state
            .as_mut()
            .expect("resident request has state")
            .set_rope_delta(delta);
        seq.last_snapshot_position = prefix;
        seq.last_snapshot = Some(Arc::clone(&snapshot));
        seq.last_snapshot_own = false;
        seq.retention_disabled = false;
        // Snapshots restore the target's state only; the draft-side caches
        // over the restored prefix were computed by whoever produced the
        // snapshot and are gone. Drafting over that hole would propose from
        // zeroed attention slots, so this sequence decodes plain instead.
        seq.mtp = None;
        seq.dflash = None;
        if prefix == seq.prompt.len() {
            seq.next_token = snapshot.next_token();
        }
        if let Some(spec) = &mut seq.spec {
            spec.observe_all(&seq.prompt[..prefix]);
        }
        Ok(())
    }

    /// Score a fully prefilled decision request.
    fn run_decision_head(
        &mut self,
        prompt: &[i32],
        decision: &DecisionSequence,
    ) -> Result<Vec<f32>, RuntimeError> {
        let head = self
            .decision_head
            .as_mut()
            .expect("admit_decision checked the head");
        let mut scores = Vec::with_capacity(decision.spans.options.len());
        head.forward(
            &self.stream,
            &decision.hidden,
            prompt.len(),
            prompt,
            &decision.spans.questions,
            &decision.spans.options,
            self.prefill.lm_head_tensor(),
            &mut scores,
        )
        .map_err(|e| RuntimeError::Decision(e.to_string()))?;
        Ok(scores)
    }

    /// Capture a currently resident request at its exact computed position.
    pub fn snapshot(&self, id: RequestId) -> Result<Arc<SequenceSnapshot>, RuntimeError> {
        let seq = self
            .sequences
            .get(&id)
            .ok_or(RuntimeError::UnknownRequest(id))?;
        let mut snapshot = seq
            .state
            .as_ref()
            .ok_or(RuntimeError::UnknownRequest(id))?
            .snapshot(
                &self.stream,
                &self.snapshot_arena,
                seq.last_snapshot.clone(),
            )?;
        // A sampled sequence's pending token was drawn from *its* RNG; naming
        // it on the snapshot would hand that draw to whichever request resumes
        // here. Leave it unset — a consumer whose prompt ends exactly at this
        // snapshot is then refused the restore instead of inheriting it.
        if seq.sampler.is_none()
            && let Some(token) = seq.next_token
        {
            snapshot.set_next_token(token);
        }
        Ok(Arc::new(snapshot))
    }

    pub fn remove(&mut self, id: RequestId) -> bool {
        self.sequences.remove(&id).is_some()
    }

    pub(crate) fn execute(
        &mut self,
        scheduled: BatchDescription,
    ) -> Result<RuntimeStep, RuntimeError> {
        let mut generated = SmallVec::new();
        let mut retained = SmallVec::new();
        let mut stopped = SmallVec::new();
        let mut decisions = SmallVec::new();
        self.execute_decodes(&scheduled, &mut generated, &mut retained, &mut stopped)?;
        for item in &scheduled.prefills {
            self.execute_prefill(
                item.id,
                item.tokens as usize,
                &mut generated,
                &mut retained,
                &mut stopped,
                &mut decisions,
            )?;
        }
        // A generating sequence only reaches its output cap after its prompt
        // is in, so the prefill clause changes nothing for it; it is what
        // keeps a zero-output decision request alive until its last chunk.
        let completed: SmallVec<[RequestId; 3]> = self
            .sequences
            .iter()
            .filter_map(|(&id, seq)| {
                (seq.prefilled == seq.prompt.len() && seq.emitted >= seq.max_output).then_some(id)
            })
            .collect();
        for id in &completed {
            self.sequences.remove(id);
        }
        Ok(RuntimeStep {
            scheduled,
            generated,
            completed,
            stopped,
            retained,
            decisions,
        })
    }

    fn execute_decodes(
        &mut self,
        scheduled: &BatchDescription,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        retained: &mut SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) -> Result<(), RuntimeError> {
        let width = scheduled.decodes.len();
        if width == 0 {
            return Ok(());
        }
        if width > self.max_batch {
            return Err(RuntimeError::BatchTooWide {
                requested: width,
                maximum: self.max_batch,
            });
        }

        // Moving the states out avoids aliasing the pass and the request map.
        // Device allocations keep stable addresses when their owning Rust
        // values move, which is the property Forward's state split relies on.
        let mut owned: SmallVec<[(RequestId, RuntimeSequence); 3]> = SmallVec::new();
        for item in &scheduled.decodes {
            let seq = self
                .sequences
                .remove(&item.id)
                .ok_or(RuntimeError::UnknownRequest(item.id))?;
            owned.push((item.id, seq));
        }

        for (_, seq) in &mut owned {
            seq.draft.clear();
        }
        // The MTP head drafts for every eligible sequence in one chained
        // batch; the n-gram speculator proposes per sequence. The two are
        // mutually exclusive by configuration, so exactly one fills drafts.
        if self.mtp.is_some() {
            self.mtp_draft_chain(&mut owned)?;
        }
        if self.dflash.is_some() {
            self.dflash_draft(&mut owned)?;
        }
        for (_, seq) in &mut owned {
            if let Some(spec) = &mut seq.spec {
                spec.propose_into(&mut seq.draft);
            }
            let remaining_after_plain = seq.max_output.saturating_sub(seq.emitted + 1) as usize;
            seq.draft.truncate(remaining_after_plain);
            // A verify step advances up to `draft + 1` positions at once;
            // capping the draft at the next retention boundary means the
            // step can land exactly on it but never skip it, so retained
            // snapshots keep their every-`retention_interval` cadence.
            if self.retention_interval > 0 && !seq.retention_disabled {
                let position = seq
                    .state
                    .as_ref()
                    .expect("resident sequence has state")
                    .position();
                let to_boundary = self.retention_interval - position % self.retention_interval;
                seq.draft.truncate(to_boundary.saturating_sub(1));
            }
            // llama.cpp's n_min, applied to what actually survived every
            // truncation: a window this short is not worth its verify pass.
            if seq.draft.len() < self.draft_n_min {
                seq.draft.clear();
            }
        }

        // Drafted tokens are fed through a single batched verify pass when
        // one was built: every sequence's whole window shares one weight
        // read, which is the speculative saving the round-gated loop below
        // never had. Empty drafts (or no verify pass) fall through to the
        // plain captured batch-decode round — except under MTP, where a
        // sequence with a draft head always takes the verify step even with
        // an empty (boundary-truncated) draft, because only the verify
        // pass's `final_norm` can refresh its seed hidden state exactly.
        if self.verify[width].is_some()
            && owned
                .iter()
                .any(|(_, seq)| !seq.draft.is_empty() || seq.mtp.is_some() || seq.dflash.is_some())
        {
            let result = self.verify_decode_step(&mut owned, generated, retained, stopped);
            for (id, seq) in owned {
                self.sequences.insert(id, seq);
            }
            return result;
        }

        // Round zero is the normal N-wide decode. Sequences whose draft token
        // matches stay active for another target-model round; mismatches stop
        // immediately with the target token. Full acceptance runs one final
        // round to obtain the standard speculative bonus token.
        let mut active: SmallVec<[usize; 3]> = (0..width).collect();
        let mut outputs = std::mem::take(&mut self.sampled);
        let mut round = 0usize;
        while !active.is_empty() {
            let mut inputs: SmallVec<[i32; 3]> = SmallVec::new();
            let mut states: SmallVec<[SequenceState; 3]> = SmallVec::new();
            for &index in &active {
                let id = owned[index].0;
                let seq = &mut owned[index].1;
                inputs.push(seq.next_token.ok_or(RuntimeError::UnknownRequest(id))?);
                states.push(seq.state.take().ok_or(RuntimeError::UnknownRequest(id))?);
            }
            let active_ids: SmallVec<[RequestId; 3]> =
                active.iter().map(|&index| owned[index].0).collect();
            let width = active.len();
            let pass = self.decode[width]
                .as_mut()
                .expect("every serving width was prebuilt");
            let graph_matches = self.graphs[width]
                .as_ref()
                .is_some_and(|(ids, _)| ids == &active_ids);
            if !graph_matches {
                let graph = pass.capture_batch_step(&self.stream, &mut states)?;
                self.graphs[width] = Some((active_ids, graph));
            }
            let replay = pass.replay_batch_step_into(
                &self.stream,
                &mut states,
                &self.graphs[width]
                    .as_ref()
                    .expect("graph installed above")
                    .1,
                &inputs,
                &mut outputs,
            );
            if let Err(error) = replay {
                outputs.clear();
                self.sampled = outputs;
                return Err(error.into());
            }

            // Host sampling overrides the device argmax verdict, per sequence
            // that asked for it, before anything downstream reads `outputs`.
            // The replayed step has already synchronized for the argmax
            // read-back, so the logits rows are final. Draft acceptance below
            // stays exact under sampling: the emitted token *is* the target
            // model's draw, and a draft is accepted only by equaling it.
            //
            // A grammar-constrained sequence takes the same route for the
            // same reason: the device argmax chose from every token in the
            // vocabulary, and the tokens the tool-call grammar forbids have
            // to be excluded before anything is chosen at all.
            if active
                .iter()
                .any(|&index| owned[index].1.chooses_on_the_host())
            {
                let stream = Arc::clone(&self.stream);
                let mut host = std::mem::take(&mut self.host_logits);
                let mut scratch = std::mem::take(&mut self.sample_scratch);
                for (row, &index) in active.iter().enumerate() {
                    if !owned[index].1.chooses_on_the_host() {
                        continue;
                    }
                    let pass = self.decode[width]
                        .as_ref()
                        .expect("every serving width was prebuilt");
                    if let Err(error) = pass.read_batch_logits_row_into(&stream, row, &mut host) {
                        outputs.clear();
                        self.sampled = outputs;
                        self.host_logits = host;
                        self.sample_scratch = scratch;
                        return Err(error.into());
                    }
                    let chosen = host
                        .as_mut_slice()
                        .map(|logits| owned[index].1.choose(logits, &mut scratch));
                    match chosen {
                        Ok(token) => outputs[row] = token,
                        Err(error) => {
                            outputs.clear();
                            self.sampled = outputs;
                            self.host_logits = host;
                            self.sample_scratch = scratch;
                            return Err(error.into());
                        }
                    }
                }
                self.host_logits = host;
                self.sample_scratch = scratch;
            }
            // Every emitted token advances the grammar, whether or not this
            // step was masked: an idle constraint is watching for its
            // trigger, and it can only see one here.
            for (row, &index) in active.iter().enumerate() {
                owned[index].1.observe(outputs[row]);
            }

            let mut next_active: SmallVec<[usize; 3]> = SmallVec::new();
            for (((index, state), output), _) in active
                .into_iter()
                .zip(states)
                .zip(outputs.iter().copied())
                .zip(inputs)
            {
                let (id, seq) = &mut owned[index];
                seq.state = Some(state);
                let position = seq
                    .state
                    .as_ref()
                    .expect("state was restored above")
                    .position();
                if self.retention_interval > 0
                    && !seq.retention_disabled
                    && position > seq.last_snapshot_position
                    && position.is_multiple_of(self.retention_interval)
                {
                    let snapshot = seq
                        .state
                        .as_ref()
                        .expect("state was restored above")
                        .snapshot(
                            &self.stream,
                            &self.snapshot_arena,
                            seq.last_snapshot.clone(),
                        );
                    match snapshot {
                        Ok(mut snapshot) => {
                            // A sampled token is this sequence's own draw;
                            // recording it would let another request inherit
                            // it as a first output token. See `snapshot()`.
                            if seq.sampler.is_none() {
                                snapshot.set_next_token(output);
                            }
                            let snapshot = Arc::new(snapshot);
                            seq.retain(&snapshot, self.retention_interval);
                            retained.push((*id, snapshot));
                        }
                        Err(StateError::SnapshotArenaExhausted) => {
                            seq.retention_disabled = true;
                        }
                        Err(error) => return Err(error.into()),
                    }
                }
                seq.next_token = Some(output);
                if self.eos_tokens.contains(&output) {
                    seq.emitted = seq.max_output;
                    stopped.push(*id);
                    continue;
                }
                if let Some(spec) = &mut seq.spec {
                    spec.observe(output);
                }
                generated.push((*id, output));
                seq.emitted += 1;
                if seq.emitted < seq.max_output
                    && owned[index]
                        .1
                        .draft
                        .get(round)
                        .is_some_and(|&draft| draft == output)
                {
                    next_active.push(index);
                }
            }
            active = next_active;
            outputs.clear();
            round += 1;
        }
        self.sampled = outputs;

        for (id, seq) in owned {
            self.sequences.insert(id, seq);
        }
        Ok(())
    }

    /// Draft up to `drafts` tokens for every MTP-eligible scheduled
    /// sequence, greedily, in one chained batch: each round runs the draft
    /// head once at the participant width (weight-bound projections batch
    /// across sequences) and feeds its own `h_nextn` back as the next
    /// round's hidden input — the draft chain, never the target's `h`,
    /// which has not run these positions yet.
    ///
    /// Drafted ids only *propose*; the verify pass recomputes everything,
    /// so nothing here can change what is emitted — only how often drafts
    /// are accepted.
    fn mtp_draft_chain(
        &mut self,
        owned: &mut SmallVec<[(RequestId, RuntimeSequence); 3]>,
    ) -> Result<(), RuntimeError> {
        let stream = Arc::clone(&self.stream);
        let rt = self.mtp.as_mut().expect("caller checked MTP is on");
        let MtpRuntime {
            shapes,
            h,
            positions,
            pos_host,
            drafts,
            hidden,
            ..
        } = rt;
        let (drafts, hidden) = (*drafts, *hidden);
        let p_min = self.draft_p_min;
        let parts: SmallVec<[usize; 3]> = owned
            .iter()
            .enumerate()
            .filter(|(_, (_, seq))| seq.mtp.is_some() && seq.next_token.is_some())
            .map(|(index, _)| index)
            .collect();
        let w = parts.len();
        if w == 0 || drafts == 0 {
            return Ok(());
        }
        let block_index = shapes
            .iter()
            .position(|(t, _)| *t == w)
            .expect("every draft width was prebuilt");
        let block = &mut shapes[block_index].1;

        // Seed the chain with each participant's pending target hidden row.
        for (r, &i) in parts.iter().enumerate() {
            let sm = owned[i].1.mtp.as_ref().expect("participant has a head");
            Cuda::copy(&stream, &sm.pending_h, 0, h, r * hidden, hidden)?;
        }
        let mut toks: SmallVec<[i32; 3]> = parts
            .iter()
            .map(|&i| owned[i].1.next_token.expect("participant has a token"))
            .collect();
        let base: SmallVec<[usize; 3]> = parts
            .iter()
            .map(|&i| {
                owned[i]
                    .1
                    .state
                    .as_ref()
                    .expect("resident sequence has state")
                    .position()
            })
            .collect();
        let mut active: SmallVec<[bool; 3]> = smallvec::smallvec![true; w];

        for j in 0..drafts {
            for (r, &b) in base.iter().enumerate() {
                pos_host[r] = (b + j) as i32;
            }
            Cuda::copy_from_host(&stream, &pos_host[..w], positions, 0)?;
            let pos_offsets: SmallVec<[usize; 3]> = base.iter().map(|&b| b + j).collect();
            // SAFETY: `r < w <= max_batch`, the length `positions` was
            // allocated with; `w * hidden` is within `h`'s largest-shape
            // allocation.
            let pos_views: SmallVec<[_; 3]> = (0..w)
                .map(|r| unsafe { crate::viewslice::subslice(&stream, positions, r, 1) })
                .collect();
            let pos_refs: SmallVec<[&cudarc::driver::CudaSlice<i32>; 3]> =
                pos_views.iter().map(|view| &**view).collect();
            let mut caches: SmallVec<[&mut KvCache; 3]> = owned
                .iter_mut()
                .filter_map(|(_, seq)| {
                    if seq.next_token.is_some() {
                        seq.mtp.as_mut().map(|sm| &mut sm.cache)
                    } else {
                        None
                    }
                })
                .collect();
            let sampled = {
                let h_view = unsafe { crate::viewslice::subslice(&stream, h, 0, w * hidden) };
                block.forward_batch_decode(
                    &stream,
                    &toks,
                    &h_view,
                    &mut caches,
                    &pos_offsets,
                    &pos_refs,
                )?
            }
            .expect("draft width shapes are built with the LM head");
            drop(caches);
            // llama.cpp's greedy p_min: a sequence whose drafted token falls
            // below the confidence gate stops contributing proposals. The
            // batch keeps chaining for the others; its rows just go unused.
            let probs = if p_min > 0.0 {
                Some(block.last_argmax_probs(&stream)?)
            } else {
                None
            };
            for (r, &i) in parts.iter().enumerate() {
                if active[r] {
                    if let Some(probs) = &probs
                        && probs[r] < p_min
                    {
                        active[r] = false;
                    } else {
                        owned[i].1.draft.push(sampled[r]);
                    }
                }
                toks[r] = sampled[r];
            }
            if !active.iter().any(|&still| still) {
                break;
            }
            if j + 1 < drafts {
                Cuda::copy_all(&stream, block.h_nextn(), h)?;
            }
        }
        Ok(())
    }

    /// One true speculative decode step: every scheduled sequence's window
    /// (`[id_last, draft...]`, padded with `id_last` where a draft came up
    /// short) through one batched verify pass, then per-sequence
    /// acceptance, rollback and bookkeeping.
    ///
    /// Emitted tokens are exactly the target model's own choices at every
    /// position — a draft is accepted only by equaling the target's
    /// argmax (or, for a sampling sequence, its own draw from the same
    /// logits row the plain path would have produced), and a rejected
    /// position emits the target's token in its place. What changes is the
    /// number of weight-read passes per emitted token, never the tokens.
    fn verify_decode_step(
        &mut self,
        owned: &mut SmallVec<[(RequestId, RuntimeSequence); 3]>,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        retained: &mut SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) -> Result<(), RuntimeError> {
        let width = owned.len();
        let window = self.window;

        let mut ids: SmallVec<[i32; 16]> = SmallVec::new();
        let mut states: SmallVec<[SequenceState; 3]> = SmallVec::new();
        for (id, seq) in owned.iter_mut() {
            let last = seq.next_token.ok_or(RuntimeError::UnknownRequest(*id))?;
            ids.push(last);
            for j in 0..window - 1 {
                // Padding a short draft with `id_last` keeps the pass shape
                // fixed; the padded rows are never compared, never emitted,
                // and their state is rolled back by the commit below.
                ids.push(seq.draft.get(j).copied().unwrap_or(last));
            }
            states.push(seq.state.take().ok_or(RuntimeError::UnknownRequest(*id))?);
        }

        let pass = self.verify[width]
            .as_mut()
            .expect("caller checked the verify pass exists");
        // Under DFlash the verify pass doubles as the feature source for the
        // *next* draft: its Moe waypoints at the tap layers stage the rows
        // the post-commit injection below turns into draft-cache K/V.
        let verify_rows: Result<Vec<i32>, RuntimeError> = match self.dflash.as_mut() {
            Some(rt) => {
                let mut tap_err: Option<DFlashError> = None;
                let DFlashRuntime { fwd, tap_at, .. } = rt;
                let stream = &self.stream;
                let rows = pass.run_batch_verify_with_stage_waypoints(
                    stream,
                    &mut states,
                    &mut self.verify_rings[..width],
                    &ids,
                    |layer, stage, buf| {
                        if tap_err.is_some() || stage != WaypointStage::Moe {
                            return;
                        }
                        if let Some(l) = layer
                            && let Some(&Some(tap)) = tap_at.get(l as usize)
                            && let Err(e) = fwd.stage_tap(stream, tap, buf, width * window)
                        {
                            tap_err = Some(e);
                        }
                    },
                );
                match (rows, tap_err) {
                    (Ok(rows), None) => Ok(rows),
                    (Ok(_), Some(e)) => Err(e.into()),
                    (Err(e), _) => Err(e.into()),
                }
            }
            None => pass
                .run_batch_verify(
                    &self.stream,
                    &mut states,
                    &mut self.verify_rings[..width],
                    &ids,
                )
                .map_err(RuntimeError::from),
        };
        let rows = match verify_rows {
            Ok(rows) => rows,
            Err(error) => {
                for ((_, seq), state) in owned.iter_mut().zip(states) {
                    seq.state = Some(state);
                }
                return Err(error);
            }
        };

        let stream = Arc::clone(&self.stream);
        let mut host = std::mem::take(&mut self.host_logits);
        let mut scratch = std::mem::take(&mut self.sample_scratch);
        let mut result = Ok(());
        for (s, mut state) in states.into_iter().enumerate() {
            let (id, seq) = &mut owned[s];
            if result.is_err() {
                // A failure on an earlier sequence: restore and skip, so
                // every sequence keeps its state even on the error path.
                seq.state = Some(state);
                continue;
            }
            let seq_rows = &rows[s * window..(s + 1) * window];
            let d_real = seq.draft.len();

            // The emissions, in order: accepted drafts then the bonus (or
            // the first mismatch's target token). For a sampling sequence
            // each row is drawn with its own sampler — the acceptance rule
            // is the same equality the round-gated path used, so sampling
            // stays exact: row `j`'s logits are conditioned on the drafted
            // prefix, which the loop has already proven equal to the
            // emitted prefix.
            let mut emit: SmallVec<[i32; 8]> = SmallVec::new();
            if seq.chooses_on_the_host() {
                let pass = self.verify[width].as_ref().expect("checked above");
                // Not a loop over `seq.draft`, which is why the range is
                // inclusive: it runs one row *past* the last draft to draw
                // the bonus token, and reaches `seq.draft[j]` only after
                // `j >= d_real` has short-circuited. Clippy reads the index
                // and proposes `seq.draft.iter().enumerate().take(d_real +
                // 1)`, which yields `d_real` items, drops the bonus row and
                // would make the verify step emit one token fewer than it
                // accepted.
                #[allow(clippy::needless_range_loop)]
                for j in 0..=d_real {
                    if let Err(error) =
                        pass.read_batch_logits_row_into(&stream, s * window + j, &mut host)
                    {
                        result = Err(error.into());
                        break;
                    }
                    // Whether the grammar was masking *before* this token
                    // decides whether the window may continue: a constraint
                    // that arms here did not get to constrain the rows after
                    // it, which the verify pass computed in one shot.
                    let was_masking = seq.is_masking();
                    let token = match host.as_mut_slice() {
                        Ok(logits) => seq.choose(logits, &mut scratch),
                        Err(error) => {
                            result = Err(error.into());
                            break;
                        }
                    };
                    seq.observe(token);
                    emit.push(token);
                    if j >= d_real || token != seq.draft[j] || (!was_masking && seq.is_masking()) {
                        break;
                    }
                }
                if result.is_err() {
                    seq.state = Some(state);
                    continue;
                }
            } else {
                // No sampler and no grammar: the device argmax already
                // decided every row, and acceptance is plain equality.
                let mut accepted = 0usize;
                while accepted < d_real && seq_rows[accepted] == seq.draft[accepted] {
                    accepted += 1;
                }
                emit.extend_from_slice(&seq.draft[..accepted]);
                emit.push(seq_rows[accepted]);
            }

            // llama.cpp's accept feedback, only for sequences that drafted
            // (its server calls `common_speculative_accept` only on slots
            // that speculated): `ngram-mod` counts low-acceptance streaks
            // toward a table reset, `ngram-map-*` caps the next draft from
            // this key at what the target just accepted. The count is
            // against the draft that actually ran, so a window the
            // retention boundary or `draft_n_min` shortened reports its
            // shortened length — these drafters only get more conservative
            // from that, and nothing they decide can change a token.
            if d_real > 0
                && let Some(spec) = &mut seq.spec
            {
                spec.accept(emit.len() - 1);
            }

            // A mid-window end-of-turn truncates the step at the eos: the
            // tokens before it are real inputs, the eos itself ends the
            // sequence exactly as it does on the plain decode path.
            let mut hit_eos = false;
            if let Some(at) = emit
                .iter()
                .position(|token| self.eos_tokens.contains(token))
            {
                emit.truncate(at + 1);
                hit_eos = true;
            }

            // Inputs folded for real: `id_last` plus every emitted token
            // except the last (which has not been fed back yet).
            let commit_positions = emit.len();
            let pos_before = state.position();
            {
                let pass = self.verify[width].as_ref().expect("checked above");
                if let Err(error) = pass.commit_verify_window(
                    &stream,
                    &mut state,
                    &self.verify_rings[s],
                    commit_positions,
                ) {
                    result = Err(error.into());
                    seq.state = Some(state);
                    continue;
                }
            }

            // DFlash: the freshly committed positions' tap rows (staged by
            // this verify pass) become real draft-cache context, replacing
            // whatever query-block K/V the last draft left in those slots.
            if let Some(cache) = seq.dflash.as_mut() {
                let rt = self
                    .dflash
                    .as_mut()
                    .expect("a sequence has draft caches only when DFlash is on");
                if let Err(error) =
                    rt.fwd
                        .inject_context(&stream, s * window, commit_positions, cache, pos_before)
                {
                    result = Err(error.into());
                    seq.state = Some(state);
                    continue;
                }
            }

            let last = *emit.last().expect("a verify step always emits");
            seq.next_token = Some(last);

            // The next draft chain's seed: the target's own hidden state at
            // the window row that produced `last`. Exactness never depends
            // on this — a stale seed can only cost acceptance rate — but
            // this row is exact, which is the point of always routing MTP
            // sequences through the verify step.
            if let Some(sm) = seq.mtp.as_mut() {
                let hidden = self
                    .mtp
                    .as_ref()
                    .expect("a sequence has a draft head only when MTP is on")
                    .hidden;
                let pass = self.verify[width].as_ref().expect("checked above");
                let row = (s * window + emit.len() - 1) * hidden;
                if let Err(error) = Cuda::copy(
                    &stream,
                    pass.final_norm(),
                    row,
                    &mut sm.pending_h,
                    0,
                    hidden,
                ) {
                    result = Err(error.into());
                    seq.state = Some(state);
                    continue;
                }
            }

            // Retention: the draft cap in `execute_decodes` means the step
            // can land exactly on a boundary but never cross it, so the
            // every-interval cadence holds. Same rules as the plain path:
            // sampled sequences record no next token on the snapshot.
            let position = state.position();
            if self.retention_interval > 0
                && !seq.retention_disabled
                && position > seq.last_snapshot_position
                && position.is_multiple_of(self.retention_interval)
            {
                match state.snapshot(&stream, &self.snapshot_arena, seq.last_snapshot.clone()) {
                    Ok(mut snapshot) => {
                        if seq.sampler.is_none() {
                            snapshot.set_next_token(last);
                        }
                        let snapshot = Arc::new(snapshot);
                        seq.retain(&snapshot, self.retention_interval);
                        retained.push((*id, snapshot));
                    }
                    Err(StateError::SnapshotArenaExhausted) => {
                        seq.retention_disabled = true;
                    }
                    Err(error) => {
                        result = Err(error.into());
                        seq.state = Some(state);
                        continue;
                    }
                }
            }

            let real = if hit_eos {
                &emit[..emit.len() - 1]
            } else {
                &emit[..]
            };
            for &token in real {
                if let Some(spec) = &mut seq.spec {
                    spec.observe(token);
                }
                generated.push((*id, token));
                seq.emitted += 1;
            }
            if hit_eos {
                seq.emitted = seq.max_output;
                stopped.push(*id);
            }
            seq.state = Some(state);
        }
        self.host_logits = host;
        self.sample_scratch = scratch;
        result
    }

    /// The narrowest prebuilt prefill pass at least `width` tokens wide, for
    /// a piece run as its prefix.
    ///
    /// A width with a pass of its own is its own answer, and so is one below
    /// the tensor-core tile (`MMA_SPLIT_TOKENS`): there a pass built for the
    /// piece takes the narrow GEMV kernels and a wider one would not, so the
    /// piece is decomposed into prebuilt widths as a generated prompt's is.
    /// At and above the tile a prefix run is bit-identical to a pass of the
    /// piece's own width (`tests/prefix_pass.rs`).
    fn prefix_pass_width(&self, width: usize) -> usize {
        if width < llmcuda_cuda::kernels::mma::MMA_SPLIT_TOKENS || width == self.prefill_chunk {
            return width;
        }
        let retention = (self.retention_prefill.is_some()).then_some(self.retention_interval);
        self.prefill_tails
            .iter()
            .map(|(w, _)| *w)
            .chain(retention)
            .chain(std::iter::once(self.prefill_chunk))
            .filter(|&w| w >= width)
            .min()
            .unwrap_or(self.prefill_chunk)
    }

    /// The prebuilt pass that just ran a prefill piece of `width` tokens —
    /// the same four-way choice the launch site makes, so the logits being
    /// read are the ones that pass produced.
    fn prefill_pass(&mut self, width: usize) -> &mut Forward {
        prefill_pass_in(
            &mut self.prefill,
            &mut self.retention_prefill,
            &mut self.prefill_tails,
            &mut self.decode,
            self.prefill_chunk,
            self.retention_interval,
            width,
        )
    }

    /// Run one prefill piece through the prebuilt pass of its shape,
    /// staging the DFlash tap rows from the pass's waypoints when the
    /// sequence has a draft cache to feed. The taps are the whole of the
    /// capture cost: one strided row copy per configured target layer,
    /// enqueued on the same stream mid-pass.
    fn run_prefill_piece(
        &mut self,
        width: usize,
        state: &mut SequenceState,
        piece: &[i32],
        wants_taps: bool,
    ) -> Result<(), RuntimeError> {
        let Self {
            prefill,
            retention_prefill,
            prefill_tails,
            decode,
            prefill_chunk,
            retention_interval,
            dflash,
            stream,
            ..
        } = self;
        let pass = prefill_pass_in(
            prefill,
            retention_prefill,
            prefill_tails,
            decode,
            *prefill_chunk,
            *retention_interval,
            width,
        );
        match dflash.as_mut() {
            Some(rt) if wants_taps => {
                let mut tap_err: Option<DFlashError> = None;
                let DFlashRuntime { fwd, tap_at, .. } = rt;
                pass.run(stream, state, piece, |layer, buf| {
                    if tap_err.is_some() {
                        return;
                    }
                    if let Some(l) = layer
                        && let Some(&Some(tap)) = tap_at.get(l as usize)
                        && let Err(e) = fwd.stage_tap(stream, tap, buf, piece.len())
                    {
                        tap_err = Some(e);
                    }
                })?;
                match tap_err {
                    Some(e) => Err(e.into()),
                    None => Ok(()),
                }
            }
            _ => Ok(pass.run(stream, state, piece, |_, _| {})?),
        }
    }

    /// Draft `drafts` tokens per DFlash-eligible scheduled sequence: one
    /// drafter query pass per sequence (`[id_last, MASK × n]`, one NFE
    /// regardless of `n`). Proposals only — the batched verify recomputes
    /// everything, so nothing here can change what is emitted.
    fn dflash_draft(
        &mut self,
        owned: &mut SmallVec<[(RequestId, RuntimeSequence); 3]>,
    ) -> Result<(), RuntimeError> {
        let stream = Arc::clone(&self.stream);
        let rt = self.dflash.as_mut().expect("caller checked DFlash is on");
        let drafts = rt.drafts;
        for (_, seq) in owned.iter_mut() {
            let Some(cache) = seq.dflash.as_mut() else {
                continue;
            };
            let Some(last) = seq.next_token else {
                continue;
            };
            let position = seq
                .state
                .as_ref()
                .expect("resident sequence has state")
                .position();
            let ids = rt
                .fwd
                .draft(&stream, last, drafts, cache, position, self.draft_p_min)?;
            seq.draft.extend_from_slice(&ids);
        }
        Ok(())
    }

    /// Catch the draft head's own KV cache up over the prefill piece that
    /// just ran: pair token `p` with the target's `final_norm` row at
    /// `p - 1` (`pending_h` carries the last row across chunk boundaries,
    /// and is zero before position 0), run the same-shaped MTP block into
    /// the sequence's draft cache, and advance the carry.
    fn mtp_catchup(
        &mut self,
        width: usize,
        piece: &[i32],
        start: usize,
        sm: &mut MtpSequence,
    ) -> Result<(), RuntimeError> {
        let Self {
            prefill,
            retention_prefill,
            prefill_tails,
            decode,
            prefill_chunk,
            retention_interval,
            mtp,
            stream,
            ..
        } = self;
        let Some(rt) = mtp.as_mut() else {
            return Ok(());
        };
        let MtpRuntime {
            shapes,
            h,
            positions,
            hidden,
            ..
        } = rt;
        let hidden = *hidden;
        let pass = prefill_pass_in(
            prefill,
            retention_prefill,
            prefill_tails,
            decode,
            *prefill_chunk,
            *retention_interval,
            width,
        );
        let fnorm = pass.final_norm();
        Cuda::copy(stream, &sm.pending_h, 0, h, 0, hidden)?;
        if width > 1 {
            Cuda::copy(stream, fnorm, 0, h, hidden, (width - 1) * hidden)?;
        }
        Cuda::copy(
            stream,
            fnorm,
            (width - 1) * hidden,
            &mut sm.pending_h,
            0,
            hidden,
        )?;
        // SAFETY: element 0 of `positions` (len `max_batch >= 1`) and the
        // first `width * hidden` elements of `h` (sized for the largest
        // shape) — both in bounds by construction.
        let mut pos0 = unsafe { crate::viewslice::subslice(stream, positions, 0, 1) };
        Cuda::copy_from_host(stream, &[start as i32], &mut *pos0, 0)?;
        let h_view = unsafe { crate::viewslice::subslice(stream, h, 0, width * hidden) };
        let index = shapes
            .iter()
            .position(|(t, _)| *t == width)
            .expect("every prefill shape was prebuilt for the draft head");
        shapes[index]
            .1
            .forward(stream, piece, &h_view, &mut sm.cache, start, &pos0)?;
        Ok(())
    }

    /// Draw the next token from the logits `prefill_pass(width)` just
    /// produced, with `sampler`.
    fn sample_prefill_output(
        &mut self,
        sampler: &mut Sampler,
        width: usize,
    ) -> Result<i32, RuntimeError> {
        let stream = Arc::clone(&self.stream);
        let mut host = std::mem::take(&mut self.host_logits);
        let mut scratch = std::mem::take(&mut self.sample_scratch);
        let drawn = self
            .prefill_pass(width)
            .read_logits_into(&stream, &mut host)
            .map_err(RuntimeError::from)
            .and_then(|()| Ok(sampler.sample(host.as_mut_slice()?, &mut scratch)));
        self.host_logits = host;
        self.sample_scratch = scratch;
        drawn
    }

    fn execute_prefill(
        &mut self,
        id: RequestId,
        tokens: usize,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        retained: &mut SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
        decisions: &mut SmallVec<[(RequestId, Vec<f32>); 2]>,
    ) -> Result<(), RuntimeError> {
        let mut seq = self
            .sequences
            .remove(&id)
            .ok_or(RuntimeError::UnknownRequest(id))?;
        let end = seq.prefilled + tokens;
        let work = &seq.prompt[seq.prefilled..end];
        let mut offset = 0usize;
        let mut last_shape = 1usize;
        while offset < work.len() {
            let position = seq
                .state
                .as_ref()
                .expect("resident sequence has state")
                .position();
            let remaining = work.len() - offset;
            // A decision prompt is scored once and never resumed, so it has
            // no retention boundary to stop at and no reason to be cut into
            // prebuilt widths: each piece runs whole, as a prefix of the
            // narrowest pass that holds it (`Forward::run_prefix`). A piece
            // holding image rows takes the prebuilt widths instead: those
            // passes are the generation path's, and `run_prefix` refuses
            // staged rows and per-token positions, which have not been
            // checked at a partial width.
            let whole = remaining.min(self.prefill_chunk);
            let (width, pass_width) = if seq.decision.is_some()
                && self.prefix_pass_width(whole) != whole
                && !chunk_overlaps_images(&seq.images, position, whole)
            {
                (whole, self.prefix_pass_width(whole))
            } else {
                let width = choose_prefill_width(
                    position,
                    remaining,
                    self.prefill_chunk,
                    self.retention_interval,
                    self.prefill_tails.iter().map(|(width, _)| *width),
                    self.max_batch,
                );
                (width, width)
            };
            let piece = &work[offset..offset + width];

            // Image-bearing sequences: fix the rotary base for this chunk,
            // and when the chunk overlaps a span, switch that one pass to
            // per-token rotary positions and stage the projector rows that
            // replace the placeholder embeddings. Text-only sequences set a
            // delta of 0 — the value the rotary scalar always carried — and
            // take neither branch.
            let stream = Arc::clone(&self.stream);
            seq.state
                .as_mut()
                .expect("resident sequence has state")
                .set_rope_delta(rope_delta_at(&seq.images, position));
            if chunk_overlaps_images(&seq.images, position, width) {
                let mut triples = std::mem::take(&mut self.mrope_host);
                fill_mrope_triples(&seq.images, position, width, &mut triples);
                let embeds = seq
                    .image_embeds
                    .as_ref()
                    .expect("overlapping spans imply encoded images");
                let fwd = self.prefill_pass(width);
                fwd.publish_mrope(&stream, &triples)?;
                let mut row_base = 0usize;
                for img in &seq.images {
                    let begin = img.start.max(position);
                    let end = img.end().min(position + width);
                    if begin < end {
                        fwd.stage_image_rows(
                            &stream,
                            embeds,
                            row_base + (begin - img.start),
                            begin - position,
                            end - begin,
                        )?;
                    }
                    row_base += img.tokens();
                }
                self.mrope_host = triples;
            }
            let wants_taps = seq.dflash.is_some();
            let run_result = if pass_width == width {
                self.run_prefill_piece(
                    width,
                    seq.state.as_mut().expect("resident sequence has state"),
                    piece,
                    wants_taps,
                )
            } else {
                let stream = Arc::clone(&self.stream);
                self.prefill_pass(pass_width)
                    .run_prefix(
                        &stream,
                        seq.state.as_mut().expect("resident sequence has state"),
                        piece,
                    )
                    .map_err(RuntimeError::from)
            };
            {
                let fwd = self.prefill_pass(pass_width);
                fwd.clear_mrope();
                fwd.clear_staged_image_rows();
            }
            run_result?;
            // A decision request keeps this chunk's final hidden states: the
            // pass's `final_norm` holds exactly these positions, first, until
            // the next chunk overwrites it.
            if let Some(decision) = seq.decision.as_mut() {
                let hidden = self.hidden;
                let rows = width * hidden;
                let stream = Arc::clone(&self.stream);
                Cuda::copy(
                    &stream,
                    self.prefill_pass(pass_width).final_norm(),
                    0,
                    &mut decision.hidden,
                    position * hidden,
                    rows,
                )?;
            }
            // Draft-head catch-up rides each chunk: the target's hidden
            // states for exactly these positions are sitting in the pass's
            // `final_norm` right now, and they are gone once the next chunk
            // overwrites it. `piece` borrows `seq.prompt` and the catch-up
            // state is `seq.mtp` — disjoint fields.
            if let Some(sm) = seq.mtp.as_mut() {
                self.mtp_catchup(width, piece, position, sm)?;
            }
            // Likewise the DFlash context: the tap rows this chunk's
            // waypoints just staged become draft-cache K/V now.
            if let Some(cache) = seq.dflash.as_mut() {
                let stream = Arc::clone(&self.stream);
                let rt = self
                    .dflash
                    .as_mut()
                    .expect("a sequence has draft caches only when DFlash is on");
                rt.fwd.inject_context(&stream, 0, width, cache, position)?;
            }
            offset += width;
            last_shape = width;
            let position = seq
                .state
                .as_ref()
                .expect("resident sequence has state")
                .position();
            if self.retention_interval > 0
                && !seq.retention_disabled
                && position > seq.last_snapshot_position
                && position.is_multiple_of(self.retention_interval)
            {
                // Inside the prompt this token is a greedy *prediction*,
                // recorded so a full-prefix resume knows what followed. At a
                // boundary that is also the end of the prompt it is the first
                // emitted token, so a sampling sequence draws it instead —
                // and then it must not be recorded, for the same reason
                // decode-time snapshots of sampled sequences record nothing.
                let sample_here = position == seq.prompt.len() && seq.sampler.is_some();
                let next = if sample_here {
                    let mut sampler = seq.sampler.take().expect("sample_here checked it");
                    let drawn = self.sample_prefill_output(&mut sampler, width);
                    seq.sampler = Some(sampler);
                    drawn?
                } else {
                    let stream = Arc::clone(&self.stream);
                    self.prefill_pass(width).sample_argmax(&stream)?
                };
                let snapshot = seq
                    .state
                    .as_ref()
                    .expect("resident sequence has state")
                    .snapshot(
                        &self.stream,
                        &self.snapshot_arena,
                        seq.last_snapshot.clone(),
                    );
                seq.next_token = Some(next);
                match snapshot {
                    Ok(mut snapshot) => {
                        if !sample_here {
                            snapshot.set_next_token(next);
                        }
                        let snapshot = Arc::new(snapshot);
                        Retention {
                            prompt_len: seq.prompt.len(),
                            position: &mut seq.last_snapshot_position,
                            newest: &mut seq.last_snapshot,
                            own: &mut seq.last_snapshot_own,
                        }
                        .advance(&snapshot, self.retention_interval);
                        retained.push((id, snapshot));
                    }
                    Err(StateError::SnapshotArenaExhausted) => {
                        seq.retention_disabled = true;
                    }
                    Err(error) => return Err(error.into()),
                }
            }
        }
        seq.prefilled = end;
        // The delta that decode inherits is the one past the last span; a
        // final chunk that *contained* a span set the base for that chunk's
        // start, which is stale now.
        seq.state
            .as_mut()
            .expect("resident sequence has state")
            .set_rope_delta(rope_delta_at(&seq.images, seq.prefilled));
        if let Some(spec) = &mut seq.spec {
            spec.observe_all(work);
        }
        if seq.prefilled == seq.prompt.len()
            && let Some(decision) = seq.decision.as_ref()
        {
            let scores = self.run_decision_head(&seq.prompt, decision)?;
            decisions.push((id, scores));
        }
        if seq.prefilled == seq.prompt.len() && seq.max_output > 0 {
            let at_retained_boundary = seq
                .state
                .as_ref()
                .is_some_and(|state| state.position() == seq.last_snapshot_position);
            let next = if work.is_empty() || at_retained_boundary {
                // For a sampled sequence this token was drawn at the boundary
                // above; the work-is-empty case cannot be a sampled sequence,
                // because placement refuses it a snapshot covering the whole
                // prompt.
                seq.next_token.ok_or(RuntimeError::SnapshotPrefix {
                    snapshot: seq.prefilled,
                    prompt: seq.prompt.len(),
                })?
            } else if seq.sampler.is_some() {
                let mut sampler = seq.sampler.take().expect("checked just above");
                let drawn = self.sample_prefill_output(&mut sampler, last_shape);
                seq.sampler = Some(sampler);
                drawn?
            } else {
                let stream = Arc::clone(&self.stream);
                self.prefill_pass(last_shape).sample_argmax(&stream)?
            };
            seq.next_token = Some(next);
            // The first output token, whether this pass drew it or a
            // whole-prompt snapshot supplied it. No mask is owed here — a
            // constraint has seen no output yet, so it cannot be armed — but
            // this is where it starts watching for its trigger.
            seq.observe(next);
            if self.eos_tokens.contains(&next) {
                seq.emitted = seq.max_output;
                stopped.push(id);
            } else {
                if let Some(spec) = &mut seq.spec {
                    spec.observe(next);
                }
                generated.push((id, next));
                seq.emitted += 1;
            }
        }
        self.sequences.insert(id, seq);
        Ok(())
    }
}

#[cfg(all(test, feature = "qwen"))]
mod tests {
    use super::{choose_prefill_width, widest_prefill_pass};

    #[test]
    fn no_piece_is_wider_than_the_retention_interval_so_no_shape_is_either() {
        let tails = [4, 8, 16, 32, 64, 128, 256];
        for position in (0..9000).step_by(97) {
            for remaining in [1, 3, 255, 2047, 2048, 2049, 4095, 4096, 4097, 9000] {
                let width =
                    choose_prefill_width(position, remaining, 4096, 2048, tails.into_iter(), 3);
                assert!(width <= 2048, "{position}+{remaining} took {width}");
            }
        }
        assert_eq!(widest_prefill_pass(4096, 2048, false), 2048);
        assert_eq!(widest_prefill_pass(1024, 2048, false), 1024);
        assert_eq!(widest_prefill_pass(4096, 2048, true), 4096);
    }

    #[test]
    fn ragged_prefill_uses_prebuilt_tail_shapes_not_token_at_a_time() {
        let tails = [4, 8, 16, 32, 64, 128, 256];
        let mut position = 0usize;
        let target = 3000usize;
        let mut widths = Vec::new();
        while position < target {
            let width = choose_prefill_width(
                position,
                target - position,
                4096,
                2048,
                tails.into_iter(),
                3,
            );
            assert!(position / 2048 == (position + width - 1) / 2048);
            widths.push(width);
            position += width;
        }
        assert_eq!(position, target);
        assert_eq!(widths[0], 2048);
        assert!(
            widths.len() < 10,
            "3K prefill should take a handful of passes"
        );
        assert_eq!(widths.iter().filter(|&&width| width == 1).count(), 0);
    }

    #[test]
    fn narrow_remainder_uses_the_prebuilt_decode_widths() {
        let tails = [4, 8, 16, 32, 64, 128, 256];
        assert_eq!(
            choose_prefill_width(2048, 3, 4096, 2048, tails.into_iter(), 3),
            3
        );
        assert_eq!(
            choose_prefill_width(2051, 2, 4096, 2048, tails.into_iter(), 3),
            2
        );
    }
}
