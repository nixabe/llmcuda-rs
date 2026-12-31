//! What the device thread and every model's runtime exchange: how a runtime
//! is configured, what one step gives back, and what can go wrong.

use std::path::PathBuf;
use std::sync::Arc;

use llmcuda_gguf::GgufError;
use llmcuda_sched::ngram::NgramConfigError;
use llmcuda_sched::request::{BatchDescription, RequestId};
use llmcuda_sched::spec::SelfSpecConfig;
use smallvec::SmallVec;

#[cfg(feature = "cuda")]
use crate::LoadError;
use crate::StateError;
use crate::cache::snapshots::SequenceSnapshot;
#[cfg(feature = "cuda")]
use crate::drafting::dflash::DFlashError;
#[cfg(feature = "cuda")]
use crate::models::qwen35moe::block::mtp::MtpBlockError;
#[cfg(feature = "cuda")]
use crate::models::qwen35moe::forward::ForwardError;
use crate::serving::worker::Devices;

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
    /// The device the model goes on, or the several it is split over, with
    /// the first at rank 0. A model is given several only if its
    /// [`llmcuda_model::Features::split`] takes them.
    pub devices: Devices,
    /// Tokens per chunked-prefill step.
    pub prefill_chunk: usize,
    /// Widest decode batch this worker will be asked to run.
    pub max_batch: usize,
    /// Self-speculative (model-free) drafting, or `None` for none at all.
    pub spec: Option<SelfSpecConfig>,
    /// Tokens the trained MTP head drafts per step, or zero for no MTP.
    /// Mutually exclusive with `spec`; `crate::serving::worker` enforces that by
    /// construction from the single `Speculation` enum.
    pub mtp_drafts: usize,
    /// The file that MTP head is in, for a model whose own does not have it.
    pub mtp_gguf: Option<PathBuf>,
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
    /// A model that reuses prefixes from checkpoints publishes no snapshots
    /// and reads `states` alone: how many checkpoints of its sequences it
    /// keeps in host memory, none disabling their resumption.
    pub snapshot_slots: crate::cache::snapshots::SnapshotArenaSize,
    /// Checkpoints of its sequences a model that takes them keeps in the
    /// card's own memory, beside the states of `snapshot_slots` in the host's.
    pub vram_checkpoints: usize,
    /// Most positions a slot's sequence may reserve: its share of the
    /// context. A runtime that keeps ended sequences makes them this long.
    pub sequence_ceiling: usize,
    /// Whether the end-of-turn token ends a sequence. A fixed-width
    /// throughput benchmark sets this false so its measurement cannot
    /// silently shrink.
    pub stop_on_eos: bool,
    /// Vision tower (mmproj) GGUF to load, or `None` for text-only serving —
    /// in which case nothing vision-related is allocated and every request
    /// carrying images is refused.
    pub mmproj: Option<PathBuf>,
    /// A GGUF holding the n-gram table to serve in place of the
    /// model file's own (one of the tables published beside a quant in
    /// another format), or `None` for the model's.
    pub engram_table: Option<PathBuf>,
    /// How many layers, from the first, keep their routed experts
    /// in host memory for the device to read across the bus. 0 holds every
    /// one on the device.
    pub host_expert_layers: usize,
    /// Experts each of those layers keeps on the device, the
    /// ones its decode steps selected last. 0 keeps none.
    pub host_expert_cache: usize,
    /// Patch budget the vision tower is pre-allocated for (4 patches per
    /// language-model token). Ignored without `mmproj`.
    pub max_image_patches: usize,
    /// Cards of the worker the vision tower may be divided over, by a model
    /// that can: the first alone, unless there is room on the others.
    pub vision_cards: usize,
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
    /// Every decoding sequence drafts, verified
    /// together on the integer tensor cores
    /// ([`crate::ServingConfig::dflash_batched`]).
    pub batched: bool,
}

#[derive(Debug)]
pub enum RuntimeError {
    Driver(Box<dyn std::error::Error + Send + Sync>),
    Gguf(GgufError),
    Schema(String),
    #[cfg(feature = "cuda")]
    Load(LoadError),
    #[cfg(feature = "cuda")]
    Forward(ForwardError),
    /// The cards of a split model could not work together.
    #[cfg(feature = "cuda")]
    Team(String),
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
    /// A prompt and its answer longer than this model's sequences can be
    /// here. The one failure that is the request's own doing and that no
    /// other try would mend.
    TooLong {
        needs: usize,
        holds: usize,
    },
    /// The device has no memory for the caches of a sequence of this many
    /// positions beside those that are running. What it keeps of ended
    /// sequences is still there.
    NoRoom {
        positions: usize,
    },
    Speculation(NgramConfigError),
    /// Building or running the MTP draft head failed.
    #[cfg(feature = "cuda")]
    Mtp(MtpBlockError),
    /// Building or running the DFlash drafter failed.
    #[cfg(feature = "cuda")]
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
    /// The runtime of a model, by its architecture, refused a request or its
    /// forward failed.
    Model(&'static str, String),
}

impl core::fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "device driver error: {e}"),
            Self::VisionNotEnabled => {
                write!(f, "request carries images but no --mmproj was loaded")
            }
            Self::Vision(e) => write!(f, "vision tower: {e}"),
            Self::ImagePlacement(e) => write!(f, "image placement: {e}"),
            Self::Decision(e) => write!(f, "decision: {e}"),
            Self::Gguf(e) => write!(f, "GGUF error: {e}"),
            Self::Schema(e) => write!(f, "model schema mismatch: {e}"),
            Self::Model(architecture, e) => write!(f, "{architecture}: {e}"),
            #[cfg(feature = "cuda")]
            Self::Load(e) => write!(f, "weight load failed: {e}"),
            #[cfg(feature = "cuda")]
            Self::Forward(e) => write!(f, "forward pass failed: {e}"),
            #[cfg(feature = "cuda")]
            Self::Team(e) => write!(f, "split over several cards: {e}"),
            Self::State(e) => write!(f, "sequence state failed: {e}"),
            Self::Speculation(e) => write!(f, "speculative decoding: {e}"),
            #[cfg(feature = "cuda")]
            Self::Mtp(e) => write!(f, "MTP draft head: {e}"),
            #[cfg(feature = "cuda")]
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
            Self::TooLong { needs, holds } => write!(
                f,
                "the prompt and its answer need {needs} tokens, and a slot has {holds}, \
                 its share of the context"
            ),
            Self::NoRoom { positions } => write!(
                f,
                "out of memory: no room on the device for a sequence of {positions} tokens \
                 beside those that are running"
            ),
            Self::RuntimeStopped => write!(f, "device runtime thread stopped"),
        }
    }
}

impl core::error::Error for RuntimeError {}

#[cfg(feature = "cuda")]
impl From<crate::device::cuda::DeviceError> for RuntimeError {
    fn from(value: crate::device::cuda::DeviceError) -> Self {
        Self::Driver(Box::new(value))
    }
}

#[cfg(feature = "cuda")]
impl From<llmcuda_cuda::CommError> for RuntimeError {
    fn from(value: llmcuda_cuda::CommError) -> Self {
        Self::Team(value.to_string())
    }
}

/// What a rank's job returned is what went wrong; only where the team itself
/// failed is there more to say.
#[cfg(feature = "cuda")]
impl From<llmcuda_cuda::TeamError<RuntimeError>> for RuntimeError {
    fn from(value: llmcuda_cuda::TeamError<RuntimeError>) -> Self {
        match value.cause {
            llmcuda_cuda::comm::Cause::Failed(error) => error,
            _ => Self::Team(value.to_string()),
        }
    }
}

#[cfg(feature = "hip")]
impl From<crate::device::hip::DeviceError> for RuntimeError {
    fn from(value: crate::device::hip::DeviceError) -> Self {
        Self::Driver(Box::new(value))
    }
}

#[cfg(feature = "cuda")]
impl From<MtpBlockError> for RuntimeError {
    fn from(value: MtpBlockError) -> Self {
        Self::Mtp(value)
    }
}

#[cfg(feature = "cuda")]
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

#[cfg(feature = "cuda")]
impl From<LoadError> for RuntimeError {
    fn from(value: LoadError) -> Self {
        Self::Load(value)
    }
}

#[cfg(feature = "cuda")]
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

/// Tokens emitted by one scheduler/device step.
#[derive(Default)]
pub struct DeviceStep {
    pub decode_items: usize,
    pub prefill_items: usize,
    pub generated: SmallVec<[(RequestId, i32); 16]>,
    pub completed: SmallVec<[RequestId; 3]>,
    pub stopped: SmallVec<[RequestId; 3]>,
    pub retained: SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>,
    /// Decision requests that finished this step, with one score per option
    /// in the order of their [`crate::DecisionSpans::options`]. Each is also in
    /// `completed`.
    pub decisions: SmallVec<[(RequestId, Vec<f32>); 2]>,
    /// Requests the runtime would not take, each with why. The worker holds
    /// nothing of them any more, and the step ran without them.
    pub refused: SmallVec<[(RequestId, RuntimeError); 1]>,
    /// Requests the runtime took this step, each with how many of its
    /// prompt's tokens were computed already and are not run again. Placement
    /// estimates that number; this is what came of it.
    pub begun: SmallVec<[(RequestId, u32); 2]>,
}

pub(crate) struct RuntimeStep {
    pub scheduled: BatchDescription,
    pub generated: SmallVec<[(RequestId, i32); 16]>,
    pub completed: SmallVec<[RequestId; 3]>,
    pub stopped: SmallVec<[RequestId; 3]>,
    pub retained: SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>,
    pub decisions: SmallVec<[(RequestId, Vec<f32>); 2]>,
}
