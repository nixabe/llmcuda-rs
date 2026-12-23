//! What building or running the pass can fail with.

use cudarc::driver::DriverError;
use llmcuda_cuda::kernels::attention::AttentionError;
use llmcuda_cuda::kernels::layer_ops::LayerOpsError;
use llmcuda_cuda::kernels::lm_head::LmHeadError;
use llmcuda_gguf::GgmlType;
use llmcuda_model::weights::Role;

use crate::cache::snapshots::StateError;
use crate::models::qwen35moe::block::attention::AttentionBlockError;
use crate::models::qwen35moe::block::gdn::GdnBlockError;
use crate::models::qwen35moe::block::gdn_verify::GdnVerifyError;
use crate::models::qwen35moe::block::moe::MoeBlockError;

/// Something went wrong building or running the forward pass.
#[derive(Debug)]
pub enum ForwardError {
    /// The driver failed.
    Driver(DriverError),
    /// A Gated DeltaNet block failed.
    Gdn(GdnBlockError),
    /// A snapshotted Gated DeltaNet layer failed.
    GdnVerify(GdnVerifyError),
    /// A Gated Attention block failed.
    Attention(AttentionBlockError),
    /// The MoE block failed.
    Moe(MoeBlockError),
    /// A layer op failed.
    LayerOps(LayerOpsError),
    /// The LM head failed.
    LmHead(LmHeadError),
    /// The attention mixer failed.
    Mixer(AttentionError),
    /// A tensor the pass needs is not resident.
    ///
    /// Not recoverable by substituting anything: a missing projection would
    /// have to be replaced by *some* matrix, and every choice produces finite,
    /// plausible, wrong logits.
    MissingWeight { role: Role, layer: Option<u32> },
    /// A Gated DeltaNet projection is resident only as its int8 repack, and
    /// the caller asked for a pass that reads the stored format instead
    /// ([`Forward::disable_tensor_cores`](super::model::Forward::disable_tensor_cores)). `slot` indexes the GDN layers.
    ProjectionNotResident { role: Role, slot: usize },
    /// A resident tensor is stored in a format this pass does not unpack.
    WrongQuant {
        role: Role,
        layer: Option<u32>,
        found: GgmlType,
        expected: GgmlType,
    },
    /// The embedding table or the LM head is not the size the vocabulary
    /// implies.
    ///
    /// Checked because the embedding gather indexes by a token id and has no
    /// other bound available: a short table reads past its own end.
    WrongTableSize {
        role: Role,
        expected: usize,
        got: usize,
    },
    /// The file does not declare a hyperparameter that must not be guessed.
    MissingMetadata { key: String },
    /// The model config names an architecture no feed-forward block serves.
    UnsupportedArchitecture { architecture: &'static str },
    /// The batch is not the size this instance was built for.
    ///
    /// Every block validates its buffer lengths exactly rather than accepting
    /// a prefix, so the token count is fixed at construction.
    WrongTokenCount { expected: usize, got: usize },
    /// [`Forward::run_prefix`](super::model::Forward::run_prefix) on a pass it does not cover: one with image
    /// rows staged or per-token rotary positions, a K2-Horizon pass, or a
    /// model whose feed-forward block is not dense.
    PrefixUnsupported(&'static str),
    /// `stage_image_rows` without `enable_image_injection` — vision serving
    /// must pre-allocate at load, never lazily (AGENTS.md rule 6).
    ImageInjectionNotEnabled,
    /// Sequence state could not be allocated or reset.
    State(StateError),
    /// [`Forward::capture_step`](super::model::Forward::capture_step) was called on a pass with stage profiling on.
    ///
    /// The profiler records CUDA events between stages, and an event recorded
    /// inside a capture belongs to the graph rather than to the wall clock —
    /// so the two cannot both be true of one pass.
    CaptureWhileProfiling,
    /// The driver returned no graph from a capture. Nothing was recorded.
    EmptyCapture,
    /// A replayed step would write past the end of the key/value caches.
    CacheExhausted {
        /// Position the sequence had reached.
        position: usize,
        /// Positions this pass would add.
        tokens: usize,
        /// Positions the caches hold.
        max_seq: usize,
    },
    /// The state carries a different number of layers than this pass runs.
    ///
    /// A state is indexed by slot inside the pass, so a mismatch would silently
    /// fold layer 7's tokens into layer 6's recurrent matrix rather than fail.
    StateShape {
        expected_gdn: usize,
        expected_attention: usize,
        got_gdn: usize,
        got_attention: usize,
    },
    /// [`Forward::run_batch_decode`](super::model::Forward::run_batch_decode) was called before [`Forward::enable_batch_decode`](super::model::Forward::enable_batch_decode).
    ///
    /// That method allocates the per-row LM head and argmax scratch batched
    /// decode needs, and `AGENTS.md` rule 6 makes allocating on this call a
    /// bug rather than a convenience — so it is a precondition the caller
    /// states explicitly, once, rather than something this method does for
    /// them on its first call.
    BatchDecodeNotEnabled,
    /// [`Forward::run_batch_prefill`](super::model::Forward::run_batch_prefill) was called before its sequence-width
    /// output and position scratch was allocated.
    BatchPrefillNotEnabled,
    /// A batched-decode pass or its per-sequence states disagree with the
    /// batch width this pass was built for.
    BatchWidth {
        expected: usize,
        got: usize,
        what: &'static str,
    },
}

impl std::fmt::Display for ForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Gdn(e) => write!(f, "{e}"),
            Self::GdnVerify(e) => write!(f, "{e}"),
            Self::Attention(e) => write!(f, "{e}"),
            Self::Moe(e) => write!(f, "{e}"),
            Self::LayerOps(e) => write!(f, "{e}"),
            Self::LmHead(e) => write!(f, "{e}"),
            Self::Mixer(e) => write!(f, "{e}"),
            Self::MissingWeight { role, layer } => match layer {
                Some(l) => write!(f, "block {l} has no resident `{role}`"),
                None => write!(f, "`{role}` is not resident"),
            },
            Self::ProjectionNotResident { role, slot } => write!(
                f,
                "Gated DeltaNet layer {slot}'s `{role}` is resident only as its int8 repack; \
                 the stored-format pass needs a load filtered by `arena_holds`",
            ),
            Self::WrongQuant {
                role,
                layer,
                found,
                expected,
            } => {
                let where_ = match layer {
                    Some(l) => format!("blk.{l}."),
                    None => String::new(),
                };
                write!(
                    f,
                    "`{where_}{role}` is {}, this pass unpacks {}",
                    found.name(),
                    expected.name(),
                )
            }
            Self::WrongTableSize {
                role,
                expected,
                got,
            } => write!(
                f,
                "`{role}` holds {got} B, the vocabulary implies {expected} B",
            ),
            Self::MissingMetadata { key } => write!(
                f,
                "the model file does not declare `{key}`, and guessing it would produce \
                 a finite, wrong forward pass",
            ),
            Self::UnsupportedArchitecture { architecture } => write!(
                f,
                "no feed-forward block is implemented for architecture `{architecture}`",
            ),
            Self::WrongTokenCount { expected, got } => write!(
                f,
                "this pass was built for {expected} tokens and was given {got}",
            ),
            Self::PrefixUnsupported(what) => {
                write!(f, "a prefix run of this pass is not supported: {what}")
            }
            Self::ImageInjectionNotEnabled => write!(
                f,
                "image rows staged on a pass without enable_image_injection"
            ),
            Self::State(e) => write!(f, "{e}"),
            Self::CaptureWhileProfiling => {
                write!(f, "cannot capture a step while stage profiling is enabled",)
            }
            Self::EmptyCapture => write!(f, "the capture recorded no work"),
            Self::CacheExhausted {
                position,
                tokens,
                max_seq,
            } => write!(
                f,
                "{tokens} tokens at position {position} would need {} cache slots, \
                 but the state holds {max_seq}",
                position + tokens,
            ),
            Self::StateShape {
                expected_gdn,
                expected_attention,
                got_gdn,
                got_attention,
            } => write!(
                f,
                "this pass runs {expected_gdn} Gated DeltaNet and {expected_attention} attention \
                 layers, but the state carries {got_gdn} and {got_attention}",
            ),
            Self::BatchDecodeNotEnabled => write!(
                f,
                "run_batch_decode was called before enable_batch_decode allocated its scratch",
            ),
            Self::BatchPrefillNotEnabled => write!(
                f,
                "run_batch_prefill was called before enable_batch_prefill allocated its scratch",
            ),
            Self::BatchWidth {
                expected,
                got,
                what,
            } => write!(
                f,
                "this pass was built for a batch of {expected}, but {what} holds {got}",
            ),
        }
    }
}

impl std::error::Error for ForwardError {}

macro_rules! from_error {
    ($src:ty, $variant:ident) => {
        impl From<$src> for ForwardError {
            fn from(e: $src) -> Self {
                Self::$variant(e)
            }
        }
    };
}

from_error!(DriverError, Driver);

from_error!(GdnBlockError, Gdn);

from_error!(GdnVerifyError, GdnVerify);

from_error!(AttentionBlockError, Attention);

from_error!(MoeBlockError, Moe);

from_error!(LayerOpsError, LayerOps);

from_error!(LmHeadError, LmHead);

from_error!(AttentionError, Mixer);
