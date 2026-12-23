//! What building or running the block can fail with.

use cudarc::driver::DriverError;
use llmcuda_cuda::kernels::layer_ops::LayerOpsError;
use llmcuda_cuda::kernels::moe::MoeError;
use llmcuda_gguf::GgmlType;
use llmcuda_model::weights::Role;

/// Something went wrong building or running a feed-forward block.
///
/// Shared with [`crate::models::qwen35moe::block::dense_ffn`], which runs on the same kernels
/// and can fail in the same ways; splitting it would have produced a second
/// enum whose variants were all the same.
#[derive(Debug)]
pub enum MoeBlockError {
    /// A MoE kernel failed.
    Moe(MoeError),
    /// A layer-op kernel failed.
    LayerOps(LayerOpsError),
    /// The driver failed.
    Driver(DriverError),
    /// NVRTC rejected the glue source, or the module failed to load.
    Compile(String),
    /// The weight directory does not carry a tensor this block needs.
    MissingTensor { role: Role, layer: u32 },
    /// The file's data section is shorter than its directory claims.
    UnreadableTensor { name: String },
    /// A dense tensor is stored in a type this block will not guess at.
    ///
    /// Named rather than silently reinterpreted: the two `bf16` routers on
    /// block 40 are exactly the case where reading the bytes as something
    /// else produces finite, plausible, wrong logits.
    UnsupportedDenseType { name: String, found: GgmlType },
    /// An expert stack is stored in a type the grouped GEMM cannot unpack.
    UnsupportedExpertType { name: String, found: GgmlType },
    /// A tensor does not hold the element count the geometry implies.
    ShapeMismatch {
        name: String,
        expected: usize,
        found: usize,
    },
    /// A buffer handed to [`MoeBlock::forward`](super::block::MoeBlock::forward) is the wrong length.
    BufferLength {
        what: &'static str,
        expected: usize,
        found: usize,
    },
    /// More tokens were presented than the block was sized for.
    TooManyTokens { tokens: usize, max_tokens: usize },
    /// A dense layer is resident as the integer repack but the block's
    /// tensor cores were disabled after it was uploaded.
    ///
    /// Reachable only through `Forward::disable_tensor_cores`, which exists
    /// for `tests/int8_forward.rs` and targets the routed model. Reported
    /// rather than silently falling back, because there is nothing to fall
    /// back *to*: the Q8_0 upload was dropped when the repack replaced it.
    Int8WeightsWithoutTensorCores { layer: u32 },
    /// A feed-forward block was handed the other architecture's weights.
    ///
    /// Structurally unreachable once a pass is built — both come from the
    /// same [`llmcuda_model::config::ModelConfig`] — but checked rather than
    /// asserted, because the alternative failure is a shape error three
    /// launches deep that says nothing about which model was loaded.
    FfnKindMismatch {
        block: &'static str,
        weights: &'static str,
    },
}

impl std::fmt::Display for MoeBlockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Moe(e) => write!(f, "{e}"),
            Self::LayerOps(e) => write!(f, "{e}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Compile(m) => write!(f, "glue kernel compilation failed: {m}"),
            Self::MissingTensor { role, layer } => {
                write!(f, "layer {layer} has no `{role}`")
            }
            Self::UnreadableTensor { name } => {
                write!(
                    f,
                    "tensor `{name}` is named by the directory but not readable"
                )
            }
            Self::UnsupportedDenseType { name, found } => write!(
                f,
                "tensor `{name}` is {}, and this block only widens f32 and bf16 — \
                 reading it as anything else would produce plausible garbage",
                found.name(),
            ),
            Self::UnsupportedExpertType { name, found } => write!(
                f,
                "expert stack `{name}` is {}, which the grouped GEMM cannot unpack \
                 (it handles Q6_K and Q8_0)",
                found.name(),
            ),
            Self::ShapeMismatch {
                name,
                expected,
                found,
            } => write!(
                f,
                "tensor `{name}` holds {found} elements, the geometry implies {expected}",
            ),
            Self::BufferLength {
                what,
                expected,
                found,
            } => write!(f, "{what} must hold {expected} floats, holds {found}"),
            Self::TooManyTokens { tokens, max_tokens } => write!(
                f,
                "{tokens} tokens exceeds the {max_tokens} this block was sized for",
            ),
            Self::Int8WeightsWithoutTensorCores { layer } => write!(
                f,
                "block {layer}'s dense FFN is resident as the integer repack, which needs \
                 the tensor cores this block was told to stop using",
            ),
            Self::FfnKindMismatch { block, weights } => write!(
                f,
                "a `{block}` feed-forward block was handed `{weights}` weights",
            ),
        }
    }
}

impl std::error::Error for MoeBlockError {}

impl From<MoeError> for MoeBlockError {
    fn from(e: MoeError) -> Self {
        Self::Moe(e)
    }
}

impl From<LayerOpsError> for MoeBlockError {
    fn from(e: LayerOpsError) -> Self {
        Self::LayerOps(e)
    }
}

impl From<DriverError> for MoeBlockError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}
