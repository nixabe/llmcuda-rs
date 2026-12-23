//! What building or running the block can fail with.

use cudarc::driver::DriverError;
use llmcuda_cuda::arena::ArenaError;
use llmcuda_cuda::kernels::attention::AttentionError;
use llmcuda_cuda::kernels::hgemm::HgemmError;
use llmcuda_cuda::kernels::layer_ops::LayerOpsError;
use llmcuda_cuda::kernels::lm_head::LmHeadError;
use llmcuda_cuda::kernels::mma::MmaError;
use llmcuda_gguf::GgmlType;
use llmcuda_model::weights::Role;

/// Something went wrong building or running a Gated Attention block.
#[derive(Debug)]
pub enum AttentionBlockError {
    /// The driver failed.
    Driver(DriverError),
    /// A reserved arena range could not be read back.
    Arena(ArenaError),
    /// One of the mixer kernels rejected a launch.
    Attention(AttentionError),
    /// The integer tensor-core path rejected a repack, a quantization, or a
    /// projection launch.
    Mma(MmaError),
    /// A sparse read's cache gather rejected a launch.
    Sparse(llmcuda_cuda::kernels::qwen4::Qwen4Error),
    /// The fp16 tensor-core path rejected a staging or projection launch.
    Half(HgemmError),
    /// RMSNorm rejected a launch.
    LayerOps(LayerOpsError),
    /// A projection rejected a launch.
    Projection(LmHeadError),
    /// K2-Horizon loading or routing rejected a tensor.
    K2(super::super::moe::MoeBlockError),
    /// The device weights do not carry a tensor this block needs.
    ///
    /// A missing projection is not recoverable by falling back to something
    /// else: the block would produce finite, plausible, wrong activations.
    MissingWeight { role: Role, layer: u32 },
    /// A weight is not the element type this block unpacks.
    WrongQuant {
        role: Role,
        layer: u32,
        found: GgmlType,
    },
    /// A weight is not the shape the model geometry implies.
    WrongShape {
        role: Role,
        layer: u32,
        expected: Vec<u64>,
        found: Vec<u64>,
    },
    /// The layer index is not a Gated Attention layer for this config.
    NotAnAttentionLayer { layer: u32 },
    /// A buffer is not the length the declared geometry requires.
    BufferShape {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    /// The sequence would run past the end of its key/value cache.
    ///
    /// The cache is allocated once for the longest sequence a worker admits,
    /// so this is admission control having failed upstream rather than a
    /// recoverable condition. Rejected rather than wrapped: overwriting
    /// position 0 would silently answer from a different prompt.
    CacheExhausted {
        position: usize,
        tokens: usize,
        max_seq: usize,
    },
}

impl std::fmt::Display for AttentionBlockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Arena(e) => write!(f, "{e}"),
            Self::Attention(e) => write!(f, "{e}"),
            Self::Mma(e) => write!(f, "{e}"),
            Self::Sparse(e) => write!(f, "sparse read: {e}"),
            Self::Half(e) => write!(f, "{e}"),
            Self::LayerOps(e) => write!(f, "{e}"),
            Self::Projection(e) => write!(f, "{e}"),
            Self::K2(e) => write!(f, "{e}"),
            Self::MissingWeight { role, layer } => {
                write!(f, "block {layer} has no resident `{role}` tensor")
            }
            Self::WrongQuant { role, layer, found } => write!(
                f,
                "blk.{layer} `{role}` is {found:?}; this block unpacks Q8_0, bf16, f16, \
                 Q4_0, Q4_K, Q5_K and Q6_K projections and f32 norms only",
            ),
            Self::WrongShape {
                role,
                layer,
                expected,
                found,
            } => write!(
                f,
                "blk.{layer} `{role}` has dims {found:?}, the model geometry implies {expected:?}",
            ),
            Self::NotAnAttentionLayer { layer } => write!(
                f,
                "layer {layer} is not a Gated Attention layer under this ModelConfig",
            ),
            Self::BufferShape {
                what,
                expected,
                actual,
            } => write!(
                f,
                "{what} holds {actual} floats, but this geometry needs {expected}",
            ),
            Self::CacheExhausted {
                position,
                tokens,
                max_seq,
            } => write!(
                f,
                "{tokens} tokens at position {position} would need {} cache slots, but the cache holds {max_seq}",
                position + tokens,
            ),
        }
    }
}

impl std::error::Error for AttentionBlockError {}

impl From<DriverError> for AttentionBlockError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

impl From<ArenaError> for AttentionBlockError {
    fn from(e: ArenaError) -> Self {
        Self::Arena(e)
    }
}

impl From<HgemmError> for AttentionBlockError {
    fn from(e: HgemmError) -> Self {
        Self::Half(e)
    }
}

impl From<MmaError> for AttentionBlockError {
    fn from(e: MmaError) -> Self {
        Self::Mma(e)
    }
}

impl From<AttentionError> for AttentionBlockError {
    fn from(e: AttentionError) -> Self {
        Self::Attention(e)
    }
}

impl From<LayerOpsError> for AttentionBlockError {
    fn from(e: LayerOpsError) -> Self {
        Self::LayerOps(e)
    }
}

impl From<LmHeadError> for AttentionBlockError {
    fn from(e: LmHeadError) -> Self {
        Self::Projection(e)
    }
}

impl From<super::super::moe::MoeBlockError> for AttentionBlockError {
    fn from(e: super::super::moe::MoeBlockError) -> Self {
        Self::K2(e)
    }
}

impl From<llmcuda_cuda::kernels::moe::MoeError> for AttentionBlockError {
    fn from(e: llmcuda_cuda::kernels::moe::MoeError) -> Self {
        Self::K2(e.into())
    }
}
