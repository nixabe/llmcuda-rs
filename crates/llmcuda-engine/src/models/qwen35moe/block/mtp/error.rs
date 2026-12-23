//! What building or running the block can fail with.

use cudarc::driver::DriverError;
use llmcuda_cuda::kernels::layer_ops::LayerOpsError;
use llmcuda_cuda::kernels::lm_head::LmHeadError;
use llmcuda_gguf::GgmlType;
use llmcuda_model::weights::Role;

use crate::models::qwen35moe::block::attention::AttentionBlockError;
use crate::models::qwen35moe::block::moe::MoeBlockError;

/// Something went wrong building or running the MTP draft head.
#[derive(Debug)]
pub enum MtpBlockError {
    /// The driver failed.
    Driver(DriverError),
    /// The dense-attention half of block 40 failed.
    Attention(AttentionBlockError),
    /// Block 40's MoE failed.
    Moe(MoeBlockError),
    /// A norm or the concat failed.
    LayerOps(LayerOpsError),
    /// `eh_proj` or the LM head GEMM failed.
    LmHead(LmHeadError),
    /// A tensor the draft head needs is not resident.
    MissingWeight { role: Role, layer: Option<u32> },
    /// A resident tensor is not the element type this block unpacks.
    WrongQuant {
        role: Role,
        layer: Option<u32>,
        found: GgmlType,
    },
    /// The batch is not the size this instance was built for.
    WrongTokenCount { expected: usize, got: usize },
    /// The model config names an architecture no feed-forward block serves.
    UnsupportedArchitecture { architecture: &'static str },
}

impl std::fmt::Display for MtpBlockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedArchitecture { architecture } => write!(
                f,
                "no feed-forward block is implemented for architecture `{architecture}`",
            ),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Attention(e) => write!(f, "{e}"),
            Self::Moe(e) => write!(f, "{e}"),
            Self::LayerOps(e) => write!(f, "{e}"),
            Self::LmHead(e) => write!(f, "{e}"),
            Self::MissingWeight { role, layer } => match layer {
                Some(l) => write!(f, "block {l} has no resident `{role}`"),
                None => write!(f, "`{role}` is not resident"),
            },
            Self::WrongQuant { role, layer, found } => {
                let where_ = match layer {
                    Some(l) => format!("blk.{l}."),
                    None => String::new(),
                };
                write!(f, "`{where_}{role}` is {}, expected Q8_0", found.name())
            }
            Self::WrongTokenCount { expected, got } => write!(
                f,
                "this MTP pass was built for {expected} tokens and was given {got}",
            ),
        }
    }
}

impl std::error::Error for MtpBlockError {}

impl From<DriverError> for MtpBlockError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

impl From<AttentionBlockError> for MtpBlockError {
    fn from(e: AttentionBlockError) -> Self {
        Self::Attention(e)
    }
}

impl From<MoeBlockError> for MtpBlockError {
    fn from(e: MoeBlockError) -> Self {
        Self::Moe(e)
    }
}

impl From<LayerOpsError> for MtpBlockError {
    fn from(e: LayerOpsError) -> Self {
        Self::LayerOps(e)
    }
}

impl From<LmHeadError> for MtpBlockError {
    fn from(e: LmHeadError) -> Self {
        Self::LmHead(e)
    }
}
