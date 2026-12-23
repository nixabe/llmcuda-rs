//! What building or running the drafter can fail with.

use cudarc::driver::DriverError;
use llmcuda_cuda::kernels::attention::AttentionError;
use llmcuda_cuda::kernels::layer_ops::LayerOpsError;
use llmcuda_cuda::kernels::lm_head::LmHeadError;
use llmcuda_gguf::GgmlType;

/// Something went wrong loading or running the DFlash drafter.
#[derive(Debug)]
pub enum DFlashError {
    /// The driver failed.
    Driver(DriverError),
    /// The drafter GGUF does not match the schema.
    Schema(String),
    /// A drafter tensor is stored in a format this path cannot read.
    WrongQuant { name: String, found: GgmlType },
    /// A target tensor the drafter shares (embeddings, LM head) is absent
    /// or the wrong format.
    TargetWeight(String),
    /// Attention kernels refused.
    Attention(AttentionError),
    /// A norm or the SwiGLU refused.
    LayerOps(LayerOpsError),
    /// A projection GEMM refused.
    LmHead(LmHeadError),
    /// A caller shape disagrees with construction.
    Shape {
        what: &'static str,
        expected: usize,
        got: usize,
    },
}

impl std::fmt::Display for DFlashError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Schema(e) => write!(f, "drafter GGUF mismatch: {e}"),
            Self::WrongQuant { name, found } => {
                write!(
                    f,
                    "drafter tensor {name} is {found:?}, not the expected format"
                )
            }
            Self::TargetWeight(e) => write!(f, "shared target tensor: {e}"),
            Self::Attention(e) => write!(f, "{e}"),
            Self::LayerOps(e) => write!(f, "{e}"),
            Self::LmHead(e) => write!(f, "{e}"),
            Self::Shape {
                what,
                expected,
                got,
            } => {
                write!(f, "{what}: expected {expected}, got {got}")
            }
        }
    }
}

impl std::error::Error for DFlashError {}

macro_rules! from_error {
    ($src:ty, $variant:ident) => {
        impl From<$src> for DFlashError {
            fn from(e: $src) -> Self {
                Self::$variant(e)
            }
        }
    };
}

from_error!(DriverError, Driver);

from_error!(AttentionError, Attention);

from_error!(LayerOpsError, LayerOps);

from_error!(LmHeadError, LmHead);
