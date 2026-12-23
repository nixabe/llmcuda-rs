//! What building or running the head can fail with.

use llmcuda_cuda::kernels::decision::DecisionKernelError;

/// Loading or running the head failed.
#[derive(Debug)]
pub enum DecisionHeadError {
    /// A tensor is missing, misshapen or in an unsupported format.
    Weights(String),
    /// A request exceeds the workspace bounds or is malformed.
    Request(String),
    /// Kernel compilation failed.
    Compile(String),
    /// The CUDA driver reported an error.
    Driver(cudarc::driver::DriverError),
}

impl core::fmt::Display for DecisionHeadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Weights(e) => write!(f, "decision head weights: {e}"),
            Self::Request(e) => write!(f, "decision request: {e}"),
            Self::Compile(e) => write!(f, "decision head kernels: {e}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
        }
    }
}

impl core::error::Error for DecisionHeadError {}

impl From<cudarc::driver::DriverError> for DecisionHeadError {
    fn from(value: cudarc::driver::DriverError) -> Self {
        Self::Driver(value)
    }
}

impl From<DecisionKernelError> for DecisionHeadError {
    fn from(value: DecisionKernelError) -> Self {
        match value {
            DecisionKernelError::Compile(e) => Self::Compile(e),
            DecisionKernelError::Driver(e) => Self::Driver(e),
            // A geometry the launchers refuse is one `forward` failed to
            // reject first, so it is reported against the request.
            DecisionKernelError::Shape(e) => Self::Request(e),
        }
    }
}

pub(super) fn weights_err(msg: impl Into<String>) -> DecisionHeadError {
    DecisionHeadError::Weights(msg.into())
}

pub(super) fn request_err(msg: impl Into<String>) -> DecisionHeadError {
    DecisionHeadError::Request(msg.into())
}
