//! What building or launching them can fail with.

use super::conv::MAX_CONV_KERNEL;
use crate::dev::DriverError;

/// Something went wrong loading or launching a layer-op kernel.
#[derive(Debug)]
pub enum LayerOpsError {
    /// The driver failed.
    Driver(DriverError),
    /// A row width the kernel cannot service.
    UnsupportedWidth { width: usize },
    /// A head geometry the rotary kernel cannot service.
    UnsupportedRotaryShape { head_dim: usize, rope_dim: usize },
    /// A convolution width the kernel cannot service.
    UnsupportedConvKernel { conv_kernel: usize },
    /// A buffer is not the length the declared geometry requires.
    ShapeMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
}

impl std::fmt::Display for LayerOpsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::UnsupportedWidth { width } => {
                write!(f, "row width {width} must be non-zero")
            }
            Self::UnsupportedRotaryShape { head_dim, rope_dim } => write!(
                f,
                "rope_dim {rope_dim} must be even and at most head_dim {head_dim}, which must \
                 itself be non-zero and at most 1024 (it is the block width)",
            ),
            Self::UnsupportedConvKernel { conv_kernel } => write!(
                f,
                "conv_kernel {conv_kernel} must be in 1..={MAX_CONV_KERNEL}",
            ),
            Self::ShapeMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what} must hold {expected} floats, holds {got}"),
        }
    }
}

impl std::error::Error for LayerOpsError {}

impl From<DriverError> for LayerOpsError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

/// Rejects a buffer whose length disagrees with the declared geometry.
pub(super) fn check_len(
    what: &'static str,
    expected: usize,
    got: usize,
) -> Result<(), LayerOpsError> {
    if got == expected {
        Ok(())
    } else {
        Err(LayerOpsError::ShapeMismatch {
            what,
            expected,
            got,
        })
    }
}
