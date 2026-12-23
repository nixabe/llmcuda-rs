//! What building or launching it can fail with.

use cudarc::driver::DriverError;

use super::format::LmHeadGeometry;

/// Something went wrong compiling, sizing, or launching the LM head.
#[derive(Debug)]
pub enum LmHeadError {
    /// NVRTC rejected the source, or the module failed to load.
    Compile(String),
    /// The driver failed.
    Driver(DriverError),
    /// A geometry the kernel cannot service, with the reason.
    UnsupportedGeometry {
        geometry: Box<LmHeadGeometry>,
        reason: &'static str,
    },
    /// `hidden` is not a whole number of the named body's warp step.
    ///
    /// Structurally unreachable behind the multiple-of-512 geometry check,
    /// and kept because that check is about the Q8_0 staging pass and could
    /// reasonably be relaxed for a format that does not stage.
    RaggedContraction {
        format: &'static str,
        hidden: usize,
        step: usize,
    },
    /// The weight tensor is not a whole number of Q8_0 blocks.
    ///
    /// Rejected rather than truncated: a partial trailing block would make
    /// the last vocabulary rows read past the tensor.
    RaggedWeights { bytes: usize, block_bytes: usize },
    /// The weight tensor does not hold `vocab * hidden` elements.
    WrongElementCount { expected: usize, found: usize },
    /// A buffer length disagrees with the declared geometry.
    ShapeMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// More tokens were presented than the buffers were sized for, or none.
    TooManyTokens { tokens: usize, max_tokens: usize },
}

impl std::fmt::Display for LmHeadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(m) => write!(f, "kernel compilation failed: {m}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::UnsupportedGeometry { geometry, reason } => {
                write!(f, "unsupported LM head geometry {geometry:?}: {reason}")
            }
            Self::RaggedContraction {
                format,
                hidden,
                step,
            } => write!(
                f,
                "the {format} GEMV covers {step} elements per warp step, so `hidden` must be a \
                 multiple of {step}, not {hidden}",
            ),
            Self::RaggedWeights { bytes, block_bytes } => write!(
                f,
                "LM head: {bytes} bytes is not a whole number of {block_bytes} B Q8_0 blocks",
            ),
            Self::WrongElementCount { expected, found } => write!(
                f,
                "LM head: expected {expected} elements for this geometry, tensor holds {found}",
            ),
            Self::ShapeMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what}: expected {expected} elements, got {got}"),
            Self::TooManyTokens { tokens, max_tokens } => write!(
                f,
                "{tokens} tokens is outside 1..={max_tokens}, the range the buffers were sized for",
            ),
        }
    }
}

impl std::error::Error for LmHeadError {}

impl From<DriverError> for LmHeadError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

/// Rejects a buffer whose length disagrees with the declared geometry.
pub(super) fn check_len(
    what: &'static str,
    expected: usize,
    got: usize,
) -> Result<(), LmHeadError> {
    if got == expected {
        Ok(())
    } else {
        Err(LmHeadError::ShapeMismatch {
            what,
            expected,
            got,
        })
    }
}
