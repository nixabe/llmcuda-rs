//! What building or launching it can fail with.

use crate::dev::DriverError;

/// Something went wrong compiling or launching a chunked GDN kernel.
#[derive(Debug)]
pub enum GdnChunkedError {
    /// NVRTC rejected the source, or the module failed to load.
    Compile(String),
    /// The driver failed.
    Driver(DriverError),
    /// A head dimension the kernel cannot service.
    UnsupportedHeadDim { head_dim: usize },
    /// Value heads are not a whole multiple of query/key heads.
    UnevenHeadGrouping { value_heads: usize, qk_heads: usize },
    /// A chunk length the kernel cannot service.
    UnsupportedChunkLen { chunk_len: usize },
    /// `U` plus the cumulative decay do not fit in a block's shared memory.
    SharedMemoryExceeded { needed: usize, available: usize },
    /// The sequence is longer than the scratch buffers were sized for.
    SequenceTooLong { seq_len: usize, capacity: usize },
}

impl std::fmt::Display for GdnChunkedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(m) => write!(f, "kernel compilation failed: {m}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::UnsupportedHeadDim { head_dim } => write!(
                f,
                "head_dim {head_dim} must be a positive multiple of 32 and at most 1024",
            ),
            Self::UnevenHeadGrouping {
                value_heads,
                qk_heads,
            } => write!(
                f,
                "{value_heads} value heads do not divide evenly among {qk_heads} query/key heads",
            ),
            Self::UnsupportedChunkLen { chunk_len } => write!(
                f,
                "chunk_len {chunk_len} must be non-zero and at most 1024 (it is the block width \
                 of the Gram kernel)",
            ),
            Self::SharedMemoryExceeded { needed, available } => write!(
                f,
                "the chunk needs {needed} bytes of shared memory per block, {available} available",
            ),
            Self::SequenceTooLong { seq_len, capacity } => write!(
                f,
                "sequence of {seq_len} tokens exceeds the scratch capacity of {capacity}",
            ),
        }
    }
}

impl std::error::Error for GdnChunkedError {}

impl From<DriverError> for GdnChunkedError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}
