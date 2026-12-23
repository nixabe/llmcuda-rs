//! What saving or restoring a sequence can fail with.

#[cfg(feature = "cuda")]
use crate::models::qwen35moe::block::attention::AttentionBlockError;
#[cfg(feature = "cuda")]
use crate::models::qwen35moe::block::gdn::GdnBlockError;

/// Something went wrong allocating or resetting sequence state.
#[derive(Debug)]
pub enum StateError {
    /// A Gated DeltaNet state could not be allocated or cleared.
    #[cfg(feature = "cuda")]
    Gdn(GdnBlockError),
    /// A key/value cache could not be allocated.
    #[cfg(feature = "cuda")]
    Attention(AttentionBlockError),
    /// The driver rejected a clear.
    Driver(Box<dyn std::error::Error + Send + Sync>),
    /// The snapshot is in another backend's memory.
    OtherBackend,
    /// A host snapshot belongs to a different model geometry or is too long.
    SnapshotShape,
    /// Every preallocated host snapshot slot is still retained.
    SnapshotArenaExhausted,
    /// The snapshot kept its attention prefix but gave up its recurrent
    /// state, so nothing can resume from it.
    SnapshotStateReleased,
}

impl std::fmt::Display for StateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            #[cfg(feature = "cuda")]
            Self::Gdn(e) => write!(f, "Gated DeltaNet state: {e}"),
            #[cfg(feature = "cuda")]
            Self::Attention(e) => write!(f, "key/value cache: {e}"),
            Self::Driver(e) => write!(f, "device driver error: {e}"),
            Self::OtherBackend => write!(f, "prefix snapshot is in another backend's memory"),
            Self::SnapshotShape => write!(f, "prefix snapshot does not match sequence geometry"),
            Self::SnapshotArenaExhausted => write!(f, "pinned snapshot arena is exhausted"),
            Self::SnapshotStateReleased => {
                write!(f, "prefix snapshot no longer holds its recurrent state")
            }
        }
    }
}

impl std::error::Error for StateError {}

impl StateError {
    /// A failure of whichever backend's driver.
    pub(crate) fn driver(e: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::Driver(Box::new(e))
    }
}

#[cfg(feature = "cuda")]
impl From<GdnBlockError> for StateError {
    fn from(e: GdnBlockError) -> Self {
        Self::Gdn(e)
    }
}

#[cfg(feature = "cuda")]
impl From<AttentionBlockError> for StateError {
    fn from(e: AttentionBlockError) -> Self {
        Self::Attention(e)
    }
}

#[cfg(feature = "cuda")]
impl From<crate::device::cuda::DeviceError> for StateError {
    fn from(e: crate::device::cuda::DeviceError) -> Self {
        Self::driver(e)
    }
}

#[cfg(feature = "hip")]
impl From<crate::device::hip::DeviceError> for StateError {
    fn from(e: crate::device::hip::DeviceError) -> Self {
        Self::driver(e)
    }
}
