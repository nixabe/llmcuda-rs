//! Snapshots of a sequence, in page-locked host memory: what another
//! request, on any card, resumes from.
//!
//! The arena preallocates both halves of a snapshot apart, at their natural
//! sizes: the attention rows of one retention interval, chained to the
//! snapshot before, and the fixed-size state only the place resumed from
//! needs. What each half holds is the model's to say
//! (`SnapshotLayout`) and to fill (`SequenceSave`).

mod arena;
mod error;
mod pools;
mod sequence;
#[cfg(test)]
mod snapshot_tests;

pub(crate) use arena::SnapshotArena;
#[cfg(all(test, feature = "cuda"))]
use arena::layout;
pub use arena::{
    SNAPSHOT_STATES_PER_SEQUENCE, SnapshotArenaSize, snapshot_bytes_per_interval,
    snapshot_bytes_per_state,
};
pub use error::StateError;
#[cfg(all(test, feature = "cuda"))]
use llmcuda_model::config::ModelConfig;
#[cfg(feature = "cuda")]
pub(crate) use pools::HostKvPrefix;
pub use pools::SnapshotSlots;
#[cfg(test)]
use pools::{ClaimPool, LeasePool};
pub use sequence::{ResumeHold, SequenceSnapshot};
