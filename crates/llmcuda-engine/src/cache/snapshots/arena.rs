//! How many of them a worker has.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_model::config::ModelConfig;

use super::error::StateError;
use super::pools::{
    ClaimPool, HostGdnState, HostKvPrefix, LeasePool, SnapshotBuffers, SnapshotSlots, StateBuffers,
    StatePool,
};
use super::sequence::SequenceSnapshot;
use crate::cache::pinned::Pinned;
use crate::models;
use crate::models::SnapshotLayout;

/// The shape of a snapshot of the model `config` describes.
///
/// # Panics
///
/// If this build does not serve it.
pub(super) fn layout(config: &ModelConfig, retention_interval: usize) -> SnapshotLayout {
    models::find(config.architecture)
        .unwrap_or_else(|why| panic!("no snapshot layout: {why}"))
        .snapshot_layout(config, retention_interval)
}

/// Pinned host bytes of one retained attention interval.
///
/// Pure arithmetic over the model configuration, so a caller can turn a
/// memory budget into a slot count — and report what that budget bought —
/// during preflight, before any device is touched.
pub fn snapshot_bytes_per_interval(config: &ModelConfig, retention_interval: usize) -> usize {
    layout(config, retention_interval).attention_bytes()
}

/// Pinned host bytes of one retained recurrent state. Independent of the
/// retention interval: the state is the same size at any depth.
pub fn snapshot_bytes_per_state(config: &ModelConfig) -> usize {
    layout(config, 1).gdn_bytes()
}

/// How many of each a worker's snapshot arena preallocates.
///
/// Two counts because the two halves of a snapshot are needed at different
/// densities (see [`SnapshotArenaSize::for_budget`]), and at their natural
/// sizes a recurrent state is 1.6 retention intervals of attention rows on
/// the target model — so the split decides what a budget covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SnapshotArenaSize {
    /// Attention intervals: one per retention interval of restorable context.
    pub intervals: usize,
    /// Recurrent states: one per place a request can resume.
    pub states: usize,
}

/// Recurrent states kept per serving sequence. A sequence holds at most
/// three at once that it will not give up — its newest, the end of its
/// prompt, and the point where it left a prefix another request had cached —
/// and the rest of this is the earlier turns and neighbouring conversations
/// a slot serves in rotation.
pub const SNAPSHOT_STATES_PER_SEQUENCE: usize = 8;

impl SnapshotArenaSize {
    /// No retention at all.
    pub const NONE: Self = Self {
        intervals: 0,
        states: 0,
    };

    /// As many intervals as a state for each: the dense arena, where no
    /// snapshot ever gives its state up.
    pub fn dense(snapshots: usize) -> Self {
        Self {
            intervals: snapshots,
            states: snapshots,
        }
    }

    /// The arena that covers `intervals` retention intervals for `sequences`
    /// concurrent sequences.
    pub fn covering(intervals: usize, sequences: usize) -> Self {
        Self {
            intervals,
            states: intervals.min(sequences * SNAPSHOT_STATES_PER_SEQUENCE),
        }
    }

    /// The widest coverage `bytes` buys for `sequences` concurrent sequences.
    ///
    /// States are bought first, up to [`SNAPSHOT_STATES_PER_SEQUENCE`] each,
    /// and never more of them than intervals; what is left is intervals.
    pub fn for_budget(
        bytes: u64,
        sequences: usize,
        bytes_per_interval: usize,
        bytes_per_state: usize,
    ) -> Self {
        let (interval, state) = (bytes_per_interval.max(1) as u64, bytes_per_state as u64);
        let wanted = (sequences * SNAPSHOT_STATES_PER_SEQUENCE) as u64;
        // A state is no use without an interval to hang it on, so a budget
        // too small for `wanted` states holds only as many as it can pair.
        let states = wanted.min(bytes / (interval + state));
        let intervals = (bytes - states * state) / interval;
        Self {
            intervals: intervals as usize,
            states: states as usize,
        }
    }

    /// This size, with neither count above `limit`'s.
    pub fn at_most(self, limit: Self) -> Self {
        Self {
            intervals: self.intervals.min(limit.intervals),
            states: self.states.min(limit.states),
        }
    }

    /// Pinned bytes this size occupies.
    pub fn bytes(self, bytes_per_interval: usize, bytes_per_state: usize) -> u64 {
        self.intervals as u64 * bytes_per_interval as u64
            + self.states as u64 * bytes_per_state as u64
    }
}

/// Fixed-capacity page-locked storage for retained sequence snapshots.
pub(crate) struct SnapshotArena {
    slots: Arc<LeasePool<SnapshotBuffers>>,
    pub(super) states: Arc<StatePool>,
    layout: SnapshotLayout,
}

impl SnapshotArena {
    pub(crate) fn new<B: Backend>(
        device: &B::Device,
        config: &ModelConfig,
        retention_interval: usize,
        size: SnapshotArenaSize,
    ) -> Result<Self, StateError> {
        let layout = layout(config, retention_interval);
        let mut buffers = Vec::with_capacity(size.intervals);
        for _ in 0..size.intervals {
            let mut attention = Vec::with_capacity(layout.attention_layers);
            for _ in 0..layout.attention_layers {
                // SAFETY: capture initializes the used prefix before publication.
                let k = unsafe { Pinned::new::<B>(device, layout.positions * layout.k_row) }
                    .map_err(StateError::driver)?;
                let v = unsafe { Pinned::new::<B>(device, layout.positions * layout.v_row) }
                    .map_err(StateError::driver)?;
                attention.push(HostKvPrefix { k, v });
            }
            buffers.push(SnapshotBuffers { attention });
        }
        let mut states = Vec::with_capacity(size.states);
        for _ in 0..size.states {
            let mut gdn = Vec::with_capacity(layout.gdn_layers);
            for _ in 0..layout.gdn_layers {
                // SAFETY: capture initializes both buffers before publication.
                let conv = unsafe { Pinned::new::<B>(device, layout.conv_elements) }
                    .map_err(StateError::driver)?;
                let recurrent = unsafe { Pinned::new::<B>(device, layout.recurrent_elements) }
                    .map_err(StateError::driver)?;
                gdn.push(HostGdnState { conv, recurrent });
            }
            states.push(StateBuffers { gdn });
        }
        Ok(Self {
            slots: LeasePool::new(buffers),
            states: ClaimPool::new(states),
            layout,
        })
    }

    /// Attention intervals this arena holds.
    pub(crate) fn capacity(&self) -> usize {
        self.slots.capacity
    }

    /// Recurrent states this arena holds.
    pub(crate) fn state_capacity(&self) -> usize {
        self.states.pool.capacity
    }

    /// Pinned bytes of one attention interval.
    #[cfg(feature = "cuda")]
    pub(crate) fn bytes_per_interval(&self) -> usize {
        self.layout.attention_bytes()
    }

    /// Pinned bytes of one recurrent state.
    #[cfg(feature = "cuda")]
    pub(crate) fn bytes_per_state(&self) -> usize {
        self.layout.gdn_bytes()
    }

    /// Room for a snapshot at `position`, chained to `parent` for the rows
    /// before it: the interval `[start, position)` of every growing cache
    /// (`start` is the parent's position, or zero) and the fixed-size state.
    /// It holds nothing until a sequence is saved into it.
    pub(crate) fn lease(
        &self,
        position: usize,
        parent: Option<Arc<SequenceSnapshot>>,
    ) -> Result<SequenceSnapshot, StateError> {
        let start = parent.as_ref().map_or(0, |snapshot| snapshot.position);
        if start > position || position - start > self.layout.positions {
            return Err(StateError::SnapshotShape);
        }
        let buffers = self
            .slots
            .checkout()
            .ok_or(StateError::SnapshotArenaExhausted)?;
        let claim = self
            .states
            .take()
            .ok_or(StateError::SnapshotArenaExhausted)?;
        Ok(SequenceSnapshot {
            position,
            start,
            row_words: (self.layout.k_row, self.layout.v_row),
            buffers,
            state: claim,
            states: Arc::clone(&self.states),
            gdn_bytes: self.layout.gdn_bytes(),
            next_token: None,
            parent,
        })
    }

    /// A view of this arena's free-slot count, shareable with the engine
    /// thread.
    ///
    /// Handed out rather than answered over the runtime's command channel so
    /// the engine can ask without waiting on the GPU thread, which is the
    /// thread it would be asking on behalf of.
    pub(crate) fn slots(&self) -> SnapshotSlots {
        SnapshotSlots {
            intervals: Arc::clone(&self.slots),
            states: Arc::clone(&self.states),
        }
    }
}
