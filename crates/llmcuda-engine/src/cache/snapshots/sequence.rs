//! One sequence's snapshot, and a claim to resume from it.

use std::sync::Arc;

use super::error::StateError;
use super::pools::{
    HostGdnState, HostKvPrefix, Lease, SnapshotBuffers, StateBuffers, StateClaim, StatePool,
};
use crate::cache::Saved;

/// What [`SequenceSnapshot::read`] calls for each interval: its first
/// position, its end, and its rows for every growing cache.
pub(crate) type IntervalVisitor<'a> =
    dyn FnMut(usize, usize, &[HostKvPrefix]) -> Result<(), StateError> + 'a;

/// A complete resumable prefix, stored in page-locked host memory.
///
/// Attention and GDN retain their natural geometries: attention contains only
/// `position` prefix positions, while each GDN layer contains its fixed-size
/// convolution and recurrent state. No group is padded to the other's size.
pub struct SequenceSnapshot {
    pub(super) position: usize,
    pub(super) start: usize,
    /// `u16` words per position of one layer's keys and of its values.
    pub(super) row_words: (usize, usize),
    pub(super) buffers: Lease<SnapshotBuffers>,
    /// The recurrent state at `position`, until it is given up.
    pub(super) state: Arc<StateClaim<Lease<StateBuffers>>>,
    pub(super) states: Arc<StatePool>,
    pub(super) gdn_bytes: usize,
    pub(super) next_token: Option<i32>,
    /// Whether what the model's own drafter keeps of the sequence is in it
    /// too, where the model has one.
    pub(super) drafter_rows: bool,
    pub(super) parent: Option<Arc<SequenceSnapshot>>,
}

impl SequenceSnapshot {
    pub fn position(&self) -> usize {
        self.position
    }

    /// `u16` words per position of one layer's keys and of its values.
    #[cfg(feature = "cuda")]
    pub(crate) fn row_words(&self) -> (usize, usize) {
        self.row_words
    }

    /// Write a leased snapshot: `fill` is given where its interval starts,
    /// the interval's rows for every growing cache and the fixed-size half.
    /// It must have its copies complete before it returns.
    pub(crate) fn write(
        &mut self,
        fill: impl FnOnce(usize, &mut [HostKvPrefix], &mut [HostGdnState]) -> Result<(), StateError>,
    ) -> Result<(), StateError> {
        // Nothing else can reach this claim yet: it has not been published,
        // and only a yielded claim is reassigned.
        let mut held = self.state.held.lock().expect("snapshot state poisoned");
        let host = held.state.as_mut().expect("a fresh claim holds its state");
        fill(self.start, &mut self.buffers.attention, &mut host.gdn)
    }

    /// Read this snapshot back: `interval(start, end, rows)` for each
    /// interval of its chain, oldest first, then `state` on the fixed-size
    /// half. The state's lock is held throughout, so `state` must have its
    /// copies complete before it returns - the pinned buffers may be handed
    /// to another snapshot the moment the lock drops.
    pub(crate) fn read(
        &self,
        interval: &mut IntervalVisitor<'_>,
        state: impl FnOnce(&[HostGdnState]) -> Result<(), StateError>,
    ) -> Result<(), StateError> {
        let held = self.state.held.lock().expect("snapshot state poisoned");
        let host = held
            .state
            .as_ref()
            .ok_or(StateError::SnapshotStateReleased)?;
        self.visit_intervals(interval)?;
        state(&host.gdn)
    }

    fn visit_intervals(&self, interval: &mut IntervalVisitor<'_>) -> Result<(), StateError> {
        if let Some(parent) = self.parent.as_deref() {
            parent.visit_intervals(interval)?;
        }
        interval(self.start, self.position, &self.buffers.attention)
    }

    /// Target-model prediction produced after computing this exact prefix.
    pub fn next_token(&self) -> Option<i32> {
        self.next_token
    }

    pub(crate) fn set_next_token(&mut self, token: i32) {
        self.next_token = Some(token);
    }

    pub(crate) fn drafter_rows(&self) -> bool {
        self.drafter_rows
    }

    pub(crate) fn set_drafter_rows(&mut self, held: bool) {
        self.drafter_rows = held;
    }

    pub fn attention_bytes(&self) -> usize {
        let own = self.buffers.attention.len()
            * (self.position - self.start)
            * (self.row_words.0 + self.row_words.1)
            * size_of::<u16>();
        own + self
            .parent
            .as_ref()
            .map_or(0, |parent| parent.attention_bytes())
    }

    /// Pinned bytes of recurrent state this snapshot holds: one state, or
    /// nothing once it has given the state up.
    pub fn gdn_bytes(&self) -> usize {
        if self.has_state() { self.gdn_bytes } else { 0 }
    }

    /// Whether a request can still resume here.
    pub fn has_state(&self) -> bool {
        self.state.present()
    }

    /// Hold this snapshot's state as a fork point without waiting on it:
    /// the arena will not reassign it, and nothing is owed.
    pub fn keep_state(&self) {
        if self.states.hold(&self.state) {
            self.state.settle();
        }
    }

    /// Let this snapshot's recurrent state be reassigned once the arena has
    /// no free one. Its attention rows stay: later snapshots restore through
    /// them.
    pub(crate) fn yield_state(&self) {
        self.state
            .yielded
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Give the recurrent state back now. For a snapshot nothing will resume
    /// from again — one dropped from the shared cache — whose attention rows
    /// a descendant may still keep alive.
    pub fn release_state(&self) {
        self.state.release();
    }
}

/// A snapshot whose recurrent state is held for one request to resume from.
///
/// Created where the request is told it can resume, dropped once it has —
/// or once it never will, because it was cancelled or refused first.
pub struct ResumeHold(Arc<SequenceSnapshot>);

impl ResumeHold {
    /// Hold `snapshot`'s recurrent state for one request, so it can be
    /// neither reassigned nor released before that request restores it.
    /// `None` when the state has already gone, and the caller must look
    /// further back.
    pub fn new(snapshot: Arc<SequenceSnapshot>) -> Option<Self> {
        snapshot
            .states
            .hold(&snapshot.state)
            .then_some(Self(snapshot))
    }

    pub fn snapshot(&self) -> &Arc<SequenceSnapshot> {
        &self.0
    }
}

impl Drop for ResumeHold {
    fn drop(&mut self) {
        self.0.state.settle();
    }
}

impl Saved for SequenceSnapshot {
    fn position(&self) -> usize {
        self.position
    }
}
