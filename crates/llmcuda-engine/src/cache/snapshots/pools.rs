//! The page-locked buffers, leased and given back.

use std::sync::{Arc, Mutex};

use crate::cache::pinned::Pinned;

pub(crate) struct HostGdnState {
    pub(crate) conv: Pinned<f32>,
    pub(crate) recurrent: Pinned<f32>,
}

/// Capacity for one attention layer's retention-interval delta. A snapshot
/// can use a shorter prefix; its start and position determine the live length.
pub(crate) struct HostKvPrefix {
    pub(crate) k: Pinned<u16>,
    pub(crate) v: Pinned<u16>,
}

/// One retention interval of attention key/value rows, every layer.
pub(super) struct SnapshotBuffers {
    pub(super) attention: Vec<HostKvPrefix>,
}

/// One complete recurrent state, every Gated DeltaNet layer.
///
/// Held apart from [`SnapshotBuffers`] because the two are needed at
/// different densities. Restoring a prefix reads the attention rows of
/// *every* snapshot behind it and the recurrent state of the deepest one
/// only, so a state is worth keeping where a request can resume and nowhere
/// else — while the attention rows have to stay wherever a later resume
/// point depends on them.
pub(super) struct StateBuffers {
    pub(super) gdn: Vec<HostGdnState>,
}

pub(super) struct LeasePool<T> {
    free: Mutex<Vec<T>>,
    pub(super) capacity: usize,
}

/// How much room a worker's pinned snapshot arena has left.
///
/// The arena is the scarce resource behind prefix sharing: a live sequence
/// that cannot check out a slot stops retaining for the rest of its life, so
/// anything holding snapshots for later has to be able to see how close it is
/// to causing that.
#[derive(Clone)]
pub struct SnapshotSlots {
    pub(super) intervals: Arc<LeasePool<SnapshotBuffers>>,
    pub(super) states: Arc<StatePool>,
}

impl SnapshotSlots {
    /// Of an arena that holds nothing.
    #[cfg(test)]
    pub(crate) fn none() -> Self {
        Self {
            intervals: LeasePool::new(Vec::new()),
            states: ClaimPool::new(Vec::new()),
        }
    }

    /// Snapshots a live sequence could take right now: the scarcer of the
    /// two pools, counting a recurrent state another snapshot would give up
    /// on demand as free.
    pub fn available(&self) -> usize {
        self.intervals.available().min(self.states.obtainable())
    }

    /// Attention intervals the arena holds in total.
    pub fn capacity(&self) -> usize {
        self.intervals.capacity
    }

    /// Recurrent states the arena holds in total.
    pub fn state_capacity(&self) -> usize {
        self.states.pool.capacity
    }
}

impl core::fmt::Debug for SnapshotSlots {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SnapshotSlots")
            .field("available", &self.available())
            .field("capacity", &self.capacity())
            .field("state_capacity", &self.state_capacity())
            .finish()
    }
}

/// Whether a snapshot's recurrent state may be given to another snapshot.
///
/// A state starts out held: the snapshot is its sequence's newest, and the
/// place that sequence — or a request continuing it — resumes from. Once the
/// sequence retains a later one, the earlier state is only read by a request
/// that *diverges* inside the following interval, and the runtime marks it
/// [`Self::yield_state`] unless that is likely (the end of a prompt, where
/// the next turn of a conversation forks). A yielded state is still restored
/// from while it lasts; it is simply the first thing to go when the pool is
/// empty. Being resumed from is evidence of a fork point, and holds it again.
pub(super) struct StateClaim<S> {
    pub(super) held: Mutex<Held<S>>,
    pub(super) yielded: std::sync::atomic::AtomicBool,
    /// Set by a resume, and never cleared: it outranks a later yield.
    resumed: std::sync::atomic::AtomicBool,
    order: std::sync::atomic::AtomicU64,
}

impl<S> StateClaim<S> {
    pub(super) fn present(&self) -> bool {
        self.held
            .lock()
            .expect("snapshot state poisoned")
            .state
            .is_some()
    }

    /// Give the state up, or mark it to go once nothing is waiting on it.
    pub(super) fn release(&self) {
        let mut held = self.held.lock().expect("snapshot state poisoned");
        if held.waiting == 0 {
            held.state.take();
        } else {
            held.released = true;
        }
    }

    /// One waiting request has restored, or has gone away without doing so.
    pub(super) fn settle(&self) {
        let mut held = self.held.lock().expect("snapshot state poisoned");
        held.waiting = held.waiting.saturating_sub(1);
        if held.waiting == 0 && held.released {
            held.state.take();
        }
    }

    fn is_yielded(&self) -> bool {
        self.yielded.load(std::sync::atomic::Ordering::Acquire)
            && !self.resumed.load(std::sync::atomic::Ordering::Acquire)
    }
}

/// A claim's state, and who is still waiting to read it.
pub(super) struct Held<S> {
    pub(super) state: Option<S>,
    /// Requests that were told they can resume here and have not yet.
    /// Admission and restore are different moments — a request can wait in
    /// its worker's queue between them — and the state must not be released
    /// under one that is waiting.
    waiting: u32,
    /// Released while a request was waiting: goes when the last one is done.
    released: bool,
}

/// The recurrent states of one worker's arena, and which of them may be
/// reassigned.
///
/// Generic over the state so the policy is testable without a device, as
/// `SharedSnapshots` is.
pub(super) struct ClaimPool<S> {
    pub(super) pool: Arc<LeasePool<S>>,
    /// Every claim that may still hold a state. Weak, so a dropped snapshot
    /// returns its lease by itself; entries without a state are swept on
    /// the next take.
    pub(super) claims: Mutex<Vec<std::sync::Weak<StateClaim<Lease<S>>>>>,
    clock: std::sync::atomic::AtomicU64,
}

pub(super) type StatePool = ClaimPool<StateBuffers>;

impl<S> ClaimPool<S> {
    pub(super) fn new(states: Vec<S>) -> Arc<Self> {
        Arc::new(Self {
            claims: Mutex::new(Vec::with_capacity(states.len() + 1)),
            pool: LeasePool::new(states),
            clock: std::sync::atomic::AtomicU64::new(0),
        })
    }

    fn tick(&self) -> u64 {
        self.clock.fetch_add(1, std::sync::atomic::Ordering::AcqRel)
    }

    /// States a new snapshot could get: free ones, plus yielded ones.
    pub(super) fn obtainable(&self) -> usize {
        let yielded = self
            .claims
            .lock()
            .expect("snapshot arena poisoned")
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .filter(|claim| claim.is_yielded() && claim.present())
            .count();
        self.pool.available() + yielded
    }

    /// A state for a new snapshot: a free one, or else the least recently
    /// used yielded one. `None` when every state is held.
    pub(super) fn take(self: &Arc<Self>) -> Option<Arc<StateClaim<Lease<S>>>> {
        let lease = self.pool.checkout().or_else(|| self.reassign())?;
        let claim = Arc::new(StateClaim {
            held: Mutex::new(Held {
                state: Some(lease),
                waiting: 0,
                released: false,
            }),
            yielded: std::sync::atomic::AtomicBool::new(false),
            resumed: std::sync::atomic::AtomicBool::new(false),
            order: std::sync::atomic::AtomicU64::new(self.tick()),
        });
        let mut claims = self.claims.lock().expect("snapshot arena poisoned");
        // Only a claim that still holds a state can ever be reassigned, and
        // there are never more of those than states, so the list stays
        // within the capacity it was built with.
        claims.retain(|claim| claim.upgrade().is_some_and(|claim| claim.present()));
        claims.push(Arc::downgrade(&claim));
        drop(claims);
        Some(claim)
    }

    fn reassign(&self) -> Option<Lease<S>> {
        let claims = self.claims.lock().expect("snapshot arena poisoned");
        loop {
            let oldest = claims
                .iter()
                .filter_map(std::sync::Weak::upgrade)
                .filter(|claim| claim.is_yielded() && claim.present())
                .min_by_key(|claim| claim.order.load(std::sync::atomic::Ordering::Acquire))?;
            let mut held = oldest.held.lock().expect("snapshot state poisoned");
            // Re-read under the lock: a resume may have held it since. One
            // that has no longer passes the filter above, so this ends.
            if oldest.is_yielded()
                && held.waiting == 0
                && let Some(lease) = held.state.take()
            {
                return Some(lease);
            }
        }
    }

    /// Hold a state for a request that is about to resume from it, until
    /// that request settles. `false` when it has already gone, and the
    /// caller must look further back.
    pub(super) fn hold(&self, claim: &StateClaim<Lease<S>>) -> bool {
        let mut held = claim.held.lock().expect("snapshot state poisoned");
        if held.state.is_none() || held.released {
            return false;
        }
        held.waiting += 1;
        claim
            .resumed
            .store(true, std::sync::atomic::Ordering::Release);
        claim
            .order
            .store(self.tick(), std::sync::atomic::Ordering::Release);
        true
    }
}

impl<T> LeasePool<T> {
    pub(super) fn new(free: Vec<T>) -> Arc<Self> {
        let capacity = free.len();
        Arc::new(Self {
            free: Mutex::new(free),
            capacity,
        })
    }

    /// Slots not currently leased out.
    pub(super) fn available(&self) -> usize {
        self.free.lock().expect("snapshot arena poisoned").len()
    }

    pub(super) fn checkout(self: &Arc<Self>) -> Option<Lease<T>> {
        self.free
            .lock()
            .expect("snapshot arena poisoned")
            .pop()
            .map(|value| Lease {
                value: Some(value),
                pool: Arc::clone(self),
            })
    }
}

pub(super) struct Lease<T> {
    value: Option<T>,
    pub(super) pool: Arc<LeasePool<T>>,
}

impl<T> Drop for Lease<T> {
    fn drop(&mut self) {
        self.pool
            .free
            .lock()
            .expect("snapshot arena poisoned")
            .push(self.value.take().expect("live lease owns its value"));
    }
}

impl<T> std::ops::Deref for Lease<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        self.value.as_ref().expect("live lease owns its value")
    }
}

impl<T> std::ops::DerefMut for Lease<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.value.as_mut().expect("live lease owns its value")
    }
}
