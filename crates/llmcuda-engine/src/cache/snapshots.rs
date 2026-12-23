//! Snapshots of a sequence, in page-locked host memory: what another
//! request, on any card, resumes from.
//!
//! The arena preallocates both halves of a snapshot apart, at their natural
//! sizes: the attention rows of one retention interval, chained to the
//! snapshot before, and the fixed-size state only the place resumed from
//! needs. What each half holds is the model's to say
//! (`SnapshotLayout`) and to fill (`SequenceSave`).

use llmcuda_backend::Backend;

use std::sync::{Arc, Mutex};

use llmcuda_model::config::ModelConfig;

use crate::cache::Saved;
use crate::cache::pinned::Pinned;

use crate::models::{self, SnapshotLayout};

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
struct SnapshotBuffers {
    attention: Vec<HostKvPrefix>,
}

/// One complete recurrent state, every Gated DeltaNet layer.
///
/// Held apart from [`SnapshotBuffers`] because the two are needed at
/// different densities. Restoring a prefix reads the attention rows of
/// *every* snapshot behind it and the recurrent state of the deepest one
/// only, so a state is worth keeping where a request can resume and nowhere
/// else — while the attention rows have to stay wherever a later resume
/// point depends on them.
struct StateBuffers {
    gdn: Vec<HostGdnState>,
}

struct LeasePool<T> {
    free: Mutex<Vec<T>>,
    capacity: usize,
}

/// How much room a worker's pinned snapshot arena has left.
///
/// The arena is the scarce resource behind prefix sharing: a live sequence
/// that cannot check out a slot stops retaining for the rest of its life, so
/// anything holding snapshots for later has to be able to see how close it is
/// to causing that.
#[derive(Clone)]
pub struct SnapshotSlots {
    intervals: Arc<LeasePool<SnapshotBuffers>>,
    states: Arc<StatePool>,
}

impl SnapshotSlots {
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
struct StateClaim<S> {
    held: Mutex<Held<S>>,
    yielded: std::sync::atomic::AtomicBool,
    /// Set by a resume, and never cleared: it outranks a later yield.
    resumed: std::sync::atomic::AtomicBool,
    order: std::sync::atomic::AtomicU64,
}

impl<S> StateClaim<S> {
    fn present(&self) -> bool {
        self.held
            .lock()
            .expect("snapshot state poisoned")
            .state
            .is_some()
    }

    /// Give the state up, or mark it to go once nothing is waiting on it.
    fn release(&self) {
        let mut held = self.held.lock().expect("snapshot state poisoned");
        if held.waiting == 0 {
            held.state.take();
        } else {
            held.released = true;
        }
    }

    /// One waiting request has restored, or has gone away without doing so.
    fn settle(&self) {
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
struct Held<S> {
    state: Option<S>,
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
struct ClaimPool<S> {
    pool: Arc<LeasePool<S>>,
    /// Every claim that may still hold a state. Weak, so a dropped snapshot
    /// returns its lease by itself; entries without a state are swept on
    /// the next take.
    claims: Mutex<Vec<std::sync::Weak<StateClaim<Lease<S>>>>>,
    clock: std::sync::atomic::AtomicU64,
}

type StatePool = ClaimPool<StateBuffers>;

impl<S> ClaimPool<S> {
    fn new(states: Vec<S>) -> Arc<Self> {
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
    fn obtainable(&self) -> usize {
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
    fn take(self: &Arc<Self>) -> Option<Arc<StateClaim<Lease<S>>>> {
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
    fn hold(&self, claim: &StateClaim<Lease<S>>) -> bool {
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
    fn new(free: Vec<T>) -> Arc<Self> {
        let capacity = free.len();
        Arc::new(Self {
            free: Mutex::new(free),
            capacity,
        })
    }

    /// Slots not currently leased out.
    fn available(&self) -> usize {
        self.free.lock().expect("snapshot arena poisoned").len()
    }

    fn checkout(self: &Arc<Self>) -> Option<Lease<T>> {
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

struct Lease<T> {
    value: Option<T>,
    pool: Arc<LeasePool<T>>,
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

/// The shape of a snapshot of the model `config` describes.
///
/// # Panics
///
/// If this build does not serve it.
fn layout(config: &ModelConfig, retention_interval: usize) -> SnapshotLayout {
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
    states: Arc<StatePool>,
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
    position: usize,
    start: usize,
    /// `u16` words per position of one layer's keys and of its values.
    row_words: (usize, usize),
    buffers: Lease<SnapshotBuffers>,
    /// The recurrent state at `position`, until it is given up.
    state: Arc<StateClaim<Lease<StateBuffers>>>,
    states: Arc<StatePool>,
    gdn_bytes: usize,
    next_token: Option<i32>,
    parent: Option<Arc<SequenceSnapshot>>,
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

#[cfg(test)]
mod snapshot_tests {
    use super::*;

    #[cfg(feature = "cuda")]
    #[test]
    fn default_retention_slot_keeps_natural_groups_separate() {
        let layout = layout(&ModelConfig::qwen3_6_35b_a3b(), 2048);
        assert_eq!(layout.attention_bytes(), 40 * 1024 * 1024);
        assert_eq!(layout.gdn_bytes(), 65_863_680);
        assert_eq!(layout.attention_bytes() + layout.gdn_bytes(), 107_806_720);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn q8_kv_snapshots_shrink_with_the_cache() {
        use llmcuda_model::{KvCacheType, KvCacheTypes};
        let f16 = ModelConfig::k2_horizon_36b_a4b();
        // 48 layers x 2048 positions x 2 halves x 2 KiB.
        assert_eq!(snapshot_bytes_per_interval(&f16, 2048), 384 << 20);
        assert_eq!(snapshot_bytes_per_state(&f16), 0);
        let q8 = ModelConfig {
            kv_cache: KvCacheTypes {
                k: KvCacheType::Q8_0,
                v: KvCacheType::Q8_0,
            },
            ..f16
        };
        // The same rows at 1088 bytes per half, 17/32 of binary16.
        assert_eq!(snapshot_bytes_per_interval(&q8, 2048), 48 * 2048 * 2 * 1088);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn a_budget_buys_states_for_its_sequences_and_intervals_with_the_rest() {
        let config = ModelConfig::qwen3_6_35b_a3b();
        let interval = snapshot_bytes_per_interval(&config, 2048);
        let state = snapshot_bytes_per_state(&config);
        assert_eq!((interval, state), (40 << 20, 65_863_680));

        // 8 GiB for three sequences: 24 states, and 167 intervals where the
        // same bytes held 79 when every interval carried a state of its own.
        let size = SnapshotArenaSize::for_budget(8 << 30, 3, interval, state);
        assert_eq!(size.states, 3 * SNAPSHOT_STATES_PER_SEQUENCE);
        assert_eq!(size.intervals, 167);
        assert!(size.bytes(interval, state) <= 8 << 30);
        assert_eq!((8u64 << 30) / (interval + state) as u64, 79);

        // Too little for every sequence's states: as many as the budget
        // holds with an interval each, never more states than intervals.
        let small = SnapshotArenaSize::for_budget(1 << 30, 3, interval, state);
        assert_eq!(
            small,
            SnapshotArenaSize {
                intervals: 11,
                states: 9
            }
        );

        // Full coverage of a context stops at the states its sequences use.
        assert_eq!(
            SnapshotArenaSize::covering(198, 3),
            SnapshotArenaSize {
                intervals: 198,
                states: 24
            }
        );
        assert_eq!(
            SnapshotArenaSize::covering(6, 3),
            SnapshotArenaSize::dense(6)
        );
    }

    #[test]
    fn a_yielded_state_is_reassigned_only_when_none_is_free() {
        let pool = ClaimPool::new(vec![1u32, 2]);
        let first = pool.take().expect("a free state");
        let second = pool.take().expect("the other free state");
        assert!(pool.take().is_none(), "both are held");
        assert_eq!(pool.obtainable(), 0);

        first
            .yielded
            .store(true, std::sync::atomic::Ordering::Release);
        assert_eq!(pool.obtainable(), 1);
        assert!(first.present(), "yielding does not give the state up");

        let third = pool.take().expect("the yielded state is reassigned");
        assert!(!first.present());
        assert!(second.present() && third.present());
    }

    #[test]
    fn the_least_recently_used_yielded_state_goes_first() {
        let pool = ClaimPool::new(vec![1u32, 2, 3]);
        let claims: Vec<_> = (0..3).map(|_| pool.take().expect("free")).collect();
        for claim in &claims {
            claim
                .yielded
                .store(true, std::sync::atomic::Ordering::Release);
        }
        // Resuming from the oldest holds it again and makes it the newest.
        assert!(pool.hold(&claims[0]));
        let _fourth = pool.take().expect("a yielded state");
        assert!(claims[0].present() && !claims[1].present() && claims[2].present());
    }

    #[test]
    fn a_resumed_state_outlives_a_later_yield() {
        let pool = ClaimPool::new(vec![1u32]);
        let first = pool.take().expect("free");
        assert!(pool.hold(&first));
        first
            .yielded
            .store(true, std::sync::atomic::Ordering::Release);
        assert!(pool.take().is_none(), "a fork point is not reassigned");
        assert!(first.present());
    }

    #[test]
    fn a_state_released_under_a_waiting_request_goes_when_it_settles() {
        let pool = ClaimPool::new(vec![1u32]);
        let claim = pool.take().expect("free");
        assert!(pool.hold(&claim));
        claim.release();
        assert!(claim.present(), "a queued request still has to restore it");
        assert!(!pool.hold(&claim), "but no new request may start waiting");
        claim.settle();
        assert!(!claim.present());
        assert_eq!(pool.pool.available(), 1);
    }

    #[test]
    fn a_state_that_has_gone_cannot_be_held() {
        let pool = ClaimPool::new(vec![1u32]);
        let first = pool.take().expect("free");
        first
            .yielded
            .store(true, std::sync::atomic::Ordering::Release);
        let _second = pool.take().expect("reassigned");
        assert!(!pool.hold(&first));
    }

    #[test]
    fn the_claim_list_never_outgrows_the_pool() {
        let pool = ClaimPool::new(vec![1u32, 2]);
        for _ in 0..100 {
            // One long-lived state and a stream of short-lived ones, as a
            // sequence's fork point and its passing boundaries are.
            drop(pool.take().expect("free"));
        }
        let kept = pool.take().expect("free");
        for _ in 0..100 {
            let passing = pool.take().expect("free");
            passing.release();
        }
        assert!(kept.present());
        assert!(pool.claims.lock().unwrap().len() <= 3);
    }

    #[test]
    fn dropping_a_snapshot_returns_its_state() {
        let pool = ClaimPool::new(vec![1u32]);
        drop(pool.take().expect("free"));
        assert_eq!(pool.pool.available(), 1);
        assert!(pool.take().is_some());
    }

    #[test]
    fn a_lease_returns_its_slot_only_after_drop() {
        let pool = LeasePool::new(vec![7u32]);
        let lease = pool.checkout().expect("one slot available");
        assert!(pool.checkout().is_none());
        assert_eq!(*lease, 7);
        drop(lease);
        assert_eq!(*pool.checkout().expect("slot returned"), 7);
    }
}
