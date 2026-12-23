//! Everything about one sequence that outlives a single forward pass.
//!
//! A forward pass is built for a fixed number of positions — see the module
//! docs on [`crate::models::qwen35moe::block::attention`] for why — so prefill and decode are two
//! differently-shaped [`Forward`](crate::models::qwen35moe::forward::Forward) objects. What makes
//! the second a *continuation* of the first rather than a new sequence is that
//! they share one of these.
//!
//! # What is carried, and what is not
//!
//! | Carried | Where | Size |
//! | --- | --- | --- |
//! | 30 Gated DeltaNet recurrent matrices and convolution windows | [`GdnState`] | fixed, ~4 MiB total |
//! | 10 attention key/value caches | [`KvCache`] | 40 KiB per position |
//! | the write position | [`SequenceState::position`] | — |
//!
//! Activations are *not* carried. They are scratch inside the pass and are
//! overwritten every call; nothing downstream of the residual stream survives
//! a step, which is what makes it safe for two `Forward` objects of different
//! shapes to alternate over one state.
//!
//! # The asymmetry between the two halves
//!
//! Gated DeltaNet state is **constant in sequence length**: the delta rule
//! folds each token into a `[value_heads][head_dim][head_dim]` matrix, so
//! position 100,000 costs exactly what position 1 costs. That is the entire
//! architectural point of the hybrid, and it is why this model can hold a
//! very long context in a cache that a forty-layer dense model would need
//! four times over.
//!
//! Attention state is **linear** in sequence length, and only ten of forty
//! layers have it. See [`KvCache`] for the arithmetic.
//!
//! # Why a reset does not clear the key/value cache
//!
//! [`SequenceState::reset`] zeroes the Gated DeltaNet states and rewinds the
//! position, but leaves the key/value caches alone. That is not an oversight
//! and not a shortcut: the attention kernel reads keys `[0, position]` only,
//! so every slot at or above a rewound position is unreachable until it has
//! been overwritten by the pass that advances back past it. Zeroing 1.25 GiB
//! to hide data that cannot be read would make a reset cost more than the
//! prefill that follows it.
//!
//! The Gated DeltaNet halves are different, and *must* be cleared: they are
//! read unconditionally on the very first token, with no position to bound
//! them. Leaving them would resume the previous prompt's recurrent matrix and
//! its last three convolution taps, which is finite, plausible, and a
//! different sequence.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_model::config::ModelConfig;

use crate::cache::SequenceSave;
use crate::cache::snapshots::{SequenceSnapshot, StateError};
use crate::models::qwen35moe::block::attention::KvCache;
use crate::models::qwen35moe::block::gdn::{GdnBlock, GdnState};

/// One sequence's carried state: 30 recurrent states, 10 key/value caches, and
/// the position they are all filled to.
pub struct SequenceState {
    gdn: Vec<GdnState>,
    kv: Vec<KvCache>,
    position: usize,
    /// `position`, on the device, as one `i32`.
    ///
    /// The rotary embedding, the causal bound and the cache append all need
    /// the position, and taking it as a host argument
    /// is exactly what stops a decode step from being captured once as a CUDA
    /// graph and replayed: a recorded launch keeps the argument it was
    /// recorded with, so the replay would rotate by, and append at, the
    /// position of the step that was captured — forever. Holding it here and
    /// pushing eight bytes before each step makes every step the same launch
    /// sequence. It is also `AGENTS.md` rule 5.
    ///
    /// The host copy stays because the bounds checks are still the host's job
    /// (`position + tokens <= max_seq`); [`Self::publish_position`] is what
    /// keeps the two in step, and it is called on the forward path rather
    /// than by [`Self::advance`] so that a failed pass cannot leave the device
    /// claiming a position no cache was written for.
    ///
    /// Two elements: `[0]` is the cache-slot / causal position,
    /// `[1]` the rotary base (`position + rope_delta`). For a text-only
    /// sequence `rope_delta` is 0 and the two are equal, which is what keeps
    /// that path byte-identical; after an image the rotary base lags the
    /// slot position because an image advances rope "time" by its longest
    /// grid edge, not its token count (see `llmcuda_kernels::mrope`). One
    /// buffer, one publish — eight bytes per step.
    d_position: CudaSlice<i32>,
    /// Aliased one-element views of `d_position[0]` / `d_position[1]`,
    /// created once at construction. Kernel wrappers demand exactly-one-
    /// element position buffers, and a captured decode graph binds whichever
    /// pointer it saw at capture — persistent views keep those pointers
    /// stable for the state's whole life (same technique as
    /// `weights::ResidentTensor`).
    slot_position_view: ManuallyDrop<CudaSlice<i32>>,
    rope_position_view: ManuallyDrop<CudaSlice<i32>>,
    /// Rotary-base offset relative to `position`. 0 for text-only; set by
    /// the runtime while prefilling image-bearing sequences and constant
    /// from the end of the prompt onward.
    rope_delta: i32,
    max_seq: usize,
}

impl SequenceState {
    /// Allocate state for one sequence of up to `max_seq` positions.
    ///
    /// `gdn_layers` and `attention_layers` are counted from `config` rather
    /// than passed, so a state can never be built with the wrong number of
    /// either for the model it will be run against.
    pub fn new(
        stream: &Arc<CudaStream>,
        gdn: &GdnBlock,
        config: &ModelConfig,
        max_seq: usize,
    ) -> Result<Self, StateError> {
        let (mut gdn_states, mut kv) = (Vec::new(), Vec::new());
        for layer in 0..config.num_layers {
            match config.layer_kind(layer) {
                llmcuda_model::config::LayerKind::GatedDeltaNet => {
                    gdn_states.push(gdn.state(stream)?);
                }
                llmcuda_model::config::LayerKind::GatedAttention => {
                    kv.push(KvCache::new(stream, config, max_seq)?);
                }
            }
        }
        let d_position = Cuda::alloc_zeros::<i32>(stream, 2)?;
        // SAFETY: both views are inside the two-element buffer just
        // allocated, and live exactly as long as the struct that owns it.
        let slot_position_view =
            unsafe { crate::device::cuda::viewslice::subslice(stream, &d_position, 0, 1) };
        let rope_position_view =
            unsafe { crate::device::cuda::viewslice::subslice(stream, &d_position, 1, 1) };
        Ok(Self {
            gdn: gdn_states,
            kv,
            position: 0,
            d_position,
            slot_position_view,
            rope_position_view,
            rope_delta: 0,
            max_seq,
        })
    }

    /// How many positions have been written.
    ///
    /// This is where the next pass appends, and it is the `pos_offset` the
    /// rotary embedding rotates by — so a state at position 0 and a state at
    /// position 5,000 produce genuinely different attention for the same
    /// token, which is the point.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The longest sequence this state was allocated for.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Device bytes held by everything in here.
    pub fn bytes(&self) -> u64 {
        let kv: u64 = self.kv.iter().map(KvCache::bytes).sum();
        let gdn: u64 = self
            .gdn
            .iter()
            .map(|s| ((s.conv.len() + s.recurrent.len()) * size_of::<f32>()) as u64)
            .sum();
        kv + gdn
    }

    /// Return to a cold start: zero the recurrent state and rewind to 0.
    ///
    /// See the module docs on why the key/value caches are left as they are.
    /// The zeroing is a `cuMemsetD8Async` per state, not a reallocation.
    pub fn reset(&mut self, stream: &Arc<CudaStream>) -> Result<(), StateError> {
        for state in &mut self.gdn {
            Cuda::zero(stream, &mut state.conv)?;
            Cuda::zero(stream, &mut state.recurrent)?;
        }
        self.position = 0;
        self.rope_delta = 0;
        Cuda::zero(stream, &mut self.d_position)?;
        Ok(())
    }

    /// Number of Gated DeltaNet layers this state carries.
    pub fn gdn_layers(&self) -> usize {
        self.gdn.len()
    }

    /// Number of attention layers this state carries.
    pub fn attention_layers(&self) -> usize {
        self.kv.len()
    }

    /// The `slot`-th Gated DeltaNet state, counting only GDN layers.
    pub(crate) fn gdn_mut(&mut self, slot: usize) -> &mut GdnState {
        &mut self.gdn[slot]
    }

    /// The `slot`-th key/value cache and the device position together.
    ///
    /// Two accessors would be two borrows of `self`, one of them mutable, in
    /// one expression. They are disjoint fields, so one call that splits them
    /// is the borrow checker's answer rather than a workaround.
    pub(crate) fn kv_and_position_mut(&mut self, slot: usize) -> (&mut KvCache, &CudaSlice<i32>) {
        (&mut self.kv[slot], &self.slot_position_view)
    }

    /// As [`Self::kv_and_position_mut`], plus the rotary-base scalar.
    ///
    /// The slot scalar drives the cache append and the causal bound; the
    /// rotary scalar drives RoPE. They differ only for image-bearing
    /// sequences (`rope_delta != 0`).
    pub(crate) fn kv_and_positions_mut(
        &mut self,
        slot: usize,
    ) -> (&mut KvCache, &CudaSlice<i32>, &CudaSlice<i32>) {
        (
            &mut self.kv[slot],
            &self.slot_position_view,
            &self.rope_position_view,
        )
    }

    /// The rotary-base offset relative to [`Self::position`].
    pub fn rope_delta(&self) -> i32 {
        self.rope_delta
    }

    /// Set the rotary-base offset. Takes effect at the next
    /// [`Self::publish_position`].
    pub(crate) fn set_rope_delta(&mut self, delta: i32) {
        self.rope_delta = delta;
    }

    /// Copy the host position — slot and rotary base — to the device.
    ///
    /// Eight bytes, once per pass, before anything reads them.
    pub(crate) fn publish_position(&mut self, stream: &Arc<CudaStream>) -> Result<(), StateError> {
        let pos = self.position as i32;
        Cuda::copy_from_host(
            stream,
            &[pos, pos + self.rope_delta],
            &mut self.d_position,
            0,
        )?;
        Ok(())
    }

    /// Record that `tokens` more positions have been written.
    ///
    /// Called by the forward pass after every block has appended, never by a
    /// caller: advancing early would make a mid-pass failure leave the state
    /// claiming positions that no cache actually holds.
    pub(crate) fn advance(&mut self, tokens: usize) {
        self.position += tokens;
    }
}

impl SequenceSave for SequenceState {
    type With<'a> = &'a Arc<CudaStream>;
    type Saved = SequenceSnapshot;
    type Error = StateError;

    fn position(&self) -> usize {
        self.position
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Copy the filled prefix and recurrent state into page-locked host RAM.
    fn save(
        &self,
        stream: &Arc<CudaStream>,
        into: &mut SequenceSnapshot,
    ) -> Result<(), StateError> {
        let position = self.position;
        let mut rows = self.kv.iter().map(KvCache::row_words);
        if into.position() != position || rows.any(|words| words != into.row_words()) {
            return Err(StateError::SnapshotShape);
        }
        into.write(|start, attention, states| {
            if attention.len() != self.kv.len() || states.len() != self.gdn.len() {
                return Err(StateError::SnapshotShape);
            }
            for (cache, prefix) in self.kv.iter().zip(attention) {
                cache.snapshot_range_into(stream, start, position, prefix)?;
            }
            for (state, host) in self.gdn.iter().zip(states) {
                let conv = host.conv.len();
                Cuda::copy_to_pinned(stream, &state.conv, 0, host.conv.on_mut::<Cuda>()?, 0, conv)?;
                let recurrent = host.recurrent.len();
                Cuda::copy_to_pinned(
                    stream,
                    &state.recurrent,
                    0,
                    host.recurrent.on_mut::<Cuda>()?,
                    0,
                    recurrent,
                )?;
            }
            Cuda::synchronize(stream)?;
            Ok(())
        })
    }

    /// Restore a snapshot created on this or another CUDA context.
    fn restore(
        &mut self,
        stream: &Arc<CudaStream>,
        snapshot: &SequenceSnapshot,
    ) -> Result<(), StateError> {
        if snapshot.position() > self.max_seq {
            return Err(StateError::SnapshotShape);
        }
        let (kv, gdn) = (&mut self.kv, &mut self.gdn);
        snapshot.read(
            &mut |start, end, attention| {
                if attention.len() != kv.len() {
                    return Err(StateError::SnapshotShape);
                }
                for (cache, prefix) in kv.iter_mut().zip(attention) {
                    cache.restore_prefix(stream, prefix, start, end)?;
                }
                Ok(())
            },
            |states| {
                if states.len() != gdn.len() {
                    return Err(StateError::SnapshotShape);
                }
                for (state, host) in gdn.iter_mut().zip(states) {
                    let conv = host.conv.len();
                    let recurrent = host.recurrent.len();
                    if state.conv.len() != conv || state.recurrent.len() != recurrent {
                        return Err(StateError::SnapshotShape);
                    }
                    Cuda::copy_from_pinned(
                        stream,
                        host.conv.on::<Cuda>()?,
                        0,
                        &mut state.conv,
                        0,
                        conv,
                    )?;
                    Cuda::copy_from_pinned(
                        stream,
                        host.recurrent.on::<Cuda>()?,
                        0,
                        &mut state.recurrent,
                        0,
                        recurrent,
                    )?;
                }
                // Before the snapshot's lock drops, and its pinned buffers
                // with it.
                Cuda::synchronize(stream)?;
                Ok(())
            },
        )?;
        self.position = snapshot.position();
        self.publish_position(stream)?;
        Cuda::synchronize(stream)?;
        Ok(())
    }

    /// Its recurrent layers cannot.
    fn go_back(&mut self, _: &Arc<CudaStream>, _: usize) -> Result<(), StateError> {
        Err(StateError::SnapshotShape)
    }
}
