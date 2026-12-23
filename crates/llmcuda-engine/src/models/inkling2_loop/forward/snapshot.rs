//! A sequence's resumable prefix: [`InklingState`] to and from the engine's
//! pinned snapshot arena.
//!
//! What a later row can still read is all a snapshot has to hold. A
//! full-attention slot reads every earlier position, so its keys and values
//! go in the arena's per-interval buffers, `[start, position)` at a time,
//! chained to the snapshot before. A sliding slot reads `window` positions
//! back, so its last `window` rows of keys and of values are fixed-size
//! state, beside every slot's four convolution carries. Rows are stored by
//! position, not by cache row, and in the cache's own format (binary16 or
//! q8_0): the sequence that resumes may hold rings of another size, or
//! none.

use super::device::Device;
use llmcuda_backend::Backend;
use std::sync::Arc;

use super::device::{Buffer, Stream};

use super::{InklingModel, InklingState};
use crate::cache::SequenceSave;
use crate::cache::snapshots::{SequenceSnapshot, StateError};

/// Rows `[first, end)` by position of a cache of `kv`-wide rows that holds
/// position `j` at row `j % ring`, as runs of contiguous cache rows:
/// `(cache row, position, rows)`.
fn runs(
    ring: Option<usize>,
    first: usize,
    end: usize,
) -> impl Iterator<Item = (usize, usize, usize)> {
    let mut at = first;
    std::iter::from_fn(move || {
        if at >= end {
            return None;
        }
        let (row, len) = match ring {
            Some(ring) => (at % ring, (end - at).min(ring - at % ring)),
            None => (at, end - at),
        };
        let run = (row, at, len);
        at += len;
        Some(run)
    })
}

/// Bytes of one binary16-sized unit of a cache row.
const WORD: usize = size_of::<u16>();

impl InklingState {
    /// The carries of one slot, in the order a snapshot stores them.
    fn carries(slot: &super::SlotState) -> [&Buffer<f32>; 4] {
        [
            &slot.k_carry,
            &slot.v_carry,
            &slot.attn_carry,
            &slot.ffn_carry,
        ]
    }
}

impl SequenceSave for InklingState {
    type With<'a> = (&'a Arc<Stream>, &'a InklingModel);
    type Saved = SequenceSnapshot;
    type Error = StateError;

    fn position(&self) -> usize {
        self.position
    }

    fn max_seq(&self) -> usize {
        self.capacity
    }

    /// Copy what a resume at this position needs into page-locked host
    /// memory; the full slots' rows before `into`'s interval are its
    /// parent's.
    fn save(
        &self,
        (stream, model): Self::With<'_>,
        into: &mut SequenceSnapshot,
    ) -> Result<(), StateError> {
        let window = model.k.sliding_window as usize;
        let layers = model.config.num_layers;
        let position = self.position;
        if into.position() != position {
            return Err(StateError::SnapshotShape);
        }
        into.write(|start, intervals, states| {
            if states.len() != self.slots.len() {
                return Err(StateError::SnapshotShape);
            }
            let mut full = intervals.iter_mut();
            for (index, (slot, host)) in self.slots.iter().zip(states.iter_mut()).enumerate() {
                let carries = Self::carries(slot);
                if host.conv.len() != carries.iter().map(|c| c.len()).sum::<usize>() {
                    return Err(StateError::SnapshotShape);
                }
                let mut at = 0;
                for carry in carries {
                    Device::copy_to_pinned(
                        stream,
                        carry,
                        0,
                        host.conv.on_mut::<Device>()?,
                        at,
                        carry.len(),
                    )?;
                    at += carry.len();
                }
                // A cache row's width in binary16-sized units: q8_0 rows
                // are narrower, and a snapshot holds them as the cache does.
                let kv = slot.width;
                if model.k.is_sliding(model.k.slot_layer(layers, index as u32)) {
                    if host.recurrent.len() != window * kv {
                        return Err(StateError::SnapshotShape);
                    }
                    let first = position.saturating_sub(window);
                    // The f32 buffer is used as binary16-sized units: twice
                    // the length, the same bytes.
                    for (half, cache) in [&slot.k, &slot.v].into_iter().enumerate() {
                        let rows = Device::address(cache, stream);
                        for (row, at, len) in runs(slot.ring, first, position) {
                            assert!((row + len) * kv <= cache.len());
                            let to = (half * window + at - first) * kv;
                            // SAFETY: the run was just checked to lie inside
                            // `cache`, which outlives this stream's work.
                            unsafe {
                                Device::copy_to_pinned_raw(
                                    stream,
                                    rows.element::<u16>(row * kv),
                                    host.recurrent.on_mut::<Device>()?,
                                    to * WORD,
                                    len * kv * WORD,
                                )
                            }?;
                        }
                    }
                } else {
                    let prefix = full.next().ok_or(StateError::SnapshotShape)?;
                    let elements = (position - start) * kv;
                    for (cache, host) in [(&slot.k, &mut prefix.k), (&slot.v, &mut prefix.v)] {
                        if elements > host.len() {
                            return Err(StateError::SnapshotShape);
                        }
                        Device::copy_to_pinned(
                            stream,
                            cache,
                            start * kv,
                            host.on_mut::<Device>()?,
                            0,
                            elements,
                        )?;
                    }
                }
            }
            if full.next().is_some() {
                return Err(StateError::SnapshotShape);
            }
            Device::synchronize(stream)?;
            Ok(())
        })
    }

    /// Become the prefix `snapshot` holds. It may come from another worker's
    /// device, and from a sequence whose rings were another size.
    fn restore(
        &mut self,
        (stream, model): Self::With<'_>,
        snapshot: &SequenceSnapshot,
    ) -> Result<(), StateError> {
        let window = model.k.sliding_window as usize;
        let layers = model.config.num_layers;
        let position = snapshot.position();
        if position > self.capacity {
            return Err(StateError::SnapshotShape);
        }
        let sliding = |index: usize| model.k.is_sliding(model.k.slot_layer(layers, index as u32));
        // Two closures write the slots, one after the other.
        let slots = std::cell::RefCell::new(&mut self.slots);
        snapshot.read(
            &mut |start, end, intervals| {
                let mut full = intervals.iter();
                for (index, slot) in slots.borrow_mut().iter_mut().enumerate() {
                    if sliding(index) {
                        continue;
                    }
                    let prefix = full.next().ok_or(StateError::SnapshotShape)?;
                    let kv = slot.width;
                    let elements = (end - start) * kv;
                    for (cache, host) in [(&mut slot.k, &prefix.k), (&mut slot.v, &prefix.v)] {
                        if elements > host.len() || end * kv > cache.len() {
                            return Err(StateError::SnapshotShape);
                        }
                        // Capture initialized this prefix; the host buffer
                        // orders the read after it.
                        Device::copy_from_pinned(
                            stream,
                            host.on::<Device>()?,
                            0,
                            cache,
                            start * kv,
                            elements,
                        )?;
                    }
                }
                if full.next().is_some() {
                    return Err(StateError::SnapshotShape);
                }
                Ok(())
            },
            |states| {
                let mut slots = slots.borrow_mut();
                if states.len() != slots.len() {
                    return Err(StateError::SnapshotShape);
                }
                for (index, (slot, host)) in slots.iter_mut().zip(states).enumerate() {
                    let mut at = 0;
                    for carry in [
                        &mut slot.k_carry,
                        &mut slot.v_carry,
                        &mut slot.attn_carry,
                        &mut slot.ffn_carry,
                    ] {
                        let len = carry.len();
                        if at + len > host.conv.len() {
                            return Err(StateError::SnapshotShape);
                        }
                        Device::copy_from_pinned(
                            stream,
                            host.conv.on::<Device>()?,
                            at,
                            carry,
                            0,
                            len,
                        )?;
                        at += len;
                    }
                    if !sliding(index) {
                        continue;
                    }
                    let kv = slot.width;
                    if host.recurrent.len() != window * kv {
                        return Err(StateError::SnapshotShape);
                    }
                    let first = position.saturating_sub(window);
                    let ring = slot.ring;
                    for (half, cache) in [&mut slot.k, &mut slot.v].into_iter().enumerate() {
                        let rows = Device::address(cache, stream);
                        for (row, at, len) in runs(ring, first, position) {
                            assert!((row + len) * kv <= cache.len());
                            let from = (half * window + at - first) * kv;
                            // SAFETY: as in `snapshot`, for the destination.
                            unsafe {
                                Device::copy_from_pinned_raw(
                                    stream,
                                    host.recurrent.on::<Device>()?,
                                    from * WORD,
                                    rows.element::<u16>(row * kv),
                                    len * kv * WORD,
                                )
                            }?;
                        }
                    }
                }
                Device::synchronize(stream)?;
                Ok(())
            },
        )?;
        self.position = position;
        Ok(())
    }

    /// Its convolution carries cannot.
    fn go_back(&mut self, _: Self::With<'_>, _: usize) -> Result<(), StateError> {
        Err(StateError::SnapshotShape)
    }
}

#[cfg(test)]
mod tests {
    use super::runs;

    #[test]
    fn a_window_is_at_most_two_runs_of_a_ring() {
        // No ring: one run, by position.
        assert_eq!(runs(None, 5, 9).collect::<Vec<_>>(), [(5, 5, 4)]);
        // Inside the ring, and wrapping its end.
        assert_eq!(runs(Some(8), 9, 13).collect::<Vec<_>>(), [(1, 9, 4)]);
        assert_eq!(
            runs(Some(8), 13, 19).collect::<Vec<_>>(),
            [(5, 13, 3), (0, 16, 3)]
        );
        assert_eq!(runs(Some(8), 4, 4).count(), 0);
    }
}
