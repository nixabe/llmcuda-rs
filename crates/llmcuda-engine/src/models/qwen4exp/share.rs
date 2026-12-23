//! A whole sequence in the pinned snapshot arena, for any card to resume.
//!
//! A checkpoint (`checkpoint.rs`) holds what a sequence overwrites as it
//! advances, and is of use only where the sequence's caches still are. A
//! snapshot holds the caches as well: for every attention layer, the MTP
//! block's last, the rows of one retention interval of its keys and values
//! and the indexer's block keys over them, chained to the snapshot before;
//! and beside them one checkpoint's buffers, the state at its position.
//!
//! On a card that still has a sequence of the same tokens only the second
//! half is read: the caches are there. That is resuming in place.

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress};

use super::device::{Device, Stream};
use super::{Qwen4Model, Qwen4State};
use crate::cache::SequenceSave;
use crate::cache::pinned::Pinned;
use crate::cache::snapshots::{HostKvPrefix, SequenceSnapshot, StateError};

/// A state with what a snapshot of it needs from outside.
pub(crate) struct Shared<'a> {
    state: &'a mut Qwen4State,
    /// Positions an indexer key covers.
    block: usize,
    /// Tokens before a position that its n-gram hashes read.
    window: usize,
    /// The sequence's tokens, up to its position at least.
    tokens: &'a [i32],
}

/// What a snapshot's interval `[start, end)` holds of one cache: where it
/// starts in the cache and in the host's half, and its bytes.
struct Run {
    device: usize,
    host: usize,
    bytes: usize,
}

impl<'a> Shared<'a> {
    pub(crate) fn new(state: &'a mut Qwen4State, model: &Qwen4Model, tokens: &'a [i32]) -> Self {
        Self {
            state,
            block: model.indexer().block,
            window: model
                .engram_geometry()
                .map_or(0, |(e, _)| e.ngram as usize - 1),
            tokens,
        }
    }

    /// The three caches of a layer over `[start, end)`: keys and the block
    /// keys behind them in the host's first half, values in its second.
    fn runs(&self, layer: usize, start: usize, end: usize) -> Result<[Run; 3], StateError> {
        if !start.is_multiple_of(self.block) || !end.is_multiple_of(self.block) {
            return Err(StateError::SnapshotShape);
        }
        let [k, v, index] = self.state.row_bytes(layer);
        let rows = |row: usize, start: usize, end: usize, host: usize| Run {
            device: start * row,
            host,
            bytes: (end - start) * row,
        };
        let keys = rows(k, start, end, 0);
        let blocks = rows(index, start / self.block, end / self.block, keys.bytes);
        Ok([keys, rows(v, start, end, 0), blocks])
    }

    /// Copy back the state alone: the caches hold the same tokens' rows up
    /// to there already.
    pub(crate) fn restore_in_place(
        &mut self,
        stream: &Arc<Stream>,
        from: &SequenceSnapshot,
    ) -> Result<(), StateError> {
        self.read(stream, from, false)
    }

    fn read(
        &mut self,
        stream: &Arc<Stream>,
        from: &SequenceSnapshot,
        caches: bool,
    ) -> Result<(), StateError> {
        let position = from.position();
        if position > self.state.max_seq() || position > self.tokens.len() {
            return Err(StateError::SnapshotShape);
        }
        let layers = self.state.cache_layers();
        // Two closures use the state, one after the other.
        let this = std::cell::RefCell::new(&mut *self);
        from.read(
            &mut |start, end, attention| {
                if !caches {
                    return Ok(());
                }
                if attention.len() != layers {
                    return Err(StateError::SnapshotShape);
                }
                let this = this.borrow();
                for (layer, host) in attention.iter().enumerate() {
                    let [keys, values, blocks] = this.runs(layer, start, end)?;
                    let to = this.state.caches(layer, stream);
                    for (run, to, host) in [
                        (keys, to[0], &host.k),
                        (values, to[1], &host.v),
                        (blocks, to[2], &host.k),
                    ] {
                        if run.host + run.bytes > host.len() * size_of::<u16>() {
                            return Err(StateError::SnapshotShape);
                        }
                        // SAFETY: `end` is within the positions the caches
                        // were made for, checked above, and they outlive
                        // this stream's work.
                        unsafe {
                            Device::copy_from_pinned_raw(
                                stream,
                                host.on::<Device>()?,
                                run.host,
                                to.byte_add(run.device),
                                run.bytes,
                            )
                        }?;
                    }
                }
                Ok(())
            },
            |states| {
                let [host] = states else {
                    return Err(StateError::SnapshotShape);
                };
                let mut at = 0;
                let mut this = this.borrow_mut();
                this.state
                    .each_carried_mut(&mut |buffer| {
                        let len = buffer.len();
                        if at + len > host.recurrent.len() {
                            return Err(super::err("a snapshot smaller than the state"));
                        }
                        let from = host.recurrent.on::<Device>().map_err(super::err)?;
                        Device::copy_from_pinned(stream, from, at, buffer, 0, len)
                            .map_err(super::err)?;
                        at += len;
                        Ok(())
                    })
                    .map_err(StateError::driver)?;
                if at != host.recurrent.len() {
                    return Err(StateError::SnapshotShape);
                }
                // Before the snapshot's lock drops, and its pinned buffers
                // with it.
                Ok(Device::synchronize(stream)?)
            },
        )?;
        self.state.position = position;
        self.state.recent.clear();
        self.state.recent.extend(
            self.tokens[position.saturating_sub(self.window)..position]
                .iter()
                .map(|&t| t as u32),
        );
        if !from.drafter_rows() {
            self.state.retire_mtp();
        }
        Ok(())
    }
}

impl SequenceSave for Shared<'_> {
    type With<'a> = &'a Arc<Stream>;
    type Saved = SequenceSnapshot;
    type Error = StateError;

    fn position(&self) -> usize {
        self.state.position()
    }

    fn max_seq(&self) -> usize {
        self.state.max_seq()
    }

    fn save(&self, stream: &Arc<Stream>, into: &mut SequenceSnapshot) -> Result<(), StateError> {
        let position = self.state.position();
        if into.position() != position {
            return Err(StateError::SnapshotShape);
        }
        // A sequence with images does not give the MTP block its rows.
        into.set_drafter_rows(self.state.mtp_live());
        into.write(|start, attention, states| {
            if attention.len() != self.state.cache_layers() {
                return Err(StateError::SnapshotShape);
            }
            for (layer, host) in attention.iter_mut().enumerate() {
                let [keys, values, blocks] = self.runs(layer, start, position)?;
                let from = self.state.caches(layer, stream);
                let HostKvPrefix { k, v } = host;
                let copy = |run: Run, from: DeviceAddress, to: &mut Pinned<u16>| {
                    if run.host + run.bytes > to.len() * size_of::<u16>() {
                        return Err(StateError::SnapshotShape);
                    }
                    // SAFETY: the rows are ones the sequence has written,
                    // inside caches that outlive this stream's work.
                    unsafe {
                        Device::copy_to_pinned_raw(
                            stream,
                            from.byte_add(run.device),
                            to.on_mut::<Device>()?,
                            run.host,
                            run.bytes,
                        )
                    }?;
                    Ok(())
                };
                copy(keys, from[0], k)?;
                copy(values, from[1], v)?;
                copy(blocks, from[2], k)?;
            }
            let [host] = states else {
                return Err(StateError::SnapshotShape);
            };
            let mut at = 0;
            self.state
                .each_carried(&mut |buffer| {
                    let len = buffer.len();
                    if at + len > host.recurrent.len() {
                        return Err(super::err("a snapshot smaller than the state"));
                    }
                    let to = host.recurrent.on_mut::<Device>().map_err(super::err)?;
                    Device::copy_to_pinned(stream, buffer, 0, to, at, len).map_err(super::err)?;
                    at += len;
                    Ok(())
                })
                .map_err(StateError::driver)?;
            if at != host.recurrent.len() {
                return Err(StateError::SnapshotShape);
            }
            Ok(Device::synchronize(stream)?)
        })
    }

    fn restore(&mut self, stream: &Arc<Stream>, from: &SequenceSnapshot) -> Result<(), StateError> {
        self.read(stream, from, true)
    }

    /// Its recurrent layers cannot.
    fn go_back(&mut self, _: &Arc<Stream>, _: usize) -> Result<(), StateError> {
        Err(StateError::SnapshotShape)
    }
}
