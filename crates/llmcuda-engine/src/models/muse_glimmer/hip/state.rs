//! A sequence's caches, and what is saved of them.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_hip::kernels::gq::muse_cache_row_bytes;
use llmcuda_hip::{Hip, HipBuffer, HipStream};

use super::super::{Res, err};
use super::model::MuseModel;
use crate::cache::buffer::{Buffer, Home};

/// One sequence's caches and how far it has read.
pub struct MuseState {
    pub(super) position: usize,
    /// One past the furthest position a pass has written: past
    /// [`Self::position`] after a verify pass whose last rows were not kept.
    written: usize,
    pub(super) max_seq: usize,
    position_bytes: usize,
    /// A layer's key and value caches: a binary16 ring on a sliding layer,
    /// the whole length on a full one, binary16 or q8_0.
    pub(super) caches: Vec<(HipBuffer<u8>, HipBuffer<u8>)>,
}

impl MuseState {
    /// Caches for a sequence of at most `max_seq` positions, the full
    /// layers' in the format the model holds them in now.
    pub fn new(stream: &Arc<HipStream>, model: &MuseModel, max_seq: usize) -> Res<Self> {
        let ring = model.muse.ring_rows() as usize;
        let mut caches = Vec::with_capacity(model.layer_count());
        let mut position_bytes = 0;
        for layer in 0..model.layer_count() {
            let attn = model.attn(layer);
            let row = muse_cache_row_bytes(model.kv_heads, attn.q8);
            let slots = if model.is_sliding(layer) {
                ring
            } else {
                position_bytes += 2 * row;
                max_seq.max(1)
            };
            let bytes = slots * row;
            caches.push((
                Hip::alloc_zeros::<u8>(stream, bytes).map_err(err)?,
                Hip::alloc_zeros::<u8>(stream, bytes).map_err(err)?,
            ));
        }
        Ok(Self {
            position: 0,
            written: 0,
            max_seq,
            position_bytes,
            caches,
        })
    }

    /// Positions consumed.
    pub fn position(&self) -> usize {
        self.position
    }

    /// The most positions this sequence holds.
    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Bytes of the caches for a position: the full layers', for a ring is as
    /// long whatever the sequence.
    pub fn position_bytes(&self) -> usize {
        self.position_bytes
    }

    /// Device bytes of the caches.
    pub fn bytes(&self) -> usize {
        self.caches
            .iter()
            .map(|(k, v)| Hip::buffer_len(k) + Hip::buffer_len(v))
            .sum()
    }

    /// Start over at position 0, keeping the caches.
    pub fn reset(&mut self) {
        self.position = 0;
        self.written = 0;
    }

    pub(super) fn advance(&mut self, n: usize) {
        self.position += n;
        self.written = self.written.max(self.position);
    }

    /// Claim the first `position` tokens are cached without computing
    /// them, for a benchmark of a step at depth. Never for serving. `false`,
    /// and nothing changed, past [`Self::max_seq`].
    pub fn assume_position(&mut self, position: usize) -> bool {
        if position > self.max_seq {
            return false;
        }
        self.position = position;
        self.written = position;
        true
    }
}

/// What resuming a sequence at a position needs: each sliding layer's last
/// window of keys and values, binary16, in host memory. Allocated once and
/// written over each time it is given a new position.
pub struct MuseCheckpoint {
    pub(super) position: usize,
    bytes: Buffer<Hip, u8>,
}

impl MuseCheckpoint {
    /// Room for one position of one of `model`'s sequences.
    pub fn new(stream: &Arc<HipStream>, model: &MuseModel, home: Home) -> Res<Self> {
        Ok(Self {
            position: 0,
            bytes: Buffer::new(stream, 2 * model.checkpoint_halves(), home).map_err(err)?,
        })
    }

    /// The position this resumes at.
    pub fn position(&self) -> usize {
        self.position
    }
}

/// The ring runs holding positions `[at - w, at)`: one, or two where they
/// wrap. `(first slot, slots)`.
fn ring_runs(at: usize, w: usize, ring: usize) -> [(usize, usize); 2] {
    let start = (at - w) % ring;
    if start + w <= ring {
        [(start, w), (0, 0)]
    } else {
        [(start, ring - start), (0, w - (ring - start))]
    }
}

impl MuseState {
    /// Copy what resuming at this state's position needs into `into`.
    pub fn save(
        &self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        into: &mut MuseCheckpoint,
    ) -> Res<()> {
        let row = 2 * model.kv_row();
        let w = (model.muse.sliding_window as usize).min(self.position);
        let ring = model.muse.ring_rows() as usize;
        let per = model.muse.sliding_window as usize * row;
        let mut at = 0;
        for (layer, (k, v)) in self.caches.iter().enumerate() {
            if !model.is_sliding(layer) {
                continue;
            }
            for cache in [k, v] {
                let mut o = at;
                for (slot, n) in ring_runs(self.position, w, ring) {
                    if n > 0 {
                        into.bytes
                            .save(stream, o, cache, slot * row, n * row)
                            .map_err(err)?;
                        o += n * row;
                    }
                }
                at += per;
            }
        }
        into.position = self.position;
        Ok(())
    }

    /// Go back to the position `to` was saved at, from this state or one that
    /// held the same tokens up to there. The linear caches keep every row
    /// before it; the rings get their window back.
    pub fn rewind(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        to: &MuseCheckpoint,
    ) -> Res<()> {
        if to.position > self.max_seq {
            return Err(err(format!(
                "a checkpoint at {} for a sequence of {}",
                to.position, self.max_seq
            )));
        }
        let row = 2 * model.kv_row();
        let w = (model.muse.sliding_window as usize).min(to.position);
        let ring = model.muse.ring_rows() as usize;
        let per = model.muse.sliding_window as usize * row;
        let mut at = 0;
        for (layer, (k, v)) in self.caches.iter_mut().enumerate() {
            if !model.is_sliding(layer) {
                continue;
            }
            for cache in [k, v] {
                let mut o = at;
                for (slot, n) in ring_runs(to.position, w, ring) {
                    if n > 0 {
                        to.bytes
                            .restore(stream, o, cache, slot * row, n * row)
                            .map_err(err)?;
                        o += n * row;
                    }
                }
                at += per;
            }
        }
        self.position = to.position;
        self.written = to.position;
        Ok(())
    }

    /// Go back to `position` with no checkpoint: possible while the rings
    /// still hold the window before it, which is when no pass has written
    /// more than `ring - window` positions past it.
    pub fn rewind_in_place(&mut self, model: &MuseModel, position: usize) -> bool {
        let slack = model.ring_slack();
        if position > self.position || self.written - position > slack {
            return false;
        }
        self.position = position;
        true
    }
}
