//! A sequence's caches, and what is saved of them.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;

use super::super::{Res, err};
use super::model::MuseModel;
use crate::cache::buffer::{Buffer, Home};

/// One sequence's caches and how far it has read.
pub struct MuseState {
    pub(super) position: usize,
    /// One past the furthest position a pass has written: past
    /// [`Self::position`] after a verify pass whose last rows were not
    /// kept ([`MusePass::verify`]), whose keys sit in the rings over older
    /// positions.
    written: usize,
    pub(super) max_seq: usize,
    position_bytes: usize,
    /// A layer's key and value caches: a ring on a sliding layer, the whole
    /// length on a full one.
    pub(super) caches: Vec<(CudaSlice<u16>, CudaSlice<u16>)>,
}

impl MuseState {
    /// Caches for a sequence of at most `max_seq` positions.
    pub fn new(stream: &Arc<CudaStream>, model: &MuseModel, max_seq: usize) -> Res<Self> {
        let row = model.kv_row();
        let ring = model.muse.ring_rows() as usize;
        let mut caches = Vec::with_capacity(model.layer_count());
        let mut position_bytes = 0;
        for layer in 0..model.layer_count() {
            let slots = if model.muse.is_sliding(layer as u32) {
                ring
            } else {
                position_bytes += 2 * size_of::<u16>() * row;
                max_seq.max(1)
            };
            caches.push((
                Cuda::alloc_zeros::<u16>(stream, slots * row).map_err(err)?,
                Cuda::alloc_zeros::<u16>(stream, slots * row).map_err(err)?,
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

    /// Device bytes [`Self::new`] takes for so many positions, each buffer
    /// by the pages a card gives it.
    pub(super) fn bytes_for(model: &MuseModel, max_seq: usize) -> usize {
        const PAGE: usize = 2 << 20;
        let of = |layer: usize| {
            let slots = match model.muse.is_sliding(layer as u32) {
                true => model.muse.ring_rows() as usize,
                false => max_seq.max(1),
            };
            2 * (size_of::<u16>() * slots * model.kv_row()).next_multiple_of(PAGE)
        };
        (0..model.layer_count()).map(of).sum()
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
            .map(|(k, v)| 2 * (k.len() + v.len()))
            .sum()
    }

    /// Start over at position 0, keeping the caches.
    pub fn reset(&mut self) {
        self.position = 0;
        self.written = 0;
    }

    /// `n` positions read.
    pub(super) fn advance(&mut self, n: usize) {
        self.position += n;
        self.written = self.written.max(self.position);
    }

    /// Claim the first `position` tokens are cached without computing
    /// them: the caches hold whatever they held. What a step costs at a
    /// depth does not depend on the keys' values, so a benchmark can
    /// measure a step half a million positions deep without prefilling to
    /// it. Never for serving. `false`, and nothing changed, past
    /// [`Self::max_seq`].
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
/// window of keys and values, in host memory. Allocated once and written
/// over each time it is given a new position.
pub struct MuseCheckpoint {
    pub(super) position: usize,
    halves: Buffer<Cuda, u16>,
}

impl MuseCheckpoint {
    /// Room for one position of one of `model`'s sequences.
    pub fn new(stream: &Arc<CudaStream>, model: &MuseModel, home: Home) -> Res<Self> {
        Ok(Self {
            position: 0,
            halves: Buffer::new(stream, model.checkpoint_halves(), home).map_err(err)?,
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
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        into: &mut MuseCheckpoint,
    ) -> Res<()> {
        let row = model.kv_row();
        let w = (model.muse.sliding_window as usize).min(self.position);
        let ring = model.muse.ring_rows() as usize;
        let per = model.muse.sliding_window as usize * row;
        let mut at = 0;
        for (layer, (k, v)) in self.caches.iter().enumerate() {
            if !model.muse.is_sliding(layer as u32) {
                continue;
            }
            for cache in [k, v] {
                let mut o = at;
                for (slot, n) in ring_runs(self.position, w, ring) {
                    if n > 0 {
                        into.halves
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
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        to: &MuseCheckpoint,
    ) -> Res<()> {
        if to.position > self.max_seq {
            return Err(err(format!(
                "a checkpoint at {} for a sequence of {}",
                to.position, self.max_seq
            )));
        }
        let row = model.kv_row();
        let w = (model.muse.sliding_window as usize).min(to.position);
        let ring = model.muse.ring_rows() as usize;
        let per = model.muse.sliding_window as usize * row;
        let mut at = 0;
        for (layer, (k, v)) in self.caches.iter_mut().enumerate() {
            if !model.muse.is_sliding(layer as u32) {
                continue;
            }
            for cache in [k, v] {
                let mut o = at;
                for (slot, n) in ring_runs(to.position, w, ring) {
                    if n > 0 {
                        to.halves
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
