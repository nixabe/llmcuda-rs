//! A sequence's recurrent state at one position, copied aside: what
//! lets a later request resume there rather than at zero.
//!
//! A sequence's attention caches and its indexer's block keys are written a
//! position at a time and never revised, so going back to an earlier
//! position needs nothing of them: the rows past it are simply written
//! again. Everything else a state carries is overwritten as it advances —
//! each Gated DeltaNet layer's recurrent state and convolution inputs, each
//! indexer's open block, the n-gram convolution's history and window — and
//! that is what a checkpoint holds.
//!
//! Shared by both forwards, each of which names its state's carried buffers
//! in one fixed order (`Qwen4State::each_carried`).

use std::sync::Arc;

use super::device::Device;
use super::device::Stream;
use llmcuda_backend::Backend;
use llmcuda_model::config::LayerKind;

use crate::cache::buffer::{Buffer, Home};
use crate::cache::residents::Footprint;
use crate::cache::{Saved, SequenceSave};

use super::super::recent;
use super::{Dflash2Context, Qwen4Error, Qwen4Model, Qwen4State, err};

/// One position's carried state. Allocated once, for a
/// model, and written over as often as it is given a new position.
pub struct Qwen4Checkpoint {
    position: usize,
    /// The carried buffers end to end, in `each_carried`'s order.
    floats: Buffer<Device, f32>,
    len: usize,
    /// The n-gram window: the tokens before `position` the next one hashes
    /// with.
    recent: Vec<u32>,
}

impl Qwen4Checkpoint {
    /// Room for one position of one of `model`'s sequences.
    pub fn new(stream: &Arc<Stream>, model: &Qwen4Model, home: Home) -> Result<Self, Qwen4Error> {
        let len = model.checkpoint_floats();
        Ok(Self {
            position: 0,
            floats: Buffer::new(stream, len, home).map_err(err)?,
            len,
            recent: recent::room(model.window()),
        })
    }

    /// The position this resumes at: how many tokens the state had consumed.
    pub fn position(&self) -> usize {
        self.position
    }
}

impl Qwen4Model {
    /// How many tokens before a position the n-gram embedding hashes with
    /// its own.
    pub(super) fn window(&self) -> usize {
        self.engram_geometry()
            .map_or(0, |(e, _)| e.ngram as usize - 1)
    }

    /// Floats one of this model's sequences carries from a position to the
    /// next, besides its caches: a checkpoint's size.
    pub fn checkpoint_floats(&self) -> usize {
        let c = self.config();
        let gd = c.gdn;
        let (d, vh, kh) = (
            gd.head_dim as usize,
            gd.value_heads as usize,
            gd.qk_heads as usize,
        );
        let channels = 2 * kh * d + vh * d;
        let per_gdn = vh * d * d + channels * (gd.conv_kernel as usize - 1);
        let gdn_layers = (0..c.num_layers)
            .filter(|&layer| matches!(c.layer_kind(layer), LayerKind::GatedDeltaNet))
            .count();
        let attention_layers = c.num_layers as usize - gdn_layers;
        let history = self
            .engram_geometry()
            .map_or(0, |(_, shape)| shape.history() * self.streams().wide());
        gdn_layers * per_gdn
            + attention_layers * self.indexer().dim
            + history
            + self.mtp_carried_floats()
    }
}

impl Qwen4State {
    /// Copy what this state carries at its position into `into`.
    pub fn save(&self, stream: &Arc<Stream>, into: &mut Qwen4Checkpoint) -> Result<(), Qwen4Error> {
        let mut at = 0usize;
        self.each_carried(&mut |buffer| {
            let end = at + buffer.len();
            if end > into.len {
                return Err(err("a checkpoint smaller than the state it is given"));
            }
            into.floats
                .save(stream, at, buffer, 0, buffer.len())
                .map_err(err)?;
            at = end;
            Ok(())
        })?;
        if at != into.len {
            return Err(err(format!(
                "a checkpoint of {} floats for a state that carries {at}",
                into.len
            )));
        }
        into.position = self.position;
        into.recent.clear();
        into.recent.extend_from_slice(&self.recent);
        Ok(())
    }

    /// Go back to the position `to` was saved at. The caches keep every row
    /// before it; the rows after are written again as the sequence advances.
    ///
    /// Only for a checkpoint saved from this state, or from one that held
    /// the same tokens up to that position.
    pub fn rewind(&mut self, stream: &Arc<Stream>, to: &Qwen4Checkpoint) -> Result<(), Qwen4Error> {
        if to.position > self.max_seq() {
            return Err(err(format!(
                "a checkpoint at position {} for a sequence of {}",
                to.position,
                self.max_seq()
            )));
        }
        let mut at = 0usize;
        self.each_carried_mut(&mut |buffer| {
            let end = at + buffer.len();
            if end > to.len {
                return Err(err("a checkpoint smaller than the state it restores"));
            }
            let len = buffer.len();
            to.floats.restore(stream, at, buffer, 0, len).map_err(err)?;
            at = end;
            Ok(())
        })?;
        if at != to.len {
            return Err(err(format!(
                "a checkpoint of {} floats for a state that carries {at}",
                to.len
            )));
        }
        self.position = to.position;
        self.recent.clear();
        self.recent.extend_from_slice(&to.recent);
        Ok(())
    }
}

impl Footprint for Qwen4State {
    fn per_position(&self, _: usize) -> usize {
        (0..self.cache_layers())
            .map(|layer| {
                let [k, v, _] = self.row_bytes(layer);
                k + v + self.block_key_bytes(layer) / Qwen4State::max_seq(self).max(1)
            })
            .sum()
    }

    fn besides(&self, _: usize) -> usize {
        let mut floats = 0;
        self.each_carried(&mut |buffer| {
            floats += Device::buffer_len(buffer);
            Ok(())
        })
        .expect("counting does not fail");
        size_of::<f32>() * floats
    }
}

impl Footprint for Dflash2Context {
    fn per_position(&self, _: usize) -> usize {
        0
    }

    fn besides(&self, _: usize) -> usize {
        self.bytes()
    }
}

impl SequenceSave for Qwen4State {
    type With<'a> = &'a Arc<Stream>;
    type Saved = Qwen4Checkpoint;
    type Error = Qwen4Error;

    fn position(&self) -> usize {
        self.position
    }

    fn max_seq(&self) -> usize {
        Qwen4State::max_seq(self)
    }

    fn save(&self, stream: &Arc<Stream>, into: &mut Qwen4Checkpoint) -> Result<(), Qwen4Error> {
        Qwen4State::save(self, stream, into)
    }

    fn restore(&mut self, stream: &Arc<Stream>, from: &Qwen4Checkpoint) -> Result<(), Qwen4Error> {
        self.rewind(stream, from)
    }

    /// Its recurrent layers cannot.
    fn go_back(&mut self, _: &Arc<Stream>, _: usize) -> Result<(), Qwen4Error> {
        Err(err("a recurrent state resumed without a checkpoint"))
    }
}

impl Saved for Qwen4Checkpoint {
    fn position(&self) -> usize {
        self.position
    }
}
