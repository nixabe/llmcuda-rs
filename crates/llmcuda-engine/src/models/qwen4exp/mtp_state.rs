//! A sequence's MTP state, the same for both forwards: what the block
//! reads besides its caches. And the copy a draft window can be taken back
//! to ([`Held`]), which is any drafter's: the MTP block's, or a DFlash2
//! drafter's on the forward that has one.
//!
//! The block itself — its weights, and the rows it runs for catch-up and
//! for a draft chain — is each forward's (`cuda/mtp.rs`, `hip/mtp.rs`),
//! since it launches through that forward's layers. Its caches are the last
//! of the state's attention caches and indexer keys.

use std::sync::Arc;

use super::device::Device;
use super::device::{Buffer, Stream};
use llmcuda_backend::Backend;

use super::super::recent;
use super::{Qwen4Error, Qwen4Model, Qwen4State, err};

/// A sequence's MTP state besides the block's caches.
pub(super) struct MtpState {
    /// The trunk's residual at the last kept position: the next row's `h`.
    /// Carried, and checkpointed.
    pub(super) pending: Buffer<f32>,
    /// A chain's last output residual.
    pub(super) chain: Buffer<f32>,
    /// The block's open indexer block as a chain found it.
    pub(super) carry: Buffer<f32>,
    /// Whether the block's caches hold every kept position.
    live: bool,
}

/// What [`Qwen4State::hold`] kept: the carried buffers, the position and
/// the n-gram window.
pub(super) struct Held {
    buffers: Vec<Buffer<f32>>,
    position: usize,
    recent: Vec<u32>,
}

impl Held {
    /// Nothing held yet, of one of `model`'s sequences.
    pub(super) fn new(model: &Qwen4Model) -> Self {
        Self {
            buffers: Vec::new(),
            position: 0,
            recent: recent::room(model.window()),
        }
    }
}

impl MtpState {
    pub(super) fn new(stream: &Arc<Stream>, model: &Qwen4Model) -> Result<Self, Qwen4Error> {
        let f = |len: usize| Device::alloc_zeros::<f32>(stream, len).map_err(err);
        let wide = model.streams().wide();
        Ok(Self {
            pending: f(wide)?,
            chain: f(wide)?,
            carry: f(model.indexer().dim)?,
            live: true,
        })
    }

    /// The sequence has rows the block was not given: no drafting from it.
    pub(super) fn retire(&mut self) {
        self.live = false;
    }
}

impl Qwen4Model {
    /// Floats a sequence carries for the MTP block: its indexer's open
    /// block and the residual it reads next. A checkpoint's share.
    pub(crate) fn mtp_carried_floats(&self) -> usize {
        if self.has_mtp() {
            self.indexer().dim + self.streams().wide()
        } else {
            0
        }
    }
}

impl Qwen4State {
    /// Make the copies [`Self::hold`] keeps, one a carried buffer: when the
    /// sequence is admitted, so that a step allocates nothing. For a state
    /// a drafter will run windows over; any other never holds.
    pub(super) fn make_held(&mut self, stream: &Arc<Stream>) -> Result<(), Qwen4Error> {
        let mut held = Vec::new();
        self.each_carried(&mut |buffer| {
            held.push(Device::alloc_zeros::<f32>(stream, buffer.len()).map_err(err)?);
            Ok(())
        })?;
        self.held.buffers = held;
        Ok(())
    }

    /// Whether this sequence can be drafted for: the block is loaded and
    /// its caches hold every position.
    pub fn mtp_live(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.live)
    }

    /// The MTP block's caches do not hold every position: no drafting.
    pub(crate) fn retire_mtp(&mut self) {
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.retire();
        }
    }

    /// Keep a copy, on the device, of everything this state overwrites as
    /// it advances, to come back to with [`Self::take_back`]: before a
    /// pass over tokens that may not all be kept. The copies are made with
    /// the state (`make_held`).
    pub fn hold(&mut self, stream: &Arc<Stream>) -> Result<(), Qwen4Error> {
        let mut held = std::mem::take(&mut self.held.buffers);
        let mut at = 0usize;
        let copied = self.each_carried(&mut |buffer| {
            if at == held.len() {
                held.push(Device::alloc_zeros::<f32>(stream, buffer.len()).map_err(err)?);
            }
            Device::copy(stream, buffer, 0, &mut held[at], 0, buffer.len()).map_err(err)?;
            at += 1;
            Ok(())
        });
        self.held.buffers = held;
        self.held.position = self.position;
        self.held.recent.clear();
        self.held.recent.extend_from_slice(&self.recent);
        copied
    }

    /// Go back to what [`Self::hold`] kept. The caches keep their rows,
    /// which are written again as the sequence advances.
    pub fn take_back(&mut self, stream: &Arc<Stream>) -> Result<(), Qwen4Error> {
        let held = std::mem::take(&mut self.held.buffers);
        let mut at = 0usize;
        let copied = self.each_carried_mut(&mut |buffer| {
            let Some(from) = held.get(at) else {
                return Err(err("nothing was held"));
            };
            Device::copy(stream, from, 0, buffer, 0, from.len()).map_err(err)?;
            at += 1;
            Ok(())
        });
        self.held.buffers = held;
        self.position = self.held.position;
        self.recent.clear();
        self.recent.extend_from_slice(&self.held.recent);
        copied
    }
}
