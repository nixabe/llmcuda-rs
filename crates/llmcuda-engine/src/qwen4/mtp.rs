//! A sequence's MTP state, the same for both forwards: what the block
//! reads besides its caches, and the copy a draft window can be taken back
//! to.
//!
//! The block itself — its weights, and the rows it runs for catch-up and
//! for a draft chain — is each forward's (`cuda/mtp.rs`, `hip/mtp.rs`),
//! since it launches through that forward's layers. Its caches are the last
//! of the state's attention caches and indexer keys.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;

use super::{Qwen4Error, Qwen4Model, Qwen4State, err};

/// A sequence's MTP state besides the block's caches.
pub(super) struct MtpState {
    /// The trunk's residual at the last kept position: the next row's `h`.
    /// Carried, and checkpointed.
    pub(super) pending: CudaSlice<f32>,
    /// A chain's last output residual.
    pub(super) chain: CudaSlice<f32>,
    /// The block's open indexer block as a chain found it.
    pub(super) carry: CudaSlice<f32>,
    /// Whether the block's caches hold every kept position.
    live: bool,
    /// What [`Qwen4State::hold`] kept: the carried buffers, the position
    /// and the n-gram window.
    held: Vec<CudaSlice<f32>>,
    held_position: usize,
    held_recent: Vec<u32>,
}

impl MtpState {
    pub(super) fn new(stream: &Arc<CudaStream>, model: &Qwen4Model) -> Result<Self, Qwen4Error> {
        let f = |len: usize| Cuda::alloc_zeros::<f32>(stream, len).map_err(err);
        let wide = model.streams().wide();
        Ok(Self {
            pending: f(wide)?,
            chain: f(wide)?,
            carry: f(model.indexer().dim)?,
            live: true,
            held: Vec::new(),
            held_position: 0,
            held_recent: Vec::new(),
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
    /// sequence is admitted, so that a step allocates nothing. A state
    /// without the MTP block has none to make.
    pub(super) fn make_held(&mut self, stream: &Arc<CudaStream>) -> Result<(), Qwen4Error> {
        if self.mtp.is_none() {
            return Ok(());
        }
        let mut held = Vec::new();
        self.each_carried(&mut |buffer| {
            held.push(Cuda::alloc_zeros::<f32>(stream, buffer.len()).map_err(err)?);
            Ok(())
        })?;
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.held = held;
        }
        Ok(())
    }

    /// Whether this sequence can be drafted for: the block is loaded and
    /// its caches hold every position.
    pub fn mtp_live(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.live)
    }

    /// Keep a copy, on the device, of everything this state overwrites as
    /// it advances, to come back to with [`Self::take_back`]: before a
    /// pass over tokens that may not all be kept. The copies are made with
    /// the state (`make_held`).
    pub fn hold(&mut self, stream: &Arc<CudaStream>) -> Result<(), Qwen4Error> {
        let Some(mut held) = self.mtp.as_mut().map(|m| std::mem::take(&mut m.held)) else {
            return Err(err("a sequence without the MTP block holds nothing"));
        };
        let mut at = 0usize;
        let copied = self.each_carried(&mut |buffer| {
            if at == held.len() {
                held.push(Cuda::alloc_zeros::<f32>(stream, buffer.len()).map_err(err)?);
            }
            Cuda::copy(stream, buffer, 0, &mut held[at], 0, buffer.len()).map_err(err)?;
            at += 1;
            Ok(())
        });
        let position = self.position;
        let mtp = self.mtp.as_mut().expect("checked");
        mtp.held = held;
        mtp.held_position = position;
        mtp.held_recent.clear();
        mtp.held_recent.extend_from_slice(&self.recent);
        copied
    }

    /// Go back to what [`Self::hold`] kept. The caches keep their rows,
    /// which are written again as the sequence advances.
    pub fn take_back(&mut self, stream: &Arc<CudaStream>) -> Result<(), Qwen4Error> {
        let Some(held) = self.mtp.as_mut().map(|m| std::mem::take(&mut m.held)) else {
            return Err(err("a sequence without the MTP block holds nothing"));
        };
        let mut at = 0usize;
        let copied = self.each_carried_mut(&mut |buffer| {
            let Some(from) = held.get(at) else {
                return Err(err("nothing was held"));
            };
            Cuda::copy(stream, from, 0, buffer, 0, from.len()).map_err(err)?;
            at += 1;
            Ok(())
        });
        let mtp = self.mtp.as_mut().expect("checked");
        mtp.held = held;
        self.position = mtp.held_position;
        self.recent.clear();
        self.recent.extend_from_slice(&mtp.held_recent);
        copied
    }
}
