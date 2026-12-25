//! What a pass found, on its way to the host.
//!
//! A card's thread submits the search or the copy and is free again; the
//! caller waits, and reads page-locked memory. It waits by looking and not
//! by sleeping, since every card is idle from there to the next pass.

use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaStream};
use llmcuda_backend::{Backend, Element, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::hy4_dfly::Drafted;
use llmcuda_cuda::kernels::hy4_trunk::Best;
use parking_lot::Mutex;

use super::scratch::MAX_OUTPUTS;
use super::{Res, err};

type Locked<T> = <Cuda as Backend>::HostBuffer<T>;

/// One card's results.
pub(super) struct Found {
    /// `[MAX_OUTPUTS]` pairs, as the search or a draft leaves them.
    pub best: Mutex<Locked<i32>>,
    /// One row's logits of the card's own tokens.
    pub logits: Mutex<Locked<f32>>,
    /// Behind the last copy to either.
    done: CudaEvent,
}

impl Found {
    /// For the card of `stream`, which has the logits of `vocab` tokens.
    pub fn new(stream: &Arc<CudaStream>, vocab: usize) -> Res<Self> {
        let ctx = stream.context();
        Ok(Self {
            best: Mutex::new(locked(ctx, MAX_OUTPUTS * 2)?),
            logits: Mutex::new(locked(ctx, vocab.max(1))?),
            done: Cuda::new_event(ctx, EventKind::Marker).map_err(err)?,
        })
    }

    /// The card's copies of this pass are all submitted.
    pub fn sent(&self, stream: &Arc<CudaStream>) -> Res<()> {
        Cuda::record_event(&self.done, stream).map_err(err)
    }

    /// Wait for them.
    pub fn wait(&self) -> Res<()> {
        Cuda::synchronize_event(&self.done).map_err(err)
    }

    /// The best of the first `rows` output rows among the card's tokens.
    pub fn best(&self, rows: usize, into: &mut [Best]) -> Res<()> {
        let raw = self.best.lock();
        let raw = Cuda::host_slice(&raw).map_err(err)?;
        for (into, raw) in into.iter_mut().zip(raw[..rows * 2].as_chunks::<2>().0) {
            *into = Best::from_raw(*raw);
        }
        Ok(())
    }

    /// What the card drafted.
    pub fn drafted(&self, into: &mut [Drafted]) -> Res<()> {
        let raw = self.best.lock();
        let raw = Cuda::host_slice(&raw).map_err(err)?;
        for (into, raw) in into.iter_mut().zip(raw.as_chunks::<2>().0) {
            *into = Drafted::from_raw(*raw);
        }
        Ok(())
    }

    /// The card's logits of the row asked for.
    pub fn logits(&self, into: &mut [f32]) -> Res<()> {
        let row = self.logits.lock();
        into.copy_from_slice(&Cuda::host_slice(&row).map_err(err)?[..into.len()]);
        Ok(())
    }
}

fn locked<T: Element>(ctx: &Arc<cudarc::driver::CudaContext>, len: usize) -> Res<Locked<T>> {
    // SAFETY: any bits are an integer or a float, and what is read of them
    // is what a card wrote.
    unsafe { Cuda::alloc_host::<T>(ctx, len) }.map_err(err)
}
