//! A row of logits on the host, over either forward.

use std::sync::Arc;

use llmcuda_backend::Backend;

use super::device::{Device, Stream};
use super::{MusePass, Res, err};

/// A row of logits in page-locked memory, had once and used again. A sampled
/// or constrained token needs all of its row on the host; into ordinary
/// memory a driver brings it by way of a buffer of its own.
pub struct HostRow(<Device as Backend>::HostBuffer<f32>);

impl HostRow {
    /// Room for a row of `vocab` logits.
    pub fn new(stream: &Arc<Stream>, vocab: usize) -> Res<Self> {
        // SAFETY: any bits are a float, and nobody is given the row before
        // `read` has filled it.
        let row = unsafe { Device::alloc_host::<f32>(Device::stream_device(stream), vocab) };
        Ok(Self(row.map_err(err)?))
    }

    /// Row `row` of the `live` that the pass before left, for a sampler or a
    /// grammar to work in.
    pub fn read(
        &mut self,
        stream: &Arc<Stream>,
        pass: &MusePass,
        row: usize,
        live: usize,
    ) -> Res<&mut [f32]> {
        let (logits, vocab) = (pass.logits(), Device::host_len(&self.0));
        let held = live.min(Device::buffer_len(logits) / vocab.max(1));
        if row >= held {
            return Err(err(format!("row {row} of {held} rows of logits")));
        }
        Device::copy_to_pinned(stream, logits, row * vocab, &mut self.0, 0, vocab)
            // For the stream and not for the buffer, which puts the thread to
            // sleep: a step is over before it has woken up.
            .and_then(|()| Device::synchronize(stream))
            .and_then(|()| Device::host_slice_mut(&mut self.0))
            .map_err(err)
    }
}
