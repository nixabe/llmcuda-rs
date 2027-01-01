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
        let row = Device::alloc_host_zeros::<f32>(Device::stream_device(stream), vocab);
        Ok(Self(row.map_err(err)?))
    }

    /// Row `row` of those the last pass left ([`MusePass::logits_rows`]), for
    /// a sampler or a grammar to work in. Refused where that pass left fewer,
    /// and where this is not as long as a row of it.
    pub fn read(&mut self, stream: &Arc<Stream>, pass: &MusePass, row: usize) -> Res<&mut [f32]> {
        let (room, vocab, live) = (Device::host_len(&self.0), pass.vocab(), pass.logits_rows());
        if room != vocab {
            return Err(err(format!("rows of {vocab} logits, and room for {room}")));
        }
        if row >= live {
            return Err(err(format!(
                "row {row} of logits, and the last pass left {live}"
            )));
        }
        Device::copy_to_pinned(stream, pass.logits(), row * vocab, &mut self.0, 0, vocab)
            // For the stream and not for the buffer, which puts the thread to
            // sleep: a step is over before it has woken up.
            .and_then(|()| Device::synchronize(stream))
            .and_then(|()| Device::host_slice_mut(&mut self.0))
            .map_err(err)
    }
}
