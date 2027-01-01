//! Where a pass's rows come from and where they go: its tokens' embeddings
//! or the card before, and the head or the card after.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::comm::Link;
use llmcuda_cuda::{CommPath, Cuda};

use super::model::NemoModel;
use super::pass::{Given, NemoPass};
use super::share::Aid;
use super::weights::is_narrow;
use super::{Res, err};

/// Embeddings on their way to a card, for the passes it can be behind by:
/// one more than its next ones wait with it.
const STAGED: usize = 3;

/// Page-locked memory for a wide pass's embeddings. From ordinary memory a
/// copy to the card waits for all the card was given before, and with it the
/// thread that has to give the other cards theirs.
pub(super) struct Staging {
    buffers: [<Cuda as Backend>::HostBuffer<f32>; STAGED],
    next: usize,
}

impl Staging {
    fn new(stream: &Arc<CudaStream>, floats: usize) -> Res<Self> {
        let buffer = || {
            // SAFETY: any bits are a float, and none is read before `upload`
            // wrote it.
            unsafe { Cuda::alloc_host::<f32>(Cuda::stream_device(stream), floats) }.map_err(err)
        };
        Ok(Self {
            buffers: [buffer()?, buffer()?, buffer()?],
            next: 0,
        })
    }

    fn upload(
        &mut self,
        stream: &Arc<CudaStream>,
        values: &[f32],
        to: &mut CudaSlice<f32>,
    ) -> Res<()> {
        let buffer = &mut self.buffers[self.next];
        self.next = (self.next + 1) % STAGED;
        // Waits for the last copy out of this one.
        let host = Cuda::host_slice_mut(buffer).map_err(err)?;
        host[..values.len()].copy_from_slice(values);
        Cuda::copy_from_pinned(stream, buffer, 0, to, 0, values.len()).map_err(err)
    }
}

/// What a pass on one of several cards has for the others. On one card it is
/// all empty.
#[derive(Default)]
pub(super) struct Ends {
    /// From the card with the layers before these, and to the one with those
    /// after.
    pub(super) before: Option<Arc<Link>>,
    pub(super) after: Option<Arc<Link>>,
    pub(super) staging: Option<Staging>,
}

impl NemoPass {
    /// Have passes over these layers go on over those of `next`, on the card
    /// of `to`.
    pub(super) fn lead_to(
        &mut self,
        stream: &Arc<CudaStream>,
        next: &mut Self,
        to: &Arc<CudaStream>,
        hidden: usize,
    ) -> Res<()> {
        let bytes = size_of::<f32>() * 3 * self.width * hidden;
        let link = Link::new(stream, to, bytes, CommPath::Auto).map_err(err)?;
        let link = Arc::new(link);
        self.ends.after = Some(Arc::clone(&link));
        next.ends.before = Some(link);
        Ok(())
    }

    /// Have a wide pass's embeddings go to the card by way of page-locked
    /// memory.
    pub(super) fn stage(&mut self, stream: &Arc<CudaStream>, hidden: usize) -> Res<()> {
        self.ends.staging = Some(Staging::new(stream, self.width * hidden)?);
        Ok(())
    }

    /// Read the embeddings of a pass over `tokens` into `self.embeddings`,
    /// but for a pass that has its rows from the card before.
    pub(super) fn embed(
        &mut self,
        model: &NemoModel,
        tokens: &[u32],
        given: &[Given<'_>],
    ) -> Res<()> {
        self.embeddings.clear();
        if self.ends.before.is_some() {
            return Ok(());
        }
        for &t in tokens {
            model.embedding(t, &mut self.embeddings);
        }
        for some in given {
            let from = some.at * model.hidden();
            let place = self.embeddings.get_mut(from..from + some.rows.len());
            let place = place.ok_or_else(|| err("given rows past the pass"))?;
            place.copy_from_slice(some.rows);
        }
        Ok(())
    }

    /// The streams a pass of `rows` enters its first layer with: of their
    /// `embeddings`, or what the card before leaves.
    pub(super) fn begin(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        embeddings: &[f32],
        rows: usize,
    ) -> Res<()> {
        let n = model.hidden();
        let mut h = self.scratch.get(stream, &self.parts.h);
        if let Some(link) = &self.ends.before {
            return link.receive(&mut h, 3 * rows * n).map_err(err);
        }
        let mut embedded = self.scratch.get(stream, &self.parts.embedded);
        self.upload(stream, embeddings, &mut embedded)?;
        let k = &model.nemo_kernels;
        k.fan_out(stream, &embedded, &mut h, rows, n).map_err(err)
    }

    /// Copy the embeddings `values` to the card.
    pub(super) fn upload(
        &mut self,
        stream: &Arc<CudaStream>,
        values: &[f32],
        to: &mut CudaSlice<f32>,
    ) -> Res<()> {
        match &mut self.ends.staging {
            Some(staging) if !is_narrow(values.len() / self.hidden) => {
                staging.upload(stream, values, to)
            }
            _ => Cuda::copy_from_host(stream, values, to, 0).map_err(err),
        }
    }

    /// Leave the logits of the last `logits` of a pass's `rows`, or all of
    /// its rows for the card after.
    pub(super) fn end(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        rows: usize,
        logits: usize,
        aid: Option<&mut Aid<'_>>,
    ) -> Res<()> {
        let n = model.hidden();
        if let Some(link) = &self.ends.after {
            let h = self.scratch.get(stream, &self.parts.h);
            return link.send(&h, 3 * rows * n).map_err(err);
        }
        if logits == 0 || model.head.is_none() {
            return Ok(());
        }
        let hidden = self.scratch.get(stream, &self.x.full);
        let mut last = self.scratch.get(stream, &self.last.full);
        let from = (rows - logits) * n;
        Cuda::copy(stream, &hidden, from, &mut last, 0, logits * n).map_err(err)?;
        self.head(stream, model, logits, aid)
    }
}
