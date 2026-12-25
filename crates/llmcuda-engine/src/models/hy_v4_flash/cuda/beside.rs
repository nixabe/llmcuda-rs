//! A second stream of a card, for work that nothing on the first needs yet.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaStream};
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;

use super::{Res, err};

/// The stream, and where the two meet.
///
/// What runs beside something else has to fit beside it: a kernel whose
/// blocks take most of a processor's registers is not placed on one that has
/// a block of another, and waits for it to end. A product's are three
/// eighths of a processor (`h4_gemv`).
pub(super) struct Beside {
    pub stream: Arc<CudaStream>,
    forked: CudaEvent,
    done: CudaEvent,
}

impl Beside {
    pub fn new(ctx: &Arc<CudaContext>) -> Res<Self> {
        let event = || Cuda::new_event(ctx, EventKind::Marker).map_err(err);
        Ok(Self {
            stream: Cuda::new_stream(ctx).map_err(err)?,
            forked: event()?,
            done: event()?,
        })
    }

    /// What the second stream is given from here on it begins once `stream`
    /// has done what that has been given so far.
    pub fn fork(&self, stream: &Arc<CudaStream>) -> Res<()> {
        Cuda::record_event(&self.forked, stream).map_err(err)?;
        Cuda::wait_event(&self.stream, &self.forked).map_err(err)
    }

    /// Give the second stream `work`.
    pub fn run(&self, work: impl FnOnce(&Arc<CudaStream>) -> Res<()>) -> Res<()> {
        work(&self.stream)?;
        Cuda::record_event(&self.done, &self.stream).map_err(err)
    }

    /// What `stream` is given from here on comes after the last
    /// [`Self::run`].
    pub fn join(&self, stream: &Arc<CudaStream>) -> Res<()> {
        Cuda::wait_event(stream, &self.done).map_err(err)
    }
}
