//! A second stream of a card, for work that nothing on the first needs yet.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaStream, DriverError};
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;

/// The stream, and where the two meet.
///
/// What runs beside something else has to fit beside it: a kernel whose
/// blocks take most of a processor's registers is not placed on one that has
/// a block of another, and waits for it to end. A product's are three
/// eighths of a processor (`h4_gemv`).
pub(crate) struct Beside {
    pub(crate) stream: Arc<CudaStream>,
    forked: CudaEvent,
    done: CudaEvent,
}

impl Beside {
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Self, DriverError> {
        let event = || Cuda::new_event(ctx, EventKind::Marker);
        Ok(Self {
            stream: Cuda::new_stream(ctx)?,
            forked: event()?,
            done: event()?,
        })
    }

    /// What the second stream is given from here on it begins once `stream`
    /// has done what that has been given so far.
    pub(crate) fn fork(&self, stream: &Arc<CudaStream>) -> Result<(), DriverError> {
        Cuda::record_event(&self.forked, stream)?;
        Cuda::wait_event(&self.stream, &self.forked)
    }

    /// Give the second stream `work`.
    pub(crate) fn run<E: From<DriverError>>(
        &self,
        work: impl FnOnce(&Arc<CudaStream>) -> Result<(), E>,
    ) -> Result<(), E> {
        work(&self.stream)?;
        Ok(Cuda::record_event(&self.done, &self.stream)?)
    }

    /// What `stream` is given from here on comes after the last
    /// [`Self::run`].
    pub(crate) fn join(&self, stream: &Arc<CudaStream>) -> Result<(), DriverError> {
        Cuda::wait_event(stream, &self.done)
    }
}
