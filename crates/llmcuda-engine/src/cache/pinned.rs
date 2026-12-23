//! Page-locked host memory of whichever backend allocated it.
//!
//! The engine files snapshots of every worker in one place, and a process
//! may have workers on two backends. So what a snapshot holds does not say
//! in its type whose memory it is; the code that copies it asks for its own
//! backend's, and is refused another's.

use std::any::Any;
use std::marker::PhantomData;

use llmcuda_backend::{Backend, Element};

use super::snapshots::StateError;

/// A page-locked buffer of `T`.
pub(crate) struct Pinned<T> {
    buffer: Box<dyn Any + Send + Sync>,
    len: usize,
    element: PhantomData<fn() -> T>,
}

impl<T: Element> Pinned<T> {
    /// `len` elements allocated by `B`. None is a buffer too, for a half a
    /// model has no use for.
    ///
    /// # Safety
    ///
    /// As [`Backend::alloc_host`]: the contents are not initialized.
    pub(crate) unsafe fn new<B: Backend>(device: &B::Device, len: usize) -> Result<Self, B::Error> {
        // SAFETY: the caller's.
        let buffer = unsafe { B::alloc_host::<T>(device, len.max(1))? };
        Ok(Self {
            buffer: Box::new(buffer),
            len,
            element: PhantomData,
        })
    }

    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    /// The buffer, if it is `B`'s.
    pub(crate) fn on<B: Backend>(&self) -> Result<&B::HostBuffer<T>, StateError> {
        self.buffer.downcast_ref().ok_or(StateError::OtherBackend)
    }

    /// As [`Self::on`], to write.
    pub(crate) fn on_mut<B: Backend>(&mut self) -> Result<&mut B::HostBuffer<T>, StateError> {
        self.buffer.downcast_mut().ok_or(StateError::OtherBackend)
    }
}
