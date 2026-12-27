//! The way from one card to the next for a thread that drives both.
//!
//! A [`Team`](super::Team) is a thread a card, for cards that work on one
//! thing at the same time. The cards of a layer split take turns, so one
//! thread can give both of them their work, and all they share is what the
//! first leaves for the second: a copy on each one's stream and an event
//! between them. Nothing waits on the host.

use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, sys};
use llmcuda_backend::Element;

use super::mailbox::{Shared, open_path};
use super::{CommError, CommPath};

/// An inbox on the card of one stream that another stream's fills.
///
/// It holds one message: the sender may be one ahead of the receiver, whose
/// card is then still at the one before, and its next [`Self::send`] waits on
/// its card, for the receiver to have taken the last.
pub struct Link {
    from: Arc<CudaStream>,
    to: Arc<CudaStream>,
    inbox: Shared,
    bytes: usize,
    /// On `from`, after a message was written.
    filled: CudaEvent,
    /// On `to`, after it was copied out.
    taken: CudaEvent,
}

impl Link {
    /// From the card of `from` to that of `to`, which may be the same, for
    /// messages of up to `bytes`. In the memory of the second where the first
    /// can write to it (over NVLink, or PCIe where the host allows it), and
    /// in the host's otherwise.
    pub fn new(
        from: &Arc<CudaStream>,
        to: &Arc<CudaStream>,
        bytes: usize,
        path: CommPath,
    ) -> Result<Self, CommError> {
        let direct = open_path(from.context(), to.context(), path)?;
        let flags = Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
        Ok(Self {
            inbox: Shared::new(to.context(), bytes.max(1), !direct)?,
            bytes,
            filled: from.context().new_event(flags)?,
            taken: to.context().new_event(flags)?,
            from: Arc::clone(from),
            to: Arc::clone(to),
        })
    }

    /// Whether messages go from card to card and not by way of the host.
    pub fn is_direct(&self) -> bool {
        !self.inbox.on_host()
    }

    /// Leave the first `len` elements of `message` for the other card, after
    /// what the sender's stream was given before.
    ///
    /// # Panics
    /// If there are fewer, or they are more than the link was made for.
    pub fn send<T: Element>(&self, message: &CudaSlice<T>, len: usize) -> Result<(), CommError> {
        let bytes = len * size_of::<T>();
        assert!(len <= message.len() && bytes <= self.bytes, "{len} to send");
        self.from.wait(&self.taken)?;
        let (from, _guard) = message.device_ptr(&self.from);
        self.copy(&self.from, self.inbox.address(), from, bytes)?;
        Ok(self.filled.record(&self.from)?)
    }

    /// Copy the first `len` elements of the last message to `into`, before
    /// what the receiver's stream is given next.
    ///
    /// # Panics
    /// If `into` has no room for them, or no message has.
    pub fn receive<T: Element>(
        &self,
        into: &mut CudaSlice<T>,
        len: usize,
    ) -> Result<(), CommError> {
        let bytes = len * size_of::<T>();
        assert!(len <= into.len() && bytes <= self.bytes, "{len} to receive");
        self.to.wait(&self.filled)?;
        let (into, _guard) = into.device_ptr_mut(&self.to);
        self.copy(&self.to, into, self.inbox.address(), bytes)?;
        Ok(self.taken.record(&self.to)?)
    }

    fn copy(&self, on: &CudaStream, to: u64, from: u64, bytes: usize) -> Result<(), CommError> {
        on.context().bind_to_thread()?;
        // SAFETY: both ranges were checked by the callers. The inbox is the
        // host's, or its own card's with the sender's let in, and with
        // unified addressing one call copies between any two memories. It is
        // freed after both streams are idle.
        unsafe { sys::cuMemcpyAsync(to, from, bytes, on.cu_stream()) }.result()?;
        Ok(())
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        for stream in [&self.from, &self.to] {
            stream.context().record_err(stream.synchronize());
        }
    }
}
