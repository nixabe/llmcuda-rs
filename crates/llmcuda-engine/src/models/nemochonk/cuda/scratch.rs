//! The memory a pass works in: one allocation, laid out before there is a
//! device.
//!
//! What a pass computes and drops is several times what it keeps from one
//! block to the next, and no two of its blocks run at once. So each block's
//! buffers start where the kept ones end, over the last block's: a buffer
//! holds what was written to it until another block runs, and no longer.
//! [`Layout`] only counts, so a memory plan made from it is what is
//! allocated.

use core::marker::PhantomData;
use core::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Element};
use llmcuda_cuda::Cuda;

use super::{Res, err};

/// What every part starts at a multiple of, in bytes.
const ALIGN: usize = 256;

/// A buffer of `len` elements somewhere in a [`Scratch`].
#[derive(Debug, Clone, Copy)]
pub(super) struct Part<T> {
    at: usize,
    len: usize,
    of: PhantomData<T>,
}

impl<T> Part<T> {
    /// Elements of it.
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// It from its element `n` on.
    pub(super) fn past(&self, n: usize) -> Self {
        debug_assert!(n <= self.len);
        Self {
            at: self.at + n * size_of::<T>(),
            len: self.len - n,
            of: PhantomData,
        }
    }
}

/// Hands out parts from the front, and counts what they come to.
#[derive(Debug, Default)]
pub(super) struct Layout {
    at: usize,
    most: usize,
}

impl Layout {
    pub(super) fn part<T: Element>(&mut self, len: usize) -> Part<T> {
        let at = self.at;
        self.at = (at + len * size_of::<T>()).next_multiple_of(ALIGN);
        self.most = self.most.max(self.at);
        Part {
            at,
            len,
            of: PhantomData,
        }
    }

    /// Run `block`, and give back what it took: what is laid out next lies
    /// over it.
    pub(super) fn over<R>(&mut self, block: impl FnOnce(&mut Self) -> R) -> R {
        let at = self.at;
        let made = block(self);
        self.at = at;
        made
    }

    /// Bytes that hold every part.
    pub(super) fn bytes(&self) -> usize {
        self.most
    }
}

/// The memory behind a [`Layout`], or behind several that are never in use
/// at once.
pub(super) struct Scratch {
    memory: CudaSlice<u8>,
}

impl Scratch {
    /// Refuses a context that tracks events, which `Cuda::open` does not
    /// make: a slice made there has two events of its own, and
    /// [`Self::get`]'s handles, never dropped, would leave them behind,
    /// some 2 MB of host memory a decoded token.
    pub(super) fn new(stream: &Arc<CudaStream>, bytes: usize) -> Res<Self> {
        if stream.context().is_event_tracking() {
            return Err(err("a pass needs a device that `Cuda::open` opened"));
        }
        Ok(Self {
            memory: Cuda::alloc_zeros::<u8>(stream, bytes.max(ALIGN)).map_err(err)?,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.memory.len()
    }

    /// The buffer `part` names, as a handle that owns nothing. It is good
    /// while `self` is, and what it holds while no other block has run.
    pub(super) fn get<T: Element>(
        &self,
        stream: &Arc<CudaStream>,
        part: &Part<T>,
    ) -> ManuallyDrop<CudaSlice<T>> {
        debug_assert!(part.at + part.len * size_of::<T>() <= self.memory.len());
        let at = Cuda::address(&self.memory, stream).element::<u8>(part.at);
        // SAFETY: the layout this memory was made for holds the part, at an
        // address aligned for any element. The handles live no longer than
        // the pass call that asks for them, within the pass that owns
        // `self`.
        unsafe { Cuda::borrow_address::<T>(stream, at, part.len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_lie_over_each_other_and_not_over_what_is_kept() {
        let mut layout = Layout::default();
        let kept = layout.part::<f32>(100);
        let (a, b) = layout.over(|l| (l.part::<u16>(1000), l.part::<u8>(3)));
        let c = layout.over(|l| l.part::<f32>(10));
        assert_eq!((kept.at, a.at, c.at), (0, 512, 512));
        assert_eq!(b.at, 512 + 2048);
        assert_eq!(layout.bytes(), b.at + ALIGN);
        // What is kept after a block starts over it, and counts.
        assert_eq!(layout.part::<u8>(1).at, 512);
    }
}
