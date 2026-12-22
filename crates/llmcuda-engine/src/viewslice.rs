//! A zero-copy, zero-allocation sub-range view into an existing device
//! buffer.
//!
//! # Why this exists
//!
//! Batched decode packs `N` sequences' one-token activations into a single
//! `[N][width]` scratch buffer so the weight-bound projections can read that
//! buffer once and amortize the weight fetch across all `N` sequences — see
//! `crate::models::qwen35moe::forward::Forward::run_batch_decode`. Two steps in the Gated
//! DeltaNet mixer do not amortize at all: the causal convolution and the
//! delta-rule recurrent update both read and write **one sequence's own
//! state**, so they must run once per sequence rather than once over the
//! batch. Those calls still need a `&CudaSlice<f32>` naming just that
//! sequence's row of the batch buffer, and every kernel wrapper in this
//! workspace takes `&CudaSlice<T>` by reference to a whole allocation, not a
//! byte range within one — the same obstacle
//! [`crate::models::qwen35moe::weights::ResidentTensor`] exists to work around for the weight
//! arena.
//!
//! This is that same technique, applied to scratch instead of weights:
//! [`CudaSlice::device_ptr`] gets the allocation's own base address, and
//! [`CudaStream::upgrade_device_ptr`] wraps an offset into it back into a
//! plain `CudaSlice`, sealed in a [`ManuallyDrop`] so it is never freed for
//! real. Nothing is copied and nothing is allocated.
//!
//! # Why a view rather than widening every wrapper to take a range
//!
//! The alternative is a prefix-tolerant `offset` parameter threaded through
//! every kernel wrapper this file's callers use — `conv1d`, `GdnKernels::step`,
//! `GatedAttentionBlock::forward`'s eleven internal calls, and so on. That
//! would touch two crates' worth of already-gated kernel signatures for a
//! capability only the batched-decode path needs. A view is the same
//! zero-cost pointer arithmetic without widening anyone else's contract.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Element};
use llmcuda_cuda::Cuda;

/// A view of `[offset, offset + len)` elements of `base`, usable anywhere a
/// kernel wrapper wants `&CudaSlice<T>` or `&mut CudaSlice<T>`.
///
/// Deref/DerefMut to `CudaSlice<T>`, and drops without freeing anything: the
/// inner slice is sealed in a [`ManuallyDrop`].
///
/// # Safety
///
/// `offset + len` must be at most `base.len()`, and the view must not outlive
/// `base`.
pub(crate) unsafe fn subslice<T: Element>(
    stream: &Arc<CudaStream>,
    base: &CudaSlice<T>,
    offset: usize,
    len: usize,
) -> ManuallyDrop<CudaSlice<T>> {
    debug_assert!(
        offset + len <= base.len(),
        "subslice [{offset}, {}) is out of bounds for a {}-element buffer",
        offset + len,
        base.len(),
    );
    let at = Cuda::address(base, stream).element::<T>(offset);
    // SAFETY: the caller guarantees `offset + len <= base.len()`, so the
    // `len` elements at `at` are inside `base`'s own allocation, and that
    // the view does not outlive `base`. The handle comes back sealed in a
    // `ManuallyDrop`, so dropping it never asks the driver to free a pointer
    // into the middle of (or the whole of) `base`'s allocation.
    unsafe { Cuda::borrow_address::<T>(stream, at, len) }
}
