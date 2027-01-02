//! A card most of whose memory somebody else has.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;

/// Take all but `bytes` of what the card of `stream` has to give, for as long
/// as what this returns is held.
///
/// By asking for it, for the driver's count of what is free is less than that:
/// the allocator holds on to some of what it was given back, a gigabyte after
/// a model was loaded, and gives it out again.
pub fn all_but(stream: &Arc<CudaStream>, bytes: usize) -> Vec<CudaSlice<u8>> {
    const PIECES: [usize; 3] = [1 << 30, 64 << 20, 2 << 20];
    let settle = || Cuda::synchronize_device(Cuda::stream_device(stream)).expect("it ends");
    // SAFETY: nothing reads it.
    let take = |bytes| unsafe { Cuda::alloc_uninit::<u8>(stream, bytes) };
    settle();
    let left = (0..bytes).step_by(PIECES[1]);
    let left = left.map(|at| take(PIECES[1].min(bytes - at)).expect("the card has as much"));
    let left: Vec<_> = left.collect();
    let mut held = Vec::new();
    for piece in PIECES {
        while let Ok(more) = take(piece) {
            held.push(more);
        }
    }
    drop(left);
    settle();
    held
}
