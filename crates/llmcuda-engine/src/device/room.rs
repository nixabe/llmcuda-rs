//! How much of a device's memory is free, by asking for it.

use llmcuda_backend::Backend;

/// What is asked for at a time. Smaller than most of a sequence's caches, so
/// that memory in pieces counts as well.
const PIECE: usize = 64 << 20;

/// What the allocator may take for a sequence beside the bytes that are counted
/// for it, for it deals out whole pages: some 4 MB were seen. Who gives up
/// something for a sequence asks for so much more first, and not only to find
/// that the last page is not there.
// Asked for by what is kept of a model's weights, on CUDA alone.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const ROUNDING: usize = 64 << 20;

/// Whether `B` would give out `bytes` more as it stands.
///
/// The allocator is asked and not the driver's count of what is free: it
/// holds memory of its own, which it gives out again, and the count has that
/// as used. What was dropped before goes back to the device first, and what
/// was asked for here after, for memory it holds in one size is no use to a
/// request for another. While it asks, some milliseconds, the device has that
/// much less for anyone else.
pub(crate) fn has_free<B: Backend>(stream: &B::Stream, bytes: usize) -> bool {
    let settled = B::synchronize(stream).is_ok();
    let mut held = Vec::with_capacity(bytes.div_ceil(PIECE));
    let had = (0..bytes).step_by(PIECE).all(|at| {
        // SAFETY: nothing reads it, and it is dropped below.
        let piece = unsafe { B::alloc_uninit::<u8>(stream, PIECE.min(bytes - at)) };
        piece.map(|piece| held.push(piece)).is_ok()
    });
    drop(held);
    settled && B::synchronize(stream).is_ok() && had
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use llmcuda_cuda::Cuda;

    /// On a card all but `LEFT` of which is taken, a kept sequence's caches
    /// among it. It leaves another program on the card nothing for a moment,
    /// so it runs only where the card was named for it.
    #[test]
    fn a_card_says_what_it_would_give() {
        const MIB: usize = 1 << 20;
        const LEFT: usize = 1024 * MIB;
        if !Cuda::available() || Cuda::device_count().unwrap_or(0) == 0 {
            println!("SKIPPED: no device");
            return;
        }
        if std::env::var_os("CUDA_VISIBLE_DEVICES").is_none() {
            println!("SKIPPED: fills the card, name one with CUDA_VISIBLE_DEVICES");
            return;
        }
        let device = Cuda::open(0).unwrap();
        let stream = Cuda::new_stream(&device).unwrap();
        // SAFETY: nothing reads what is held here.
        let take = |bytes| unsafe { Cuda::alloc_uninit::<u8>(&stream, bytes) };
        let kept: Vec<_> = (0..24).map(|_| take(150 * MIB).unwrap()).collect();
        let free = Cuda::memory_info(&device).unwrap().free as usize;
        let others = take(free - LEFT).unwrap();
        assert!(has_free::<Cuda>(&stream, 0));
        assert!(has_free::<Cuda>(&stream, LEFT - 128 * MIB));
        assert!(!has_free::<Cuda>(&stream, LEFT + 128 * MIB));
        // Asking took nothing, and what is dropped is given out again: in
        // other sizes too, and in one longer than what is left.
        drop(kept);
        let longer: Vec<_> = (0..24).map(|_| take(180 * MIB)).collect();
        assert!(longer.iter().all(Result::is_ok), "{} MiB more", 24 * 30);
        drop(longer);
        let started = std::time::Instant::now();
        assert!(has_free::<Cuda>(&stream, 24 * 150 * MIB + LEFT - 128 * MIB));
        println!("4.4 GiB asked for in {:?}", started.elapsed());
        drop(others);
    }
}
