//! The memory ranks meet in, and which of it each can write to.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use cudarc::driver::{CudaContext, CudaStream, DriverError, result, sys};

use super::CommPath;
use super::runs::RUN_SLOTS;

/// Blocks of a launch, at most: all of them must be on a card at once, with
/// room for as many of another rank sharing it.
pub(super) const LANES: usize = 64;
/// Threads of a block.
pub(super) const THREADS: usize = 256;
/// Elements a thread exchanges a word at a time.
pub(super) const WORDS_EACH: usize = 4;
/// Elements the word-at-a-time exchange can carry.
pub(super) const WORD_SLOT: usize = LANES * THREADS * WORDS_EACH;
/// Words a lane carries in one large exchange.
pub(super) const LANE_WORDS: usize = 32 * 1024;
/// Elements one launch of the large exchange carries.
pub(super) const LANE_SLOT: usize = LANES * LANE_WORDS;
/// Bytes between two counts, so that none shares a line with another.
pub(super) const COUNT_STRIDE: usize = 128;
/// Blocks, and threads of each, of a kernel that sums on the way
/// (`joint.cuh`). A block sends before it waits, and so many are on a card
/// at once.
pub const JOINT_BLOCKS: usize = 256;
pub const JOINT_THREADS: usize = 128;
/// Elements such a sum can carry.
pub(super) const JOINT_SLOT: usize = JOINT_BLOCKS * JOINT_THREADS;
/// Slots of the exchanges. See `comm.cu` for why two are enough.
const SLOTS: usize = 2;

const COUNTS: usize = LANES * COUNT_STRIDE;
/// Where the parts of a mailbox begin, in bytes.
pub(super) const WORDS_AT: usize = 0;
pub(super) const JOINT_AT: usize = WORDS_AT + SLOTS * WORD_SLOT * size_of::<u64>();
pub(super) const LANE_COUNTS_AT: usize = JOINT_AT + SLOTS * JOINT_SLOT * size_of::<u64>();
pub(super) const RELAY_COUNTS_AT: usize = LANE_COUNTS_AT + COUNTS;
pub(super) const TAKEN_AT: usize = RELAY_COUNTS_AT + COUNTS;
/// The labels behind the runs of `runs.rs`.
pub(super) const RUN_LABELS_AT: usize = TAKEN_AT + COUNTS;
pub(super) const LANES_AT: usize = RUN_LABELS_AT + RUN_SLOTS * COUNT_STRIDE;
/// What a team passes on, or the runs it sums by: never both.
pub(super) const RELAY_AT: usize = LANES_AT + SLOTS * LANE_SLOT * size_of::<u32>();

/// How much [`send_next`](llmcuda_backend::Collective::send_next) may leave
/// with the next rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Relay {
    /// Words a lane of one slot holds.
    pub(super) room: usize,
    /// A power of two.
    pub(super) slots: usize,
}

impl Relay {
    pub(super) fn new(words: usize, slots: usize) -> Self {
        Self {
            // Whole 128-byte lines, so that no two lanes write to one.
            room: words.div_ceil(LANES).next_multiple_of(32),
            slots: slots.max(1).next_power_of_two(),
        }
    }

    /// Words one slot holds.
    pub(super) fn capacity(self) -> usize {
        self.room * LANES
    }
}

/// Bytes of the mailbox `to` reads from `from`, with room for runs of `run`
/// elements.
pub(super) fn mailbox_bytes(from: usize, to: usize, relay: Relay, run: usize) -> usize {
    let relayed = if to == from + 1 {
        relay.slots * relay.capacity() * size_of::<u32>()
    } else {
        0
    };
    RELAY_AT + relayed.max(RUN_SLOTS * run * size_of::<u16>())
}

/// Whether kernels of `from` can write to the memory of `to`, having asked
/// the driver to let them.
///
/// Called on the thread of `from`. What the driver refuses is not an error:
/// the two then meet in host memory.
pub(super) fn open_path(
    from: &Arc<CudaContext>,
    to: &Arc<CudaContext>,
    path: CommPath,
) -> Result<bool, DriverError> {
    if path == CommPath::Host {
        return Ok(false);
    }
    // Two ranks on one card, as a test may have them, share its context.
    if from.cu_ctx() == to.cu_ctx() {
        return Ok(true);
    }
    if from.cu_device() == to.cu_device() {
        return Ok(false);
    }
    from.bind_to_thread()?;
    let mut can = 0;
    // SAFETY: both devices are open, and `can` is written before it is read.
    unsafe { sys::cuDeviceCanAccessPeer(&mut can, from.cu_device(), to.cu_device()) }.result()?;
    if can == 0 {
        return Ok(false);
    }
    // SAFETY: `from` is current on this thread and `to` is a live context.
    let enabled = unsafe { sys::cuCtxEnablePeerAccess(to.cu_ctx(), 0) };
    Ok(matches!(
        enabled,
        sys::cudaError_enum::CUDA_SUCCESS
            | sys::cudaError_enum::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
    ))
}

/// An allocation that other ranks write to.
///
/// Not a backend buffer: those come from the driver's memory pool, which a
/// peer cannot reach, and host ones are written by their own device alone.
pub(super) struct Shared {
    context: Arc<CudaContext>,
    address: u64,
    bytes: usize,
    on_host: bool,
}

// SAFETY: a plain allocation, used from other threads by address alone and
// freed once.
unsafe impl Send for Shared {}
// SAFETY: as above; `&Shared` gives out only its address.
unsafe impl Sync for Shared {}

impl Shared {
    /// `bytes` of `context`'s card, or of host memory every card can reach.
    pub(super) fn new(
        context: &Arc<CudaContext>,
        bytes: usize,
        on_host: bool,
    ) -> Result<Self, DriverError> {
        context.bind_to_thread()?;
        let address = if on_host {
            let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
            // SAFETY: a context is current; the contents are set by `clear`
            // before anything reads them. With unified addressing, which
            // every 64-bit host has, devices use the host's address.
            unsafe { result::malloc_host(bytes, flags) }? as u64
        } else {
            // SAFETY: as above.
            unsafe { result::malloc_sync(bytes) }?
        };
        Ok(Self {
            context: Arc::clone(context),
            address,
            bytes,
            on_host,
        })
    }

    pub(super) fn address(&self) -> u64 {
        self.address
    }

    pub(super) fn on_host(&self) -> bool {
        self.on_host
    }

    /// Zero it. Nothing may be using it, and `stream` is of its context.
    pub(super) fn clear(&self, stream: &CudaStream) -> Result<(), DriverError> {
        self.context.bind_to_thread()?;
        if self.on_host {
            // SAFETY: the allocation is `bytes` long and idle.
            unsafe { core::ptr::write_bytes(self.address as *mut u8, 0, self.bytes) };
            Ok(())
        } else {
            // SAFETY: as above.
            unsafe { result::memset_d8_async(self.address, 0, self.bytes, stream.cu_stream()) }?;
            stream.synchronize()
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        self.context.record_err(self.context.bind_to_thread());
        // SAFETY: allocated by `new`, freed here alone; whoever shared it
        // has seen every rank idle.
        self.context.record_err(unsafe {
            if self.on_host {
                result::free_host(self.address as *mut _)
            } else {
                result::free_sync(self.address)
            }
        });
    }
}

/// How the ranks tell each other that one has failed: words of host memory
/// that a kernel waiting for another rank reads too.
pub(super) struct Signal {
    words: Shared,
    /// The rank that failed first, plus one.
    first: AtomicU32,
}

/// Words between two of a [`Signal`]'s.
const APART: usize = 16;

impl Signal {
    pub(super) fn new(context: &Arc<CudaContext>, ranks: usize) -> Result<Self, DriverError> {
        let words = Shared::new(context, (1 + ranks) * APART * size_of::<u32>(), true)?;
        let signal = Self {
            words,
            first: AtomicU32::new(0),
        };
        signal.clear(ranks);
        Ok(signal)
    }

    fn word(&self, index: usize) -> &AtomicU32 {
        // SAFETY: within the allocation, aligned, and written by kernels and
        // through atomics alone.
        unsafe { &*(self.words.address() as *const AtomicU32).add(index * APART) }
    }

    /// Where a kernel reads that a rank has failed.
    pub(super) fn halt_address(&self) -> u64 {
        core::ptr::from_ref(self.word(0)) as u64
    }

    /// Where a kernel of `rank` says that it has given up waiting.
    pub(super) fn late_address(&self, rank: usize) -> u64 {
        core::ptr::from_ref(self.word(1 + rank)) as u64
    }

    /// `rank` has failed: every wait, on a device or at a submission, ends.
    pub(super) fn raise(&self, rank: usize) {
        let failed = rank as u32 + 1;
        let _ = self
            .first
            .compare_exchange(0, failed, Ordering::AcqRel, Ordering::Acquire);
        self.halt();
    }

    /// End every wait without a rank having failed.
    pub(super) fn halt(&self) {
        self.word(0).store(1, Ordering::Release);
    }

    pub(super) fn is_raised(&self) -> bool {
        self.word(0).load(Ordering::Acquire) != 0
    }

    /// The rank that failed first.
    pub(super) fn first(&self) -> Option<usize> {
        (self.first.load(Ordering::Acquire) as usize).checked_sub(1)
    }

    /// The rank a kernel of `rank` gave up waiting for.
    pub(super) fn late(&self, rank: usize) -> Option<usize> {
        (self.word(1 + rank).load(Ordering::Acquire) as usize).checked_sub(1)
    }

    pub(super) fn clear(&self, ranks: usize) {
        for index in 0..=ranks {
            self.word(index).store(0, Ordering::Release);
        }
        self.first.store(0, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_holds_what_was_asked_for() {
        for (words, slots) in [(1, 1), (12_288, 2), (4096 * 4 * 3072, 3)] {
            let relay = Relay::new(words, slots);
            assert!(relay.capacity() >= words && relay.capacity() < words + 64 * 32 + 1);
            assert!(relay.slots >= slots && relay.slots.is_power_of_two());
        }
        // Only to the next rank.
        let relay = Relay::new(1 << 20, 2);
        assert_eq!(mailbox_bytes(1, 0, relay, 0), RELAY_AT);
        assert_eq!(mailbox_bytes(0, 2, relay, 0), RELAY_AT);
        assert_eq!(mailbox_bytes(1, 2, relay, 0), RELAY_AT + (2 << 22));
        // Runs come from every other rank.
        let runs = mailbox_bytes(1, 0, Relay::new(0, 0), 1024);
        assert_eq!(runs, RELAY_AT + RUN_SLOTS * 2048);
    }
}
