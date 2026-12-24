//! Asking the OS to read ranges of a mapping before they are touched.

use super::{Backing, GgufFile};

#[cfg(unix)]
use memmap2::Mmap;

/// The least that Linux reads of what one `MADV_WILLNEED` names.
#[cfg(unix)]
const PREFETCH_LEAST: usize = 128 << 10;

/// Start reading `len` bytes from `offset` of the mapping.
///
/// Linux starts one device transfer for a `MADV_WILLNEED`, of 128 KiB to a
/// few MiB by the device, and drops the rest of the range without a word. So
/// the range is asked for again from every 128 KiB of it: what the first
/// call started is passed over, and what it dropped is started.
#[cfg(unix)]
pub(super) fn prefetch_range(map: &Mmap, offset: usize, len: usize) {
    for at in (0..len).step_by(PREFETCH_LEAST) {
        let _ = map.advise_range(memmap2::Advice::WillNeed, offset + at, len - at);
    }
}

/// Ranges one `PrefetchVirtualMemory` call takes from [`GgufFile::prefetch`].
#[cfg(windows)]
pub(super) const PREFETCH_BATCH: usize = 256;

/// `WIN32_MEMORY_RANGE_ENTRY`.
#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MemoryRange {
    pub address: *const core::ffi::c_void,
    pub bytes: usize,
}

#[cfg(windows)]
pub(super) fn prefetch_ranges(ranges: &[MemoryRange]) {
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn PrefetchVirtualMemory(
            process: *mut core::ffi::c_void,
            entries: usize,
            ranges: *const MemoryRange,
            flags: u32,
        ) -> i32;
    }
    if ranges.is_empty() {
        return;
    }
    // SAFETY: every range lies inside a live read-only mapping of this
    // process (checked by the caller); the call only reads them in. A
    // failure leaves the pages to be faulted in on first touch, as without
    // it, so its result is ignored.
    unsafe { PrefetchVirtualMemory(GetCurrentProcess(), ranges.len(), ranges.as_ptr(), 0) };
}

/// Bytes [`GgufFile::preload`] asks for at once, and how many such pieces
/// are being read at any time.
const PRELOAD_PIECE: usize = 1 << 20;
const PRELOAD_AHEAD: usize = 8;

/// Step at which [`GgufFile::preload`] reads a piece: no page is smaller.
const PRELOAD_STRIDE: usize = 4096;

impl GgufFile {
    /// Read `range` of the file into the OS's file cache now, not at the
    /// first touch of each page, and leave it out of this process's resident
    /// set ([`Self::release_range`]).
    ///
    /// For a table a server reads a few scattered rows at a time through the
    /// mapping: read cold, the first requests to touch it wait on the disk a
    /// page at a time. Read here, those reads are soft faults on the file
    /// cache, which every process and every mapping of the same file shares
    /// — one copy however many map it. The cache is the OS's: under memory
    /// pressure it may drop the pages again, and a later read goes back to
    /// the disk. A range not wholly inside one of the file's mappings is
    /// ignored. Allocates nothing.
    pub fn preload(&self, range: &[u8]) {
        self.preload_all([range]);
    }

    /// [`Self::preload`] for several ranges, one after another.
    ///
    /// The next `PRELOAD_AHEAD` pieces are asked for while the first of
    /// them is waited for: enough at once that a disk is kept busy, and so
    /// few that whatever else uses it waits for these and no more.
    ///
    /// One thread at a time reads, and the others wait for it. The loaders of
    /// two cards that share a layer want the same bytes at the same moment,
    /// and Linux gives two readers of one range every other page each: the
    /// disk then sees transfers of 4 to 12 KiB, thousands of them.
    pub fn preload_all<'a>(&self, ranges: impl IntoIterator<Item = &'a [u8]>) {
        // The lock guards no data, so a reader that panicked left none bad.
        let _one = self.preloading.lock().unwrap_or_else(|e| e.into_inner());
        let mapped = |r: &&[u8]| self.shards.iter().any(|b| b.offset_of(r).is_some());
        let pieces = ranges.into_iter().filter(mapped);
        let pieces = pieces.flat_map(|range| range.chunks(PRELOAD_PIECE));
        let mut asked: [&[u8]; PRELOAD_AHEAD] = [&[]; PRELOAD_AHEAD];
        let mut turn = 0;
        for piece in pieces {
            self.read_in(std::mem::replace(&mut asked[turn], piece));
            self.ask_for(piece);
            turn = (turn + 1) % PRELOAD_AHEAD;
        }
        for i in 0..PRELOAD_AHEAD {
            self.read_in(asked[(turn + i) % PRELOAD_AHEAD]);
        }
    }

    /// Start reading a piece of [`Self::preload_all`]'s.
    fn ask_for(&self, piece: &[u8]) {
        #[cfg(unix)]
        for backing in &self.shards {
            if let (Backing::Mmap(m), Some(at)) = (backing, backing.offset_of(piece)) {
                return prefetch_range(m, at, piece.len());
            }
        }
        #[cfg(not(unix))]
        self.prefetch([piece]);
    }

    /// Wait until `piece` is in the file cache, and leave it there alone.
    fn read_in(&self, piece: &[u8]) {
        // One read a page: a step no larger than the smallest page touches
        // every page it crosses, and the last byte the page the steps end
        // short of.
        for at in (0..piece.len()).step_by(PRELOAD_STRIDE) {
            std::hint::black_box(piece[at]);
        }
        if let Some(last) = piece.last() {
            std::hint::black_box(*last);
        }
        self.release_range(piece);
    }
}
