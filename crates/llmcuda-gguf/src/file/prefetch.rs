//! Asking the OS to read ranges of a mapping before they are touched.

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
