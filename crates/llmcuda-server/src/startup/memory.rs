//! How much host memory the prefix cache may take.

use llmcuda_engine::{DEFAULT_SNAPSHOT_SLOTS_PER_WORKER, SnapshotArenaSize};
use llmcuda_server::size;
use tracing::{info, warn};

/// Fraction of the host's *available* memory the prefix cache may claim when
/// no `--cache-ram` is given: a quarter. The arena is page-locked, so it does
/// not page out, and the weights still need the page cache — pinning too much
/// squeezes the model file out of it and turns every restart into a cold read.
const DEFAULT_CACHE_RAM_SHARE: u64 = 4;

/// `MemAvailable` from `/proc/meminfo`, in bytes.
///
/// Deliberately `MemAvailable` rather than `MemFree`: the page cache holding
/// the weights is reclaimable and should not read as unavailable, while the
/// arena that would displace it should not read as free.
#[cfg(not(windows))]
pub(crate) fn host_available_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    meminfo.lines().find_map(|line| {
        let rest = line.strip_prefix("MemAvailable:")?;
        let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
        Some(kib * 1024)
    })
}

/// Available physical memory from `GlobalMemoryStatusEx`, in bytes.
///
/// Windows' counterpart of `MemAvailable`: free pages plus the standby list,
/// which is where the page cache holding the weights lives.
#[cfg(windows)]
pub(crate) fn host_available_bytes() -> Option<u64> {
    /// `MEMORYSTATUSEX`.
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatus {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatus) -> i32;
    }
    let mut status = MemoryStatus {
        length: size_of::<MemoryStatus>() as u32,
        ..MemoryStatus::default()
    };
    // SAFETY: `status` is a `MEMORYSTATUSEX` with `dwLength` set, which is
    // all the call requires; it writes only within that struct.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) } != 0;
    ok.then_some(status.avail_phys)
}

/// The arena when no `--cache-ram` is given: full coverage, bounded by a
/// share of what the host can spare, and never fewer bytes than
/// [`DEFAULT_SNAPSHOT_SLOTS_PER_WORKER`] pairs of an interval and a state per
/// worker — which is also what it gets when the host's memory cannot be read.
///
/// The floor is a byte count split as an explicit budget is, not 24 of each.
/// One state per interval is right where a state is the smaller half (a
/// `qwen35moe` state is 62.8 MiB against a 40 MiB interval), but an
/// `inkling2_loop` state is 195.7 MiB against 64: 24 of each spent three
/// quarters of the floor on states one slot never uses and covered 49,152
/// positions, where the same bytes split eight states to the rest cover
/// about 147,000. For three slots of `qwen35moe` the two are identical.
pub(crate) fn default_arena(
    available: Option<u64>,
    workers: u64,
    sequences: usize,
    bytes_per_interval: usize,
    bytes_per_state: usize,
    full_coverage: SnapshotArenaSize,
) -> SnapshotArenaSize {
    let floor = SnapshotArenaSize::dense(DEFAULT_SNAPSHOT_SLOTS_PER_WORKER)
        .bytes(bytes_per_interval, bytes_per_state)
        * workers;
    let budget = available.map_or(floor, |bytes| (bytes / DEFAULT_CACHE_RAM_SHARE).max(floor));
    SnapshotArenaSize::for_budget(
        budget / workers,
        sequences,
        bytes_per_interval,
        bytes_per_state,
    )
    .at_most(full_coverage)
}

/// How many checkpoints of its sequences' state a worker keeps in host memory: what `--cache-ram` buys at `bytes_each`, or without
/// one a share of what the host can spare, and never more than `full`, one
/// for every retention boundary of every slot.
pub(crate) fn checkpoints_for(
    cache_ram: Option<u64>,
    available: Option<u64>,
    workers: u64,
    bytes_each: usize,
    full: usize,
) -> usize {
    let budget = match cache_ram {
        Some(size::FULL_COVERAGE) => return full,
        Some(budget) => budget,
        None => available.map_or(0, |bytes| bytes / DEFAULT_CACHE_RAM_SHARE),
    };
    let bought = budget / workers.max(1) / (bytes_each.max(1) as u64);
    full.min(usize::try_from(bought).unwrap_or(usize::MAX))
}

/// The preflight's account of prefix reuse from checkpoints: what the budget
/// bought, and how far apart that leaves the places a request can resume.
pub(crate) fn report_checkpoints(
    checkpoints: usize,
    sequences: usize,
    workers: u64,
    bytes_each: usize,
    per_slot_context: usize,
    retention_interval: usize,
) {
    let mib = bytes_each as f64 / (1024.0 * 1024.0);
    info!(
        "
cache ram        {:.2} GiB — per worker, {} checkpoints of a sequence's recurrent state at {:.2} MiB",
        size::gib(checkpoints as u64 * bytes_each as u64 * workers),
        checkpoints,
        mib,
    );
    if checkpoints == 0 {
        warn!("                 no checkpoints kept — every request prefills its whole prompt");
        return;
    }
    info!(
        "                 a sequence that ends stays on the device, and a request that begins as it did resumes at its last checkpoint"
    );
    let per_slot = (checkpoints / sequences.max(1)).max(1);
    let boundaries = per_slot_context.div_ceil(retention_interval.max(1));
    if per_slot >= boundaries {
        info!(
            "                 one every {} tokens, at any depth of a slot's {}",
            retention_interval, per_slot_context,
        );
    } else {
        // A sequence that outgrows its checkpoints keeps its newest and
        // thins the rest to twice their spacing, as often as it must.
        warn!(
            "                 {} a slot for the {} boundaries of its {} tokens — one every {} tokens to a depth of {}, further apart beyond it; the newest is always kept",
            per_slot,
            boundaries,
            per_slot_context,
            retention_interval,
            per_slot * retention_interval,
        );
    }
}
