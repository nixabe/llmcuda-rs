//! How much host memory the prefix cache may take.

use llmcuda_engine::{
    DEFAULT_SNAPSHOT_SLOTS_PER_WORKER, SnapshotArenaSize, snapshot_bytes_per_interval,
    snapshot_bytes_per_state,
};
use llmcuda_model::PrefixReuse;
use llmcuda_server::cli::Args;
use llmcuda_server::size;
use tracing::{info, warn};

use super::preflight::Served;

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

/// The preflight's account of prefix reuse from checkpoints, `on_card` and
/// `in_host`: what the budget of host memory bought, and how far apart all of
/// them leave the places a request can resume.
pub(crate) fn report_checkpoints(
    (on_card, in_host): (usize, usize),
    sequences: usize,
    workers: u64,
    bytes_each: usize,
    per_slot_context: usize,
    retention_interval: usize,
) {
    let mib = bytes_each as f64 / (1024.0 * 1024.0);
    let checkpoints = on_card + in_host;
    info!(
        "
cache ram        {:.2} GiB — per worker, {} checkpoints of a sequence's recurrent state at {:.2} MiB",
        size::gib(in_host as u64 * bytes_each as u64 * workers),
        in_host,
        mib,
    );
    if on_card > 0 {
        info!("                 beside the {on_card} on the card, which are used first");
    }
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

/// The prefix cache's arena of one of `workers`, with `total_context`
/// positions, from `--cache-ram` or what the host can spare, beside `on_card`
/// checkpoints in the card's memory, for a model that keeps those, each of
/// `checkpoint` bytes. With `report`, the preflight's account of it.
pub(crate) fn prefix_arena(
    args: &Args,
    served: &Served,
    total_context: u32,
    retention_interval: usize,
    workers: usize,
    (on_card, checkpoint): (usize, usize),
    report: bool,
) -> SnapshotArenaSize {
    let decisions = served.features.decisions;
    // Sized before anything is allocated, so the preflight can say what the
    // budget actually bought — a slot count is the quantity that matters and
    // a byte figure is what was asked for.
    let bytes_per_interval = snapshot_bytes_per_interval(&served.model, retention_interval);
    let bytes_per_state = snapshot_bytes_per_state(&served.model);
    let workers = workers.max(1) as u64;
    let sequences = args.slots_per_worker as usize;

    // What "the cache always hits" actually costs. A snapshot's attention
    // rows cover one retention interval, so a slot serving
    // `per_slot_context` tokens needs that many intervals to be restorable
    // everywhere in its context, and a worker needs that for every slot it
    // serves. Recurrent states are needed only where a request resumes — a
    // handful per sequence, whatever the depth — so they are counted apart
    // (`SnapshotArenaSize`): at 65.9 MiB against an interval's 40, one per
    // interval would be most of what full coverage costs.
    //
    // Below this the arena does not degrade gracefully: `reclaim_for` yields
    // rather than publish when slots are scarce, so a worker that cannot hold
    // its sessions' retention points publishes *nothing* and every turn
    // re-prefills from zero. Measured with three growing conversations on one
    // card: 24 slots gave 0% prefix reuse on every request and 319 s of wall
    // clock; 119 slots gave 73-86% and 133 s.
    let per_slot_context = (total_context / args.slots_per_worker.max(1)) as usize;
    let full_coverage = SnapshotArenaSize::covering(
        sequences * per_slot_context.div_ceil(retention_interval.max(1)),
        sequences,
    );
    let for_budget = |bytes: u64| {
        SnapshotArenaSize::for_budget(
            bytes / workers,
            sequences,
            bytes_per_interval,
            bytes_per_state,
        )
        .at_most(full_coverage)
    };

    let arena = match args.cache_ram {
        // A decision model scores a prompt and is done, and its requests never
        // resume from a prefix (a restored prefix has no final hidden states
        // for the head to read), so an arena would pin host RAM nothing reads.
        _ if served.features.reuse == PrefixReuse::None => SnapshotArenaSize::NONE,
        // Such a model publishes no snapshots: it keeps its sequences on the
        // device and checkpoints of what their caches do not hold here,
        // which is all the arena's states are to it.
        _ if served.features.reuse == PrefixReuse::Checkpoints => SnapshotArenaSize {
            intervals: 0,
            // Those the card has room for are there, in its VRAM budget. The
            // rest are here if host memory was asked for as well.
            states: if on_card > 0 && args.cache_ram.is_none() {
                0
            } else {
                let boundaries = sequences * per_slot_context.div_ceil(retention_interval.max(1));
                checkpoints_for(
                    args.cache_ram,
                    host_available_bytes(),
                    workers,
                    checkpoint,
                    boundaries.saturating_sub(on_card),
                )
            },
        },
        Some(size::FULL_COVERAGE) => full_coverage,
        Some(budget) => for_budget(budget),
        // Default to full coverage, bounded by a share of what the host can
        // spare. A fixed 24 covers only 16K per slot, which is under a single
        // agent turn at this context; scaling with the configuration is what
        // makes the shipped `-c 405504 -s 3` work rather than silently miss.
        None => default_arena(
            host_available_bytes(),
            workers,
            sequences,
            bytes_per_interval,
            bytes_per_state,
            full_coverage,
        ),
    };
    if !report {
        return arena;
    }
    if served.features.reuse == PrefixReuse::Checkpoints {
        report_checkpoints(
            (on_card, arena.states),
            sequences,
            workers,
            checkpoint,
            per_slot_context,
            retention_interval,
        );
    } else {
        let cache_ram = arena.bytes(bytes_per_interval, bytes_per_state) * workers;
        info!(
            "\ncache ram        {:.2} GiB pinned — per worker, {} intervals at {:.2} MiB and {} recurrent states at {:.2} MiB",
            size::gib(cache_ram),
            arena.intervals,
            bytes_per_interval as f64 / (1024.0 * 1024.0),
            arena.states,
            bytes_per_state as f64 / (1024.0 * 1024.0),
        );
        // Coverage is the number that predicts whether a conversation keeps
        // hitting: a slot can restore anywhere inside this many tokens, and
        // re-prefills from zero beyond it.
        let coverage_per_slot = arena.intervals / sequences.max(1) * retention_interval;
        info!(
            "                 {} tokens of restore coverage per slot, of {} served ({:.0}% of the context)",
            coverage_per_slot,
            per_slot_context,
            100.0 * coverage_per_slot as f64 / per_slot_context.max(1) as f64,
        );
        if decisions {
            info!("                 none kept — a decision model scores each prompt whole");
            if args.cache_ram.is_some() {
                warn!("                 --cache-ram is ignored for a decision model");
            }
        } else if arena.intervals == 0 {
            warn!("                 no snapshots retained — prefix sharing is off");
        } else if arena.intervals < full_coverage.intervals {
            warn!(
                "                 below full coverage — a conversation deeper than {} tokens re-prefills from zero on every turn",
                coverage_per_slot
            );
            warn!(
                "                 `--cache-ram full` would take {} intervals and {} states per worker ({:.2} GiB total)",
                full_coverage.intervals,
                full_coverage.states,
                size::gib(full_coverage.bytes(bytes_per_interval, bytes_per_state) * workers),
            );
        }
        if !decisions && arena.intervals.min(arena.states) < sequences {
            // The engine keeps one slot per concurrent sequence free before it
            // will publish anything, so below that line it publishes nothing at
            // all — and whichever sequence loses the race for the remaining slots
            // stops retaining for the rest of its life.
            warn!(
                "                 fewer snapshots than the {} concurrent sequences per worker — \
                 nothing will be shared, and retention will switch off for whichever sequence \
                 loses the race",
                args.slots_per_worker
            );
        }
    }
    arena
}
