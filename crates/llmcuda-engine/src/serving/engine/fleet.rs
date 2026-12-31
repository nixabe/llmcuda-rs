//! The engine: its workers, and what they share.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use llmcuda_cache::config::CacheConfig;
use llmcuda_cache::radix::{BlockHash, RadixTree};
use llmcuda_model::{DeviceBackend, ModelConfig};
use llmcuda_sched::config::SchedulerConfig;
use llmcuda_sched::request::RequestId;
use parking_lot::{Mutex, MutexGuard};

use crate::cache::prefix::SequenceChain;
use crate::cache::shared::SharedPrefixes;
use crate::image::recent::Recent;
use crate::serving::board::Board;
use crate::serving::runtime::RuntimeError;
use crate::serving::worker::{DeviceId, Devices, RecentRows, ServingConfig, Worker, WorkerId};

/// One worker of an engine, before it has its device, or the several that
/// share one copy of the model.
///
/// Cards differ in memory, so each worker has its own sizes; what a prefix
/// is named by, the block size, all of them share.
#[derive(Debug, Clone)]
pub struct WorkerPlan {
    pub devices: Devices,
    /// The card's product name. Workers of one backend and name, with as many
    /// cards, are taken to be as fast as each other.
    pub card: String,
    pub cache: CacheConfig,
    pub sched: SchedulerConfig,
    /// Attention blocks its sequences share: its context.
    pub attention_blocks: u32,
    /// Sequences it holds at once.
    pub gdn_slots: u32,
}

/// The workers, one router, and one shared prefix cache a backend.
pub struct Engine {
    /// One lock per worker, which is what lets the three of them run at
    /// their own pace.
    ///
    /// The engine used to be one `Mutex<Engine>` stepped by one driver
    /// thread that joined all three workers every step, so every card ran at
    /// the speed of the slowest. Measured on a decode beside two prefills on
    /// *other* cards: mean inter-token latency 12.1 ms → 146.0 ms, with 21 of
    /// 199 tokens absorbing 26.9 s of the 29.0 s the session took. The median
    /// was unchanged at 12.1 ms, which is why this went unnoticed for so
    /// long — the cost is entirely in the tail. See `docs/BENCHMARKS.md`.
    pub(super) workers: Vec<Mutex<Worker>>,
    /// How each worker stood after its last step, in their order.
    pub(super) boards: Vec<Arc<Board>>,
    /// Each worker's [`WorkerPlan::card`].
    pub(super) cards: Vec<String>,
    /// What the workers of each backend can resume from.
    ///
    /// Apart by backend: a snapshot is in the page-locked memory of the
    /// backend that took it, and in the layout of that backend's caches.
    pub(super) prefixes: Vec<(DeviceBackend, SharedPrefixes)>,
    /// Which of `prefixes` is each worker's.
    pub(super) group: Vec<usize>,
    /// The first worker on a card of the same kind, by worker.
    pub(super) alike: Vec<usize>,
    /// What names each live sequence's blocks, extended as it generates.
    ///
    /// Keyed by worker as well as request, so a driver thread only ever
    /// touches its own rows; the lock is held for a map operation, never
    /// across a GPU step.
    pub(super) request_chains: Mutex<HashMap<(WorkerId, RequestId), SequenceChain>>,
    pub(super) request_refs: Mutex<HashMap<(WorkerId, RequestId), Vec<BlockHash>>>,
    /// Serializes the routing decision.
    ///
    /// A decision reads every worker's board and then posts the request on
    /// the chosen one's, which is only right if no other handler decides in
    /// between: concurrent ones all see the same idle card and all pile onto
    /// it. Measured with nine simultaneous 64K sessions on three cards:
    /// placements came out 4/2/3 rather than 3/3/3, and the fourth session on
    /// the oversubscribed card waited for a slot — a 150 s first token
    /// against 113 s for its neighbours, and 269 s on a worse split.
    ///
    /// Held for the decision only, not for the admission that follows, which
    /// waits out the chosen card's step.
    pub(super) placement: Mutex<()>,
    pub(super) block_size: u32,
    /// Snapshot slots each worker must keep free for its own live sequences.
    ///
    /// One per concurrent sequence, which is exactly enough that every live
    /// sequence can take its next snapshot the moment it reaches a retention
    /// boundary. Below that, the shared cache is holding slots a live
    /// sequence is about to need.
    pub(super) slot_reserve: usize,
}

impl Engine {
    /// Build an engine over `devices`, one worker per device, all alike.
    pub fn new(
        devices: &[DeviceId],
        cache: CacheConfig,
        sched: SchedulerConfig,
        attention_blocks_per_worker: u32,
        gdn_slots_per_worker: u32,
    ) -> Self {
        let plan = |&device: &DeviceId| WorkerPlan {
            devices: device.into(),
            card: String::new(),
            cache: cache.clone(),
            sched,
            attention_blocks: attention_blocks_per_worker,
            gdn_slots: gdn_slots_per_worker,
        };
        Self::with_workers(devices.iter().map(plan).collect())
    }

    /// Build an engine of `plans`, a worker each.
    ///
    /// All workers of one backend share one prefix tree. They share nothing
    /// else.
    ///
    /// # Panics
    ///
    /// If there are none, or they differ in block size: a request's blocks
    /// are named once, for every worker.
    pub fn with_workers(plans: Vec<WorkerPlan>) -> Self {
        let block_size = plans[0].cache.attention_block_size();
        assert!(
            plans
                .iter()
                .all(|plan| plan.cache.attention_block_size() == block_size),
            "workers of one engine have one block size"
        );
        let slot_reserve = plans.iter().map(|plan| plan.gdn_slots).max().unwrap_or(0) as usize;
        let mut prefixes: Vec<(DeviceBackend, SharedPrefixes)> = Vec::with_capacity(1);
        let group = plans
            .iter()
            .map(|plan| {
                let backend = plan.devices.backend;
                let known = prefixes.iter().position(|(b, _)| *b == backend);
                known.unwrap_or_else(|| {
                    let deepest = plans
                        .iter()
                        .filter(|other| other.devices.backend == backend)
                        .map(|other| other.attention_blocks)
                        .max();
                    prefixes.push((
                        backend,
                        SharedPrefixes::new(
                            block_size,
                            plan.cache.gdn_retention_interval(),
                            deepest.unwrap_or(0) as usize,
                        ),
                    ));
                    prefixes.len() - 1
                })
            })
            .collect();
        let alike = plans
            .iter()
            .map(|plan| {
                let same = |other: &WorkerPlan| {
                    let shape = |of: &WorkerPlan| {
                        let devices = &of.devices;
                        (devices.backend, devices.count(), devices.split())
                    };
                    shape(other) == shape(plan) && other.card == plan.card
                };
                plans.iter().position(same).expect("itself at least")
            })
            .collect();
        let cards = plans.iter().map(|plan| plan.card.clone()).collect();
        let workers: Vec<Worker> = plans
            .into_iter()
            .enumerate()
            .map(|(i, plan)| {
                Worker::new(
                    WorkerId(i as u32),
                    plan.devices,
                    plan.cache,
                    plan.sched,
                    plan.attention_blocks,
                    plan.gdn_slots,
                )
            })
            .collect();

        Self {
            boards: workers.iter().map(|w| Arc::clone(w.board())).collect(),
            workers: workers.into_iter().map(Mutex::new).collect(),
            cards,
            prefixes,
            group,
            alike,
            request_chains: Mutex::new(HashMap::new()),
            request_refs: Mutex::new(HashMap::new()),
            placement: Mutex::new(()),
            block_size,
            slot_reserve,
        }
    }

    /// Number of workers.
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// The prefix tree `worker` shares with the others of its backend.
    ///
    /// # Panics
    ///
    /// If the engine has no such worker.
    pub fn prefix_tree(&self, worker: WorkerId) -> &Arc<RadixTree> {
        self.prefixes(worker).tree()
    }

    /// What `worker` can resume from.
    pub(super) fn prefixes(&self, worker: WorkerId) -> &SharedPrefixes {
        &self.prefixes[self.group[worker.0 as usize]].1
    }

    /// Lock one worker.
    ///
    /// Hold the guard for as short a span as the work allows: a driver
    /// thread takes it for a whole GPU step, so anything that blocks on it
    /// waits out that step.
    pub fn worker(&self, id: WorkerId) -> Option<MutexGuard<'_, Worker>> {
        self.workers.get(id.0 as usize).map(|worker| worker.lock())
    }

    /// Load one model replica on every worker's configured device.
    ///
    /// All of them at once. The devices are independent — separate contexts,
    /// separate arenas, separate PCIe paths — so loading them one after
    /// another simply multiplied startup by the worker count.
    ///
    /// The larger win is on the host side, and it is why this matters even
    /// though a single upload is not PCIe-bound: every worker reads the *same*
    /// mapped file. Serially, each read raced the page cache and lost whenever
    /// the model did not fit in what was left of it, so the file was pulled
    /// off disk once per worker. Concurrently, the first fault brings a page
    /// in and the others find it already there — one pass over the file
    /// instead of three, which on a slow disk is the whole startup.
    ///
    /// A failure is reported after every worker has finished rather than at
    /// the first error, because the scope must join them all regardless; the
    /// lowest-numbered failing worker is the one named.
    pub fn bind_devices(
        &self,
        model_path: &Path,
        model: ModelConfig,
        serving: ServingConfig,
    ) -> Result<(), (WorkerId, RuntimeError)> {
        let alike = vec![(model, serving); self.workers.len()];
        self.bind_each(model_path, alike)
    }

    /// [`Self::bind_devices`] with each worker's own settings, in the
    /// workers' order: backends differ in what they serve a model with.
    ///
    /// # Panics
    ///
    /// If there is not one for each worker.
    pub fn bind_each(
        &self,
        model_path: &Path,
        serving: Vec<(ModelConfig, ServingConfig)>,
    ) -> Result<(), (WorkerId, RuntimeError)> {
        assert_eq!(serving.len(), self.workers.len(), "one a worker");
        let rows = serving.iter().map(|(_, serving)| serving.image_row_bytes);
        let rows = RecentRows::new(Recent::new(rows.max().unwrap_or(0)));
        let rows = Arc::new(rows);
        let outcomes: Vec<(WorkerId, Result<(), RuntimeError>)> = std::thread::scope(|scope| {
            let threads: Vec<_> = self
                .workers
                .iter()
                .zip(serving)
                .map(|(worker, (model, serving))| {
                    let rows = Arc::clone(&rows);
                    scope.spawn(move || {
                        let mut worker = worker.lock();
                        worker.share_image_rows(rows);
                        let id = worker.id();
                        (id, worker.bind_device(model_path, model, serving))
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| thread.join().expect("a worker bind thread panicked"))
                .collect()
        });
        for (id, outcome) in outcomes {
            outcome.map_err(|error| (id, error))?;
        }
        Ok(())
    }

    /// Cancel a live request and release its scheduler, runtime, and cache
    /// bookkeeping regardless of whether it is waiting or running.
    pub fn cancel(&self, request: RequestId) -> bool {
        let Some(worker) = self.workers.iter().find_map(|worker| {
            let worker = worker.lock();
            (worker.scheduler().is_waiting(request) || worker.scheduler().is_running(request))
                .then_some(worker.id())
        }) else {
            return false;
        };
        self.request_chains.lock().remove(&(worker, request));
        if let Some(hashes) = self.request_refs.lock().remove(&(worker, request)) {
            self.prefixes(worker).tree().decr_ref_chain(&hashes);
        }
        self.worker(worker)
            .is_some_and(|mut worker| worker.cancel(request))
    }
}

impl core::fmt::Debug for Engine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let total = |count: fn(&SharedPrefixes) -> usize| -> usize {
            self.prefixes.iter().map(|(_, p)| count(p)).sum()
        };
        f.debug_struct("Engine")
            .field("workers", &self.workers.len())
            .field("prefix_tree_nodes", &total(|p| p.tree().len()))
            .field("shared_snapshots", &total(SharedPrefixes::snapshot_count))
            .finish()
    }
}
