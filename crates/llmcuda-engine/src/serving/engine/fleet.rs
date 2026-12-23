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
use crate::serving::router::RouterConfig;
use crate::serving::runtime::RuntimeError;
use crate::serving::worker::{DeviceId, ServingConfig, Worker, WorkerId};

/// Three workers, one router, one shared prefix cache.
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
    /// What the workers of each backend can resume from.
    ///
    /// Apart by backend: a snapshot is in the page-locked memory of the
    /// backend that took it, and in the layout of that backend's caches.
    pub(super) prefixes: Vec<(DeviceBackend, SharedPrefixes)>,
    /// Which of `prefixes` is each worker's.
    pub(super) group: Vec<usize>,
    pub(super) router: RouterConfig,
    /// What names each live sequence's blocks, extended as it generates.
    ///
    /// Keyed by worker as well as request, so a driver thread only ever
    /// touches its own rows; the lock is held for a map operation, never
    /// across a GPU step.
    pub(super) request_chains: Mutex<HashMap<(WorkerId, RequestId), SequenceChain>>,
    pub(super) request_refs: Mutex<HashMap<(WorkerId, RequestId), Vec<BlockHash>>>,
    /// Serializes the route-and-admit decision.
    ///
    /// Scoring reads every worker's load and then admits to the cheapest
    /// one, which is only correct if no other handler admits in between.
    /// One `Mutex<Engine>` used to provide that for free; per-worker locks
    /// do not, and concurrent scorers all see the same least-loaded card and
    /// all pile onto it. Measured with nine simultaneous 64K sessions on
    /// three cards: placements came out 4/2/3 rather than 3/3/3, and the
    /// fourth session on the oversubscribed card waited for a slot — a
    /// 150 s first token against 113 s for its neighbours, and 269 s on a
    /// worse split.
    ///
    /// This is held across scoring and admission only. It never covers a GPU
    /// step, so the driver loops never wait on it.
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
    /// Build an engine over `devices`, one worker per device.
    ///
    /// All workers of one backend share one prefix tree. They share nothing
    /// else.
    pub fn new(
        devices: &[DeviceId],
        cache: CacheConfig,
        sched: SchedulerConfig,
        attention_blocks_per_worker: u32,
        gdn_slots_per_worker: u32,
        router: RouterConfig,
    ) -> Self {
        let mut prefixes: Vec<(DeviceBackend, SharedPrefixes)> = Vec::with_capacity(1);
        let group = devices
            .iter()
            .map(|device| {
                let known = prefixes.iter().position(|(b, _)| *b == device.backend);
                known.unwrap_or_else(|| {
                    prefixes.push((
                        device.backend,
                        SharedPrefixes::new(
                            cache.attention_block_size(),
                            cache.gdn_retention_interval(),
                            attention_blocks_per_worker as usize,
                        ),
                    ));
                    prefixes.len() - 1
                })
            })
            .collect();
        let workers = devices
            .iter()
            .enumerate()
            .map(|(i, &device)| {
                Mutex::new(Worker::new(
                    WorkerId(i as u32),
                    device,
                    cache.clone(),
                    sched,
                    attention_blocks_per_worker,
                    gdn_slots_per_worker,
                ))
            })
            .collect();

        Self {
            workers,
            prefixes,
            group,
            router,
            request_chains: Mutex::new(HashMap::new()),
            request_refs: Mutex::new(HashMap::new()),
            placement: Mutex::new(()),
            block_size: cache.attention_block_size(),
            slot_reserve: gdn_slots_per_worker as usize,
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
        let outcomes: Vec<(WorkerId, Result<(), RuntimeError>)> = std::thread::scope(|scope| {
            let threads: Vec<_> = self
                .workers
                .iter()
                .map(|worker| {
                    let model = model.clone();
                    let serving = serving.clone();
                    scope.spawn(move || {
                        let mut worker = worker.lock();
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
            .field("router", &self.router)
            .finish()
    }
}
