//! The worker's host side: its pools, its scheduler, its device's thread.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use llmcuda_cache::config::{CacheConfig, CapacityReport};
use llmcuda_cache::pool::{BlockId, BlockPool};
use llmcuda_grammar::ToolConstraint;
use llmcuda_model::ModelConfig;
use llmcuda_sched::config::SchedulerConfig;
use llmcuda_sched::ngram::NgramConfig;
use llmcuda_sched::ngram_map::{NgramMapConfig, NgramSimpleConfig};
use llmcuda_sched::ngram_mod::NgramModConfig;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use llmcuda_sched::scheduler::Scheduler;
use llmcuda_sched::spec::SelfSpecConfig;
use smallvec::SmallVec;

use super::config::{Devices, ServingConfig, Speculation, WorkerId};
use super::images::{Encoding, RecentRows};
use crate::cache::snapshots::SnapshotSlots;
use crate::image::recent::Recent;
use crate::sampling::SamplingParams;
use crate::serving::DeviceRuntimeHandle;
use crate::serving::board::Board;
use crate::serving::runtime::{RuntimeConfig, RuntimeError};

/// One worker's host-side state.
pub struct Worker {
    pub(super) id: WorkerId,
    pub(super) devices: Devices,
    pub(super) cache: CacheConfig,
    /// Attention KV blocks — the group that grows with sequence position.
    pub(super) attention_pool: BlockPool,
    /// Gated DeltaNet state slots — fixed size per sequence, never padded to
    /// the attention page size. See `docs/CACHE.md`.
    pub(super) gdn_pool: BlockPool,
    pub(super) scheduler: Scheduler,
    pub(super) runtime: Option<DeviceRuntimeHandle>,
    pub(super) batch_scratch: BatchDescription,
    pub(super) pending: HashMap<RequestId, PendingSequence>,
    pub(super) reservations: Vec<CacheReservation>,
    pub(super) vocab: Option<u32>,
    /// Where it leaves how it stands, for the router.
    pub(super) board: Arc<Board>,
    /// A run of steps that carry prompt and decode nothing: when it began,
    /// with the device idle, and the prompt tokens so far.
    pub(super) prompt_run: Option<(Instant, u32)>,
    /// Requests the runtime would not take in the step in progress. Here and
    /// not in the step, for one that fails after it has let go of them.
    pub(super) refused: SmallVec<[(RequestId, RuntimeError); 1]>,
    /// The rows of images lately encoded, the engine's.
    pub(super) image_rows: Arc<RecentRows>,
}

pub(super) struct CacheReservation {
    pub(super) request: Option<RequestId>,
    pub(super) attention: Vec<BlockId>,
    pub(super) gdn: Option<BlockId>,
}

pub(super) struct PendingSequence {
    pub(super) request: NewRequest,
    pub(super) prompt: Vec<i32>,
    pub(super) images: Vec<crate::image::SequenceImage>,
    /// The snapshot to resume from, its recurrent state held until this
    /// sequence has restored it or is dropped without doing so.
    pub(super) snapshot: Option<crate::cache::snapshots::ResumeHold>,
    pub(super) sampling: SamplingParams,
    pub(super) constraint: Option<Box<ToolConstraint>>,
    pub(super) decision: Option<crate::serving::decision::DecisionSpans>,
    pub(super) encoding: Encoding,
}

impl Worker {
    /// Build a worker's host-side state.
    ///
    /// The two pools are constructed with their own natural page sizes, taken
    /// from `cache`. They are deliberately not derived from one another.
    pub fn new(
        id: WorkerId,
        devices: impl Into<Devices>,
        cache: CacheConfig,
        sched: SchedulerConfig,
        attention_blocks: u32,
        gdn_slots: u32,
    ) -> Self {
        let devices = devices.into();
        let attention_pool =
            BlockPool::new("attention", cache.attention_page_bytes(), attention_blocks);
        let gdn_pool = BlockPool::new("gdn", cache.gdn_page_bytes(), gdn_slots);
        let scheduler = Scheduler::new(sched, attention_blocks);

        let width = scheduler.config().max_concurrent_decodes() as usize;
        let reservations = (0..width)
            .map(|_| CacheReservation {
                request: None,
                attention: Vec::with_capacity(attention_blocks as usize),
                gdn: None,
            })
            .collect();
        let board = Arc::new(Board::new(id, devices.clone(), &scheduler));
        Self {
            board,
            prompt_run: None,
            refused: SmallVec::new(),
            image_rows: Arc::new(RecentRows::new(Recent::new(0))),
            id,
            devices,
            cache,
            attention_pool,
            gdn_pool,
            scheduler,
            runtime: None,
            batch_scratch: BatchDescription::with_capacity(width, width),
            pending: HashMap::new(),
            reservations,
            vocab: None,
        }
    }

    /// This worker's identifier.
    pub fn id(&self) -> WorkerId {
        self.id
    }

    /// The cache geometry this worker was built with.
    pub fn cache_config(&self) -> &CacheConfig {
        &self.cache
    }

    /// Free and total capacity, reported per group.
    ///
    /// Deliberately two independent figures. Summing attention blocks and GDN
    /// slots into one "capacity" number is the mistake `docs/CACHE.md`
    /// rule 1 exists to prevent.
    pub fn capacity(&self) -> CapacityReport {
        CapacityReport {
            attention_free_blocks: self.attention_pool.free_count(),
            attention_total_blocks: self.attention_pool.total(),
            attention_block_size: self.cache.attention_block_size(),
            gdn_free_slots: self.gdn_pool.free_count(),
            gdn_total_slots: self.gdn_pool.total(),
            gdn_bytes_per_slot: self.cache.gdn_page_bytes(),
        }
    }

    /// Fraction of the attention block pool in use, in `[0, 1]`.
    ///
    /// Counted from the attention group alone, because only it grows with
    /// sequence position. The GDN group is a fixed per-slot cost and mixing
    /// it in would make utilization mean nothing.
    pub fn kv_utilization(&self) -> f64 {
        let total = self.attention_pool.total();
        if total == 0 {
            return 1.0;
        }
        let used = total - self.attention_pool.free_count();
        f64::from(used) / f64::from(total)
    }

    /// Where this worker leaves how it stands.
    pub(crate) fn board(&self) -> &Arc<Board> {
        &self.board
    }

    /// Leave how it stands now.
    pub(super) fn post(&self) {
        self.board.post(&self.scheduler);
    }

    /// Create the CUDA half of this worker and prebuild every decode width.
    pub fn bind_device(
        &mut self,
        model_path: &Path,
        model: ModelConfig,
        serving: ServingConfig,
    ) -> Result<(), RuntimeError> {
        self.bind_device_inner(model_path, model, serving, true)
    }

    /// Bind the real scheduler/runtime path while leaving EOS as an ordinary
    /// token, so a fixed-width throughput benchmark cannot silently shrink.
    pub fn bind_device_for_benchmark(
        &mut self,
        model_path: &Path,
        model: ModelConfig,
        serving: ServingConfig,
    ) -> Result<(), RuntimeError> {
        self.bind_device_inner(model_path, model, serving, false)
    }

    fn bind_device_inner(
        &mut self,
        model_path: &Path,
        model: ModelConfig,
        serving: ServingConfig,
        stop_on_eos: bool,
    ) -> Result<(), RuntimeError> {
        let max_batch = self.scheduler.config().max_concurrent_decodes() as usize;
        let drafts = self.scheduler.config().draft_tokens_per_step() as usize;
        let history_capacity =
            (self.attention_pool.total() * self.cache.attention_block_size()) as usize;
        // The self-speculative drafters' draft caps (`ngram`'s window,
        // `ngram-simple`/`ngram-map-*`'s `size_m`, `ngram-mod`'s `n_max`)
        // are the scheduler's draft count: the scheduler charges those
        // tokens against its step budget, and a second copy here could
        // disagree.
        let spec = match serving.speculation {
            _ if drafts == 0 => None,
            Speculation::None | Speculation::Mtp | Speculation::DFlash => None,
            Speculation::Ngram { min, max } => Some(SelfSpecConfig::Ngram(
                NgramConfig::new(min, max, drafts, history_capacity)
                    .map_err(RuntimeError::Speculation)?,
            )),
            Speculation::NgramSimple { size_n } => Some(SelfSpecConfig::Simple(
                NgramSimpleConfig::new(size_n, drafts, history_capacity)
                    .map_err(RuntimeError::Speculation)?,
            )),
            Speculation::NgramMod { n_match, n_min } => Some(SelfSpecConfig::Mod(
                NgramModConfig::new(n_match, n_min, drafts, history_capacity)
                    .map_err(RuntimeError::Speculation)?,
            )),
            Speculation::NgramMapK { size_n, min_hits } => Some(SelfSpecConfig::Map(
                NgramMapConfig::new(size_n, drafts, true, min_hits, history_capacity)
                    .map_err(RuntimeError::Speculation)?,
            )),
            Speculation::NgramMapK4v { size_n, min_hits } => Some(SelfSpecConfig::Map(
                NgramMapConfig::new(size_n, drafts, false, min_hits, history_capacity)
                    .map_err(RuntimeError::Speculation)?,
            )),
        };
        let mtp_drafts = match serving.speculation {
            Speculation::Mtp => drafts,
            _ => 0,
        };
        let mtp_gguf = match serving.speculation {
            Speculation::Mtp => serving.dflash_gguf.clone(),
            _ => None,
        };
        let dflash = match serving.speculation {
            Speculation::DFlash if drafts > 0 => Some(crate::serving::runtime::DFlashServing {
                gguf: serving.dflash_gguf.clone().ok_or_else(|| {
                    RuntimeError::Schema(
                        "--spec-type dflash needs a drafter GGUF (dflash_gguf)".into(),
                    )
                })?,
                drafts,
                batched: serving.dflash_batched,
            }),
            _ => None,
        };
        let vocab = model.vocab_size;
        self.runtime = Some(DeviceRuntimeHandle::spawn(
            model_path.to_path_buf(),
            model,
            RuntimeConfig {
                devices: self.devices.clone(),
                prefill_chunk: serving.prefill_chunk,
                max_batch,
                spec,
                mtp_drafts,
                mtp_gguf,
                dflash,
                draft_n_min: serving.draft_n_min,
                draft_p_min: serving.draft_p_min,
                retention_interval: self.cache.gdn_retention_interval() as usize,
                snapshot_slots: serving.snapshot_slots,
                vram_checkpoints: serving.vram_checkpoints,
                sequence_ceiling: self.scheduler.per_slot_token_ceiling() as usize,
                stop_on_eos,
                mmproj: serving.mmproj.clone(),
                engram_table: serving.engram_table.clone(),
                host_expert_layers: serving.host_expert_layers,
                host_expert_cache: serving.host_expert_cache,
                max_image_patches: serving.max_image_patches,
                vision_cards: serving.vision_cards,
                decision_max_positions: serving.decision_max_positions,
            },
        )?);
        if let Some(kept) = self
            .runtime
            .as_ref()
            .and_then(DeviceRuntimeHandle::kept_here)
        {
            self.board.set_kept_here(Arc::clone(kept));
        }
        self.vocab = Some(vocab);
        Ok(())
    }

    pub fn is_device_bound(&self) -> bool {
        self.runtime.is_some()
    }

    /// How much room this worker's pinned snapshot arena has left, or `None`
    /// for a host-only worker, which has no arena to run out of.
    pub fn snapshot_slots(&self) -> Option<&SnapshotSlots> {
        self.runtime
            .as_ref()
            .map(DeviceRuntimeHandle::snapshot_slots)
    }

    /// Read-only access to the scheduler.
    pub fn scheduler(&self) -> &Scheduler {
        &self.scheduler
    }
}

impl core::fmt::Debug for Worker {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Worker")
            .field("id", &self.id)
            .field("devices", &self.devices)
            .field("kv_utilization", &self.kv_utilization())
            .field("waiting", &self.scheduler.waiting_len())
            .field("running", &self.scheduler.running_len())
            .field("device_bound", &self.is_device_bound())
            .finish()
    }
}
