//! The runtime, and loading a model onto its device.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_gguf::{GgufFile, LockWhen};
use llmcuda_model::{EngramMapping, EngramStore, ModelConfig};
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::device::{Context, Device, Stream};
use super::super::tower::Tower;
use super::super::{
    Dflash2, Dflash2Context, EngramPlacement, GROUP_MIN_ROWS, MAX_BATCHED_DECODES, Qwen4Checkpoint,
    Qwen4Model, Qwen4Pass, Qwen4State, SERVING_GROUP_PASSES, SERVING_PASS_ROWS, serving_widths,
};
use super::sequence::Sequence;
use crate::cache::buffer::Home;
use crate::cache::residents::{Residents, Retention};
use crate::cache::snapshots::{SnapshotArena, SnapshotArenaSize};
use crate::sampling::HostRow;
use crate::sampling::picker::end_tokens;
use crate::serving::runtime::{RuntimeConfig, RuntimeError};

/// Most positions one prefill piece holds, a group's included: inline room
/// for a piece's tokens, copied out of the sequence for the pass.
pub(super) const PIECE_ROWS: usize = SERVING_PASS_ROWS * SERVING_GROUP_PASSES;

/// The rows of the widest window of a whole pass, of at most `most`: the
/// widest of `passes` that fits. A forward's pass widths are its own
/// ([`serving_widths`]), and the narrowest is one row.
pub(super) fn window_rows(passes: &[(usize, Qwen4Pass)], most: usize) -> usize {
    passes
        .iter()
        .map(|&(rows, _)| rows)
        .filter(|&rows| rows <= most)
        .max()
        .unwrap_or(1)
}

/// One card's `qwen4exp` model, prebuilt passes and live sequences.
pub(crate) struct Qwen4ExpRuntime {
    pub(super) ctx: Arc<Context>,
    pub(super) stream: Arc<Stream>,
    /// The vision tower, with `--mmproj`.
    pub(super) tower: Option<Tower>,
    pub(super) model: Qwen4Model,
    /// Prefill passes, widest first, at the widths the forward names
    /// ([`serving_widths`]), down to one, which is also the decode step.
    pub(super) passes: Vec<(usize, Qwen4Pass)>,
    /// Decode passes for two sequences, three, and so on up to the batch
    /// width, each with a head over its rows. One sequence steps through the
    /// one-row prefill pass.
    pub(super) batches: Vec<Qwen4Pass>,
    pub(super) sequences: HashMap<RequestId, Sequence>,
    /// A row of logits for a sampled or constrained sequence's choice.
    pub(super) host_logits: HostRow<Device>,
    pub(super) scratch: Vec<(f32, u32)>,
    /// One pass's tokens, widened for the forward.
    pub(super) pass_tokens: Vec<u32>,
    pub(super) eos: SmallVec<[i32; 2]>,
    pub(super) vocab: u32,
    /// Where snapshots of its sequences go for any card to resume, if the
    /// arena was given intervals to hold their caches' rows.
    pub(super) arena: SnapshotArena,
    /// Tokens between a sequence's snapshots; zero takes none.
    pub(super) retention_interval: usize,
    /// Ended sequences a request may resume, and their checkpoints.
    pub(super) residents: Residents<Qwen4State, Dflash2Context>,
    /// Tokens the MTP block drafts a decode step, none without it.
    pub(super) drafts: usize,
    /// Fewest drafts worth a window, and the least probability the block
    /// gives a draft it goes on from.
    pub(super) draft_n_min: usize,
    pub(super) draft_p_min: f32,
    /// A DFlash2 drafter in place of the MTP block, the tokens it drafts a
    /// step, and where a block's drafts are left.
    pub(super) dflash: Option<Dflash2>,
    pub(super) dflash_drafts: usize,
    pub(super) draft_tokens: Vec<i32>,
}

impl Qwen4ExpRuntime {
    pub(crate) fn load(
        model_path: &Path,
        mut config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let device_ordinal = runtime.devices.first().ordinal;
        let refuse = |what: &str| {
            RuntimeError::Model(
                llmcuda_model::qwen4::ARCHITECTURE,
                format!("qwen4exp does not serve {what}"),
            )
        };
        if runtime.prefill_chunk == 0 {
            return Err(RuntimeError::ZeroPrefillChunk);
        }
        if runtime.max_batch == 0 {
            return Err(RuntimeError::ZeroBatchWidth);
        }
        if runtime.spec.is_some() {
            return Err(refuse(
                "the n-gram drafter; its MTP block and a DFlash2 drafter draft for it",
            ));
        }
        if runtime.dflash.is_some() && runtime.mtp_drafts > 0 {
            return Err(refuse("two drafters at once"));
        }
        if runtime.mmproj.is_some() && !Qwen4Model::SERVES_IMAGES {
            return Err(refuse("images in this build"));
        }
        let Some(q4) = config.get::<llmcuda_model::Qwen4Config>() else {
            return Err(refuse("a model that is not qwen4exp"));
        };
        let store = q4.engram_store;
        let placement = match store {
            EngramStore::Device => EngramPlacement::Device,
            EngramStore::Host => EngramPlacement::Host,
            EngramStore::Mapped(_) => EngramPlacement::Mapped,
        };

        if let Some(q4) = config.get_mut::<llmcuda_model::Qwen4Config>() {
            q4.mtp_loaded = runtime.mtp_drafts > 0;
        }

        let ctx = Device::open(device_ordinal)?;
        let stream = Device::default_stream(&ctx);
        let used = || -> Result<u64, RuntimeError> {
            let (free, total) = super::super::device::memory_info(&ctx)?;
            Ok(total - free)
        };
        let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        let at_start = used()?;
        let file = Arc::new(GgufFile::open(model_path)?);
        let table = match &runtime.engram_table {
            Some(path) => Some(Arc::new(GgufFile::open(path)?)),
            None => None,
        };
        let mut model = Qwen4Model::load_serving(
            &ctx,
            &stream,
            &file,
            placement,
            table.as_ref(),
            runtime.host_expert_layers,
            runtime.mtp_drafts > 0,
        )?;
        model.cache_host_experts(&stream, runtime.host_expert_cache)?;
        if let EngramStore::Mapped(mapping) = store
            && mapping != EngramMapping::default()
        {
            let started = std::time::Instant::now();
            let read = if mapping.preload {
                model.preload_engram()
            } else {
                0
            };
            if mapping.lock {
                model.lock_engram(match mapping.preload {
                    true => LockWhen::Now,
                    false => LockWhen::AsRead,
                })?;
            }
            tracing::info!(
                "device {device_ordinal} qwen4exp: n-gram table {}: {:.2} GiB in {:.1} s",
                mapping.describe(),
                read as f64 / (1u64 << 30) as f64,
                started.elapsed().as_secs_f64(),
            );
        }
        model.set_kv_cache(config.kv_cache)?;
        let widest = runtime.prefill_chunk.min(SERVING_PASS_ROWS);
        // Before the passes: their scratch holds the rows it reads.
        let dflash = match &runtime.dflash {
            Some(serving) if serving.drafts > 0 => {
                let before = used()?;
                let drafter = Arc::new(GgufFile::open(&serving.gguf)?);
                let dflash = Dflash2::load(&ctx, &stream, &drafter, &mut model, widest)?;
                Device::synchronize(&stream)?;
                tracing::info!(
                    "device {device_ordinal} qwen4exp DFlash2 drafter: up to {} tokens a step, \
                     weights {:.0} MiB ({:.0} MiB by the device's count), {:.1} MiB of context \
                     a sequence",
                    serving.drafts.min(dflash.max_drafts()),
                    mib(dflash.weight_bytes() as u64),
                    mib(used()?.saturating_sub(before)),
                    mib(dflash.context_bytes()),
                );
                Some(dflash)
            }
            _ => None,
        };
        let dflash_drafts = match (&dflash, &runtime.dflash) {
            (Some(dflash), Some(serving)) => serving.drafts.min(dflash.max_drafts()),
            _ => 0,
        };
        let after_weights = used()?;

        // The prefill passes the forward runs a grant through, widest first;
        // the narrowest is one row, which is also the decode step.
        let mut passes = Vec::new();
        for width in serving_widths(widest) {
            passes.push((width, Qwen4Pass::new(&ctx, &stream, &model, width)?));
        }
        if SERVING_GROUP_PASSES > 1 && passes[0].0 >= GROUP_MIN_ROWS {
            passes[0]
                .1
                .reserve_group(&stream, &model, SERVING_GROUP_PASSES)?;
        }
        // A draft window is one pass, the token and its drafts: a count of
        // drafts that no prefill width holds gets a pass of its own, so that
        // `--spec-draft-n-max 2` is a window of three rows and not of two.
        let window = runtime.mtp_drafts.max(dflash_drafts) + 1;
        if window > 1
            && window < passes[0].0
            && let Some(at) = passes.iter().position(|&(rows, _)| rows < window)
            && passes[at - 1].0 != window
        {
            passes.insert(at, (window, Qwen4Pass::new(&ctx, &stream, &model, window)?));
        }
        // A draft window's head over every row, made here rather than at a
        // sequence's first window.
        if model.has_mtp() || dflash.is_some() {
            let most = window_rows(&passes, runtime.mtp_drafts.max(dflash_drafts) + 1);
            for (rows, pass) in &mut passes {
                if *rows <= most {
                    pass.prepare_rows(&stream, &model)?;
                }
            }
        }
        let mut batches = Vec::new();
        for rows in 2..=runtime.max_batch.min(MAX_BATCHED_DECODES) {
            let mut pass = Qwen4Pass::new(&ctx, &stream, &model, rows)?;
            pass.enable_batch(&ctx, &stream, &model)?;
            batches.push(pass);
        }
        Device::synchronize(&stream)?;
        // With room for whole snapshots a request resumes from those, on this
        // card and on others; without, from checkpoints of its own ended
        // sequences.
        let interval = runtime.retention_interval;
        let shares = runtime.snapshot_slots.intervals > 0
            && interval > 0
            && interval.is_multiple_of(model.indexer().block);
        let in_host = if shares {
            0
        } else {
            runtime.snapshot_slots.states
        };
        let on_card = runtime.vram_checkpoints;
        let buffers = Home::of_each(on_card, in_host)
            .map(|home| Qwen4Checkpoint::new(&stream, &model, home))
            .collect::<Result<_, _>>()?;
        let residents = Residents::new(
            Retention {
                interval: runtime.retention_interval,
                width: runtime.max_batch,
                ceiling: runtime.sequence_ceiling,
                in_place: None,
                snapshots: shares,
            },
            buffers,
        );
        tracing::info!(
            "device {device_ordinal} qwen4exp: weights {:.0} MiB (n-gram table {}), \
             {} passes up to {} rows and {} decode batches {:.0} MiB",
            mib(after_weights - at_start),
            match placement {
                EngramPlacement::Device => "on the device",
                EngramPlacement::Host => "in host memory",
                EngramPlacement::Mapped => "in the file mapping",
            },
            passes.len(),
            passes[0].0,
            batches.len(),
            mib(used()? - after_weights),
        );
        if on_card + in_host > 0 {
            tracing::info!(
                "device {device_ordinal} qwen4exp: checkpoints of {:.1} MiB, {}, one every {} \
                 tokens",
                mib(model.checkpoint_floats() as u64 * 4),
                Home::describe(on_card, in_host),
                runtime.retention_interval.max(1),
            );
        }

        let eos = end_tokens(&file, runtime.stop_on_eos);
        let arena = SnapshotArena::new::<Device>(
            &ctx,
            &config,
            runtime.retention_interval.max(1),
            if shares {
                runtime.snapshot_slots
            } else {
                SnapshotArenaSize::NONE
            },
        )?;
        if shares {
            let floats = crate::models::SnapshotLayout::gdn_bytes(
                crate::models::ModelSpec::snapshot_layout(
                    &super::super::super::spec::Qwen4Exp,
                    &config,
                    interval,
                ),
            ) / size_of::<f32>();
            if floats != model.checkpoint_floats() {
                return Err(RuntimeError::Schema(format!(
                    "a snapshot's state is laid out for {floats} floats, and a sequence carries {}",
                    model.checkpoint_floats()
                )));
            }
            tracing::info!(
                "device {device_ordinal} qwen4exp: snapshots for {} intervals of {interval} \
                 tokens at {:.1} MiB and {} states at {:.1} MiB, pinned",
                arena.capacity(),
                mib(arena.bytes_per_interval() as u64),
                arena.state_capacity(),
                mib(arena.bytes_per_state() as u64),
            );
        }
        // After the passes: on a card this full, the model comes first.
        let tower = match runtime.mmproj.as_deref() {
            Some(path) => Some(Tower::load(
                &ctx,
                &stream,
                path,
                &config,
                runtime.max_image_patches,
                config
                    .get::<llmcuda_model::Qwen4Config>()
                    .copied()
                    .is_some_and(|q4| q4.vision_on_demand),
            )?),
            None => None,
        };
        let vocab = config.vocab_size;
        let host_logits = HostRow::new(Device::stream_device(&stream), vocab as usize)?;
        Ok(Self {
            ctx,
            stream,
            tower,
            model,
            passes,
            batches,
            sequences: HashMap::with_capacity(runtime.max_batch * 4),
            host_logits,
            scratch: Vec::with_capacity(vocab as usize),
            pass_tokens: Vec::with_capacity(
                (widest * SERVING_GROUP_PASSES).max(MAX_BATCHED_DECODES),
            ),
            eos,
            vocab,
            arena,
            retention_interval: if shares { interval } else { 0 },
            residents,
            drafts: runtime.mtp_drafts,
            draft_n_min: runtime.draft_n_min,
            draft_p_min: runtime.draft_p_min,
            dflash,
            dflash_drafts,
            draft_tokens: Vec::with_capacity(16),
        })
    }
}
