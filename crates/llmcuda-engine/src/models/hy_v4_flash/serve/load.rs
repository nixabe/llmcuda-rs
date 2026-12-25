//! The runtime, and loading a model onto its cards.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_model::{DflyConfig, Hy4Config, ModelConfig, SplitMode, hy4};
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::cuda::{HyCheckpoint, HyModel, HyState, Limits, MAX_SEQUENCES};
use super::super::plan;
use super::drafted::DRAFTS;
use super::runtime::Sequence;
use crate::cache::buffer::Home;
use crate::cache::residents::{Residents, Retention};
use crate::cache::snapshots::{SnapshotArena, SnapshotArenaSize};
use crate::drafting::length::Costs;
use crate::sampling::picker::end_tokens;
use crate::serving::runtime::{DFlashServing, RuntimeConfig, RuntimeError};

/// A worker's `hy_v4_flash` model and live sequences.
pub(crate) struct HyFlashRuntime {
    pub(super) model: HyModel,
    pub(super) sequences: HashMap<RequestId, Sequence>,
    /// Ended sequences a request may resume, and their checkpoints.
    pub(super) residents: Residents<HyState>,
    pub(super) host_logits: Vec<f32>,
    pub(super) scratch: Vec<(f32, u32)>,
    pub(super) eos: SmallVec<[i32; 2]>,
    /// Most tokens drafted a step, none without a drafter, and the fewest a
    /// step is made with.
    pub(super) drafts: usize,
    pub(super) draft_n_min: usize,
    pub(super) draft_p_min: f32,
    pub(super) drafted: Vec<i32>,
    /// What passes and drafts take, for how long a draft is worth.
    pub(super) costs: Costs,
    /// Holds nothing: this runtime publishes no snapshots.
    pub(super) arena: SnapshotArena,
}

pub(super) fn refuse(what: &str) -> RuntimeError {
    RuntimeError::Model(
        hy4::ARCHITECTURE,
        format!("hy_v4_flash does not serve {what}"),
    )
}

/// Load the drafter of `serving` beside `model`, whose own file is `file`,
/// and say how many tokens it is to draft at most.
fn add_drafter(
    model: &mut HyModel,
    file: &GgufFile,
    serving: &DFlashServing,
) -> Result<usize, RuntimeError> {
    if serving.batched {
        return Err(refuse("drafts of several sequences in one pass"));
    }
    let drafter = GgufFile::open(&serving.gguf)?;
    if !DflyConfig::is_dfly(&drafter) {
        return Err(refuse("a drafter that is not DFly"));
    }
    model.add_drafter(&drafter, file)?;
    let drafts = serving.drafts.min(model.max_draft_tokens());
    let bytes = model.drafter_bytes()?;
    let mib: Vec<String> = bytes.iter().map(|b| (b >> 20).to_string()).collect();
    tracing::info!(
        "hy_v4_flash: up to {drafts} tokens drafted a step, the drafter {} MiB a card",
        mib.join(" + ")
    );
    Ok(drafts)
}

impl HyFlashRuntime {
    pub(crate) fn load(
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        if runtime.prefill_chunk == 0 {
            return Err(RuntimeError::ZeroPrefillChunk);
        }
        if runtime.max_batch == 0 {
            return Err(RuntimeError::ZeroBatchWidth);
        }
        if runtime.spec.is_some() || runtime.mtp_drafts > 0 {
            return Err(refuse("drafts but those of its DFly drafter"));
        }
        if runtime.mmproj.is_some() {
            return Err(refuse("images"));
        }
        let hy: &Hy4Config = config
            .get()
            .ok_or_else(|| refuse("a model that is not hy_v4_flash"))?;
        let file = Arc::new(GgufFile::open(model_path)?);
        let devices = &runtime.devices;
        let ceiling = runtime.sequence_ceiling.max(1);
        let limits = Limits {
            pass_rows: runtime
                .prefill_chunk
                .min(hy.serving_pass_rows as usize)
                .min(ceiling),
            positions: ceiling,
        };
        let capacities = devices.ordinals().iter().map(|&ordinal| {
            let device = Cuda::open(ordinal)?;
            Ok(Cuda::memory_info(&device)?.total)
        });
        let capacities = capacities.collect::<Result<Vec<u64>, RuntimeError>>()?;
        let positions = (ceiling * runtime.max_batch) as u64;
        let ranges = match devices.split() {
            SplitMode::Layer => plan::layer_ranges(&file, &config, positions, &capacities),
            SplitMode::None | SplitMode::Tensor => Vec::new(),
        };
        let mut model = HyModel::load(
            devices.ordinals(),
            devices.split(),
            &ranges,
            &file,
            config,
            limits,
        )?;
        let drafts = match &runtime.dflash {
            None => 0,
            Some(serving) => add_drafter(&mut model, &file, serving)?,
        };
        let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
        for (rank, bytes) in model.weight_bytes()?.into_iter().enumerate() {
            tracing::info!(
                "{devices}: card {} has {}, {:.2} GiB of weights",
                devices.ordinals()[rank],
                match ranges.get(rank) {
                    Some(range) => format!("layers {}-{}", range.start, range.end - 1),
                    None if devices.count() > 1 => "a part of every layer".to_owned(),
                    None => "every layer".to_owned(),
                },
                gib(bytes),
            );
        }

        let (on_card, in_host) = (runtime.vram_checkpoints, runtime.snapshot_slots.states);
        let buffers: Vec<HyCheckpoint> = Home::of_each(on_card, in_host)
            .map(|home| model.new_checkpoint(home.over(devices.count())))
            .collect::<Result<_, _>>()?;
        let residents = Residents::new(
            Retention {
                interval: runtime.retention_interval,
                width: runtime.max_batch,
                ceiling: runtime.sequence_ceiling,
                in_place: Some(model.rows_back()),
                snapshots: false,
            },
            buffers,
        );
        let eos = end_tokens(&file, runtime.stop_on_eos);
        let vocab = model.config().vocab_size as usize;
        let device = Cuda::open(devices.first().ordinal)?;
        let arena = SnapshotArena::new::<Cuda>(
            &device,
            model.config(),
            runtime.retention_interval.max(1),
            SnapshotArenaSize::NONE,
        )?;
        tracing::info!(
            "{devices}: hy_v4_flash passes of up to {} rows, checkpoints {}",
            model.pass_rows(),
            Home::describe(on_card, in_host),
        );
        Ok(Self {
            model,
            sequences: HashMap::with_capacity(runtime.max_batch * 4),
            residents,
            host_logits: vec![0.0; vocab],
            scratch: Vec::with_capacity(vocab),
            eos,
            drafts,
            draft_n_min: runtime.draft_n_min,
            draft_p_min: runtime.draft_p_min,
            drafted: Vec::with_capacity(MAX_SEQUENCES),
            costs: Costs::new(DRAFTS),
            arena,
        })
    }
}
