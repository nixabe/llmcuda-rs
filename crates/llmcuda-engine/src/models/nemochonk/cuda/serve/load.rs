//! The runtime, and loading a model onto its device.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_model::{KvCacheType, ModelConfig, NemoConfig, PixtralConfig};
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::vision::NemoVision;
use super::super::{NemoCheckpoint, NemoModel, NemoPass, NemoState};
use super::drafted::Drafting;
use super::images::ImageRows;
use super::refuse;
use crate::cache::buffer::Home;
use crate::cache::residents::{Residents, Retention};
use crate::cache::snapshots::{SnapshotArena, SnapshotArenaSize};
use crate::drafting::DraftTally;
use crate::drafting::length::Lengths;
use crate::image::ImagePlacement;
use crate::sampling::picker::{Output, TokenPicker, end_tokens};
use crate::serving::runtime::{RuntimeConfig, RuntimeError};

/// What the runtime keeps of a live sequence.
pub(super) struct Sequence {
    pub(super) state: NemoState,
    /// The prompt, then every decoded token the state has consumed.
    pub(super) tokens: Vec<i32>,
    pub(super) prompt_len: usize,
    pub(super) prefilled: usize,
    pub(super) output: Output,
    pub(super) picker: TokenPicker,
    /// Where this sequence can be resumed, ascending.
    pub(super) checkpoints: Vec<NemoCheckpoint>,
    /// Where the prompt's images are, and the rows of those still unread.
    pub(super) images: Vec<ImagePlacement>,
    pub(super) image_rows: ImageRows,
    /// How long this text's drafts are worth being, and what they did.
    pub(super) lengths: Lengths,
    pub(super) tally: DraftTally,
}

/// One card's `nemochonk` model, its pass, and live sequences.
pub(crate) struct NemoRuntime {
    pub(super) stream: Arc<CudaStream>,
    pub(super) model: NemoModel,
    pub(super) pass: NemoPass,
    pub(super) tower: Option<NemoVision>,
    pub(super) drafting: Option<Drafting>,
    pub(super) sequences: HashMap<RequestId, Sequence>,
    pub(super) host_logits: Vec<f32>,
    pub(super) scratch: Vec<(f32, u32)>,
    pub(super) pass_tokens: Vec<u32>,
    pub(super) eos: SmallVec<[i32; 2]>,
    pub(super) vocab: u32,
    /// How a sequence's keys and values are held.
    pub(super) cache: KvCacheType,
    /// Holds nothing: this runtime publishes no snapshots.
    pub(super) arena: SnapshotArena,
    /// Ended sequences a request may resume.
    pub(super) residents: Residents<NemoState>,
}

impl NemoRuntime {
    pub(crate) fn load(
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let device_ordinal = runtime.devices.first().ordinal;
        if runtime.prefill_chunk == 0 {
            return Err(RuntimeError::ZeroPrefillChunk);
        }
        if runtime.max_batch == 0 {
            return Err(RuntimeError::ZeroBatchWidth);
        }
        let mtp = match &runtime.mtp_gguf {
            Some(path) if runtime.mtp_drafts > 0 => Some(path),
            _ => None,
        };
        let others = runtime.spec.is_some() || runtime.dflash.is_some();
        if others || mtp.is_some() != (runtime.mtp_drafts > 0) {
            return Err(refuse("drafts but those of its MTP block's file"));
        }
        if config.kv_cache.k != config.kv_cache.v {
            return Err(refuse("keys and values in two formats"));
        }
        let ctx = Cuda::open(device_ordinal)?;
        let stream = Cuda::default_stream(&ctx);
        let used = || -> Result<u64, RuntimeError> {
            let memory = Cuda::memory_info(&ctx)?;
            Ok(memory.total - memory.free)
        };
        let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        // Another process may free some meanwhile.
        let between = |from: u64, to: u64| mib(to.saturating_sub(from));
        let at_start = used()?;
        let file = GgufFile::open(model_path)?;
        let model = NemoModel::load(&ctx, &stream, &file)?;
        Cuda::synchronize(&stream)?;
        let after_weights = used()?;
        let tower = match &runtime.mmproj {
            Some(path) => {
                let on_demand = config
                    .get::<NemoConfig>()
                    .is_some_and(|n| n.vision_on_demand);
                let file = GgufFile::open(path)?;
                let cfg = PixtralConfig::from_gguf(&file, config.hidden_size)
                    .map_err(|why| RuntimeError::Vision(why.to_string()))?;
                let cells = runtime.max_image_patches.div_ceil(4);
                let tower = NemoVision::load(&ctx, &stream, &file, &cfg, cells, on_demand)?;
                Cuda::synchronize(&stream)?;
                tracing::info!(
                    "device {device_ordinal} vision tower: images of up to {cells} tokens, \
                     {:.0} MiB on the card{}",
                    between(after_weights, used()?),
                    if on_demand {
                        ", its blocks in host memory"
                    } else {
                        ""
                    }
                );
                Some(tower)
            }
            None => None,
        };
        let after_tower = used()?;
        let drafting = match mtp {
            Some(path) => {
                let drafting = Drafting::load(&ctx, &stream, path, &model, &runtime)?;
                Cuda::synchronize(&stream)?;
                tracing::info!(
                    "device {device_ordinal} nemochonk drafts with its MTP block, {:.0} MiB",
                    between(after_tower, used()?)
                );
                Some(drafting)
            }
            None => None,
        };
        let after_drafter = used()?;
        let ceiling = runtime.sequence_ceiling.max(1);
        let beside = tower.as_ref().map_or(0, NemoVision::scratch_bytes);
        let mut pass = NemoPass::beside(&stream, &model, runtime.prefill_chunk, ceiling, beside)?;
        if drafting.is_some() {
            pass = pass.with_drafts(&stream, &model)?;
        }
        Cuda::synchronize(&stream)?;
        let after_pass = used()?;
        let (on_card, in_host) = (runtime.vram_checkpoints, runtime.snapshot_slots.states);
        let buffers = Home::of_each(on_card, in_host)
            .map(|home| NemoCheckpoint::new(&stream, &model, home, drafting.is_some()))
            .collect::<Result<_, _>>()?;
        let residents = Residents::new(
            Retention {
                interval: runtime.retention_interval,
                width: runtime.max_batch,
                ceiling: runtime.sequence_ceiling,
                in_place: Some(0),
                snapshots: false,
            },
            buffers,
        );
        tracing::info!(
            "device {device_ordinal} nemochonk: weights {:.0} MiB, a pass of {} rows {:.0} MiB; \
             checkpoints of {:.1} MiB, {}, one every {} tokens",
            between(at_start, after_weights),
            pass.width(),
            between(after_drafter, after_pass),
            mib(NemoCheckpoint::bytes(&model, drafting.is_some())),
            Home::describe(on_card, in_host),
            runtime.retention_interval.max(1),
        );
        let eos = end_tokens(&file, runtime.stop_on_eos);
        let arena = SnapshotArena::new::<Cuda>(
            &ctx,
            &config,
            runtime.retention_interval.max(1),
            SnapshotArenaSize::NONE,
        )?;
        let vocab = config.vocab_size;
        Ok(Self {
            stream,
            pass_tokens: Vec::with_capacity(pass.width()),
            model,
            pass,
            tower,
            drafting,
            sequences: HashMap::with_capacity(runtime.max_batch * 4),
            host_logits: vec![0.0; vocab as usize],
            scratch: Vec::with_capacity(vocab as usize),
            eos,
            vocab,
            cache: config.kv_cache.k,
            arena,
            residents,
        })
    }
}
