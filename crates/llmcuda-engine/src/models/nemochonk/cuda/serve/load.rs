//! The runtime, and loading a model onto its device.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_model::{KvCacheType, ModelConfig};
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::{NemoCheckpoint, NemoModel, NemoPass, NemoState};
use crate::cache::buffer::Home;
use crate::cache::residents::{Residents, Retention};
use crate::cache::snapshots::{SnapshotArena, SnapshotArenaSize};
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
}

/// One card's `nemochonk` model, its pass, and live sequences.
pub(crate) struct NemoRuntime {
    pub(super) stream: Arc<CudaStream>,
    pub(super) model: NemoModel,
    pub(super) pass: NemoPass,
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
        let drafts = runtime.spec.is_some() || runtime.mtp_drafts > 0 || runtime.dflash.is_some();
        if drafts || runtime.mmproj.is_some() || config.kv_cache.k != config.kv_cache.v {
            return Err(RuntimeError::Model(
                llmcuda_model::nemochonk::ARCHITECTURE,
                "nemochonk serves no drafting or images, and keeps keys and values alike".into(),
            ));
        }
        let ctx = CudaContext::new(device_ordinal)?;
        let stream = Cuda::default_stream(&ctx);
        let used = || -> Result<u64, RuntimeError> {
            let memory = Cuda::memory_info(&ctx)?;
            Ok(memory.total - memory.free)
        };
        let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        let at_start = used()?;
        let file = GgufFile::open(model_path)?;
        let model = NemoModel::load(&ctx, &stream, &file)?;
        Cuda::synchronize(&stream)?;
        let after_weights = used()?;
        let ceiling = runtime.sequence_ceiling.max(1);
        let pass = NemoPass::new(&stream, &model, runtime.prefill_chunk, ceiling)?;
        Cuda::synchronize(&stream)?;
        let after_pass = used()?;
        let (on_card, in_host) = (runtime.vram_checkpoints, runtime.snapshot_slots.states);
        let buffers = Home::of_each(on_card, in_host)
            .map(|home| NemoCheckpoint::new(&stream, &model, home))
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
            mib(after_weights - at_start),
            pass.width(),
            mib(after_pass - after_weights),
            mib(4 * NemoCheckpoint::floats(&model) as u64),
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
