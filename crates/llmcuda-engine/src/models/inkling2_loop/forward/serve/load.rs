//! The runtime, and loading a model onto its device.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_gguf::GgufFile;
use llmcuda_kernels::inkling_vision::InklingVisionWeights;
use llmcuda_model::{DSparkConfig, InklingConfig, InklingVisionConfig, ModelConfig};
use llmcuda_sched::request::RequestId;
use llmcuda_sched::spec::SelfSpecFactory;
use smallvec::SmallVec;

use super::super::device::{Context, Device, Stream};
use super::super::dspark::{DSpark, DSparkContext};
use super::super::vision::InklingVisionForward;
use super::super::{InklingDecode, InklingModel, InklingPass, InklingRunError};
use super::policy::StepCosts;
use super::sequence::Sequence;
use crate::cache::snapshots::SnapshotArena;
use crate::sampling::picker::end_tokens;
use crate::serving::runtime::{RuntimeConfig, RuntimeError};

impl From<InklingRunError> for RuntimeError {
    fn from(error: InklingRunError) -> Self {
        Self::Model(llmcuda_model::inkling::ARCHITECTURE, error.0)
    }
}

/// One card's `inkling2_loop` model, prebuilt passes and live sequences.
pub(crate) struct Inkling2LoopRuntime {
    pub(super) stream: Arc<Stream>,
    pub(super) model: Arc<InklingModel>,
    /// Prefill passes, widest first: every power of two up to the chunk.
    pub(super) passes: Vec<(usize, InklingPass)>,
    /// Decode steps by width, `decode[w - 1]`.
    pub(super) decode: Vec<InklingDecode>,
    pub(super) sequences: HashMap<RequestId, Sequence>,
    /// The sequences of the decode step in flight, lifted out of the map so
    /// their states can be borrowed together.
    pub(super) stepping: Vec<(RequestId, Sequence)>,
    pub(super) step_tokens: Vec<i32>,
    pub(super) host_logits: Vec<f32>,
    pub(super) scratch: Vec<(f32, u32)>,
    pub(super) eos: SmallVec<[i32; 2]>,
    pub(super) vocab: u32,
    pub(super) max_pass_rows: usize,
    pub(super) arena: SnapshotArena,
    /// Positions between snapshots; zero when the arena holds none.
    pub(super) retention_interval: usize,
    /// Present when the server speculates with an n-gram drafter.
    pub(super) spec: Option<SelfSpecFactory>,
    /// Present when the server speculates with a trained DSpark drafter,
    /// and the tokens it drafts a step.
    pub(super) dspark: Option<DSpark>,
    pub(super) dspark_drafts: usize,
    /// The drafter context of the sequence that left last and the tokens
    /// its positions were made from: a request that begins as that one did
    /// keeps the context up to where it resumes, which a prefix snapshot
    /// does not hold. Its buffers are the next sequence's either way.
    pub(super) spare_dspark: Option<(DSparkContext, Vec<i32>)>,
    /// The fewest tokens worth drafting.
    pub(super) draft_n_min: usize,
    /// What blocks of drafts have cost, by step width: `[w - 1]`.
    pub(super) step_costs: Vec<StepCosts>,
    /// Seconds the drafter took in the step in flight.
    pub(super) step_drafting: f64,
    /// Rows of each sequence in a step of windows, and how many it keeps.
    pub(super) window_lens: Vec<usize>,
    pub(super) window_keep: Vec<usize>,
    /// The tokens each sequence chose in a step of windows, end to end.
    pub(super) window_chosen: Vec<i32>,
    /// Present when the server was given a vision projector.
    pub(super) vision: Option<InklingVisionForward>,
}

impl Inkling2LoopRuntime {
    pub(crate) fn load(
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let device_ordinal = runtime.devices.first().ordinal;
        let refuse = |what: &str| {
            RuntimeError::Model(
                llmcuda_model::inkling::ARCHITECTURE,
                format!("inkling2_loop does not serve {what}"),
            )
        };
        if runtime.prefill_chunk == 0 {
            return Err(RuntimeError::ZeroPrefillChunk);
        }
        if runtime.max_batch == 0 {
            return Err(RuntimeError::ZeroBatchWidth);
        }
        if runtime.max_batch > super::super::decode::MAX_DECODE_ROWS {
            return Err(RuntimeError::BatchTooWide {
                requested: runtime.max_batch,
                maximum: super::super::decode::MAX_DECODE_ROWS,
            });
        }
        // The n-gram drafters need nothing of the model. Of the trained
        // ones the MTP head is Qwen's; the drafter beside the model is a
        // DSpark one, which reads hidden states the model has to keep.
        if runtime.mtp_drafts > 0 {
            return Err(refuse("an MTP head; the n-gram and DSpark drafters work"));
        }
        let drafter = match &runtime.dflash {
            Some(serving) => {
                let file = GgufFile::open(&serving.gguf)?;
                let shape = DSparkConfig::from_gguf(&file, &config).map_err(|e| {
                    RuntimeError::Model(
                        llmcuda_model::inkling::ARCHITECTURE,
                        format!("drafter: {e}"),
                    )
                })?;
                let drafts = serving.drafts.min(shape.max_draft_tokens() as usize);
                Some((file, shape, drafts))
            }
            None => None,
        };
        let spec = runtime.spec.map(SelfSpecFactory::new);
        let dspark_drafts = drafter.as_ref().map_or(0, |(_, _, drafts)| *drafts);
        let drafts = spec
            .as_ref()
            .map_or(0, SelfSpecFactory::max_draft_tokens)
            .max(dspark_drafts);
        // The sliding layers' rings are sized for passes this wide; the
        // pager counted them at that size.
        let max_pass_rows = runtime
            .prefill_chunk
            .min(InklingConfig::SERVING_PASS_ROWS as usize);
        if let Some(k) = &config.get::<llmcuda_model::InklingConfig>().copied()
            && (k.serving_pass_rows as usize) < max_pass_rows
        {
            return Err(refuse(
                "prefill passes wider than the ring caches the pager counted",
            ));
        }

        let ctx = Device::open(device_ordinal)?;
        let stream = Device::default_stream(&ctx);
        // What the driver says each stage of the build took, its own
        // rounding and context included.
        let used = |ctx: &Arc<Context>| -> Result<u64, RuntimeError> {
            let (free, total) = super::super::device::memory_info(ctx)?;
            Ok(total - free)
        };
        let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        let at_start = used(&ctx)?;
        let file = GgufFile::open(model_path)?;
        let mut model = if config
            .get::<llmcuda_model::InklingConfig>()
            .copied()
            .is_some_and(|k| k.host_embeddings)
        {
            InklingModel::load_embeddings_on_host(&ctx, &stream, &file)?
        } else {
            InklingModel::load(&ctx, &stream, &file)?
        };
        model.set_kv_cache(config.kv_cache)?;
        model.set_sliding_cache(
            config
                .get::<llmcuda_model::InklingConfig>()
                .copied()
                .is_some_and(|k| k.sliding_q8),
        );
        if let Some((_, shape, _)) = &drafter {
            model.keep_features(&shape.target_layers)?;
        }
        let after_weights = used(&ctx)?;
        let model = Arc::new(model);
        let vocab = config.vocab_size;

        // Every power of two up to the chunk, widest first, in one arena:
        // only one runs at a time, and each piece's features and logits
        // are read before the next piece runs.
        let mut widths = Vec::new();
        let mut width = max_pass_rows.next_power_of_two();
        if width > max_pass_rows {
            width /= 2;
        }
        while width > 0 {
            widths.push(width);
            width /= 2;
        }
        let passes: Vec<(usize, InklingPass)> = widths
            .iter()
            .copied()
            .zip(InklingPass::family(&model, &stream, &widths, 1)?)
            .collect();
        let after_passes = used(&ctx)?;
        // Without drafts a step is a row a sequence. With them it is up to
        // as many rows as the step holds, whoever they belong to.
        let widest = if drafts > 0 {
            super::super::decode::MAX_DECODE_ROWS
        } else {
            runtime.max_batch
        };
        // One arena likewise: a step's logits and features are read, and a
        // windowed one committed, before the next step runs.
        let mut decode = InklingDecode::family(&model, &stream, widest, drafts > 0)?;
        decode.reverse();
        let after_decode = used(&ctx)?;
        tracing::info!(
            "device {device_ordinal} resident: weights {:.0} MiB, {} prefill passes up to {} rows \
             {:.0} MiB, {} decode steps {:.0} MiB ({:.0} MiB in use before them)",
            mib(after_weights - at_start),
            passes.len(),
            max_pass_rows,
            mib(after_passes - after_weights),
            decode.len(),
            mib(after_decode - after_passes),
            mib(at_start),
        );
        let dspark = match &drafter {
            Some((file, _, _)) => {
                let full_keep = config
                    .get::<llmcuda_model::InklingConfig>()
                    .copied()
                    .map(|k| k.draft_context as usize)
                    .filter(|keep| *keep > 0);
                let dspark = DSpark::load(
                    &ctx,
                    &stream,
                    file,
                    &model,
                    max_pass_rows.max(super::super::decode::MAX_DECODE_ROWS),
                    full_keep,
                )?;
                tracing::info!(
                    "device {device_ordinal} DSpark drafter: up to {dspark_drafts} tokens a step, \
                     weights and scratch {:.0} MiB",
                    mib(used(&ctx)? - after_decode),
                );
                Some(dspark)
            }
            None => None,
        };

        let vision = match runtime.mmproj.as_deref() {
            Some(path) => {
                let failed = |e: String| RuntimeError::Vision(e);
                let projector = GgufFile::open(path).map_err(|e| failed(e.to_string()))?;
                let tower = InklingVisionConfig::from_gguf(&projector, &config)
                    .map_err(|e| failed(e.to_string()))?;
                let weights = InklingVisionWeights::from_gguf(&projector, &tower)
                    .map_err(|e| failed(e.to_string()))?;
                let patches = runtime
                    .max_image_patches
                    .next_multiple_of(tower.merge_factor() as usize)
                    .max(tower.merge_factor() as usize);
                let build = if config
                    .get::<llmcuda_model::InklingConfig>()
                    .copied()
                    .is_some_and(|k| k.vision_on_demand)
                {
                    InklingVisionForward::on_demand
                } else {
                    InklingVisionForward::new
                };
                Some(
                    build(&ctx, stream.clone(), &tower, &weights, patches)
                        .map_err(|e| failed(e.to_string()))?,
                )
            }
            None => None,
        };

        let eos = end_tokens(&file, runtime.stop_on_eos);
        let arena = SnapshotArena::new::<Device>(
            &ctx,
            &config,
            runtime.retention_interval.max(1),
            runtime.snapshot_slots,
        )?;
        // A prefill piece ends at every boundary, so a boundary has to be a
        // pass this runtime can run.
        let retention_interval = if arena.capacity() == 0 || arena.state_capacity() == 0 {
            0
        } else {
            runtime.retention_interval
        };
        Ok(Self {
            stream,
            model,
            passes,
            decode,
            sequences: HashMap::with_capacity(runtime.max_batch * 4),
            stepping: Vec::with_capacity(runtime.max_batch),
            step_tokens: Vec::with_capacity(runtime.max_batch),
            host_logits: vec![0.0; vocab as usize],
            scratch: Vec::with_capacity(vocab as usize),
            eos,
            vocab,
            max_pass_rows,
            arena,
            retention_interval,
            spec,
            dspark,
            dspark_drafts,
            spare_dspark: None,
            draft_n_min: runtime.draft_n_min,
            step_costs: vec![StepCosts::default(); widest],
            step_drafting: 0.0,
            window_lens: Vec::with_capacity(widest),
            window_keep: Vec::with_capacity(widest),
            window_chosen: Vec::with_capacity(widest),
            vision,
        })
    }
}
