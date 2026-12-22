//! The serving runtime for `inkling2_loop`: what a worker's device thread
//! runs in place of `DeviceRuntime` for this architecture.
//!
//! It answers the same commands — admit, remove, execute a scheduler step —
//! and returns the same step record, so the scheduler, the pager and the
//! engine above it are unchanged: prefix snapshots are retained and resumed
//! as there, images are encoded at admission and their rows stand in the
//! prompt, and the n-gram drafters are verified in the decode step itself.
//! It has no decision requests and no trained drafter. Every token is chosen
//! on the host from a row of logits, greedy or sampled, grammar applied
//! first.
//!
//! Nothing is allocated per step. Prefill passes are prebuilt at every power
//! of two up to the chunk, so a grant of any length is a handful of exact
//! passes — and any cut of a prompt into passes is the same bits
//! (`inkling_forward.rs`). Decode steps are prebuilt at every width.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream};
use llmcuda_gguf::GgufFile;
use llmcuda_grammar::ToolConstraint;
use llmcuda_kernels::inkling_vision::{InklingVisionWeights, PreprocessedInklingImage};
use llmcuda_model::{DSparkConfig, InklingConfig, InklingVisionConfig, ModelConfig};
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use smallvec::SmallVec;

use super::dspark::{DSpark, DSparkContext};
use super::vision::InklingVisionForward;
use super::{
    GivenRows, InklingDecode, InklingModel, InklingPass, InklingRunError, InklingState, Segment,
};
use crate::image::{SequenceImage, validate_placements};
use crate::runtime::{RuntimeConfig, RuntimeError, RuntimeStep};
use crate::sampling::{Sampler, SamplingParams};
use crate::serving::ModelRuntime;
use crate::state::{SequenceSnapshot, SnapshotArena, SnapshotSlots, StateError};
use crate::viewslice::subslice;
use llmcuda_sched::spec::{SelfSpecFactory, SelfSpeculator};

impl From<InklingRunError> for RuntimeError {
    fn from(error: InklingRunError) -> Self {
        Self::Inkling(error.0)
    }
}

/// What a trained drafter's blocks have been worth on one sequence, and so
/// how long a block to ask it for next.
///
/// A step that verifies drafts costs more than a plain one whether or not
/// the model keeps them: the drafter's pass, and a row of the model for
/// every drafted token. This drafter has no confidence head to cut a block
/// short by (its file says so, `dflash.has_confidence_head`), so the
/// sequence's own record stands in: how often the first draft is kept, and
/// each later one given those before it. The block asked for is the length
/// with the most expected tokens for its cost, which is no block at all
/// where the model keeps too few — then one draft every few steps keeps
/// the record current, since text changes.
struct DraftPolicy {
    /// `kept[j]`: how often draft `j` has been kept when every draft
    /// before it was, as a running average.
    kept: [f32; Self::LONGEST],
    /// Steps since the last block, while none is worth asking for.
    idle: u32,
    /// The block to ask for because the last one was kept whole, or zero.
    run: usize,
}

impl DraftPolicy {
    /// The longest block the record covers.
    const LONGEST: usize = 16;
    /// Where the record starts: high enough that a new sequence drafts.
    const PRIOR: f32 = 0.75;
    /// The weight of the newest block in the record.
    const RATE: f32 = 0.2;
    /// Whether a block kept whole is followed by a longer one than the
    /// record asks for. It is on the CUDA build, where it was measured (a
    /// prompt whose drafts were four-fifths kept: 98 tok/s by the record
    /// alone, 108 with it). On the HIP build it is not: on a Radeon RX 9070,
    /// six prompts of 300 to 400 tokens at up to seven drafts, the record
    /// alone was level or ahead on every one — 85–89 / 84–87 / 99–100 /
    /// 99–101 / 118 / 105 tok/s against 82–85 / 80–82 / 97–98 / 97–98 /
    /// 111 / 94 — and growing by two where this doubles was between the
    /// two. The two builds' costs of a block are about the same, so which
    /// is right on the CUDA cards for those prompts is not known.
    const GROWS: bool = cfg!(feature = "qwen");
    /// With no block worth asking for, how often one draft is tried anyway.
    const PROBE_EVERY: u32 = 8;

    fn new() -> Self {
        Self {
            kept: [Self::PRIOR; Self::LONGEST],
            idle: 0,
            run: 0,
        }
    }

    /// Tokens a step is expected to emit with a block of `n`, for what it
    /// costs in plain steps.
    fn worth(&self, n: usize, costs: BlockCosts) -> f32 {
        let mut tokens = 1.0;
        let mut run = 1.0;
        for kept in &self.kept[..n] {
            run *= kept;
            tokens += run;
        }
        tokens / (1.0 + costs.draft + costs.row * n as f32)
    }

    /// The block to ask for this step: between `n_min` and `n_max` tokens,
    /// or none.
    ///
    /// The record's best length, or longer when the last block was kept
    /// whole: text is predictable in stretches, and inside one the record
    /// — an average over the stretches and what lies between them —
    /// undersells a long block. Measured on a prompt whose drafts were
    /// four-fifths kept, the record alone settled near blocks of four and
    /// 98 tok/s where whole blocks reached 108.
    fn choose(&mut self, n_min: usize, n_max: usize, costs: BlockCosts) -> usize {
        let n_max = n_max.min(Self::LONGEST);
        let n_min = n_min.max(1);
        // A plain step is one token for one step.
        let mut best = (1.0f32, 0usize);
        for n in n_min..=n_max {
            let worth = self.worth(n, costs);
            if worth > best.0 {
                best = (worth, n);
            }
        }
        if self.run >= n_min && self.run > best.1 {
            best.1 = self.run.min(n_max);
        }
        if best.1 > 0 || n_min > n_max {
            self.idle = 0;
            return best.1;
        }
        self.idle += 1;
        if self.idle < Self::PROBE_EVERY {
            return 0;
        }
        self.idle = 0;
        n_min
    }

    /// The model kept `kept` of a block of `drafted`.
    fn observe(&mut self, drafted: usize, kept: usize) {
        let drafted = drafted.min(Self::LONGEST);
        self.run = if Self::GROWS && kept >= drafted {
            2 * drafted + 1
        } else {
            0
        };
        for (j, average) in self.kept[..drafted].iter_mut().enumerate() {
            if j > kept {
                // Never verified: draft `kept` was the one rejected.
                break;
            }
            let outcome = if j < kept { 1.0 } else { 0.0 };
            *average += Self::RATE * (outcome - *average);
        }
    }
}

/// What a block of drafts costs, in plain steps: the drafter's pass, and
/// each token of it (a row the model verifies, and the drafter's own cost
/// of a slot).
#[derive(Debug, Clone, Copy, PartialEq)]
struct BlockCosts {
    draft: f32,
    row: f32,
}

impl BlockCosts {
    /// Before a server has timed its own steps. Measured on this model's
    /// serving shape, one sequence after a short prompt
    /// (docs/BENCHMARKS.md): a plain step is 14.1 ms, the drafter 4.5 ms
    /// and 0.6 a token, a verified row 3.9 — 0.32 of a step and 0.32 a
    /// token. A long block is charged a little more than that.
    const PRIOR: Self = Self {
        draft: 0.30,
        row: 0.35,
    };
}

/// A line `y = a + b x` through weighted samples, each sample's weight
/// multiplied by [`Self::DECAY`] as a new one arrives: what a step costs
/// moves as a sequence grows, and the fit follows it.
#[derive(Debug, Clone, Copy, Default)]
struct Line {
    w: f64,
    x: f64,
    xx: f64,
    y: f64,
    xy: f64,
}

impl Line {
    /// About the last fifty samples.
    const DECAY: f64 = 0.98;

    fn add(&mut self, x: f64, y: f64) {
        for sum in [
            &mut self.w,
            &mut self.x,
            &mut self.xx,
            &mut self.y,
            &mut self.xy,
        ] {
            *sum *= Self::DECAY;
        }
        self.w += 1.0;
        self.x += x;
        self.xx += x * x;
        self.y += y;
        self.xy += x * y;
    }

    /// The mean of `y`, once there is a sample.
    fn mean(&self) -> Option<f64> {
        (self.w > 0.0).then_some(self.y / self.w)
    }

    /// `(a, b)`, once the samples are spread over `x` enough to tell the
    /// slope from the intercept.
    fn fit(&self) -> Option<(f64, f64)> {
        if self.w < 4.0 {
            return None;
        }
        let mx = self.x / self.w;
        let spread = self.xx / self.w - mx * mx;
        if spread < 0.25 {
            return None;
        }
        let b = (self.xy / self.w - mx * self.y / self.w) / spread;
        Some((self.y / self.w - b * mx, b))
    }
}

/// [`BlockCosts`] as the server's own steps have taken them, for steps of
/// one width: the model's time against the rows drafts add, and the
/// drafter's time against the tokens it drafts, each a [`Line`].
///
/// A step reads its tokens back, so a host clock around it is its time.
/// The constants it replaces were measured on one card after a short
/// prompt, and a step's parts do not grow alike with the sequence: at
/// 188,518 positions on a Radeon RX 9070 a plain step is 20.5 ms where the
/// drafter's pass, bounded by `--ctx-size-draft`, is not much longer than
/// after a short prompt, and a verify window's rows share one walk of each
/// full-attention cache.
#[derive(Debug, Clone, Copy, Default)]
struct StepCosts {
    /// Milliseconds of a step's model against its drafted rows.
    model: Line,
    /// Milliseconds of a drafter's pass against the tokens it drafted.
    drafter: Line,
    /// The last costs both lines gave, kept while they cannot give more.
    learned: Option<BlockCosts>,
}

impl StepCosts {
    /// The costs to plan a block by.
    fn costs(&mut self) -> BlockCosts {
        if let (Some((plain, row)), Some(pass)) = (self.model.fit(), self.drafter.mean())
            && plain > 0.0
        {
            // The drafter's cost a token where its samples tell it apart
            // from its cost a pass; otherwise all of it a pass.
            let (pass, token) = self
                .drafter
                .fit()
                .filter(|(c, d)| *c >= 0.0 && *d >= 0.0)
                .unwrap_or((pass, 0.0));
            self.learned = Some(BlockCosts {
                draft: (pass / plain).clamp(0.02, 4.0) as f32,
                row: ((row.max(0.0) + token) / plain).clamp(0.02, 4.0) as f32,
            });
        }
        self.learned.unwrap_or(BlockCosts::PRIOR)
    }
}

struct Sequence {
    state: InklingState,
    prompt: Vec<i32>,
    prefilled: usize,
    /// The token the next decode step consumes: the last one emitted.
    next_token: Option<i32>,
    emitted: u32,
    max_output: u32,
    sampler: Option<Sampler>,
    constraint: Option<Box<ToolConstraint>>,
    /// The newest snapshot of this sequence's prefix, taken here or resumed
    /// from, and the parent of the next one.
    last_snapshot: Option<Arc<SequenceSnapshot>>,
    last_snapshot_position: usize,
    /// Whether this sequence took `last_snapshot` itself.
    last_snapshot_own: bool,
    /// Set when the arena ran out: this sequence retains nothing more.
    retention_disabled: bool,
    /// Resumed from a snapshot of its whole prompt: the first output token
    /// is the snapshot's, emitted on the first grant.
    first_from_snapshot: bool,
    /// Proposes tokens from what this sequence has seen, when the server
    /// speculates.
    spec: Option<SelfSpeculator>,
    /// The trained drafter's picture of this sequence, when the server
    /// drafts with one.
    dspark: Option<DSparkContext>,
    /// With a drafter context: the tokens emitted, which with the prompt
    /// are what its positions were made from.
    emitted_tokens: Vec<i32>,
    /// What the trained drafter's blocks have been worth on this sequence.
    policy: DraftPolicy,
    /// Decode steps taken, tokens drafted for them and drafts kept.
    steps: u32,
    drafted: u32,
    accepted: u32,
    /// Seconds the drafter took for this sequence, its passes waited for.
    draft_seconds: f64,
    /// The tokens drafted for the step in flight.
    draft: Vec<i32>,
    /// The prompt's image spans, in order: first position, rows, and the
    /// first row of `image_rows` that holds them.
    images: SmallVec<[(usize, usize, usize); 2]>,
    /// Every image's rows from the vision tower, encoded at admission.
    image_rows: Option<CudaSlice<f32>>,
}

impl Sequence {
    /// What drafting did for this sequence, as it leaves.
    fn log_drafts(&self, id: RequestId) {
        if self.drafted > 0 {
            tracing::debug!(
                "request {id:?}: {} tokens in {} steps, {} of {} drafted tokens kept, \
                 {:.1} ms a step drafting",
                self.emitted,
                self.steps,
                self.accepted,
                self.drafted,
                1e3 * self.draft_seconds / f64::from(self.steps.max(1)),
            );
        }
    }

    /// Whether a snapshot is due at the position the state has reached.
    fn at_boundary(&self, interval: usize) -> bool {
        let position = self.state.position();
        interval > 0
            && !self.retention_disabled
            && position > self.last_snapshot_position
            && position.is_multiple_of(interval)
    }

    /// Whether what this sequence picks next is the model's argmax and
    /// nothing else, so that another request may inherit it.
    fn picks_the_argmax(&self) -> bool {
        self.sampler.is_none() && self.constraint.is_none()
    }

    /// Take a snapshot at the current position, recording `next` as what
    /// follows it when `record`. An exhausted arena ends this sequence's
    /// retention and is not an error. As `DeviceRuntime`'s `Retention`: the
    /// snapshot before gives up its fixed-size state unless it is the
    /// prompt's last boundary, which a later request is likeliest to want.
    #[allow(clippy::too_many_arguments)]
    fn retain(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &InklingModel,
        arena: &SnapshotArena,
        interval: usize,
        next: i32,
        record: bool,
    ) -> Result<Option<Arc<SequenceSnapshot>>, RuntimeError> {
        let snapshot = self
            .state
            .snapshot(stream, model, arena, self.last_snapshot.clone());
        let mut snapshot = match snapshot {
            Ok(snapshot) => snapshot,
            Err(StateError::SnapshotArenaExhausted) => {
                self.retention_disabled = true;
                return Ok(None);
            }
            Err(error) => return Err(error.into()),
        };
        if record {
            snapshot.set_next_token(next);
        }
        let snapshot = Arc::new(snapshot);
        if self.last_snapshot_own
            && let Some(previous) = self.last_snapshot.as_ref()
        {
            let prompt_tail = self.prompt.len() / interval * interval;
            if previous.position() != prompt_tail {
                previous.yield_state();
            }
        }
        self.last_snapshot_position = snapshot.position();
        self.last_snapshot = Some(Arc::clone(&snapshot));
        self.last_snapshot_own = true;
        Ok(Some(snapshot))
    }

    /// Pick a token from a row of logits, the grammar applied first.
    fn choose(&mut self, logits: &mut [f32], scratch: &mut Vec<(f32, u32)>) -> i32 {
        if let Some(constraint) = self.constraint.as_mut() {
            constraint.mask(logits);
        }
        let token = match self.sampler.as_mut() {
            Some(sampler) => sampler.sample(logits, scratch),
            None => crate::runtime::argmax(logits),
        };
        if let Some(constraint) = self.constraint.as_mut() {
            constraint.observe(token);
        }
        token
    }
}

/// Snapshots a step took, by request.
type Retained = SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>;

/// One card's `inkling2_loop` model, prebuilt passes and live sequences.
pub(crate) struct InklingRuntime {
    stream: Arc<CudaStream>,
    model: Arc<InklingModel>,
    /// Prefill passes, widest first: every power of two up to the chunk.
    passes: Vec<(usize, InklingPass)>,
    /// Decode steps by width, `decode[w - 1]`.
    decode: Vec<InklingDecode>,
    sequences: HashMap<RequestId, Sequence>,
    /// The sequences of the decode step in flight, lifted out of the map so
    /// their states can be borrowed together.
    stepping: Vec<(RequestId, Sequence)>,
    step_tokens: Vec<i32>,
    host_logits: Vec<f32>,
    scratch: Vec<(f32, u32)>,
    eos: SmallVec<[i32; 2]>,
    vocab: u32,
    max_pass_rows: usize,
    arena: SnapshotArena,
    /// Positions between snapshots; zero when the arena holds none.
    retention_interval: usize,
    /// Present when the server speculates with an n-gram drafter.
    spec: Option<SelfSpecFactory>,
    /// Present when the server speculates with a trained DSpark drafter,
    /// and the tokens it drafts a step.
    dspark: Option<DSpark>,
    dspark_drafts: usize,
    /// The drafter context of the sequence that left last and the tokens
    /// its positions were made from: a request that begins as that one did
    /// keeps the context up to where it resumes, which a prefix snapshot
    /// does not hold. Its buffers are the next sequence's either way.
    spare_dspark: Option<(DSparkContext, Vec<i32>)>,
    /// The fewest tokens worth drafting.
    draft_n_min: usize,
    /// What blocks of drafts have cost, by step width: `[w - 1]`.
    step_costs: Vec<StepCosts>,
    /// Seconds the drafter took in the step in flight.
    step_drafting: f64,
    /// Rows of each sequence in a step of windows, and how many it keeps.
    window_lens: Vec<usize>,
    window_keep: Vec<usize>,
    /// The tokens each sequence chose in a step of windows, end to end.
    window_chosen: Vec<i32>,
    /// Present when the server was given a vision projector.
    vision: Option<InklingVisionForward>,
}

impl InklingRuntime {
    pub(crate) fn load(
        device_ordinal: usize,
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let refuse =
            |what: &str| RuntimeError::Inkling(format!("inkling2_loop does not serve {what}"));
        if runtime.prefill_chunk == 0 {
            return Err(RuntimeError::ZeroPrefillChunk);
        }
        if runtime.max_batch == 0 {
            return Err(RuntimeError::ZeroBatchWidth);
        }
        if runtime.max_batch > super::decode::MAX_DECODE_ROWS {
            return Err(RuntimeError::BatchTooWide {
                requested: runtime.max_batch,
                maximum: super::decode::MAX_DECODE_ROWS,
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
                let shape = DSparkConfig::from_gguf(&file, &config)
                    .map_err(|e| RuntimeError::Inkling(format!("drafter: {e}")))?;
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
        if let Some(k) = &config.inkling
            && (k.serving_pass_rows as usize) < max_pass_rows
        {
            return Err(refuse(
                "prefill passes wider than the ring caches the pager counted",
            ));
        }

        let ctx = Cuda::open(device_ordinal)?;
        let stream = Cuda::default_stream(&ctx);
        // What the driver says each stage of the build took, its own
        // rounding and context included.
        let used = |ctx: &Arc<CudaContext>| -> Result<u64, RuntimeError> {
            let (free, total) = llmcuda_cuda::memory_info(ctx)?;
            Ok(total - free)
        };
        let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        let at_start = used(&ctx)?;
        let file = GgufFile::open(model_path)?;
        let mut model = if config.inkling.is_some_and(|k| k.host_embeddings) {
            InklingModel::load_embeddings_on_host(&ctx, &stream, &file)?
        } else {
            InklingModel::load(&ctx, &stream, &file)?
        };
        model.set_kv_cache(config.kv_cache)?;
        model.set_sliding_cache(config.inkling.is_some_and(|k| k.sliding_q8));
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
            super::decode::MAX_DECODE_ROWS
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
                    .inkling
                    .map(|k| k.draft_context as usize)
                    .filter(|keep| *keep > 0);
                let dspark = DSpark::load(
                    &ctx,
                    &stream,
                    file,
                    &model,
                    max_pass_rows.max(super::decode::MAX_DECODE_ROWS),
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
                let build = if config.inkling.is_some_and(|k| k.vision_on_demand) {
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

        let mut eos: SmallVec<[i32; 2]> = SmallVec::new();
        if runtime.stop_on_eos {
            for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
                if let Some(token) = file.get_u32(key)
                    && !eos.contains(&(token as i32))
                {
                    eos.push(token as i32);
                }
            }
        }
        let arena = SnapshotArena::new(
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

    /// As [`Self::admit`], for a sequence that will resume at `prefix`:
    /// what its drafter context starts with.
    fn admit_at(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
        prefix: usize,
    ) -> Result<(), RuntimeError> {
        if self.sequences.contains_key(&req.id) {
            return Err(RuntimeError::DuplicateRequest(req.id));
        }
        if prompt.len() != req.prompt_tokens as usize {
            return Err(RuntimeError::PromptLength {
                declared: req.prompt_tokens,
                actual: prompt.len(),
            });
        }
        if let Some(&token) = prompt
            .iter()
            .find(|&&token| token < 0 || token as u32 >= self.vocab)
        {
            return Err(RuntimeError::TokenOutOfRange {
                token,
                vocab: self.vocab,
            });
        }
        let (spans, image_rows) = self.encode_images(&images, prompt.len())?;
        // The whole sequence's cache, reserved for its whole life, and room
        // past its end for the drafts of its last step.
        let drafts = self
            .spec
            .as_ref()
            .map_or(0, SelfSpecFactory::max_draft_tokens)
            .max(self.dspark_drafts);
        let dspark = match &self.dspark {
            Some(dspark) => {
                let positions = req.full_seq_len() as usize + drafts;
                // The last sequence's buffers if they are the right ones,
                // freed before new ones are made if not.
                let spare = self
                    .spare_dspark
                    .take()
                    .filter(|(context, _)| dspark.context_fits(context, positions));
                let context = match spare {
                    Some((mut context, tokens)) => {
                        // Its context too, when this prompt is that
                        // sequence's tokens up to where it resumes.
                        let shared = prefix > 0
                            && prefix <= prompt.len()
                            && tokens.get(..prefix) == Some(&prompt[..prefix]);
                        if !(shared && context.rewind(prefix)) {
                            context.restart(prefix);
                        }
                        context
                    }
                    None => {
                        let mut context = dspark.new_context(&self.stream, positions)?;
                        context.restart(prefix);
                        context
                    }
                };
                Some(context)
            }
            None => None,
        };
        let state = InklingState::bounded(
            &self.stream,
            &self.model,
            req.full_seq_len() as usize + drafts,
            self.max_pass_rows,
        )?;
        self.sequences.insert(
            req.id,
            Sequence {
                state,
                prompt,
                prefilled: 0,
                next_token: None,
                emitted: 0,
                max_output: req.max_output_tokens,
                sampler: (!sampling.is_greedy()).then(|| Sampler::new(sampling)),
                constraint,
                last_snapshot: None,
                last_snapshot_position: 0,
                last_snapshot_own: false,
                retention_disabled: false,
                first_from_snapshot: false,
                spec: self.spec.as_ref().map(SelfSpecFactory::new_speculator),
                emitted_tokens: Vec::with_capacity(match dspark {
                    Some(_) => req.max_output_tokens as usize,
                    None => 0,
                }),
                dspark,
                policy: DraftPolicy::new(),
                steps: 0,
                drafted: 0,
                accepted: 0,
                draft_seconds: 0.0,
                draft: Vec::with_capacity(drafts),
                images: spans,
                image_rows,
            },
        );
        Ok(())
    }

    /// Encode a request's images into one device buffer, rows in placement
    /// order, and say where each span sits. The one device allocation a
    /// request makes, at admission.
    #[allow(clippy::type_complexity)]
    fn encode_images(
        &mut self,
        images: &[SequenceImage],
        prompt_len: usize,
    ) -> Result<(SmallVec<[(usize, usize, usize); 2]>, Option<CudaSlice<f32>>), RuntimeError> {
        let mut spans = SmallVec::new();
        if images.is_empty() {
            return Ok((spans, None));
        }
        let vision = self.vision.as_mut().ok_or(RuntimeError::VisionNotEnabled)?;
        let placements: SmallVec<[_; 2]> = images.iter().map(|i| i.placement).collect();
        validate_placements(&placements, prompt_len).map_err(RuntimeError::ImagePlacement)?;
        let merge = vision.config().spatial_merge;
        let hidden = vision.config().projection_dim as usize;
        let total: usize = images.iter().map(|i| i.placement.tokens()).sum();
        let rows = Cuda::alloc_zeros::<f32>(&self.stream, total * hidden)?;
        let mut row = 0usize;
        for image in images {
            let (mh, mw) = (image.image.grid_h / merge, image.image.grid_w / merge);
            if (image.placement.grid_h, image.placement.grid_w) != (mh, mw) {
                return Err(RuntimeError::ImagePlacement(format!(
                    "placement grid {}x{} does not match the preprocessed {mh}x{mw}",
                    image.placement.grid_h, image.placement.grid_w
                )));
            }
            // The server preprocessed for this tower: raster patches.
            let pre = PreprocessedInklingImage {
                patches: image.image.patches.clone(),
                grid_w: image.image.grid_w,
                grid_h: image.image.grid_h,
            };
            let out = vision
                .encode(&pre)
                .map_err(|e| RuntimeError::Vision(e.to_string()))?;
            let tokens = image.placement.tokens();
            // SAFETY: both views lie inside their buffers.
            let src = unsafe { subslice(&self.stream, out, 0, tokens * hidden) };
            let mut dst = unsafe { subslice(&self.stream, &rows, row * hidden, tokens * hidden) };
            Cuda::copy_all(&self.stream, &*src, &mut *dst)?;
            spans.push((image.placement.start, tokens, row));
            row += tokens;
        }
        Cuda::synchronize(&self.stream)?;
        vision.release();
        Ok((spans, Some(rows)))
    }

    /// Keep a leaving sequence's drafter context and the tokens it was
    /// made from, in place of the one kept before.
    fn keep_context(&mut self, seq: Sequence) {
        let Sequence {
            dspark,
            mut prompt,
            emitted_tokens,
            ..
        } = seq;
        if let Some(context) = dspark {
            prompt.extend_from_slice(&emitted_tokens);
            prompt.truncate(context.end());
            // The one before goes first: the card may not hold three.
            self.spare_dspark = None;
            self.spare_dspark = Some((context, prompt));
        }
    }

    /// What drafting did for a sequence as it leaves, and what blocks
    /// cost a step of one sequence by then.
    fn log_drafts(&self, id: RequestId, seq: &Sequence) {
        seq.log_drafts(id);
        if seq.drafted > 0
            && let Some(costs) = self.step_costs.first().and_then(|c| c.learned)
        {
            tracing::debug!(
                "a block of drafts costs {:.2} of a plain step and {:.2} a token",
                costs.draft,
                costs.row
            );
        }
    }

    /// Copy one row of logits to the host and let the sequence choose.
    fn choose_from(
        stream: &Arc<CudaStream>,
        logits: &cudarc::driver::CudaSlice<f32>,
        row: usize,
        host: &mut [f32],
        scratch: &mut Vec<(f32, u32)>,
        seq: &mut Sequence,
    ) -> Result<i32, RuntimeError> {
        let vocab = host.len();
        // SAFETY: the row lies inside `logits`, which outlives the view.
        let view = unsafe { subslice(stream, logits, row * vocab, vocab) };
        Cuda::copy_to_host(stream, &*view, 0, host)?;
        Ok(seq.choose(host, scratch))
    }

    /// Record a chosen token: an end-of-sequence token ends the request and
    /// is not emitted; anything else is, and feeds the next step.
    fn emit(
        eos: &[i32],
        id: RequestId,
        token: i32,
        seq: &mut Sequence,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) {
        if eos.contains(&token) {
            seq.emitted = seq.max_output;
            seq.next_token = None;
            stopped.push(id);
        } else {
            generated.push((id, token));
            seq.emitted += 1;
            seq.next_token = Some(token);
            if seq.dspark.is_some() {
                seq.emitted_tokens.push(token);
            }
            if let Some(spec) = seq.spec.as_mut() {
                spec.observe(token);
            }
        }
    }

    /// Draft for every sequence of the step, and whether any drafted.
    ///
    /// A draft is cut to what the sequence may still emit, to the rows left
    /// before its next retention boundary (a window may land on one, never
    /// cross it), and dropped when shorter than `draft_n_min`. Then the
    /// longest drafts give up tokens until the step's rows fit.
    fn draft(&mut self) -> Result<bool, RuntimeError> {
        let widest = self.decode.len();
        let mut rows = self.stepping.len();
        self.step_drafting = 0.0;
        let step_costs = &mut self.step_costs[rows - 1];
        let costs = step_costs.costs();
        for (_, seq) in &mut self.stepping {
            seq.draft.clear();
            let mut room = (seq.max_output - seq.emitted).saturating_sub(1) as usize;
            if self.retention_interval > 0 && !seq.retention_disabled {
                let position = seq.state.position();
                let to_boundary = self.retention_interval - position % self.retention_interval;
                room = room.min(to_boundary - 1);
            }
            if let Some(spec) = seq.spec.as_mut() {
                spec.propose_into(&mut seq.draft);
            } else if let (Some(dspark), Some(context)) =
                (self.dspark.as_mut(), seq.dspark.as_mut())
            {
                let wanted = seq
                    .policy
                    .choose(self.draft_n_min, self.dspark_drafts, costs)
                    .min(room);
                if wanted > 0 && wanted >= self.draft_n_min {
                    // The draft reads its tokens back, so this is the
                    // drafter's whole time and not its enqueueing.
                    let started = std::time::Instant::now();
                    dspark.draft(
                        &self.stream,
                        &self.model,
                        context,
                        seq.next_token.expect("a stepping sequence has a token"),
                        wanted,
                        seq.state.position(),
                        &mut seq.draft,
                    )?;
                    let seconds = started.elapsed().as_secs_f64();
                    seq.draft_seconds += seconds;
                    self.step_drafting += seconds;
                    step_costs
                        .drafter
                        .add(seq.draft.len() as f64, 1e3 * seconds);
                    tracing::trace!(
                        "draft after position {}: {:?}",
                        seq.state.position(),
                        seq.draft
                    );
                }
            } else {
                continue;
            }
            seq.draft.truncate(room);
            if seq.draft.len() < self.draft_n_min {
                seq.draft.clear();
            }
            rows += seq.draft.len();
        }
        while rows > widest {
            let longest = self
                .stepping
                .iter_mut()
                .map(|(_, seq)| &mut seq.draft)
                .max_by_key(|draft| draft.len())
                .expect("a step has sequences");
            longest.pop();
            rows -= 1;
        }
        Ok(rows > self.stepping.len())
    }

    /// One step over `self.stepping` with at least one draft: every
    /// sequence's next token and its drafts as a window, and from each
    /// window the tokens the model itself chooses, for as long as they are
    /// the drafted ones.
    fn step_windows(
        &mut self,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
        retained: &mut Retained,
    ) -> Result<(), RuntimeError> {
        self.window_lens.clear();
        self.step_tokens.clear();
        for (_, seq) in &self.stepping {
            self.window_lens.push(1 + seq.draft.len());
            self.step_tokens
                .push(seq.next_token.expect("a stepping sequence has a token"));
            self.step_tokens.extend(&seq.draft);
        }
        let rows = self.step_tokens.len();
        let decode = &mut self.decode[rows - 1];
        {
            let mut states: SmallVec<[&mut InklingState; 8]> = self
                .stepping
                .iter_mut()
                .map(|(_, s)| &mut s.state)
                .collect();
            decode.step_windows(
                &self.stream,
                &mut states,
                &self.window_lens,
                &self.step_tokens,
            )?;
        }
        decode.logits(&self.stream)?;

        // Row j of a window is the model after the next token and j
        // drafts. Its choice is emitted; the row after it stands only if
        // that choice is the draft it was computed from.
        self.window_keep.clear();
        self.window_chosen.clear();
        let mut row = 0;
        for (_, seq) in &mut self.stepping {
            let len = 1 + seq.draft.len();
            let mut kept = 0;
            for j in 0..len {
                let token = Self::choose_from(
                    &self.stream,
                    decode.head_logits(),
                    row + j,
                    &mut self.host_logits,
                    &mut self.scratch,
                    seq,
                )?;
                self.window_chosen.push(token);
                kept += 1;
                if j + 1 == len || token != seq.draft[j] || self.eos.contains(&token) {
                    break;
                }
            }
            if let Some(spec) = seq.spec.as_mut()
                && !seq.draft.is_empty()
            {
                spec.accept(kept - 1);
            }
            seq.steps += 1;
            seq.drafted += seq.draft.len() as u32;
            seq.accepted += kept as u32 - 1;
            if seq.dspark.is_some() && !seq.draft.is_empty() {
                seq.policy.observe(seq.draft.len(), kept - 1);
            }
            self.window_keep.push(kept);
            row += len;
        }
        {
            let mut states: SmallVec<[&mut InklingState; 8]> = self
                .stepping
                .iter_mut()
                .map(|(_, s)| &mut s.state)
                .collect();
            decode.commit(&self.stream, &mut states, &self.window_keep)?;
        }
        // The rows each sequence kept are context now.
        if let (Some(dspark), Some(planes)) = (self.dspark.as_mut(), decode.features()) {
            let mut row = 0;
            for (((_, seq), kept), len) in self
                .stepping
                .iter_mut()
                .zip(&self.window_keep)
                .zip(&self.window_lens)
            {
                if let Some(context) = seq.dspark.as_mut() {
                    dspark.inject(
                        &self.stream,
                        &self.model,
                        planes,
                        rows,
                        row,
                        *kept,
                        context,
                        seq.state.position() - kept,
                    )?;
                }
                row += len;
            }
        }
        let mut at = 0;
        for ((id, seq), kept) in self.stepping.iter_mut().zip(&self.window_keep) {
            let chosen = &self.window_chosen[at..at + kept];
            at += kept;
            let last = *chosen.last().expect("a window keeps a row");
            if seq.at_boundary(self.retention_interval) {
                let record = seq.sampler.is_none();
                if let Some(snapshot) = seq.retain(
                    &self.stream,
                    &self.model,
                    &self.arena,
                    self.retention_interval,
                    last,
                    record,
                )? {
                    retained.push((*id, snapshot));
                }
            }
            for token in chosen {
                Self::emit(&self.eos, *id, *token, seq, generated, stopped);
            }
        }
        Ok(())
    }

    /// One decode step over `self.stepping`, and a token chosen for each.
    fn step_decodes(
        &mut self,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
        retained: &mut Retained,
    ) -> Result<(), RuntimeError> {
        let width = self.stepping.len();
        if width == 0 {
            return Ok(());
        }
        if width > self.decode.len() {
            return Err(RuntimeError::BatchTooWide {
                requested: width,
                maximum: self.decode.len(),
            });
        }
        // The step's time but the drafter's, for the costs of the next
        // blocks; a step that took a snapshot also copied it out, which is
        // not what a block costs.
        let started = std::time::Instant::now();
        let snapshots = retained.len();
        let rows = if self.draft()? {
            self.step_windows(generated, stopped, retained)?;
            self.window_lens.iter().sum()
        } else {
            self.step_plain(generated, stopped, retained)?;
            width
        };
        if self.dspark.is_some() && retained.len() == snapshots {
            let seconds = started.elapsed().as_secs_f64() - self.step_drafting;
            self.step_costs[width - 1]
                .model
                .add((rows - width) as f64, 1e3 * seconds);
        }
        Ok(())
    }

    /// [`Self::step_decodes`]' step when no sequence drafted: a row each.
    fn step_plain(
        &mut self,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
        retained: &mut Retained,
    ) -> Result<(), RuntimeError> {
        let width = self.stepping.len();
        let decode = &mut self.decode[width - 1];
        {
            let mut states: SmallVec<[&mut InklingState; 8]> = self
                .stepping
                .iter_mut()
                .map(|(_, s)| &mut s.state)
                .collect();
            decode.step(&self.stream, &mut states, &self.step_tokens)?;
        }
        if let (Some(dspark), Some(planes)) = (self.dspark.as_mut(), decode.features()) {
            for (row, (_, seq)) in self.stepping.iter_mut().enumerate() {
                if let Some(context) = seq.dspark.as_mut() {
                    dspark.inject(
                        &self.stream,
                        &self.model,
                        planes,
                        width,
                        row,
                        1,
                        context,
                        seq.state.position() - 1,
                    )?;
                }
            }
        }
        decode.logits(&self.stream)?;
        for (row, (id, seq)) in self.stepping.iter_mut().enumerate() {
            seq.steps += 1;
            let token = Self::choose_from(
                &self.stream,
                decode.head_logits(),
                row,
                &mut self.host_logits,
                &mut self.scratch,
                seq,
            )?;
            // The token just chosen is what follows the prefix the state
            // now holds.
            if seq.at_boundary(self.retention_interval) {
                let record = seq.sampler.is_none();
                if let Some(snapshot) = seq.retain(
                    &self.stream,
                    &self.model,
                    &self.arena,
                    self.retention_interval,
                    token,
                    record,
                )? {
                    retained.push((*id, snapshot));
                }
            }
            Self::emit(&self.eos, *id, token, seq, generated, stopped);
        }
        Ok(())
    }
}

impl ModelRuntime for InklingRuntime {
    fn refuse(&self, what: &str) -> RuntimeError {
        RuntimeError::Inkling(format!("inkling2_loop does not serve {what}"))
    }

    fn slots(&self) -> SnapshotSlots {
        self.arena.slots()
    }

    fn admit(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<u32, RuntimeError> {
        self.admit_at(req, prompt, images, sampling, constraint, 0)?;
        Ok(0)
    }

    /// Admit a request whose prompt begins with the prefix `snapshot`
    /// holds: the state is restored and prefill continues from there.
    fn admit_restored(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        snapshot: Arc<SequenceSnapshot>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<(), RuntimeError> {
        let prefix = snapshot.position();
        if prefix > prompt.len() {
            return Err(RuntimeError::SnapshotPrefix {
                snapshot: prefix,
                prompt: prompt.len(),
            });
        }
        self.admit_at(req, prompt, images, sampling, constraint, prefix)?;
        let seq = self
            .sequences
            .get_mut(&req.id)
            .expect("admit inserted the request");
        if let Err(error) = seq.state.restore(&self.stream, &self.model, &snapshot) {
            self.sequences.remove(&req.id);
            return Err(error.into());
        }
        seq.prefilled = prefix;
        seq.last_snapshot_position = prefix;
        // A snapshot restores the model's state, not the drafter's: its
        // context is the last sequence's up to here if this prompt begins
        // as that one did, and starts over here if not (`admit_at`).
        if let Some(spec) = seq.spec.as_mut() {
            spec.observe_all(&seq.prompt[..prefix]);
        }
        if prefix == seq.prompt.len() {
            seq.next_token = snapshot.next_token();
            seq.first_from_snapshot = true;
        }
        seq.last_snapshot = Some(snapshot);
        Ok(())
    }

    fn remove(&mut self, id: RequestId) -> bool {
        let Some(seq) = self.sequences.remove(&id) else {
            return false;
        };
        self.log_drafts(id, &seq);
        self.keep_context(seq);
        true
    }

    fn execute(&mut self, scheduled: BatchDescription) -> Result<RuntimeStep, RuntimeError> {
        let mut generated = SmallVec::new();
        let mut stopped = SmallVec::new();
        let mut retained: Retained = SmallVec::new();

        // Decodes first, all of them in one step.
        self.stepping.clear();
        self.step_tokens.clear();
        for item in &scheduled.decodes {
            let seq = self
                .sequences
                .remove(&item.id)
                .ok_or(RuntimeError::UnknownRequest(item.id))?;
            match seq.next_token {
                Some(token) if seq.emitted < seq.max_output => {
                    self.step_tokens.push(token);
                    self.stepping.push((item.id, seq));
                }
                // Nothing to feed: the request is finished and this step's
                // sweep will collect it.
                _ => {
                    self.sequences.insert(item.id, seq);
                }
            }
        }
        let outcome = self.step_decodes(&mut generated, &mut stopped, &mut retained);
        // Back into the map whatever happened, so a failed step leaves
        // every sequence removable.
        for (id, seq) in self.stepping.drain(..) {
            self.sequences.insert(id, seq);
        }
        outcome?;

        for item in &scheduled.prefills {
            let seq = self
                .sequences
                .get_mut(&item.id)
                .ok_or(RuntimeError::UnknownRequest(item.id))?;
            let mut left = (item.tokens as usize).min(seq.prompt.len() - seq.prefilled);
            // A whole-prompt resume has nothing to prefill: its first token
            // is the one the snapshot recorded.
            if seq.first_from_snapshot {
                seq.first_from_snapshot = false;
                if seq.max_output > 0 {
                    let token = seq.next_token.ok_or(RuntimeError::SnapshotPrefix {
                        snapshot: seq.prefilled,
                        prompt: seq.prompt.len(),
                    })?;
                    if let Some(constraint) = seq.constraint.as_mut() {
                        constraint.observe(token);
                    }
                    Self::emit(&self.eos, item.id, token, seq, &mut generated, &mut stopped);
                }
            }
            while left > 0 {
                // A piece ends at a retention boundary, never across one.
                let reach = match self.retention_interval {
                    0 => left,
                    _ if seq.retention_disabled => left,
                    interval => left.min(interval - seq.prefilled % interval),
                };
                let (rows, pass) = self
                    .passes
                    .iter_mut()
                    .find(|(rows, _)| *rows <= reach)
                    .expect("the narrowest pass is one row");
                let rows = *rows;
                {
                    // The image rows this piece covers, in place of their
                    // placeholder tokens.
                    let mut given: SmallVec<[GivenRows<'_>; 2]> = SmallVec::new();
                    if let Some(image_rows) = seq.image_rows.as_ref() {
                        let (lo, hi) = (seq.prefilled, seq.prefilled + rows);
                        for &(start, tokens, first) in &seq.images {
                            let (from, to) = (start.max(lo), (start + tokens).min(hi));
                            if from < to {
                                given.push(GivenRows {
                                    at: from - lo,
                                    from: image_rows,
                                    first: first + (from - start),
                                    rows: to - from,
                                });
                            }
                        }
                    }
                    pass.run_with_rows(
                        &self.stream,
                        &mut [Segment {
                            state: &mut seq.state,
                            rows,
                        }],
                        &seq.prompt[seq.prefilled..seq.prefilled + rows],
                        &given,
                        None,
                    )?;
                    if let (Some(dspark), Some(context), Some(planes)) =
                        (self.dspark.as_mut(), seq.dspark.as_mut(), pass.features())
                    {
                        dspark.inject(
                            &self.stream,
                            &self.model,
                            planes,
                            rows,
                            0,
                            rows,
                            context,
                            seq.prefilled,
                        )?;
                    }
                }
                if let Some(spec) = seq.spec.as_mut() {
                    spec.observe_all(&seq.prompt[seq.prefilled..seq.prefilled + rows]);
                }
                seq.prefilled += rows;
                left -= rows;
                // The prompt's last row yields the first output token; a
                // boundary inside the prompt yields the model's own
                // prediction, recorded so that a request resuming there
                // with nothing left to prefill knows what follows.
                let first = seq.prefilled == seq.prompt.len() && seq.max_output > 0;
                let boundary = seq.at_boundary(self.retention_interval);
                if !first && !boundary {
                    continue;
                }
                pass.logits(&self.stream, rows - 1, 1)?;
                let (token, record) = if first {
                    let record = seq.picks_the_argmax();
                    let token = Self::choose_from(
                        &self.stream,
                        pass.head_logits(),
                        0,
                        &mut self.host_logits,
                        &mut self.scratch,
                        seq,
                    )?;
                    (token, record)
                } else {
                    let vocab = self.host_logits.len();
                    // SAFETY: the first row of the pass's logits.
                    let view = unsafe { subslice(&self.stream, pass.head_logits(), 0, vocab) };
                    Cuda::copy_to_host(&self.stream, &*view, 0, &mut self.host_logits)?;
                    (crate::runtime::argmax(&self.host_logits), true)
                };
                if boundary
                    && let Some(snapshot) = seq.retain(
                        &self.stream,
                        &self.model,
                        &self.arena,
                        self.retention_interval,
                        token,
                        record,
                    )?
                {
                    retained.push((item.id, snapshot));
                }
                if first {
                    Self::emit(&self.eos, item.id, token, seq, &mut generated, &mut stopped);
                }
            }
        }

        let completed: SmallVec<[RequestId; 3]> = self
            .sequences
            .iter()
            .filter_map(|(&id, seq)| {
                (seq.prefilled == seq.prompt.len() && seq.emitted >= seq.max_output).then_some(id)
            })
            .collect();
        for id in &completed {
            if let Some(seq) = self.sequences.remove(id) {
                self.log_drafts(*id, &seq);
                self.keep_context(seq);
            }
        }
        Ok(RuntimeStep {
            scheduled,
            generated,
            completed,
            stopped,
            retained,
            decisions: SmallVec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{BlockCosts, DraftPolicy, Line, StepCosts};

    const PRIOR: BlockCosts = BlockCosts::PRIOR;

    #[test]
    fn a_new_sequence_drafts_and_a_kept_record_asks_for_the_whole_block() {
        let mut policy = DraftPolicy::new();
        let first = policy.choose(0, 7, PRIOR);
        assert!(first >= 1, "the prior is worth a block");
        for _ in 0..40 {
            let n = policy.choose(0, 7, PRIOR);
            assert!(n >= 1);
            policy.observe(n, n);
        }
        assert_eq!(policy.choose(0, 7, PRIOR), 7);
        // Never more than the drafter's block, and never fewer than asked.
        assert_eq!(policy.choose(0, 3, PRIOR), 3);
        assert_eq!(policy.choose(5, 7, PRIOR), 7);
    }

    #[test]
    fn a_rejected_record_stops_drafting_but_for_a_probe() {
        let mut policy = DraftPolicy::new();
        let mut drafted = Vec::new();
        for _ in 0..64 {
            let n = policy.choose(0, 7, PRIOR);
            drafted.push(n);
            if n > 0 {
                policy.observe(n, 0);
            }
        }
        // Blocks until the record says otherwise, then one draft in every
        // `PROBE_EVERY` steps.
        assert!(drafted[0] >= 1);
        let tail = &drafted[32..];
        assert_eq!(
            tail.iter().filter(|n| **n > 0).count(),
            tail.len() / DraftPolicy::PROBE_EVERY as usize
        );
        assert!(tail.iter().all(|n| *n <= 1));
        // And a record that turns comes back.
        for _ in 0..200 {
            let n = policy.choose(0, 7, PRIOR);
            if n > 0 {
                policy.observe(n, n);
            }
        }
        assert_eq!(policy.choose(0, 7, PRIOR), 7);
    }

    #[test]
    fn a_block_is_cut_where_the_record_falls_off() {
        // The first two drafts kept nine times in ten, the third never.
        let mut policy = DraftPolicy::new();
        let mut asked = Vec::new();
        for step in 0..300 {
            let n = policy.choose(0, 7, PRIOR);
            asked.push(n);
            if n > 0 {
                let kept = if step % 10 == 0 { 0 } else { n.min(2) };
                policy.observe(n, kept);
            }
        }
        // Where blocks grow, one of two kept whole is followed by one of
        // five, which is cut at two; the record's own choice is two.
        let tail = &asked[200..];
        assert!(tail.iter().all(|n| *n == 2 || *n == 5), "{tail:?}");
        assert!(tail.contains(&2));
        assert_eq!(tail.contains(&5), DraftPolicy::GROWS);
        policy.run = 0;
        assert_eq!(policy.choose(0, 7, PRIOR), 2);
    }

    #[test]
    #[cfg(feature = "qwen")]
    fn a_block_kept_whole_is_followed_by_a_longer_one() {
        let mut policy = DraftPolicy::new();
        // A record that says one draft is not worth a step...
        for _ in 0..40 {
            policy.observe(1, 0);
        }
        assert_eq!(policy.choose(0, 7, PRIOR), 0);
        // ...and a probe that was kept: three next, then seven.
        policy.observe(1, 1);
        assert_eq!(policy.choose(0, 7, PRIOR), 3);
        policy.observe(3, 3);
        assert_eq!(policy.choose(0, 7, PRIOR), 7);
        // A block cut short ends the run.
        policy.observe(7, 2);
        assert!(policy.choose(0, 7, PRIOR) < 7);
    }

    #[test]
    fn a_floor_above_what_is_worth_asking_for_asks_for_nothing() {
        // First drafts kept half the time: one draft is not worth its
        // step, and six are worth less.
        let mut policy = DraftPolicy::new();
        for step in 0..200 {
            let n = policy.choose(0, 7, PRIOR);
            if n > 0 {
                policy.observe(n, step % 2);
            }
        }
        // Nothing but the probes, and those honour the floor.
        let asked: Vec<usize> = (0..4 * DraftPolicy::PROBE_EVERY)
            .map(|_| policy.choose(6, 7, PRIOR))
            .filter(|n| *n > 0)
            .collect();
        assert_eq!(asked, [6; 4]);
    }

    #[test]
    fn what_was_not_verified_is_not_recorded() {
        let mut policy = DraftPolicy::new();
        policy.observe(5, 2);
        assert!(policy.kept[0] > DraftPolicy::PRIOR);
        assert!(policy.kept[1] > DraftPolicy::PRIOR);
        assert!(policy.kept[2] < DraftPolicy::PRIOR);
        assert_eq!(policy.kept[3], DraftPolicy::PRIOR);
        assert_eq!(policy.kept[4], DraftPolicy::PRIOR);
    }

    #[test]
    fn a_line_finds_its_slope_once_the_samples_spread() {
        let mut line = Line::default();
        // One x only: a mean, no slope.
        for _ in 0..10 {
            line.add(0.0, 20.0);
        }
        assert_eq!(line.mean(), Some(20.0));
        assert!(line.fit().is_none());
        // Steps of 0, 2 and 5 drafted rows at 20 ms and 1.5 a row.
        for x in [0.0, 2.0, 5.0].iter().cycle().take(30) {
            line.add(*x, 20.0 + 1.5 * x);
        }
        let (a, b) = line.fit().expect("spread");
        assert!((a - 20.0).abs() < 1e-9 && (b - 1.5).abs() < 1e-9, "{a} {b}");
        // And follows a step that grows: the old samples fade.
        for x in [0.0, 2.0, 5.0].iter().cycle().take(600) {
            line.add(*x, 30.0 + 1.5 * x);
        }
        let (a, _) = line.fit().unwrap();
        assert!((a - 30.0).abs() < 0.01, "{a}");
    }

    #[test]
    fn costs_are_the_prior_until_steps_tell_them_and_then_the_steps() {
        let mut costs = StepCosts::default();
        assert_eq!(costs.costs(), PRIOR);
        // A 20 ms step, 1.6 ms a drafted row, a 3 ms pass and 0.4 a token.
        for n in [0.0, 1.0, 3.0, 7.0].iter().cycle().take(40) {
            costs.model.add(*n, 20.0 + 1.6 * n);
            if *n > 0.0 {
                costs.drafter.add(*n, 3.0 + 0.4 * n);
            }
        }
        let learned = costs.costs();
        assert!((learned.draft - 0.15).abs() < 1e-4, "{learned:?}");
        assert!((learned.row - 0.10).abs() < 1e-4, "{learned:?}");
        // Kept while the samples no longer tell the slope.
        for _ in 0..400 {
            costs.model.add(7.0, 31.2);
        }
        assert_eq!(costs.costs(), learned);
    }

    #[test]
    fn cheaper_blocks_are_worth_drafting_where_the_prior_drafts_none() {
        // Every draft kept half the time: at the prior's costs one draft
        // is worth 1.5 tokens for 1.65 steps, and no block is worth a step.
        let mut policy = DraftPolicy::new();
        policy.kept = [0.5; DraftPolicy::LONGEST];
        assert_eq!(policy.choose(0, 7, PRIOR), 0);
        let cheap = BlockCosts {
            draft: 0.15,
            row: 0.15,
        };
        assert!(policy.choose(0, 7, cheap) >= 1);
    }
}
