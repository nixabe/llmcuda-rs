//! The serving runtime for `qwen4exp`: what a worker's device thread runs in
//! place of [`crate::runtime::DeviceRuntime`] for this architecture.
//!
//! It answers the same commands — admit, remove, execute a scheduler step —
//! and returns the same step record, so the scheduler, the pager and the
//! engine above it are unchanged. Every token is chosen on the host from a
//! row of logits, greedy or sampled, grammar applied first.
//!
//! What it does not do, each refused where it is asked for: prefix
//! snapshots (a request never resumes from another's cache), images,
//! decision requests, and drafting of any kind. A decode step advances its
//! sequences one after another through the one-position pass: the weights
//! are read once a sequence, not once a step.
//!
//! Nothing is allocated per step. Prefill passes are prebuilt at every power
//! of two up to [`SERVING_PASS_ROWS`], so a grant of any length is a handful
//! of exact passes, and any cut of a prompt into passes reaches the same
//! logits (`qwen4_forward.rs`).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_grammar::ToolConstraint;
use llmcuda_model::ModelConfig;
use llmcuda_model::config::EngramStore;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use smallvec::SmallVec;

use super::{EngramPlacement, Qwen4Error, Qwen4Model, Qwen4Pass, Qwen4State};
use crate::image::SequenceImage;
use crate::runtime::{RuntimeConfig, RuntimeError, RuntimeStep};
use crate::sampling::{Sampler, SamplingParams};
use crate::state::{SnapshotArena, SnapshotArenaSize, SnapshotSlots};

/// The widest prefill pass this runtime builds. Each pass holds its own
/// scratch, and the passes together about twice the widest's.
pub const SERVING_PASS_ROWS: usize = 512;

/// Most widest passes a prefill grant runs as one group, layer by layer
/// (`Qwen4Pass::run_group`): a scheduler step grants a sequence at most
/// 2,048 positions, four passes of 512.
pub const SERVING_GROUP_PASSES: usize = 4;

/// Narrowest pass run in groups: below this a pass's experts are on the
/// vector dots and nothing is shared across a group.
const GROUP_MIN_ROWS: usize = 32;

impl From<Qwen4Error> for RuntimeError {
    fn from(error: Qwen4Error) -> Self {
        Self::Qwen4(error.0)
    }
}

struct Sequence {
    state: Qwen4State,
    prompt: Vec<i32>,
    prefilled: usize,
    /// The token the next decode step consumes: the last one emitted.
    next_token: Option<i32>,
    emitted: u32,
    max_output: u32,
    sampler: Option<Sampler>,
    constraint: Option<Box<ToolConstraint>>,
}

impl Sequence {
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

/// One card's `qwen4exp` model, prebuilt passes and live sequences.
pub(crate) struct Qwen4Runtime {
    stream: Arc<CudaStream>,
    model: Qwen4Model,
    /// Prefill passes, widest first: every power of two down to one, which
    /// is also the decode step.
    passes: Vec<(usize, Qwen4Pass)>,
    sequences: HashMap<RequestId, Sequence>,
    host_logits: Vec<f32>,
    scratch: Vec<(f32, u32)>,
    /// One pass's tokens, widened for the forward.
    pass_tokens: Vec<u32>,
    eos: SmallVec<[i32; 2]>,
    vocab: u32,
    /// Holds nothing: this runtime keeps no snapshots.
    arena: SnapshotArena,
}

impl Qwen4Runtime {
    pub(crate) fn load(
        device_ordinal: usize,
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let refuse = |what: &str| RuntimeError::Qwen4(format!("qwen4exp does not serve {what}"));
        if runtime.prefill_chunk == 0 {
            return Err(RuntimeError::ZeroPrefillChunk);
        }
        if runtime.max_batch == 0 {
            return Err(RuntimeError::ZeroBatchWidth);
        }
        if runtime.spec.is_some() || runtime.mtp_drafts > 0 || runtime.dflash.is_some() {
            return Err(refuse("speculative decoding"));
        }
        if runtime.mmproj.is_some() {
            return Err(refuse("images"));
        }
        let placement = match config.qwen4 {
            Some(q4) => match q4.engram_store {
                EngramStore::Device => EngramPlacement::Device,
                EngramStore::Host => EngramPlacement::Host,
                EngramStore::Mapped => EngramPlacement::Mapped,
            },
            None => return Err(refuse("a model that is not qwen4exp")),
        };

        let ctx = Cuda::open(device_ordinal)?;
        let stream = Cuda::default_stream(&ctx);
        let used = || -> Result<u64, RuntimeError> {
            let (free, total) = llmcuda_cuda::memory_info(&ctx)?;
            Ok(total - free)
        };
        let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        let at_start = used()?;
        let file = Arc::new(GgufFile::open(model_path)?);
        let table = match &runtime.engram_table {
            Some(path) => Some(Arc::new(GgufFile::open(path)?)),
            None => None,
        };
        let mut model = Qwen4Model::load_with_table(
            &ctx,
            &stream,
            &file,
            placement,
            table.as_ref(),
            runtime.host_expert_layers,
        )?;
        model.set_kv_cache(config.kv_cache)?;
        let after_weights = used()?;

        let mut passes = Vec::new();
        let widest = runtime.prefill_chunk.min(SERVING_PASS_ROWS);
        let mut width = widest.next_power_of_two();
        if width > widest {
            width /= 2;
        }
        while width >= 1 {
            passes.push((width, Qwen4Pass::new(&ctx, &stream, &model, width)?));
            width /= 2;
        }
        if passes[0].0 >= GROUP_MIN_ROWS {
            passes[0]
                .1
                .reserve_group(&stream, &model, SERVING_GROUP_PASSES)?;
        }
        Cuda::synchronize(&stream)?;
        tracing::info!(
            "device {device_ordinal} qwen4exp: weights {:.0} MiB (n-gram table {}), \
             {} passes up to {} rows {:.0} MiB",
            mib(after_weights - at_start),
            match placement {
                EngramPlacement::Device => "on the device",
                EngramPlacement::Host => "in host memory",
                EngramPlacement::Mapped => "in the file mapping",
            },
            passes.len(),
            passes[0].0,
            mib(used()? - after_weights),
        );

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
            SnapshotArenaSize::NONE,
        )?;
        let vocab = config.vocab_size;
        Ok(Self {
            stream,
            model,
            passes,
            sequences: HashMap::with_capacity(runtime.max_batch * 4),
            host_logits: vec![0.0; vocab as usize],
            scratch: Vec::with_capacity(vocab as usize),
            pass_tokens: Vec::with_capacity(widest * SERVING_GROUP_PASSES),
            eos,
            vocab,
            arena,
        })
    }

    pub(crate) fn slots(&self) -> SnapshotSlots {
        self.arena.slots()
    }

    pub(crate) fn admit(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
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
        if !images.is_empty() {
            return Err(RuntimeError::VisionNotEnabled);
        }
        // The whole sequence's cache, reserved for its whole life.
        let max_seq = req.full_seq_len() as usize;
        // The one device allocation a request can cause, here at admission:
        // score scratch for a sequence longer than any before it.
        for (_, pass) in &mut self.passes {
            pass.reserve(&self.stream, &self.model, max_seq)?;
        }
        let state = self.passes[0]
            .1
            .new_state(&self.stream, &self.model, max_seq)?;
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
            },
        );
        Ok(())
    }

    pub(crate) fn remove(&mut self, id: RequestId) -> bool {
        self.sequences.remove(&id).is_some()
    }

    /// Run `tokens` through the pass built for exactly that many — or for a
    /// whole fraction of them, as a group — and when `choose`, pick the
    /// token that follows them.
    #[allow(clippy::too_many_arguments)]
    fn advance(
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        pass: &mut Qwen4Pass,
        pass_tokens: &mut Vec<u32>,
        host_logits: &mut [f32],
        scratch: &mut Vec<(f32, u32)>,
        seq: &mut Sequence,
        tokens: &[i32],
        choose: bool,
    ) -> Result<Option<i32>, RuntimeError> {
        pass_tokens.clear();
        pass_tokens.extend(tokens.iter().map(|&t| t as u32));
        if tokens.len() > pass.tokens() {
            pass.run_group(stream, model, &mut seq.state, pass_tokens)?;
        } else {
            pass.run(stream, model, &mut seq.state, pass_tokens)?;
        }
        if !choose {
            return Ok(None);
        }
        Cuda::copy_to_host(stream, pass.logits(), 0, host_logits)?;
        Ok(Some(seq.choose(host_logits, scratch)))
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
        }
    }

    pub(crate) fn execute(
        &mut self,
        scheduled: BatchDescription,
    ) -> Result<RuntimeStep, RuntimeError> {
        let mut generated = SmallVec::new();
        let mut stopped = SmallVec::new();

        // Decodes first, one sequence after another.
        let (_, step) = self.passes.last_mut().expect("the one-row pass");
        for item in &scheduled.decodes {
            let seq = self
                .sequences
                .get_mut(&item.id)
                .ok_or(RuntimeError::UnknownRequest(item.id))?;
            let Some(token) = seq.next_token.filter(|_| seq.emitted < seq.max_output) else {
                // Nothing to feed: the request is finished and this step's
                // sweep will collect it.
                continue;
            };
            let chosen = Self::advance(
                &self.stream,
                &self.model,
                step,
                &mut self.pass_tokens,
                &mut self.host_logits,
                &mut self.scratch,
                seq,
                &[token],
                true,
            )?
            .expect("asked to choose");
            Self::emit(
                &self.eos,
                item.id,
                chosen,
                seq,
                &mut generated,
                &mut stopped,
            );
        }

        for item in &scheduled.prefills {
            let seq = self
                .sequences
                .get_mut(&item.id)
                .ok_or(RuntimeError::UnknownRequest(item.id))?;
            let mut left = (item.tokens as usize).min(seq.prompt.len() - seq.prefilled);
            while left > 0 {
                let (rows, pass) = self
                    .passes
                    .iter_mut()
                    .find(|(rows, _)| *rows <= left)
                    .expect("the narrowest pass is one row");
                // Several of the widest pass run as one group.
                let group = if *rows >= GROUP_MIN_ROWS {
                    (left / *rows).min(SERVING_GROUP_PASSES)
                } else {
                    1
                };
                let rows = *rows * group;
                let end = seq.prefilled + rows;
                // The prompt's last row yields the first output token.
                let first = end == seq.prompt.len() && seq.max_output > 0;
                let piece: SmallVec<[i32; SERVING_PASS_ROWS * SERVING_GROUP_PASSES]> =
                    seq.prompt[seq.prefilled..end].into();
                let chosen = Self::advance(
                    &self.stream,
                    &self.model,
                    pass,
                    &mut self.pass_tokens,
                    &mut self.host_logits,
                    &mut self.scratch,
                    seq,
                    &piece,
                    first,
                )?;
                seq.prefilled = end;
                left -= rows;
                if let Some(token) = chosen {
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
            self.sequences.remove(id);
        }
        Ok(RuntimeStep {
            scheduled,
            generated,
            completed,
            stopped,
            retained: SmallVec::new(),
            decisions: SmallVec::new(),
        })
    }
}
