//! The serving runtime for `muse-glimmer`: what a worker's device thread
//! runs in place of [`crate::runtime::DeviceRuntime`] for this architecture.
//!
//! It answers the same commands — admit, remove, execute a scheduler step —
//! and returns the same step record, so the scheduler, the pager and the
//! engine above it are unchanged. Every token is chosen from a row of
//! logits: on the device for a greedy sequence, on the host for a sampled
//! or constrained one, grammar applied first.
//!
//! What it does not do, each refused where it is asked for: the shared
//! prefix tree's snapshots, decision requests, drafting, and images.
//!
//! **Decode.** A step advances its sequences together, one row each of one
//! pass ([`MusePass::decode`]), so the weights are read once a step; past
//! [`MAX_BATCHED_DECODES`] a step runs in groups of that many. A row's
//! arithmetic does not depend on the rows beside it, so a request generates
//! the tokens it generates alone.
//!
//! **Prefix reuse**, by `qwen4exp`'s route (`qwen4::serve`). A sequence that
//! ends stays on the device, a resident, with host copies of its rings'
//! window at the retention boundaries it passed ([`MuseCheckpoint`]); a
//! request whose prompt begins as that sequence did takes the caches over
//! and starts at the furthest point the two share that the runtime can
//! restore: a checkpoint, or — within the rings' slack past the shared
//! prefix — the sequence's own rings as they stand, which is a
//! conversation's next turn when it repeats the last one whole. The linear
//! caches never leave the device. It is per runtime, so with several
//! workers a request finds its prefix only on the worker that served it.
//!
//! Nothing is allocated per step: one pass's scratch is made at load, and a
//! sequence's caches at its admission. A prefill piece never crosses a
//! retention boundary.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_grammar::ToolConstraint;
use llmcuda_model::ModelConfig;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use smallvec::SmallVec;

use super::{MAX_BATCHED_DECODES, MuseCheckpoint, MuseError, MuseModel, MusePass, MuseState};
use crate::image::SequenceImage;
use crate::runtime::{RuntimeConfig, RuntimeError, RuntimeStep};
use crate::sampling::{Sampler, SamplingParams};
use crate::state::{SnapshotArena, SnapshotArenaSize, SnapshotSlots};

impl From<MuseError> for RuntimeError {
    fn from(error: MuseError) -> Self {
        Self::Muse(error.0)
    }
}

struct Sequence {
    state: MuseState,
    /// The prompt, then every decoded token the state has consumed.
    tokens: Vec<i32>,
    prompt_len: usize,
    prefilled: usize,
    /// The token the next decode step consumes: the last one emitted.
    next_token: Option<i32>,
    emitted: u32,
    max_output: u32,
    sampler: Option<Sampler>,
    constraint: Option<Box<ToolConstraint>>,
    /// Where this sequence can be resumed, ascending.
    checkpoints: Vec<MuseCheckpoint>,
}

impl Sequence {
    /// Whether this sequence takes the likeliest token of the unmasked row,
    /// which the device chooses without the row crossing to the host.
    fn greedy(&self) -> bool {
        self.sampler.is_none() && self.constraint.is_none()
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

/// A sequence that has ended, its caches still on the device for a request
/// that begins as it did.
struct Resident {
    state: MuseState,
    /// The tokens the state consumed, one a position.
    tokens: Vec<i32>,
    /// Ascending.
    checkpoints: Vec<MuseCheckpoint>,
    /// When it ended, on the runtime's clock: the oldest gives way first.
    retired: u64,
}

/// Which of a sequence's checkpoints, at `positions` ascending, gives way to
/// a new one at `incoming` when there is no buffer free: the one whose
/// neighbours are closest together, the earliest of equals. As
/// `qwen4::serve`'s.
fn thinned(positions: impl Iterator<Item = usize>, incoming: usize) -> Option<usize> {
    let mut best: Option<(usize, usize)> = None;
    let mut before = 0;
    let mut positions = positions.enumerate().peekable();
    while let Some((index, at)) = positions.next() {
        let after = positions.peek().map_or(incoming, |&(_, next)| next);
        let gap = after - before;
        if best.is_none_or(|(least, _)| gap < least) {
            best = Some((gap, index));
        }
        before = at;
    }
    best.map(|(_, index)| index)
}

/// How a request resumes a resident: at one of its checkpoints, or in
/// place at a position its rings still cover.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Resume {
    Checkpoint(usize),
    InPlace(usize),
}

/// Where a request for `prompt` resumes a resident that consumed `held`:
/// inside what the two share and before the prompt's last token — whose
/// logits are the first output's, so it is always run — at the furthest of
/// the last checkpoint there (at `positions` ascending) and, when the
/// resident read no more than `slack` positions past it, the shared length
/// itself.
fn resume_point(
    held: &[i32],
    prompt: &[i32],
    positions: impl Iterator<Item = usize>,
    slack: usize,
) -> Option<(Resume, usize)> {
    let shared = held.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    let limit = shared.min(prompt.len().saturating_sub(1));
    let checkpoint = positions
        .enumerate()
        .take_while(|&(_, at)| at <= limit)
        .last()
        .map(|(index, at)| (Resume::Checkpoint(index), at));
    let in_place =
        (limit > 0 && held.len() - limit <= slack).then_some((Resume::InPlace(limit), limit));
    match (checkpoint, in_place) {
        (Some(c), Some(i)) => Some(if i.1 > c.1 { i } else { c }),
        (c, i) => c.or(i),
    }
}

/// One card's `muse-glimmer` model, its pass, and live sequences.
pub(crate) struct MuseRuntime {
    stream: Arc<CudaStream>,
    model: MuseModel,
    pass: MusePass,
    sequences: HashMap<RequestId, Sequence>,
    host_logits: Vec<f32>,
    scratch: Vec<(f32, u32)>,
    pass_tokens: Vec<u32>,
    eos: SmallVec<[i32; 2]>,
    vocab: u32,
    /// Holds nothing: this runtime publishes no snapshots.
    arena: SnapshotArena,
    residents: Vec<Resident>,
    /// Checkpoint buffers no sequence holds.
    spare: Vec<MuseCheckpoint>,
    /// Positions between checkpoints, or zero: none are taken.
    retain: usize,
    /// Most checkpoints one sequence takes before it thins its own.
    per_sequence: usize,
    /// Positions a kept sequence's caches are made for: a slot's share of
    /// the context, so that any request the slot admits can take it over.
    ceiling: usize,
    /// Sequences this runtime serves at once.
    width: usize,
    clock: u64,
}

impl MuseRuntime {
    pub(crate) fn load(
        device_ordinal: usize,
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
        let refuse = |what: &str| RuntimeError::Muse(format!("muse-glimmer does not serve {what}"));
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
        if config.muse.is_none() {
            return Err(refuse("a model that is not muse-glimmer"));
        }
        if config.kv_cache.is_quantized() {
            return Err(refuse("a q8_0 cache; its caches are f16"));
        }
        let ctx = Cuda::open(device_ordinal)?;
        let stream = Cuda::default_stream(&ctx);
        let used = || -> Result<u64, RuntimeError> {
            let (free, total) = llmcuda_cuda::memory_info(&ctx)?;
            Ok(total - free)
        };
        let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        let at_start = used()?;
        let file = GgufFile::open(model_path)?;
        let model = MuseModel::load(&ctx, &stream, &file)?;
        let after_weights = used()?;
        let width = runtime.prefill_chunk.min(super::SERVING_PASS_ROWS);
        let pass = MusePass::new(&stream, &model, width, runtime.sequence_ceiling.max(1))?;
        Cuda::synchronize(&stream)?;
        let checkpoints = runtime.snapshot_slots.states;
        let spare: Vec<MuseCheckpoint> = (0..checkpoints)
            .map(|_| MuseCheckpoint::new(&model))
            .collect();
        tracing::info!(
            "device {device_ordinal} muse-glimmer: weights {:.0} MiB, a pass of {width} rows \
             {:.0} MiB",
            mib(after_weights - at_start),
            mib(used()? - after_weights),
        );
        if checkpoints > 0 {
            tracing::info!(
                "device {device_ordinal} muse-glimmer: {checkpoints} checkpoints of {:.1} MiB in \
                 host memory, one every {} tokens",
                mib(model.checkpoint_halves() as u64 * 2),
                runtime.retention_interval.max(1),
            );
        }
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
            pass,
            sequences: HashMap::with_capacity(runtime.max_batch * 4),
            host_logits: vec![0.0; vocab as usize],
            scratch: Vec::with_capacity(vocab as usize),
            pass_tokens: Vec::with_capacity(width.max(MAX_BATCHED_DECODES)),
            eos,
            vocab,
            arena,
            residents: Vec::with_capacity(runtime.max_batch),
            spare,
            retain: if checkpoints > 0 {
                runtime.retention_interval.max(1)
            } else {
                0
            },
            per_sequence: (checkpoints / runtime.max_batch).max(1),
            ceiling: runtime.sequence_ceiling,
            width: runtime.max_batch,
            clock: 0,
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
    ) -> Result<u32, RuntimeError> {
        if self.sequences.contains_key(&req.id) {
            return Err(RuntimeError::DuplicateRequest(req.id));
        }
        if !images.is_empty() {
            return Err(RuntimeError::VisionNotEnabled);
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
        // The whole sequence's cache, reserved for its whole life.
        let full = req.full_seq_len() as usize;
        let slack = self.model.ring_slack();
        let resume = self
            .residents
            .iter()
            .enumerate()
            .filter(|(_, resident)| resident.state.max_seq() >= full)
            .filter_map(|(index, resident)| {
                let positions = resident.checkpoints.iter().map(MuseCheckpoint::position);
                let (how, at) = resume_point(&resident.tokens, &prompt, positions, slack)?;
                Some((index, how, at))
            })
            .max_by_key(|&(_, _, at)| at);
        let (state, checkpoints) = match resume {
            Some((index, how, at)) => {
                let mut resident = self.residents.swap_remove(index);
                let resumed = match how {
                    Resume::Checkpoint(c) => {
                        self.spare.extend(resident.checkpoints.drain(c + 1..));
                        resident
                            .state
                            .rewind(&self.stream, &self.model, &resident.checkpoints[c])
                    }
                    Resume::InPlace(position) => {
                        let keep = resident
                            .checkpoints
                            .iter()
                            .take_while(|c| c.position() <= position)
                            .count();
                        self.spare.extend(resident.checkpoints.drain(keep..));
                        if resident.state.rewind_in_place(&self.model, position) {
                            Ok(())
                        } else {
                            Err(MuseError("a resume past the rings' slack".into()))
                        }
                    }
                };
                if let Err(error) = resumed {
                    self.spare.append(&mut resident.checkpoints);
                    return Err(error.into());
                }
                tracing::info!(
                    "muse-glimmer: request {} resumes at {at} of its {} prompt tokens",
                    req.id.0,
                    prompt.len(),
                );
                (resident.state, resident.checkpoints)
            }
            None => {
                // A new sequence's caches take the place of the oldest kept.
                while self.sequences.len() + self.residents.len() >= self.width
                    && self.evict_oldest()
                {}
                // A kept sequence is made for a slot's whole share, so that
                // a later, longer request can take it over.
                let max_seq = if self.retain > 0 {
                    full.max(self.ceiling)
                } else {
                    full
                };
                // The one device allocation a request can cause, here at
                // admission: its caches, and split workspace for a sequence
                // deeper than any before it.
                self.pass.reserve(&self.stream, &self.model, max_seq)?;
                let state = MuseState::new(&self.stream, &self.model, max_seq)?;
                (state, Vec::with_capacity(self.per_sequence))
            }
        };
        let prefilled = state.position();
        let prompt_len = prompt.len();
        let mut tokens = prompt;
        tokens.reserve(req.max_output_tokens as usize);
        self.sequences.insert(
            req.id,
            Sequence {
                state,
                tokens,
                prompt_len,
                prefilled,
                next_token: None,
                emitted: 0,
                max_output: req.max_output_tokens,
                sampler: (!sampling.is_greedy()).then(|| Sampler::new(sampling)),
                constraint,
                checkpoints,
            },
        );
        Ok(prefilled as u32)
    }

    pub(crate) fn remove(&mut self, id: RequestId) -> bool {
        match self.sequences.remove(&id) {
            Some(seq) => {
                self.retire(seq);
                true
            }
            None => false,
        }
    }

    /// Give up the resident that ended longest ago. False when there is
    /// none.
    fn evict_oldest(&mut self) -> bool {
        let oldest = self
            .residents
            .iter()
            .enumerate()
            .min_by_key(|(_, resident)| resident.retired)
            .map(|(index, _)| index);
        match oldest {
            Some(index) => {
                let mut resident = self.residents.swap_remove(index);
                self.spare.append(&mut resident.checkpoints);
                true
            }
            None => false,
        }
    }

    /// Keep an ended sequence for a request that begins as it did.
    fn retire(&mut self, mut seq: Sequence) {
        if self.retain == 0 && self.ceiling == 0 {
            return;
        }
        seq.tokens.truncate(seq.state.position());
        while self.sequences.len() + self.residents.len() >= self.width && self.evict_oldest() {}
        if self.sequences.len() + self.residents.len() >= self.width {
            self.spare.append(&mut seq.checkpoints);
            return;
        }
        self.clock += 1;
        self.residents.push(Resident {
            state: seq.state,
            tokens: seq.tokens,
            checkpoints: seq.checkpoints,
            retired: self.clock,
        });
    }

    fn checkpoint(
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        spare: &mut Vec<MuseCheckpoint>,
        retain: usize,
        per_sequence: usize,
        seq: &mut Sequence,
    ) -> Result<(), RuntimeError> {
        let at = seq.state.position();
        if retain == 0 || at == 0 || !at.is_multiple_of(retain) {
            return Ok(());
        }
        let mut buffer = if seq.checkpoints.len() < per_sequence
            && let Some(buffer) = spare.pop()
        {
            buffer
        } else if let Some(index) =
            thinned(seq.checkpoints.iter().map(MuseCheckpoint::position), at)
        {
            seq.checkpoints.remove(index)
        } else {
            return Ok(());
        };
        match seq.state.save(stream, model, &mut buffer) {
            Ok(()) => {
                seq.checkpoints.push(buffer);
                Ok(())
            }
            Err(error) => {
                spare.push(buffer);
                Err(error.into())
            }
        }
    }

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

    /// One decode step for a group of at most [`MAX_BATCHED_DECODES`]
    /// sequences.
    fn step_group(
        &mut self,
        group: &[(RequestId, i32)],
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) -> Result<(), RuntimeError> {
        // The sequences leave the table for the step, so that each can be
        // borrowed beside the others, and return to it after.
        let mut taken: SmallVec<[(RequestId, Sequence); 8]> = group
            .iter()
            .map(|(id, _)| {
                (
                    *id,
                    self.sequences.remove(id).expect("looked up by the caller"),
                )
            })
            .collect();
        self.pass_tokens.clear();
        self.pass_tokens
            .extend(group.iter().map(|&(_, t)| t as u32));
        let ran = {
            let mut states: SmallVec<[&mut MuseState; 8]> =
                taken.iter_mut().map(|(_, seq)| &mut seq.state).collect();
            self.pass
                .decode(&self.stream, &self.model, &mut states, &self.pass_tokens)
        };
        let mut outcome: Result<(), RuntimeError> = ran.map_err(RuntimeError::from);
        let mut greedy: SmallVec<[i32; 8]> = SmallVec::new();
        if outcome.is_ok() && taken.iter().any(|(_, seq)| seq.greedy()) {
            match self.pass.greedy(&self.stream, &self.model, taken.len()) {
                Ok(ids) => greedy.extend_from_slice(ids),
                Err(e) => outcome = Err(e.into()),
            }
        }
        if outcome.is_ok() {
            let vocab = self.host_logits.len();
            for (row, ((id, seq), &(_, token))) in taken.iter_mut().zip(group).enumerate() {
                let chosen = if seq.greedy() {
                    greedy[row]
                } else {
                    if let Err(e) = Cuda::copy_to_host(
                        &self.stream,
                        self.pass.logits(),
                        row * vocab,
                        &mut self.host_logits,
                    ) {
                        outcome = Err(e.into());
                        break;
                    }
                    seq.choose(&mut self.host_logits, &mut self.scratch)
                };
                seq.tokens.push(token);
                if let Err(e) = Self::checkpoint(
                    &self.stream,
                    &self.model,
                    &mut self.spare,
                    self.retain,
                    self.per_sequence,
                    seq,
                ) {
                    outcome = Err(e);
                    break;
                }
                Self::emit(&self.eos, *id, chosen, seq, generated, stopped);
            }
        }
        for (id, seq) in taken {
            self.sequences.insert(id, seq);
        }
        outcome
    }

    pub(crate) fn execute(
        &mut self,
        scheduled: BatchDescription,
    ) -> Result<RuntimeStep, RuntimeError> {
        let mut generated = SmallVec::new();
        let mut stopped = SmallVec::new();

        // Decodes first, together.
        let mut live: SmallVec<[(RequestId, i32); 8]> = SmallVec::new();
        for item in &scheduled.decodes {
            let seq = self
                .sequences
                .get(&item.id)
                .ok_or(RuntimeError::UnknownRequest(item.id))?;
            // Without a token to feed the request is finished, and this
            // step's sweep will collect it.
            if let Some(token) = seq.next_token.filter(|_| seq.emitted < seq.max_output) {
                live.push((item.id, token));
            }
        }
        for group in live.chunks(MAX_BATCHED_DECODES) {
            self.step_group(group, &mut generated, &mut stopped)?;
        }

        for item in &scheduled.prefills {
            let seq = self
                .sequences
                .get_mut(&item.id)
                .ok_or(RuntimeError::UnknownRequest(item.id))?;
            let mut left = (item.tokens as usize).min(seq.prompt_len - seq.prefilled);
            while left > 0 {
                // A piece ends at a retention boundary and never crosses one:
                // the state there is what a checkpoint holds.
                let fit = match self.retain {
                    0 => left,
                    retain => left.min(retain - seq.prefilled % retain),
                };
                let rows = fit.min(self.pass.width());
                let end = seq.prefilled + rows;
                // The prompt's last row yields the first output token.
                let first = end == seq.prompt_len && seq.max_output > 0;
                self.pass_tokens.clear();
                self.pass_tokens
                    .extend(seq.tokens[seq.prefilled..end].iter().map(|&t| t as u32));
                self.pass.prefill(
                    &self.stream,
                    &self.model,
                    &mut seq.state,
                    &self.pass_tokens,
                    first,
                    None,
                )?;
                seq.prefilled = end;
                left -= rows;
                Self::checkpoint(
                    &self.stream,
                    &self.model,
                    &mut self.spare,
                    self.retain,
                    self.per_sequence,
                    seq,
                )?;
                if first {
                    let token = if seq.greedy() {
                        self.pass.greedy(&self.stream, &self.model, 1)?[0]
                    } else {
                        Cuda::copy_to_host(
                            &self.stream,
                            self.pass.logits(),
                            0,
                            &mut self.host_logits,
                        )?;
                        seq.choose(&mut self.host_logits, &mut self.scratch)
                    };
                    Self::emit(&self.eos, item.id, token, seq, &mut generated, &mut stopped);
                }
            }
        }

        let completed: SmallVec<[RequestId; 3]> = self
            .sequences
            .iter()
            .filter_map(|(&id, seq)| {
                (seq.prefilled == seq.prompt_len && seq.emitted >= seq.max_output).then_some(id)
            })
            .collect();
        for id in &completed {
            if let Some(seq) = self.sequences.remove(id) {
                self.retire(seq);
            }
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

#[cfg(test)]
mod tests {
    use super::{Resume, resume_point, thinned};

    #[test]
    fn thinning_keeps_the_newest() {
        let mut positions: Vec<usize> = Vec::new();
        for at in 1..=40 {
            if positions.len() == 4 {
                let index = thinned(positions.iter().copied(), at).expect("has some");
                positions.remove(index);
            }
            positions.push(at);
        }
        assert_eq!(positions.len(), 4);
        assert_eq!(positions.last(), Some(&40));
        assert!(positions.is_sorted());
    }

    #[test]
    fn a_request_resumes_at_the_furthest_restorable_shared_position() {
        let held: Vec<i32> = (0..100).collect();
        let at = |prompt: &[i32], slack: usize| {
            resume_point(&held, prompt, [20, 40, 60, 80].into_iter(), slack)
        };
        // A longer prompt that repeats the held tokens whole: in place, at
        // the end, while the rings cover it.
        let longer: Vec<i32> = (0..150).collect();
        assert_eq!(at(&longer, 30), Some((Resume::InPlace(100), 100)));
        // Parted at 50: in place only if the rings reach back that far.
        let mut parted = longer.clone();
        parted[50] = -1;
        assert_eq!(at(&parted, 30), Some((Resume::Checkpoint(1), 40)));
        assert_eq!(at(&parted, 60), Some((Resume::InPlace(50), 50)));
        // Differs before everything kept, out of the rings' reach.
        parted[19] = -1;
        assert_eq!(at(&parted, 30), None);
        // The prompt's last token is always run.
        assert_eq!(at(&held[..60], 0), Some((Resume::Checkpoint(1), 40)));
        assert_eq!(at(&held[..61], 0), Some((Resume::Checkpoint(2), 60)));
        assert_eq!(at(&[], 1000), None);
    }
}
