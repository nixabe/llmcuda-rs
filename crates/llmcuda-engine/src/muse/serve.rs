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
//! prefix tree's snapshots, decision requests, and drafting other than by a
//! DFlash2 drafter.
//!
//! **Images and video**, with `--mmproj` ([`MuseVisionForward`]): a
//! request's images and frame pairs are encoded at its admission into one
//! binary16 buffer it holds, and each prefill piece takes their rows in
//! place of the placeholder tokens' embeddings. The positions are plain
//! (llama.cpp's `MTMD_POS_TYPE_NORMAL` for this model). In the prompt the
//! runtime keeps, an image position holds a key from the image's content
//! hash and its offset in place of the placeholder, never a token (it is
//! negative), so a resident is resumed only as far as its images match.
//!
//! **Decode.** A step advances its sequences together, one row each of one
//! pass ([`MusePass::decode`]), so the weights are read once a step; past
//! [`MAX_BATCHED_DECODES`] a step runs in groups of that many. A row's
//! arithmetic does not depend on the rows beside it, so a request generates
//! the tokens it generates alone.
//!
//! **Drafting**, with a DFlash2 drafter (`--spec-type spec-dflash`,
//! [`MuseDflash2`]): a sequence that decodes alone drafts. The drafter
//! proposes a block after the sequence's token, and the token and the
//! block are one verify pass ([`MusePass::verify`]) — the decode step's
//! arithmetic, a row a position — whose rows are kept for as long as each
//! row's choice is the draft the next was fed; the rows past those are
//! taken back. Every kept row is the row a decode step would have made, so
//! a request generates the tokens it generates without a drafter, bit for
//! bit. Sequences that decode together do not draft: a verify pass of
//! their rows on the GEMV costs more than plain decoding saves, past three
//! rows (`docs/BENCHMARKS.md`). They step as one decode pass, tapped, so
//! that each drafter context goes on. Every pass taps the trunk's residual
//! stream for the drafters' contexts, and a prompt's last window is tapped
//! as it is prefilled.
//!
//! **Batched drafting** (`--spec-dflash-batched`): every decoding sequence
//! drafts, the blocks in one drafter pass ([`MuseDflash2::draft_many`]),
//! and the trunk checks every sequence's token and drafts in one pass on
//! the integer tensor cores ([`MusePass::verify_many`]), up to
//! [`MAX_VERIFY_ROWS`] rows. That product gives a row the same bits
//! whatever rows are beside it, so a request generates the same tokens at
//! any concurrency; but it sums in another order than the GEMV, so they
//! are not plain decoding's where two tokens nearly tie.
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

use cudarc::driver::{CudaSlice, CudaStream};
use half::f16;
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_grammar::ToolConstraint;
use llmcuda_kernels::muse_vision::{MuseVisionWeights, PreprocessedMuseImage};
use llmcuda_model::{ModelConfig, MuseVisionConfig};
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use smallvec::SmallVec;

use super::dflash2::{DraftBlock, Injection, MuseDflash2, MuseDraftContext};
use super::vision::MuseVisionForward;
use super::{
    EmbedRows, MAX_BATCHED_DECODES, MAX_VERIFY_ROWS, MuseCheckpoint, MuseError, MuseModel,
    MusePass, MuseState,
};
use crate::image::{SequenceImage, validate_placements};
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
    /// The drafter's context, with a drafter.
    dflash: Option<MuseDraftContext>,
    /// Tokens drafted for this sequence, how many of them the trunk chose
    /// too, and the windows they were verified in.
    drafted: u32,
    accepted: u32,
    windows: u32,
    /// Image spans still to prefill, `(start, tokens, first row)` in
    /// `image_rows`, ascending.
    images: SmallVec<[(usize, usize, usize); 2]>,
    /// Their encoded rows, `[..][hidden]` binary16.
    image_rows: Option<CudaSlice<f16>>,
}

/// What `tokens` holds at an image position: the image's lane at that
/// offset with the sign bit set, so it is never a token and two images
/// differ in it (see [`crate::image::ImagePlacement::lane`]).
fn image_key(lane: u32) -> i32 {
    (lane | 0x8000_0000) as i32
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
    /// A DFlash2 drafter, the most tokens it drafts a step, the fewest
    /// worth a verify pass and the least probability a draft continues at;
    /// and where a block's drafts are left.
    dflash: Option<MuseDflash2>,
    dflash_drafts: usize,
    draft_n_min: usize,
    draft_p_min: f32,
    draft_tokens: Vec<i32>,
    /// Every decoding sequence drafts, verified together on the tensor
    /// cores; and where each one's drafts are left.
    dflash_batched: bool,
    draft_outs: Vec<Vec<i32>>,
    /// The perception encoder, with `--mmproj`; and where a piece's image
    /// rows are widened for the pass.
    vision: Option<MuseVisionForward>,
    image_scratch: Option<CudaSlice<f32>>,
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
        if runtime.spec.is_some() || runtime.mtp_drafts > 0 {
            return Err(refuse(
                "speculative decoding other than a DFlash2 drafter's",
            ));
        }
        let Some(muse_config) = config.muse else {
            return Err(refuse("a model that is not muse-glimmer"));
        };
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
        let file = Arc::new(GgufFile::open(model_path)?);
        let model = MuseModel::load(&ctx, &stream, &file)?;
        let after_weights = used()?;
        let width = runtime.prefill_chunk.min(super::SERVING_PASS_ROWS);
        let batched = runtime
            .dflash
            .as_ref()
            .is_some_and(|serving| serving.batched && serving.drafts > 0);
        // A batched verify pass holds several sequences' drafts.
        let rows = if batched {
            MAX_VERIFY_ROWS
        } else {
            MAX_BATCHED_DECODES
        };
        let pass = MusePass::with_rows(
            &stream,
            &model,
            width,
            runtime.sequence_ceiling.max(1),
            rows,
        )?;
        Cuda::synchronize(&stream)?;
        let (dflash, dflash_drafts) = match &runtime.dflash {
            Some(serving) if serving.drafts > 0 => {
                let before = used()?;
                let drafter = Arc::new(GgufFile::open(&serving.gguf)?);
                if !llmcuda_model::Dflash2Config::is_dflash2(&drafter) {
                    return Err(refuse("a drafter that is not DFlash2"));
                }
                let dflash = MuseDflash2::load(&ctx, &stream, &drafter, &file, &model, width)?;
                Cuda::synchronize(&stream)?;
                // A verify pass is at most a pass's rows.
                let drafts = serving.drafts.min(dflash.max_drafts()).min(rows - 1);
                tracing::info!(
                    "device {device_ordinal} muse-glimmer DFlash2 drafter: up to {drafts} tokens \
                     a step{}, weights {:.0} MiB ({:.0} MiB by the device's count), {:.1} MiB of \
                     context a sequence",
                    if batched {
                        ", every sequence's verified together on the tensor cores"
                    } else {
                        " while a sequence decodes alone"
                    },
                    mib(dflash.weight_bytes() as u64),
                    mib(used()?.saturating_sub(before)),
                    mib(dflash.context_bytes()),
                );
                (Some(dflash), drafts)
            }
            _ => (None, 0),
        };
        let (vision, image_scratch) = match runtime.mmproj.as_deref() {
            Some(path) => {
                let before = used()?;
                let failed = |e: String| RuntimeError::Vision(e);
                let projector = GgufFile::open(path).map_err(|e| failed(e.to_string()))?;
                let encoder = MuseVisionConfig::from_gguf(&projector, &config)
                    .map_err(|e| failed(e.to_string()))?;
                let weights = MuseVisionWeights::from_gguf(&projector, &encoder)
                    .map_err(|e| failed(e.to_string()))?;
                // An image's patches under the server's ceiling, or a frame
                // pair's, whichever is more.
                let pair = (encoder.video_pair_tokens * encoder.merge_factor() * 4) as usize;
                let patches = runtime
                    .max_image_patches
                    .max(pair)
                    .next_multiple_of(encoder.merge_factor() as usize);
                let build = if muse_config.vision_on_demand {
                    MuseVisionForward::on_demand
                } else {
                    MuseVisionForward::new
                };
                let tower = build(&ctx, stream.clone(), &encoder, &weights, patches, true)
                    .map_err(|e| failed(e.to_string()))?;
                let scratch = Cuda::alloc_zeros::<f32>(&stream, width * model.hidden)?;
                Cuda::synchronize(&stream)?;
                tracing::info!(
                    "device {device_ordinal} muse-glimmer perception encoder: up to {patches} \
                     patches a frame, images and video, {:.0} MiB on the device{}",
                    mib(used()?.saturating_sub(before)),
                    if muse_config.vision_on_demand {
                        "; its weights only while it encodes"
                    } else {
                        ""
                    },
                );
                (Some(tower), Some(scratch))
            }
            None => (None, None),
        };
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
            dflash,
            dflash_drafts,
            draft_n_min: runtime.draft_n_min,
            draft_p_min: runtime.draft_p_min,
            draft_tokens: Vec::with_capacity(16),
            dflash_batched: batched,
            draft_outs: (0..MAX_BATCHED_DECODES)
                .map(|_| Vec::with_capacity(MAX_VERIFY_ROWS))
                .collect(),
            vision,
            image_scratch,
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
        if !images.is_empty() && self.vision.is_none() {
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
        let placements: SmallVec<[_; 2]> = images.iter().map(|i| i.placement).collect();
        validate_placements(&placements, prompt.len()).map_err(RuntimeError::ImagePlacement)?;
        // Image positions keyed by content, for the residents' matching and
        // this sequence's own.
        let mut prompt = prompt;
        for placement in &placements {
            for offset in 0..placement.tokens() {
                prompt[placement.start + offset] = image_key(placement.lane(offset));
            }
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
        // The images the prefill has still to read, encoded before any
        // cache is taken or made: an encoder on demand needs the room, and
        // a refusal here has nothing to undo. Their buffer is the one
        // device allocation they make.
        let (image_spans, image_rows) =
            self.encode_images(&images, resume.map_or(0, |(_, _, at)| at))?;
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
        let dflash = match &self.dflash {
            Some(dflash) => Some(dflash.new_context(&self.stream)?),
            None => None,
        };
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
                dflash,
                drafted: 0,
                accepted: 0,
                windows: 0,
                images: image_spans,
                image_rows,
            },
        );
        Ok(prefilled as u32)
    }

    /// Encode the images a prefill from `prefilled` reads into one binary16
    /// buffer, rows in prompt order, and say where each span's rows start.
    #[allow(clippy::type_complexity)]
    fn encode_images(
        &mut self,
        images: &[SequenceImage],
        prefilled: usize,
    ) -> Result<(SmallVec<[(usize, usize, usize); 2]>, Option<CudaSlice<f16>>), RuntimeError> {
        let mut spans = SmallVec::new();
        let needed: SmallVec<[&SequenceImage; 2]> = images
            .iter()
            .filter(|image| image.placement.end() > prefilled)
            .collect();
        if needed.is_empty() {
            return Ok((spans, None));
        }
        let vision = self.vision.as_mut().ok_or(RuntimeError::VisionNotEnabled)?;
        let cfg = *vision.config();
        let hidden = cfg.projection_dim as usize;
        let total: usize = needed.iter().map(|i| i.placement.tokens()).sum();
        let mut rows = Cuda::alloc_zeros::<f16>(&self.stream, total * hidden)?;
        let mut row = 0usize;
        for image in needed {
            let pre = PreprocessedMuseImage {
                patches: image.image.patches.clone(),
                grid_w: image.image.grid_w,
                grid_h: image.image.grid_h,
                video: image.video,
            };
            let tokens = image.placement.tokens();
            if pre.tokens(&cfg) != tokens {
                return Err(RuntimeError::ImagePlacement(format!(
                    "a placement of {tokens} tokens for an input of {}",
                    pre.tokens(&cfg)
                )));
            }
            let out = vision
                .encode_half(&pre)
                .map_err(|e| RuntimeError::Vision(e.to_string()))?;
            Cuda::copy(
                &self.stream,
                out,
                0,
                &mut rows,
                row * hidden,
                tokens * hidden,
            )?;
            spans.push((image.placement.start, tokens, row));
            row += tokens;
        }
        Cuda::synchronize(&self.stream)?;
        vision.release();
        Ok((spans, Some(rows)))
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
        let mut at = [0usize; MAX_BATCHED_DECODES];
        for ((_, seq), at) in taken.iter().zip(&mut at) {
            *at = seq.state.position();
        }
        let ran = {
            let mut states: SmallVec<[&mut MuseState; 8]> =
                taken.iter_mut().map(|(_, seq)| &mut seq.state).collect();
            let (stream, model) = (&self.stream, &self.model);
            match self.dflash.as_mut() {
                // Each row's taps keep its sequence's drafter context going,
                // for when it next decodes alone.
                Some(dflash) => {
                    let rows = group.len();
                    let mut tap = |layer: usize, h: &CudaSlice<f32>| {
                        dflash.tap(stream, model, layer, h, 0, rows)
                    };
                    self.pass.decode_tapped(
                        stream,
                        model,
                        &mut states,
                        &self.pass_tokens,
                        Some(&mut tap),
                    )
                }
                None => self
                    .pass
                    .decode(stream, model, &mut states, &self.pass_tokens),
            }
        };
        let mut outcome: Result<(), RuntimeError> = ran.map_err(RuntimeError::from);
        if outcome.is_ok()
            && let Some(dflash) = self.dflash.as_mut()
        {
            let mut runs: SmallVec<[Injection<'_>; MAX_BATCHED_DECODES]> = SmallVec::new();
            for (row, (_, seq)) in taken.iter_mut().enumerate() {
                if let Some(ctx) = seq.dflash.as_mut() {
                    if ctx.end() != at[row] {
                        ctx.restart(at[row]);
                    }
                    runs.push(Injection {
                        ctx,
                        first: row,
                        rows: 1,
                        pos: at[row],
                    });
                }
            }
            if let Err(e) = dflash.inject_many(&self.stream, &self.model, &mut runs) {
                outcome = Err(e.into());
            }
        }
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

    /// How many tokens are drafted for `seq` this step: as many as asked
    /// for, short of the request's last token, of the next retention
    /// boundary (a pass never crosses one) and of the sequence's end. None
    /// when its drafter's context does not reach its position, or when
    /// fewer than are worth a verify pass.
    fn draft_room(&self, seq: &Sequence) -> usize {
        let at = seq.state.position();
        if !seq.dflash.as_ref().is_some_and(|c| c.reaches(at)) {
            return 0;
        }
        let mut room = self
            .dflash_drafts
            .min(seq.max_output.saturating_sub(seq.emitted).saturating_sub(1) as usize)
            .min(seq.state.max_seq().saturating_sub(at + 1));
        if self.retain > 0 {
            room = room.min(self.retain - at % self.retain - 1);
        }
        if room < self.draft_n_min { 0 } else { room }
    }

    /// One decode step of a sequence with a drafter: its token and the
    /// block drafted after it as one verify pass, the rows kept for as long
    /// as each row's choice is the draft the next row was fed, and the kept
    /// rows given to the drafter's context. With nothing drafted the pass
    /// is the token's alone, which is still tapped.
    fn step_drafted(
        &mut self,
        id: RequestId,
        token: i32,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) -> Result<(), RuntimeError> {
        let mut seq = self.sequences.remove(&id).expect("looked up by the caller");
        let outcome = self.verify_drafts(id, token, &mut seq, generated, stopped);
        self.sequences.insert(id, seq);
        outcome
    }

    fn verify_drafts(
        &mut self,
        id: RequestId,
        token: i32,
        seq: &mut Sequence,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) -> Result<(), RuntimeError> {
        let drafts = self.draft_room(seq);
        let at = seq.state.position();
        let dflash = self
            .dflash
            .as_mut()
            .expect("a sequence with a context has a drafter");
        let context = seq
            .dflash
            .as_mut()
            .expect("a drafted sequence has a context");
        self.draft_tokens.clear();
        if drafts > 0 {
            dflash.draft(
                &self.stream,
                &self.model,
                context,
                token,
                drafts,
                at,
                self.draft_p_min,
                &mut self.draft_tokens,
            )?;
        }
        let mut window: SmallVec<[i32; MAX_BATCHED_DECODES]> = SmallVec::new();
        window.push(token);
        window.extend(
            self.draft_tokens
                .iter()
                .copied()
                .take(MAX_BATCHED_DECODES - 1),
        );
        let rows = window.len();
        self.pass_tokens.clear();
        self.pass_tokens.extend(window.iter().map(|&t| t as u32));
        {
            let (stream, model) = (&self.stream, &self.model);
            let mut tap =
                |layer: usize, h: &CudaSlice<f32>| dflash.tap(stream, model, layer, h, 0, rows);
            self.pass.verify(
                stream,
                model,
                &mut seq.state,
                &self.pass_tokens,
                Some(&mut tap),
            )?;
        }
        // A greedy sequence's choices are made on the device, every row's
        // in one launch; a sampled or constrained one has each row copied
        // to the host.
        let mut greedy: SmallVec<[i32; MAX_BATCHED_DECODES]> = SmallVec::new();
        if seq.greedy() {
            greedy.extend_from_slice(self.pass.greedy(&self.stream, &self.model, rows)?);
        }
        let vocab = self.host_logits.len();
        let mut kept = 0usize;
        for row in 0..rows {
            let chosen = if seq.greedy() {
                greedy[row]
            } else {
                Cuda::copy_to_host(
                    &self.stream,
                    self.pass.logits(),
                    row * vocab,
                    &mut self.host_logits,
                )?;
                seq.choose(&mut self.host_logits, &mut self.scratch)
            };
            kept = row + 1;
            Self::emit(&self.eos, id, chosen, seq, generated, stopped);
            if seq.emitted >= seq.max_output || window.get(row + 1) != Some(&chosen) {
                break;
            }
        }
        seq.tokens.extend_from_slice(&window[..kept]);
        if kept < rows && !seq.state.rewind_in_place(&self.model, at + kept) {
            return Err(MuseError("a verify pass wider than the rings' slack".into()).into());
        }
        seq.drafted += (rows - 1) as u32;
        seq.accepted += (kept - 1) as u32;
        seq.windows += u32::from(rows > 1);
        // The kept rows' taps become the drafter's context there. Context
        // that does not reach the window starts over at it.
        let context = seq
            .dflash
            .as_mut()
            .expect("a drafted sequence has a context");
        if context.end() != at {
            context.restart(at);
        }
        dflash.inject(&self.stream, &self.model, context, kept, at)?;
        Self::checkpoint(
            &self.stream,
            &self.model,
            &mut self.spare,
            self.retain,
            self.per_sequence,
            seq,
        )
    }

    /// One step of sequences that all draft (`--spec-dflash-batched`):
    /// their blocks in one drafter pass, then every sequence's token and
    /// drafts in one verify pass on the tensor cores, each sequence's rows
    /// kept for as long as each row's choice is the draft the next was fed.
    fn step_batched(
        &mut self,
        group: &[(RequestId, i32)],
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) -> Result<(), RuntimeError> {
        let mut taken: SmallVec<[(RequestId, Sequence); 8]> = group
            .iter()
            .map(|(id, _)| {
                (
                    *id,
                    self.sequences.remove(id).expect("looked up by the caller"),
                )
            })
            .collect();
        let outcome = self.verify_batched(group, &mut taken, generated, stopped);
        for (id, seq) in taken {
            self.sequences.insert(id, seq);
        }
        outcome
    }

    fn verify_batched(
        &mut self,
        group: &[(RequestId, i32)],
        taken: &mut [(RequestId, Sequence)],
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) -> Result<(), RuntimeError> {
        let m = group.len();
        // Each sequence's drafts, within an even share of the rows of the
        // verify pass and of the drafter's block, both of which hold them
        // all.
        let block = self
            .dflash
            .as_ref()
            .map_or(0, |dflash| dflash.max_drafts() + 1);
        let share = (MAX_VERIFY_ROWS.min(block) / m).saturating_sub(1);
        let mut rooms = [0usize; MAX_BATCHED_DECODES];
        let mut at = [0usize; MAX_BATCHED_DECODES];
        for (i, (_, seq)) in taken.iter().enumerate() {
            rooms[i] = self.draft_room(seq).min(share);
            at[i] = seq.state.position();
        }
        let dflash = self
            .dflash
            .as_mut()
            .expect("batched drafting has a drafter");
        {
            let mut blocks: SmallVec<[DraftBlock<'_>; MAX_BATCHED_DECODES]> = taken
                .iter_mut()
                .zip(group)
                .enumerate()
                .map(|(i, ((_, seq), &(_, token)))| DraftBlock {
                    ctx: seq
                        .dflash
                        .as_mut()
                        .expect("a drafted sequence has a context"),
                    id_last: token,
                    position: at[i],
                    n_draft: rooms[i],
                })
                .collect();
            dflash.draft_many(
                &self.stream,
                &self.model,
                &mut blocks,
                self.draft_p_min,
                &mut self.draft_outs[..m],
            )?;
        }
        // One verify pass: each sequence's token and its drafts.
        let mut windows: SmallVec<[i32; MAX_VERIFY_ROWS]> = SmallVec::new();
        let mut counts = [0usize; MAX_BATCHED_DECODES];
        for (i, &(_, token)) in group.iter().enumerate() {
            windows.push(token);
            let drafts = &self.draft_outs[i][..self.draft_outs[i].len().min(rooms[i])];
            windows.extend_from_slice(drafts);
            counts[i] = 1 + drafts.len();
        }
        let rows = windows.len();
        self.pass_tokens.clear();
        self.pass_tokens.extend(windows.iter().map(|&t| t as u32));
        {
            let (stream, model) = (&self.stream, &self.model);
            let mut tap =
                |layer: usize, h: &CudaSlice<f32>| dflash.tap(stream, model, layer, h, 0, rows);
            let mut states: SmallVec<[&mut MuseState; MAX_BATCHED_DECODES]> =
                taken.iter_mut().map(|(_, seq)| &mut seq.state).collect();
            self.pass.verify_many(
                stream,
                model,
                &mut states,
                &self.pass_tokens,
                &counts[..m],
                Some(&mut tap),
            )?;
        }
        let mut greedy: SmallVec<[i32; MAX_VERIFY_ROWS]> = SmallVec::new();
        if taken.iter().any(|(_, seq)| seq.greedy()) {
            greedy.extend_from_slice(self.pass.greedy(&self.stream, &self.model, rows)?);
        }
        let vocab = self.host_logits.len();
        let mut kept = [0usize; MAX_BATCHED_DECODES];
        let mut first = 0;
        for (i, (id, seq)) in taken.iter_mut().enumerate() {
            let window = &windows[first..first + counts[i]];
            for row in 0..counts[i] {
                let chosen = if seq.greedy() {
                    greedy[first + row]
                } else {
                    Cuda::copy_to_host(
                        &self.stream,
                        self.pass.logits(),
                        (first + row) * vocab,
                        &mut self.host_logits,
                    )?;
                    seq.choose(&mut self.host_logits, &mut self.scratch)
                };
                kept[i] = row + 1;
                Self::emit(&self.eos, *id, chosen, seq, generated, stopped);
                if seq.emitted >= seq.max_output || window.get(row + 1) != Some(&chosen) {
                    break;
                }
            }
            seq.tokens.extend_from_slice(&window[..kept[i]]);
            if kept[i] < counts[i] && !seq.state.rewind_in_place(&self.model, at[i] + kept[i]) {
                return Err(MuseError("a verify pass wider than the rings' slack".into()).into());
            }
            seq.drafted += (counts[i] - 1) as u32;
            seq.accepted += (kept[i] - 1) as u32;
            seq.windows += u32::from(counts[i] > 1);
            first += counts[i];
        }
        // Each sequence's kept rows become its drafter's context.
        {
            let mut runs: SmallVec<[Injection<'_>; MAX_BATCHED_DECODES]> = SmallVec::new();
            let mut first = 0;
            for (i, (_, seq)) in taken.iter_mut().enumerate() {
                let ctx = seq
                    .dflash
                    .as_mut()
                    .expect("a drafted sequence has a context");
                if ctx.end() != at[i] {
                    ctx.restart(at[i]);
                }
                runs.push(Injection {
                    ctx,
                    first,
                    rows: kept[i],
                    pos: at[i],
                });
                first += counts[i];
            }
            dflash.inject_many(&self.stream, &self.model, &mut runs)?;
        }
        for (_, seq) in taken.iter_mut() {
            Self::checkpoint(
                &self.stream,
                &self.model,
                &mut self.spare,
                self.retain,
                self.per_sequence,
                seq,
            )?;
        }
        Ok(())
    }

    pub(crate) fn execute(
        &mut self,
        scheduled: BatchDescription,
    ) -> Result<RuntimeStep, RuntimeError> {
        let mut generated = SmallVec::new();
        let mut stopped = SmallVec::new();

        // Decodes first. With a drafter, a sequence decoding alone drafts
        // and the rest step together, a row each; batched, every one
        // drafts, verified together.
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
        if self.dflash.is_some() && self.dflash_batched {
            for group in live.chunks(MAX_BATCHED_DECODES) {
                self.step_batched(group, &mut generated, &mut stopped)?;
            }
        } else if let [(id, token)] = live[..]
            && self.dflash.is_some()
        {
            self.step_drafted(id, token, &mut generated, &mut stopped)?;
        } else {
            for group in live.chunks(MAX_BATCHED_DECODES) {
                self.step_group(group, &mut generated, &mut stopped)?;
            }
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
                // An image position's key is no token: any will do there, as
                // its row replaces the embedding.
                self.pass_tokens.clear();
                self.pass_tokens.extend(
                    seq.tokens[seq.prefilled..end]
                        .iter()
                        .map(|&t| if t < 0 { 0 } else { t as u32 }),
                );
                // The rows of the images this piece overlaps, widened into
                // the scratch at their rows of the piece.
                let mut given: SmallVec<[EmbedRows<'_>; 2]> = SmallVec::new();
                if let (Some(vision), Some(scratch), Some(rows_buf)) = (
                    self.vision.as_ref(),
                    self.image_scratch.as_mut(),
                    seq.image_rows.as_ref(),
                ) {
                    let hidden = self.model.hidden;
                    let mut spans: SmallVec<[(usize, usize); 2]> = SmallVec::new();
                    for &(start, tokens, row) in &seq.images {
                        let (from, to) = (start.max(seq.prefilled), (start + tokens).min(end));
                        if from >= to {
                            continue;
                        }
                        let at = from - seq.prefilled;
                        vision
                            .widen(
                                rows_buf,
                                (row + from - start) * hidden,
                                scratch,
                                at * hidden,
                                (to - from) * hidden,
                            )
                            .map_err(|e| RuntimeError::Vision(e.to_string()))?;
                        spans.push((at, to - from));
                    }
                    let scratch = &*scratch;
                    given.extend(spans.into_iter().map(|(at, count)| EmbedRows {
                        row: at,
                        count,
                        src: scratch,
                        src_row: at,
                    }));
                }
                // A drafter reads the prompt's last window: this piece's
                // rows from there are tapped, and become its context.
                let window = self.dflash.as_ref().map_or(0, MuseDflash2::window);
                let skip = seq
                    .prompt_len
                    .saturating_sub(window)
                    .saturating_sub(seq.prefilled);
                let (stream, model) = (&self.stream, &self.model);
                match (self.dflash.as_mut(), seq.dflash.as_mut()) {
                    (Some(dflash), Some(context)) if skip < rows => {
                        {
                            let mut tap = |layer: usize, h: &CudaSlice<f32>| {
                                dflash.tap(stream, model, layer, h, skip, rows - skip)
                            };
                            self.pass.prefill_with_rows(
                                stream,
                                model,
                                &mut seq.state,
                                &self.pass_tokens,
                                &given,
                                first,
                                Some(&mut tap),
                            )?;
                        }
                        let at = seq.prefilled + skip;
                        if context.end() != at {
                            context.restart(at);
                        }
                        dflash.inject(stream, model, context, rows - skip, at)?;
                    }
                    _ => self.pass.prefill_with_rows(
                        stream,
                        model,
                        &mut seq.state,
                        &self.pass_tokens,
                        &given,
                        first,
                        None,
                    )?,
                }
                drop(given);
                seq.prefilled = end;
                // The rows of images now wholly behind the prefill are not
                // read again.
                seq.images
                    .retain(|&mut (start, tokens, _)| start + tokens > end);
                if seq.images.is_empty() {
                    seq.image_rows = None;
                }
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
                if seq.drafted > 0 {
                    tracing::info!(
                        "muse-glimmer: request {} kept {} of {} drafted tokens in {} windows",
                        id.0,
                        seq.accepted,
                        seq.drafted,
                        seq.windows,
                    );
                }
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
