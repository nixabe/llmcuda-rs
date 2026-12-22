//! The serving runtime for `qwen4exp`: what a worker's device thread runs in
//! place of `DeviceRuntime` for this architecture.
//!
//! It answers the same commands — admit, remove, execute a scheduler step —
//! and returns the same step record, so the scheduler, the pager and the
//! engine above it are unchanged. Every token is chosen on the host from a
//! row of logits, greedy or sampled, grammar applied first.
//!
//! What it does not do, each refused where it is asked for: the shared
//! prefix tree's snapshots, decision requests, and drafting by anything but
//! the model's own MTP block.
//!
//! The runtime is shared by both builds' forwards (`qwen4/cuda` and
//! `qwen4/hip`). What differs between them is the shape of the
//! passes it holds, which each forward names: [`SERVING_PASS_ROWS`],
//! [`MAX_BATCHED_DECODES`], [`SERVING_GROUP_PASSES`], how a grant is cut
//! ([`super::next_piece`]) and which pass runs a piece
//! ([`Qwen4Pass::takes`]).
//!
//! **Decode.** A step advances its sequences together, one row each of one
//! pass ([`Qwen4Pass::run_batch`]), so the weights are read once a step, on
//! a forward that has batched passes (the CUDA build's). A pass is prebuilt
//! for every count up to [`MAX_BATCHED_DECODES`]; past that a step runs in
//! groups of that many. The rows of such a pass take the arithmetic a
//! one-row pass takes, so a request generates the tokens it generates
//! alone. A sequence the MTP block drafts for, or one with images, steps
//! alone: a batched row neither feeds the block nor takes an image
//! sequence's rotary positions.
//!
//! **MTP drafting** (`cuda/mtp.rs`, and `hip/mtp.rs` on the HIP build;
//! the window is the widest pass that fits, [`window_rows`]). A decode step
//! of a sequence the block has every row of runs the block as a chain from
//! the trunk's last residual, a draft a link; then the trunk over the last
//! token and the drafts as one pass, every row's logits kept; then the
//! sequence's own choice at each row, grammar and sampler and all, for as
//! long as it is the draft that row was fed next. The tokens emitted are
//! the trunk's choices, never the block's. If every row was kept the block
//! is given them; if not the state goes back to what it was before the
//! pass and the kept rows are run again, which is the cost of a miss.
//!
//! **Images**: a request's are encoded at admission by the Qwen3.6
//! family's tower (`tower.rs`) and given to its sequence, whose forward
//! reads their rows and positions (`cuda/images.rs`, and `hip/images.rs`
//! on the HIP build). Such a sequence steps alone.
//!
//! **Prefix reuse.** A request does resume from an earlier one's cache, by
//! its own route. A sequence that ends stays on the device, a [`Resident`],
//! with host copies of its recurrent state at the retention boundaries it
//! passed ([`Qwen4Checkpoint`]); a request whose prompt begins as that
//! sequence did takes the state over and starts at the last such boundary
//! the two share. The caches themselves never leave the device, which is
//! what makes this affordable on one card: a checkpoint is the recurrent
//! state alone. It is per runtime, so with several workers a request finds
//! its prefix only on the worker that served it.
//!
//! Nothing is allocated per step. The prefill passes are prebuilt: on the
//! CUDA build one of [`SERVING_PASS_ROWS`] rows, which runs any piece of 64
//! rows or more, and one at every power of two under that; on the HIP build
//! one at every power of two up to [`SERVING_PASS_ROWS`], the widest run
//! in groups of up to [`SERVING_GROUP_PASSES`]. A piece never crosses a
//! retention boundary.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_grammar::ToolConstraint;
use llmcuda_model::ModelConfig;
use llmcuda_model::config::EngramStore;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use smallvec::SmallVec;

use super::tower::Tower;
use super::{Dflash2, Dflash2Context};
use super::{
    EngramPlacement, GROUP_MIN_ROWS, Qwen4Checkpoint, Qwen4Error, Qwen4Model, Qwen4Pass,
    Qwen4State, next_piece, serving_widths,
};
use super::{MAX_BATCHED_DECODES, SERVING_GROUP_PASSES, SERVING_PASS_ROWS};
use crate::image::{ImagePlacement, SequenceImage, validate_placements};
use crate::runtime::{RuntimeConfig, RuntimeError, RuntimeStep};
use crate::sampling::{Sampler, SamplingParams};
use crate::serving::ModelRuntime;
use crate::state::{SnapshotArena, SnapshotArenaSize, SnapshotSlots};

/// Most positions one prefill piece holds, a group's included: inline room
/// for a piece's tokens, copied out of the sequence for the pass.
const PIECE_ROWS: usize = SERVING_PASS_ROWS * SERVING_GROUP_PASSES;

/// The rows of the widest window of a whole pass, of at most `most`: the
/// widest of `passes` that fits. A forward's pass widths are its own
/// ([`serving_widths`]), and the narrowest is one row.
fn window_rows(passes: &[(usize, Qwen4Pass)], most: usize) -> usize {
    passes
        .iter()
        .map(|&(rows, _)| rows)
        .filter(|&rows| rows <= most)
        .max()
        .unwrap_or(1)
}

impl From<Qwen4Error> for RuntimeError {
    fn from(error: Qwen4Error) -> Self {
        Self::Qwen4(error.0)
    }
}

struct Sequence {
    state: Qwen4State,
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
    checkpoints: Vec<Qwen4Checkpoint>,
    /// Tokens drafted for this sequence, how many of them the trunk chose
    /// too, and the windows they were verified in.
    drafted: u32,
    accepted: u32,
    windows: u32,
    /// With a DFlash2 drafter, for a sequence of text: its context.
    dflash: Option<Dflash2Context>,
}

/// A sequence that has ended, its state still on the device for a request
/// that begins as it did.
struct Resident {
    state: Qwen4State,
    /// The tokens the state consumed, one a position.
    tokens: Vec<i32>,
    /// Ascending, and never empty: a sequence with none is not kept.
    checkpoints: Vec<Qwen4Checkpoint>,
    /// When it ended, on the runtime's clock: the oldest gives way first.
    retired: u64,
    /// Its drafter context, which holds the positions before any of its
    /// checkpoints that are still in its window.
    dflash: Option<Dflash2Context>,
}

/// Which of a sequence's checkpoints, at `positions` ascending, gives way to
/// a new one at `incoming` when there is no buffer free: the one whose
/// neighbours are closest together, the earliest of equals.
///
/// What is left is spaced evenly, at twice the distance each time the
/// sequence outgrows its buffers, and always includes the newest — which is
/// the one a conversation's next turn resumes from.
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

/// Where a request for `prompt` resumes a sequence that consumed `held`:
/// the last of its checkpoints, at `positions` ascending, inside what the
/// two share, and before the prompt's last token — whose logits are the
/// first output's, so it is always run.
///
/// An image is the same token at every one of its positions whatever the
/// picture, so the two share nothing from the first image that is not in
/// both, at the same place, with the same content.
fn resume_point(
    (held, held_images): (&[i32], &[ImagePlacement]),
    (prompt, images): (&[i32], &[ImagePlacement]),
    positions: impl Iterator<Item = usize>,
) -> Option<usize> {
    let mut shared = held.iter().zip(prompt).take_while(|(a, b)| a == b).count();
    for at in 0..held_images.len().max(images.len()) {
        let (a, b) = (held_images.get(at), images.get(at));
        if a != b {
            let starts = a.into_iter().chain(b).map(|image| image.start);
            shared = shared.min(starts.min().unwrap_or(shared));
            break;
        }
    }
    let limit = shared.min(prompt.len().saturating_sub(1));
    positions
        .take_while(|&at| at <= limit)
        .count()
        .checked_sub(1)
}

impl Sequence {
    /// Whether this sequence takes the likeliest token of the unmasked row,
    /// which the device can choose without the row crossing to the host —
    /// on a forward that chooses there ([`Qwen4Pass::CHOOSES_GREEDY`]).
    fn greedy(&self) -> bool {
        Qwen4Pass::CHOOSES_GREEDY && self.sampler.is_none() && self.constraint.is_none()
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

/// One card's `qwen4exp` model, prebuilt passes and live sequences.
pub(crate) struct Qwen4Runtime {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    /// The vision tower, with `--mmproj`.
    tower: Option<Tower>,
    model: Qwen4Model,
    /// Prefill passes, widest first, at the widths the forward names
    /// ([`serving_widths`]), down to one, which is also the decode step.
    passes: Vec<(usize, Qwen4Pass)>,
    /// Decode passes for two sequences, three, and so on up to the batch
    /// width, each with a head over its rows. One sequence steps through the
    /// one-row prefill pass.
    batches: Vec<Qwen4Pass>,
    sequences: HashMap<RequestId, Sequence>,
    host_logits: Vec<f32>,
    scratch: Vec<(f32, u32)>,
    /// One pass's tokens, widened for the forward.
    pass_tokens: Vec<u32>,
    eos: SmallVec<[i32; 2]>,
    vocab: u32,
    /// Holds nothing: this runtime publishes no snapshots.
    arena: SnapshotArena,
    /// Ended sequences a request may resume. With the live ones, never more
    /// than `width`: each holds a whole sequence's caches.
    residents: Vec<Resident>,
    /// Checkpoint buffers no sequence holds.
    spare: Vec<Qwen4Checkpoint>,
    /// Positions between checkpoints, or zero: nothing is kept.
    retain: usize,
    /// Most checkpoints one sequence takes before it thins its own.
    per_sequence: usize,
    /// Positions a kept sequence's caches are made for: a slot's share of
    /// the context, so that any request the slot admits can take it over.
    ceiling: usize,
    /// Sequences this runtime serves at once.
    width: usize,
    clock: u64,
    /// Tokens the MTP block drafts a decode step, none without it.
    drafts: usize,
    /// Fewest drafts worth a window, and the least probability the block
    /// gives a draft it goes on from.
    draft_n_min: usize,
    draft_p_min: f32,
    /// A DFlash2 drafter in place of the MTP block, the tokens it drafts a
    /// step, and where a block's drafts are left.
    dflash: Option<Dflash2>,
    dflash_drafts: usize,
    draft_tokens: Vec<i32>,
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
        let placement = match config.qwen4 {
            Some(q4) => match q4.engram_store {
                EngramStore::Device => EngramPlacement::Device,
                EngramStore::Host => EngramPlacement::Host,
                EngramStore::Mapped | EngramStore::MappedPreload => EngramPlacement::Mapped,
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
        if config
            .qwen4
            .is_some_and(|q4| q4.engram_store == EngramStore::MappedPreload)
        {
            let started = std::time::Instant::now();
            let bytes = model.preload_engram();
            tracing::info!(
                "device {device_ordinal} qwen4exp: n-gram table read into the page cache, \
                 {:.2} GiB in {:.1} s",
                bytes as f64 / (1u64 << 30) as f64,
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
                Cuda::synchronize(&stream)?;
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
        Cuda::synchronize(&stream)?;
        let checkpoints = runtime.snapshot_slots.states;
        let spare: Vec<Qwen4Checkpoint> = (0..checkpoints)
            .map(|_| Qwen4Checkpoint::new(&model))
            .collect();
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
        if checkpoints > 0 {
            tracing::info!(
                "device {device_ordinal} qwen4exp: {checkpoints} checkpoints of {:.1} MiB in \
                 host memory, one every {} tokens",
                mib(model.checkpoint_floats() as u64 * 4),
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
        // After the passes: on a card this full, the model comes first.
        let tower = match runtime.mmproj.as_deref() {
            Some(path) => Some(Tower::load(
                &ctx,
                &stream,
                path,
                &config,
                runtime.max_image_patches,
                config.qwen4.is_some_and(|q4| q4.vision_on_demand),
            )?),
            None => None,
        };
        let vocab = config.vocab_size;
        Ok(Self {
            ctx,
            stream,
            tower,
            model,
            passes,
            batches,
            sequences: HashMap::with_capacity(runtime.max_batch * 4),
            host_logits: vec![0.0; vocab as usize],
            scratch: Vec::with_capacity(vocab as usize),
            pass_tokens: Vec::with_capacity(
                (widest * SERVING_GROUP_PASSES).max(MAX_BATCHED_DECODES),
            ),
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
            drafts: runtime.mtp_drafts,
            draft_n_min: runtime.draft_n_min,
            draft_p_min: runtime.draft_p_min,
            dflash,
            dflash_drafts,
            draft_tokens: Vec::with_capacity(16),
        })
    }

    /// Give up the resident that ended longest ago: its caches are freed and
    /// its checkpoints' buffers are spare again. False when there is none.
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

    /// Keep an ended sequence for a request that begins as it did — if it
    /// passed a retention boundary, without which nothing could resume it.
    fn retire(&mut self, mut seq: Sequence) {
        if seq.checkpoints.is_empty() {
            return;
        }
        // A cancelled prefill consumed less than its prompt.
        seq.tokens.truncate(seq.state.position());
        while self.sequences.len() + self.residents.len() >= self.width && self.evict_oldest() {}
        self.clock += 1;
        self.residents.push(Resident {
            state: seq.state,
            tokens: seq.tokens,
            checkpoints: seq.checkpoints,
            retired: self.clock,
            dflash: seq.dflash,
        });
    }

    /// Save `seq`'s carried state when it stands on a retention boundary,
    /// into a spare buffer or, the sequence having its share, into the one
    /// of its own that [`thinned`] gives up.
    fn checkpoint(
        stream: &Arc<CudaStream>,
        spare: &mut Vec<Qwen4Checkpoint>,
        retain: usize,
        per_sequence: usize,
        seq: &mut Sequence,
    ) -> Result<(), RuntimeError> {
        let at = seq.state.position();
        if retain == 0 || !at.is_multiple_of(retain) {
            return Ok(());
        }
        let mut buffer = if seq.checkpoints.len() < per_sequence
            && let Some(buffer) = spare.pop()
        {
            buffer
        } else if let Some(index) =
            thinned(seq.checkpoints.iter().map(Qwen4Checkpoint::position), at)
        {
            seq.checkpoints.remove(index)
        } else {
            return Ok(());
        };
        match seq.state.save(stream, &mut buffer) {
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
        if seq.greedy() {
            return Ok(Some(pass.greedy(stream)?));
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

    /// Whether `seq` decodes on the one-row pass even when others step
    /// beside it: a batched row neither gives the MTP block its position
    /// nor rotates an image sequence's text by its own positions.
    fn steps_alone(seq: &Sequence) -> bool {
        seq.state.mtp_live() || seq.dflash.is_some() || !seq.state.image_placements().is_empty()
    }

    /// Give `seq`'s drafter context the `rows` positions from `at` that
    /// pass `pass` of the group just run kept features of. Context that
    /// does not reach `at` starts over there: what is behind it was not
    /// kept.
    fn inject(
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        dflash: Option<&mut Dflash2>,
        seq: &mut Sequence,
        pass: usize,
        rows: usize,
        at: usize,
    ) -> Result<(), RuntimeError> {
        if let (Some(dflash), Some(context)) = (dflash, seq.dflash.as_mut()) {
            if context.end() != at {
                context.restart(at);
            }
            dflash.inject(stream, model, pass, rows, context, at)?;
        }
        Ok(())
    }

    /// One decode step of one sequence, on the one-row pass.
    fn step_alone(
        &mut self,
        id: RequestId,
        token: i32,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) -> Result<(), RuntimeError> {
        let seq = self
            .sequences
            .get_mut(&id)
            .ok_or(RuntimeError::UnknownRequest(id))?;
        let (_, step) = self.passes.last_mut().expect("the one-row pass");
        let at = seq.state.position();
        self.model.want_features(seq.dflash.is_some());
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
        );
        self.model.want_features(false);
        let chosen = chosen?.expect("asked to choose");
        Self::inject(
            &self.stream,
            &self.model,
            self.dflash.as_mut(),
            seq,
            0,
            1,
            at,
        )?;
        seq.tokens.push(token);
        Self::checkpoint(
            &self.stream,
            &mut self.spare,
            self.retain,
            self.per_sequence,
            seq,
        )?;
        Self::emit(&self.eos, id, chosen, seq, generated, stopped);
        Ok(())
    }

    /// How many tokens are drafted for `seq` this step, by the MTP block or
    /// by a drafter with context up to the sequence's position: as many
    /// as asked for, short of the request's last token, of the next
    /// retention boundary (a pass never crosses one) and of the
    /// sequence's end, and one less than a pass's rows, the window being
    /// one pass. None for a sequence the block does not have every row of.
    fn draft_room(&self, seq: &Sequence) -> usize {
        let at = seq.state.position();
        let most = if seq.state.mtp_live() {
            self.drafts
        } else if seq.dflash.as_ref().is_some_and(|c| c.reaches(at)) {
            self.dflash_drafts
        } else {
            0
        };
        if most == 0 {
            return 0;
        }
        let mut room = most
            .min((seq.max_output - seq.emitted).saturating_sub(1) as usize)
            .min(seq.state.max_seq().saturating_sub(at + 1))
            .min(self.passes[0].0 - 1);
        if self.retain > 0 {
            room = room.min(self.retain - at % self.retain - 1);
        }
        // The widest window of a whole pass.
        let room = window_rows(&self.passes, room + 1) - 1;
        if room < self.draft_n_min { 0 } else { room }
    }

    /// A decode step with `drafts` tokens drafted: the chain, the window,
    /// and the sequence's choice at each of its rows.
    #[allow(clippy::too_many_arguments)]
    fn step_drafted(
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        passes: &mut [(usize, Qwen4Pass)],
        pass_tokens: &mut Vec<u32>,
        host_logits: &mut [f32],
        scratch: &mut Vec<(f32, u32)>,
        eos: &[i32],
        id: RequestId,
        seq: &mut Sequence,
        token: i32,
        drafts: usize,
        p_min: f32,
        mut dflash: Option<(&mut Dflash2, &mut Vec<i32>)>,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) -> Result<(), RuntimeError> {
        let vocab = host_logits.len();
        let step = &mut passes.last_mut().expect("the narrowest pass is one row").1;
        let at = seq.state.position();
        let mut window: SmallVec<[i32; 8]> = SmallVec::new();
        window.push(token);
        // A drafter's block, or the MTP block's chain: each link's most
        // likely token is the next link's.
        let chain = match (dflash.as_mut(), seq.dflash.as_mut()) {
            (Some((dflash, block)), Some(context)) => {
                dflash.draft(stream, model, context, token, drafts, at, p_min, block)?;
                window.extend_from_slice(block);
                0
            }
            _ => drafts,
        };
        let drafting = dflash.is_some() && seq.dflash.is_some();
        for link in 0..chain {
            let fed = window[link] as u32;
            step.draft(stream, model, &mut seq.state, fed, link)?;
            // The block's most likely token. Where no probability is asked
            // of it the device chooses, and the row stays there.
            let draft = if Qwen4Pass::CHOOSES_GREEDY && p_min <= 0.0 {
                step.greedy(stream)?
            } else {
                Cuda::copy_to_host(stream, step.logits(), 0, host_logits)?;
                let draft = crate::runtime::argmax(host_logits);
                // A link the block is unsure of ends the chain: what
                // follows it would be drafted from a guess.
                if p_min > 0.0 {
                    let top = host_logits[draft as usize];
                    let mass: f32 = host_logits.iter().map(|&l| (l - top).exp()).sum();
                    if mass.recip() < p_min {
                        break;
                    }
                }
                draft
            };
            window.push(draft);
        }
        if !drafting {
            step.end_draft(stream, &mut seq.state)?;
        }
        // A window is a whole pass: the drafts past the widest are let go.
        // A chain stopped at its first link leaves a window of the token
        // alone, which the one-row pass runs.
        window.truncate(window_rows(passes, window.len()));
        let drafts = window.len() - 1;

        // The trunk over the window, every row's logits kept.
        let (_, pass) = passes
            .iter_mut()
            .find(|(rows, _)| *rows == window.len())
            .expect("a window is a pass's rows");
        pass_tokens.clear();
        pass_tokens.extend(window.iter().map(|&t| t as u32));
        seq.state.hold(stream)?;
        model.want_features(drafting);
        let ran = pass.run_rows(stream, model, &mut seq.state, pass_tokens);
        model.want_features(false);
        ran?;
        // A greedy sequence's choices are made on the device, every row's
        // in one launch, as a batched step's are; a sampled or constrained
        // one has each row copied to the host.
        let mut greedy: SmallVec<[i32; 32]> = SmallVec::new();
        if seq.greedy() {
            greedy.resize(window.len(), 0);
            pass.greedy_batch(stream, &mut greedy)?;
        }
        let rows = pass
            .row_logits()
            .ok_or_else(|| RuntimeError::Qwen4("the window left no logits".into()))?;

        // The sequence's own choice at each row, for as long as it is the
        // draft the next row was fed.
        let mut kept = 0usize;
        for row in 0..window.len() {
            let chosen = if seq.greedy() {
                greedy[row]
            } else {
                Cuda::copy_to_host(stream, rows, row * vocab, host_logits)?;
                seq.choose(host_logits, scratch)
            };
            kept = row + 1;
            Self::emit(eos, id, chosen, seq, generated, stopped);
            if seq.emitted >= seq.max_output || window.get(row + 1) != Some(&chosen) {
                break;
            }
        }
        seq.drafted += drafts as u32;
        seq.accepted += kept as u32 - 1;
        seq.windows += 1;
        seq.tokens.extend_from_slice(&window[..kept]);

        if kept == window.len() {
            if drafting {
                let dflash = dflash.as_mut().map(|(dflash, _)| &mut **dflash);
                Self::inject(stream, model, dflash, seq, 0, kept, at)?;
            } else {
                pass.catch_up(stream, model, &mut seq.state, pass_tokens)?;
            }
        } else {
            // Back to before the window, and the kept rows again: these
            // are the sequence's for good, and the MTP block is given them.
            seq.state.take_back(stream)?;
            let mut done = 0usize;
            while done < kept {
                let (rows, pass) = passes
                    .iter_mut()
                    .find(|(rows, _)| *rows <= kept - done)
                    .expect("the narrowest pass is one row");
                model.want_features(drafting);
                let ran = pass.run(
                    stream,
                    model,
                    &mut seq.state,
                    &pass_tokens[done..done + *rows],
                );
                model.want_features(false);
                ran?;
                if drafting {
                    let dflash = dflash.as_mut().map(|(dflash, _)| &mut **dflash);
                    Self::inject(stream, model, dflash, seq, 0, *rows, at + done)?;
                }
                done += *rows;
            }
        }
        Ok(())
    }
}

impl ModelRuntime for Qwen4Runtime {
    fn refuse(&self, what: &str) -> RuntimeError {
        RuntimeError::Qwen4(format!("qwen4exp does not serve {what}"))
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
        let placements: Vec<ImagePlacement> = images.iter().map(|i| i.placement).collect();
        let image_rows = if images.is_empty() {
            None
        } else {
            let tower = self.tower.as_mut().ok_or(RuntimeError::VisionNotEnabled)?;
            validate_placements(&placements, prompt.len()).map_err(RuntimeError::ImagePlacement)?;
            // The n-gram embedding reads an image position as the token
            // the prompt holds there, which has to be the one it was
            // trained to see.
            let expected = self
                .model
                .config()
                .qwen4
                .and_then(|q4| q4.engram)
                .map(|engram| engram.image_token as i32);
            let held = |image: &ImagePlacement| {
                expected.is_none_or(|token| {
                    prompt[image.start..image.end()].iter().all(|&t| t == token)
                })
            };
            if !placements.iter().all(held) {
                return Err(RuntimeError::ImagePlacement(
                    "an image's positions do not hold the model's image token".into(),
                ));
            }
            Some(tower.encode(&self.ctx, &self.stream, &images)?)
        };
        // The whole sequence's cache, reserved for its whole life.
        let full = req.full_seq_len() as usize;
        // The resident this prompt shares the most restorable positions
        // with, and which of its checkpoints that is.
        let resume = self
            .residents
            .iter()
            .enumerate()
            .filter(|(_, resident)| resident.state.max_seq() >= full)
            .filter_map(|(index, resident)| {
                let positions = resident.checkpoints.iter().map(Qwen4Checkpoint::position);
                let checkpoint = resume_point(
                    (&resident.tokens, resident.state.image_placements()),
                    (&prompt, &placements),
                    positions,
                )?;
                Some((index, checkpoint))
            })
            .max_by_key(|&(index, checkpoint)| {
                self.residents[index].checkpoints[checkpoint].position()
            });
        let (state, checkpoints, kept_context) = match resume {
            Some((index, checkpoint)) => {
                let mut resident = self.residents.swap_remove(index);
                self.spare
                    .extend(resident.checkpoints.drain(checkpoint + 1..));
                let at = &resident.checkpoints[checkpoint];
                if let Err(error) = resident.state.rewind(&self.stream, at) {
                    self.spare.append(&mut resident.checkpoints);
                    return Err(error.into());
                }
                tracing::info!(
                    "qwen4exp: request {} resumes at {} of its {} prompt tokens",
                    req.id.0,
                    at.position(),
                    prompt.len(),
                );
                // The drafter's context for the positions before it, which
                // a checkpoint does not hold; one that cannot go back is
                // started over at the first injection.
                let at = at.position();
                let context = resident
                    .dflash
                    .take()
                    .filter(|_| resident.state.image_placements().is_empty())
                    .map(|mut context| {
                        context.rewind(at);
                        context
                    });
                (resident.state, resident.checkpoints, context)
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
                // admission: its caches, and score scratch for a sequence
                // longer than any before it.
                for (_, pass) in &mut self.passes {
                    pass.reserve(&self.stream, &self.model, max_seq)?;
                }
                for pass in &mut self.batches {
                    pass.reserve(&self.stream, &self.model, max_seq)?;
                }
                let state = self.passes[0]
                    .1
                    .new_state(&self.stream, &self.model, max_seq)?;
                (state, Vec::with_capacity(self.per_sequence), None)
            }
        };
        let mut state = state;
        match image_rows {
            Some(rows) => state.set_images(
                &self.stream,
                &self.model,
                placements,
                rows,
                self.passes[0].0,
            )?,
            None => state.clear_images(),
        }
        let prefilled = state.position();
        let prompt_len = prompt.len();
        // An image sequence does not draft: a window's rows are text's.
        let dflash = match (&self.dflash, kept_context) {
            (Some(_), Some(context)) if state.image_placements().is_empty() => Some(context),
            (Some(dflash), _) if state.image_placements().is_empty() => {
                Some(dflash.new_context(&self.stream)?)
            }
            _ => None,
        };
        // Room for every token it may decode, so that recording one does
        // not allocate.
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
                drafted: 0,
                accepted: 0,
                windows: 0,
                dflash,
            },
        );
        Ok(prefilled as u32)
    }

    fn remove(&mut self, id: RequestId) -> bool {
        match self.sequences.remove(&id) {
            Some(seq) => {
                self.retire(seq);
                true
            }
            None => false,
        }
    }

    fn execute(&mut self, scheduled: BatchDescription) -> Result<RuntimeStep, RuntimeError> {
        let mut generated = SmallVec::new();
        let mut stopped = SmallVec::new();

        // Decodes first. A sequence the MTP block drafts for, or one with
        // images, steps alone; the rest step together.
        let mut live: SmallVec<[(RequestId, i32); 8]> = SmallVec::new();
        for item in &scheduled.decodes {
            let seq = self
                .sequences
                .get(&item.id)
                .ok_or(RuntimeError::UnknownRequest(item.id))?;
            // Without a token to feed the request is finished, and this
            // step's sweep will collect it.
            let Some(token) = seq.next_token.filter(|_| seq.emitted < seq.max_output) else {
                continue;
            };
            let drafts = self.draft_room(seq);
            if drafts == 0 && !Self::steps_alone(seq) {
                live.push((item.id, token));
                continue;
            }
            if drafts == 0 {
                self.step_alone(item.id, token, &mut generated, &mut stopped)?;
                continue;
            }
            let seq = self.sequences.get_mut(&item.id).expect("found above");
            Self::step_drafted(
                &self.stream,
                &self.model,
                &mut self.passes,
                &mut self.pass_tokens,
                &mut self.host_logits,
                &mut self.scratch,
                &self.eos,
                item.id,
                seq,
                token,
                drafts,
                self.draft_p_min,
                self.dflash.as_mut().map(|d| (d, &mut self.draft_tokens)),
                &mut generated,
                &mut stopped,
            )?;
            Self::checkpoint(
                &self.stream,
                &mut self.spare,
                self.retain,
                self.per_sequence,
                seq,
            )?;
        }
        let widest = self.batches.len() + 1;
        for group in live.chunks(widest) {
            if let [(id, token)] = *group {
                self.step_alone(id, token, &mut generated, &mut stopped)?;
                continue;
            }
            // The sequences leave the table for the step, so that each can
            // be borrowed beside the others, and return to it after.
            let mut taken: SmallVec<[(RequestId, Sequence); 8]> = group
                .iter()
                .map(|(id, _)| (*id, self.sequences.remove(id).expect("looked up above")))
                .collect();
            self.pass_tokens.clear();
            self.pass_tokens
                .extend(group.iter().map(|&(_, t)| t as u32));
            let pass = &mut self.batches[group.len() - 2];
            let ran = {
                let mut states: SmallVec<[&mut Qwen4State; 8]> =
                    taken.iter_mut().map(|(_, seq)| &mut seq.state).collect();
                pass.run_batch(&self.stream, &self.model, &mut states, &self.pass_tokens)
            };
            let mut outcome = ran.map_err(RuntimeError::from);
            // The device chooses for the greedy sequences; a sampled or
            // constrained one has its row copied to the host.
            let mut greedy: SmallVec<[i32; 8]> = SmallVec::new();
            if outcome.is_ok() && taken.iter().any(|(_, seq)| seq.greedy()) {
                greedy.resize(taken.len(), 0);
                outcome = pass
                    .greedy_batch(&self.stream, &mut greedy)
                    .map_err(RuntimeError::from);
            }
            if outcome.is_ok() {
                let logits = pass.batch_logits().expect("a batch pass has a head");
                let vocab = self.host_logits.len();
                for (row, ((id, seq), &(_, token))) in taken.iter_mut().zip(group).enumerate() {
                    let chosen = if seq.greedy() {
                        greedy[row]
                    } else {
                        if let Err(e) = Cuda::copy_to_host(
                            &self.stream,
                            logits,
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
                        &mut self.spare,
                        self.retain,
                        self.per_sequence,
                        seq,
                    ) {
                        outcome = Err(e);
                        break;
                    }
                    Self::emit(&self.eos, *id, chosen, seq, &mut generated, &mut stopped);
                }
            }
            for (id, seq) in taken {
                self.sequences.insert(id, seq);
            }
            outcome?;
        }

        for item in &scheduled.prefills {
            let seq = self
                .sequences
                .get_mut(&item.id)
                .ok_or(RuntimeError::UnknownRequest(item.id))?;
            let mut left = (item.tokens as usize).min(seq.prompt_len - seq.prefilled);
            while left > 0 {
                // A pass ends at a retention boundary and never crosses one:
                // the state there is what a checkpoint holds.
                let fit = match self.retain {
                    0 => left,
                    retain => left.min(retain - seq.prefilled % retain),
                };
                let rows = next_piece(fit, self.passes[0].0);
                let (_, pass) = self
                    .passes
                    .iter_mut()
                    .find(|(_, pass)| pass.takes(rows))
                    .expect("a pass for every piece the cut yields");
                // Several of the widest pass run as one group, on a forward
                // that shares work across one.
                let group = if SERVING_GROUP_PASSES > 1
                    && rows == pass.tokens()
                    && rows >= GROUP_MIN_ROWS
                {
                    (fit / rows).min(SERVING_GROUP_PASSES)
                } else {
                    1
                };
                let pass_rows = rows;
                let rows = rows * group;
                let end = seq.prefilled + rows;
                // A draft's block reads no further back than its window:
                // the prompt's rows before that are not kept for it.
                let tapped = match (&self.dflash, &seq.dflash) {
                    (Some(dflash), Some(_)) => end + dflash.window() > seq.prompt_len,
                    _ => false,
                };
                let at = seq.prefilled;
                self.model.want_features(tapped);
                // The prompt's last row yields the first output token.
                let first = end == seq.prompt_len && seq.max_output > 0;
                let piece: SmallVec<[i32; PIECE_ROWS]> = seq.tokens[seq.prefilled..end].into();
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
                );
                self.model.want_features(false);
                let chosen = chosen?;
                if tapped {
                    for g in 0..group {
                        Self::inject(
                            &self.stream,
                            &self.model,
                            self.dflash.as_mut(),
                            seq,
                            g,
                            pass_rows,
                            at + g * pass_rows,
                        )?;
                    }
                }
                seq.prefilled = end;
                left -= rows;
                Self::checkpoint(
                    &self.stream,
                    &mut self.spare,
                    self.retain,
                    self.per_sequence,
                    seq,
                )?;
                if let Some(token) = chosen {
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
                        "qwen4exp: request {} kept {} of {} drafted tokens in {} windows",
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
    use super::{ImagePlacement, resume_point, thinned};

    /// What a sequence holds after passing every boundary up to
    /// `boundaries`, with `buffers` checkpoints to its name.
    fn held(buffers: usize, boundaries: usize) -> Vec<usize> {
        let mut positions: Vec<usize> = Vec::new();
        for at in 1..=boundaries {
            if positions.len() == buffers {
                let index = thinned(positions.iter().copied(), at).expect("has some");
                positions.remove(index);
            }
            positions.push(at);
        }
        positions
    }

    #[test]
    fn a_sequence_with_buffers_to_spare_keeps_every_boundary() {
        assert_eq!(held(8, 5), vec![1, 2, 3, 4, 5]);
        assert_eq!(thinned(std::iter::empty(), 1), None);
    }

    #[test]
    fn thinning_keeps_the_newest_and_spreads_the_rest() {
        for (buffers, boundaries) in [(1, 9), (4, 40), (8, 100), (16, 98), (130, 98)] {
            let positions = held(buffers, boundaries);
            assert_eq!(positions.len(), buffers.min(boundaries));
            assert_eq!(positions.last(), Some(&boundaries), "the newest is kept");
            assert!(positions.is_sorted(), "{positions:?}");
            // No stretch of the sequence is further from a checkpoint than
            // four times what an even spread would leave.
            let even = boundaries.div_ceil(buffers);
            let widest = std::iter::once(0)
                .chain(positions.iter().copied())
                .zip(positions.iter().copied())
                .map(|(before, at)| at - before)
                .max()
                .unwrap();
            assert!(
                widest <= 4 * even,
                "{buffers} buffers over {boundaries}: {positions:?}"
            );
        }
    }

    #[test]
    fn a_request_resumes_at_the_last_checkpoint_inside_what_it_shares() {
        let held: Vec<i32> = (0..100).collect();
        let at = |prompt: &[i32]| {
            resume_point((&held, &[]), (prompt, &[]), [20, 40, 60, 80].into_iter())
        };
        // A longer prompt that begins the same: the last checkpoint.
        let longer: Vec<i32> = (0..150).collect();
        assert_eq!(at(&longer), Some(3));
        // One that parts ways at 50: the checkpoint at 40.
        let mut parted = longer.clone();
        parted[50] = -1;
        assert_eq!(at(&parted), Some(1));
        // One that differs before the first checkpoint: nowhere.
        parted[19] = -1;
        assert_eq!(at(&parted), None);
        // A prompt that ends on a checkpoint still runs its last token.
        assert_eq!(at(&held[..60]), Some(1));
        assert_eq!(at(&held[..61]), Some(2));
        assert_eq!(at(&[]), None);
    }

    #[test]
    fn two_prompts_share_nothing_past_an_image_they_do_not_both_hold() {
        // An image is one token repeated, whatever the picture.
        let tokens: Vec<i32> = (0..100)
            .map(|i| if (30..46).contains(&i) { 7 } else { i })
            .collect();
        let image = |start: usize, content_hash: u64| ImagePlacement {
            start,
            grid_h: 4,
            grid_w: 4,
            content_hash,
        };
        let at = |held: &[ImagePlacement], new: &[ImagePlacement]| {
            resume_point(
                (&tokens, held),
                (&tokens, new),
                [20, 40, 60, 80].into_iter(),
            )
        };
        // The same picture in the same place: as far as the tokens go.
        assert_eq!(at(&[image(30, 1)], &[image(30, 1)]), Some(3));
        // Another picture there, or none: up to where it starts.
        assert_eq!(at(&[image(30, 1)], &[image(30, 2)]), Some(0));
        assert_eq!(at(&[image(30, 1)], &[]), Some(0));
        assert_eq!(at(&[], &[image(30, 1)]), Some(0));
        // A second picture that differs: past the first, short of it.
        let second = |hash| [image(30, 1), image(70, hash)];
        assert_eq!(at(&second(5), &second(6)), Some(2));
        // An image before the first checkpoint: nowhere.
        assert_eq!(at(&[image(10, 1)], &[image(10, 2)]), None);
    }
}
