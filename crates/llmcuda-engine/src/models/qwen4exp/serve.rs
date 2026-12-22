//! The serving runtime for `qwen4exp`: what a worker's device thread runs in
//! place of `Qwen35MoeRuntime` for this architecture.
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
use llmcuda_model::EngramStore;
use llmcuda_model::ModelConfig;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use smallvec::SmallVec;

use super::tower::Tower;
use super::{Dflash2, Dflash2Context};
use super::{
    EngramPlacement, GROUP_MIN_ROWS, Qwen4Checkpoint, Qwen4Error, Qwen4Model, Qwen4Pass,
    Qwen4State, next_piece, serving_widths,
};
use super::{MAX_BATCHED_DECODES, SERVING_GROUP_PASSES, SERVING_PASS_ROWS};
use crate::cache::Prompt;
use crate::cache::residents::{Residents, Retention, log_resume};
use crate::cache::snapshots::{SnapshotArena, SnapshotArenaSize, SnapshotSlots};
use crate::image::{ImagePlacement, SequenceImage, validate_placements};
use crate::sampling::SamplingParams;
use crate::sampling::picker::{Generated, Output, Stopped, TokenPicker, argmax, end_tokens};
use crate::serving::runtime::{RuntimeConfig, RuntimeError, RuntimeStep};
use crate::serving::{ModelRuntime, check_prompt};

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
        Self::Model(llmcuda_model::qwen4::ARCHITECTURE, error.0)
    }
}

struct Sequence {
    state: Qwen4State,
    /// The prompt, then every decoded token the state has consumed.
    tokens: Vec<i32>,
    prompt_len: usize,
    /// Where the prompt's images are.
    images: Vec<ImagePlacement>,
    prefilled: usize,
    output: Output,
    picker: TokenPicker,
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

impl Sequence {
    /// Whether this sequence takes the likeliest token of the unmasked row,
    /// which the device can choose without the row crossing to the host —
    /// on a forward that chooses there ([`Qwen4Pass::CHOOSES_GREEDY`]).
    fn greedy(&self) -> bool {
        Qwen4Pass::CHOOSES_GREEDY && self.picker.greedy()
    }
}

/// One card's `qwen4exp` model, prebuilt passes and live sequences.
pub(crate) struct Qwen4ExpRuntime {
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
    /// Ended sequences a request may resume, and their checkpoints.
    residents: Residents<Qwen4State, Dflash2Context>,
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

impl Qwen4ExpRuntime {
    pub(crate) fn load(
        device_ordinal: usize,
        model_path: &Path,
        config: ModelConfig,
        runtime: RuntimeConfig,
    ) -> Result<Self, RuntimeError> {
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
        let placement = match config.get::<llmcuda_model::Qwen4Config>().copied() {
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
            .get::<llmcuda_model::Qwen4Config>()
            .copied()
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
        let buffers = (0..checkpoints)
            .map(|_| Qwen4Checkpoint::new(&model))
            .collect();
        let residents = Residents::new(
            Retention {
                interval: runtime.retention_interval,
                width: runtime.max_batch,
                ceiling: runtime.sequence_ceiling,
                in_place: None,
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
        if checkpoints > 0 {
            tracing::info!(
                "device {device_ordinal} qwen4exp: {checkpoints} checkpoints of {:.1} MiB in \
                 host memory, one every {} tokens",
                mib(model.checkpoint_floats() as u64 * 4),
                runtime.retention_interval.max(1),
            );
        }

        let eos = end_tokens(&file, runtime.stop_on_eos);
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
                config
                    .get::<llmcuda_model::Qwen4Config>()
                    .copied()
                    .is_some_and(|q4| q4.vision_on_demand),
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
            residents,
            drafts: runtime.mtp_drafts,
            draft_n_min: runtime.draft_n_min,
            draft_p_min: runtime.draft_p_min,
            dflash,
            dflash_drafts,
            draft_tokens: Vec::with_capacity(16),
        })
    }

    /// Keep an ended sequence for a request that begins as it did.
    fn retire(&mut self, seq: Sequence) {
        self.residents.keep(
            self.sequences.len(),
            seq.state,
            seq.tokens,
            seq.images,
            seq.checkpoints,
            seq.dflash,
        );
    }

    /// Save `seq`'s carried state when it stands on a retention boundary.
    fn checkpoint(
        stream: &Arc<CudaStream>,
        residents: &mut Residents<Qwen4State, Dflash2Context>,
        seq: &mut Sequence,
    ) -> Result<(), RuntimeError> {
        residents.checkpoint(&seq.state, stream, &mut seq.checkpoints)?;
        Ok(())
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
        Ok(Some(seq.picker.pick(host_logits, scratch)))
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
        generated: &mut Generated,
        stopped: &mut Stopped,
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
        Self::checkpoint(&self.stream, &mut self.residents, seq)?;
        seq.output.emit(&self.eos, id, chosen, generated, stopped);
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
            .min(seq.output.left().saturating_sub(1))
            .min(seq.state.max_seq().saturating_sub(at + 1))
            .min(self.passes[0].0 - 1);
        room = self.residents.before_boundary(at, room + 1) - 1;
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
        generated: &mut Generated,
        stopped: &mut Stopped,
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
                let draft = argmax(host_logits);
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
        let rows = pass.row_logits().ok_or_else(|| {
            RuntimeError::Model(
                llmcuda_model::qwen4::ARCHITECTURE,
                "the window left no logits".into(),
            )
        })?;

        // The sequence's own choice at each row, for as long as it is the
        // draft the next row was fed.
        let mut kept = 0usize;
        for row in 0..window.len() {
            let chosen = if seq.greedy() {
                greedy[row]
            } else {
                Cuda::copy_to_host(stream, rows, row * vocab, host_logits)?;
                seq.picker.pick(host_logits, scratch)
            };
            kept = row + 1;
            seq.output.emit(eos, id, chosen, generated, stopped);
            if seq.output.finished() || window.get(row + 1) != Some(&chosen) {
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

impl ModelRuntime for Qwen4ExpRuntime {
    fn refuse(&self, what: &str) -> RuntimeError {
        RuntimeError::Model(
            llmcuda_model::qwen4::ARCHITECTURE,
            format!("qwen4exp does not serve {what}"),
        )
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
        check_prompt(&req, &prompt, self.vocab)?;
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
                .get::<llmcuda_model::Qwen4Config>()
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
        let resume = self.residents.find(
            Prompt {
                tokens: &prompt,
                images: &placements,
                blocks: &[],
            },
            full,
        );
        let (state, checkpoints, kept_context) = match resume {
            Some(found) => {
                let at = found.position;
                let mut resident = self.residents.take(found, &self.stream)?;
                log_resume("qwen4exp", req.id, at, prompt.len());
                // The drafter's context for the positions before it, which
                // a checkpoint does not hold; one that cannot go back is
                // started over at the first injection.
                let context = resident
                    .drafter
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
                self.residents.make_room(self.sequences.len());
                // A kept sequence is made for a slot's whole share, so that
                // a later, longer request can take it over.
                let max_seq = self.residents.capacity(full);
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
                (state, self.residents.no_checkpoints(), None)
            }
        };
        let mut state = state;
        match image_rows {
            Some(rows) => state.set_images(
                &self.stream,
                &self.model,
                placements.clone(),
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
                images: placements,
                output: Output::new(req.max_output_tokens),
                picker: TokenPicker::new(sampling, constraint),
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
            let Some(token) = seq.output.next_token() else {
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
            Self::checkpoint(&self.stream, &mut self.residents, seq)?;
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
                        seq.picker.pick(&mut self.host_logits, &mut self.scratch)
                    };
                    seq.tokens.push(token);
                    if let Err(e) = Self::checkpoint(&self.stream, &mut self.residents, seq) {
                        outcome = Err(e);
                        break;
                    }
                    seq.output
                        .emit(&self.eos, *id, chosen, &mut generated, &mut stopped);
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
                let fit = self.residents.before_boundary(seq.prefilled, left);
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
                let first = end == seq.prompt_len && seq.output.wanted();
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
                Self::checkpoint(&self.stream, &mut self.residents, seq)?;
                if let Some(token) = chosen {
                    seq.output
                        .emit(&self.eos, item.id, token, &mut generated, &mut stopped);
                }
            }
        }

        let completed: SmallVec<[RequestId; 3]> = self
            .sequences
            .iter()
            .filter_map(|(&id, seq)| {
                (seq.prefilled == seq.prompt_len && seq.output.finished()).then_some(id)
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
