//! The serving runtime for `muse-glimmer`: what a worker's device thread
//! runs in place of `DeviceRuntime` for this architecture.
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
//! **Images**, and video on CUDA, with `--mmproj` (`MuseImages`, the
//! forward's own): a request's images and frame pairs are encoded at its
//! admission into rows it holds, and each prefill piece takes them in
//! place of the placeholder tokens' embeddings. The positions are plain
//! (llama.cpp's `MTMD_POS_TYPE_NORMAL` for this model). A kept
//! sequence is resumed only as far as its images are the request's
//! (`cache::residents`).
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
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_gguf::GgufFile;
use llmcuda_grammar::ToolConstraint;
use llmcuda_model::ModelConfig;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use smallvec::SmallVec;

use super::dflash2::{DraftBlock, Injection, MuseDflash2, MuseDraftContext};
use super::images::{EncodedImages, MuseImages};
use super::{
    MAX_BATCHED_DECODES, MAX_VERIFY_ROWS, MuseCheckpoint, MuseError, MuseModel, MusePass,
    MuseState, Tap,
};
use crate::cache::residents::{Consumed, Residents, Retention, log_resume};
use crate::image::{ImagePlacement, SequenceImage, validate_placements};
use crate::runtime::{RuntimeConfig, RuntimeError, RuntimeStep};
use crate::sampling::SamplingParams;
use crate::sampling::picker::{Generated, Output, Stopped, TokenPicker, end_tokens};
use crate::serving::{ModelRuntime, check_prompt};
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
    output: Output,
    picker: TokenPicker,
    /// Where this sequence can be resumed, ascending.
    checkpoints: Vec<MuseCheckpoint>,
    /// The drafter's context, with a drafter.
    dflash: Option<MuseDraftContext>,
    /// Tokens drafted for this sequence, how many of them the trunk chose
    /// too, and the windows they were verified in.
    drafted: u32,
    accepted: u32,
    windows: u32,
    /// Where the prompt's images are.
    images: Vec<ImagePlacement>,
    /// Those still to prefill, encoded.
    image_rows: Option<EncodedImages>,
}

/// A prefill piece whose first row is prompt position `from`, with the rows
/// of `images` in place of their positions' embeddings.
#[allow(clippy::too_many_arguments)]
fn prefill_piece(
    pass: &mut MusePass,
    vision: Option<&mut MuseImages>,
    stream: &Arc<CudaStream>,
    model: &MuseModel,
    state: &mut MuseState,
    tokens: &[u32],
    images: Option<&EncodedImages>,
    from: usize,
    logits: bool,
    tap: Option<Tap<'_>>,
) -> Result<(), RuntimeError> {
    match (vision, images) {
        (Some(vision), Some(images)) => vision.prefill(
            pass, stream, model, state, tokens, images, from, logits, tap,
        ),
        _ => Ok(pass.prefill(stream, model, state, tokens, logits, tap)?),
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
    /// Ended sequences a request may resume, and their checkpoints.
    residents: Residents<MuseState, MuseCheckpoint>,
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
    /// The vision tower, with `--mmproj`.
    vision: Option<MuseImages>,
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
        if config.muse.is_none() {
            return Err(refuse("a model that is not muse-glimmer"));
        }
        MuseModel::check_kv_cache(config.kv_cache)?;
        let ctx = Cuda::open(device_ordinal)?;
        let stream = Cuda::default_stream(&ctx);
        let used = || -> Result<u64, RuntimeError> {
            let (free, total) = llmcuda_cuda::memory_info(&ctx)?;
            Ok(total - free)
        };
        let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
        let at_start = used()?;
        let file = Arc::new(GgufFile::open(model_path)?);
        let mut model = MuseModel::load(&ctx, &stream, &file)?;
        // The forward says which cache formats it keeps: binary16 on CUDA,
        // q8_0 full-attention caches too on HIP.
        model.set_kv_cache(config.kv_cache)?;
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
        let vision = match runtime.mmproj.as_deref() {
            Some(path) => {
                let before = used()?;
                let (images, what) = MuseImages::load(
                    &ctx,
                    &stream,
                    path,
                    &config,
                    runtime.max_image_patches,
                    width,
                )?;
                Cuda::synchronize(&stream)?;
                tracing::info!(
                    "device {device_ordinal} muse-glimmer {what}, {:.0} MiB by the device's count",
                    mib(used()?.saturating_sub(before)),
                );
                Some(images)
            }
            None => None,
        };
        let checkpoints = runtime.snapshot_slots.states;
        let buffers = (0..checkpoints)
            .map(|_| MuseCheckpoint::new(&model))
            .collect();
        let residents = Residents::new(
            Retention {
                interval: runtime.retention_interval,
                width: runtime.max_batch,
                ceiling: runtime.sequence_ceiling,
                in_place: Some(model.ring_slack()),
            },
            buffers,
        );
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
        let eos = end_tokens(&file, runtime.stop_on_eos);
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
            residents,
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
        })
    }

    /// Keep an ended sequence for a request that begins as it did.
    fn retire(&mut self, seq: Sequence) {
        let position = seq.state.position();
        self.residents.keep(
            self.sequences.len(),
            seq.state,
            position,
            seq.tokens,
            seq.images,
            seq.checkpoints,
            None,
        );
    }

    /// Save `seq`'s carried state when it stands on a retention boundary.
    fn checkpoint(
        stream: &Arc<CudaStream>,
        model: &MuseModel,
        residents: &mut Residents<MuseState, MuseCheckpoint>,
        seq: &mut Sequence,
    ) -> Result<(), RuntimeError> {
        let state = &seq.state;
        residents.checkpoint(state.position(), &mut seq.checkpoints, |into| {
            Ok(state.save(stream, model, into)?)
        })
    }

    /// One decode step for a group of at most [`MAX_BATCHED_DECODES`]
    /// sequences.
    fn step_group(
        &mut self,
        group: &[(RequestId, i32)],
        generated: &mut Generated,
        stopped: &mut Stopped,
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
        if outcome.is_ok() && taken.iter().any(|(_, seq)| seq.picker.greedy()) {
            match self.pass.greedy(&self.stream, &self.model, taken.len()) {
                Ok(ids) => greedy.extend_from_slice(ids),
                Err(e) => outcome = Err(e.into()),
            }
        }
        if outcome.is_ok() {
            let vocab = self.host_logits.len();
            for (row, ((id, seq), &(_, token))) in taken.iter_mut().zip(group).enumerate() {
                let chosen = if seq.picker.greedy() {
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
                    seq.picker.pick(&mut self.host_logits, &mut self.scratch)
                };
                seq.tokens.push(token);
                if let Err(e) =
                    Self::checkpoint(&self.stream, &self.model, &mut self.residents, seq)
                {
                    outcome = Err(e);
                    break;
                }
                seq.output.emit(&self.eos, *id, chosen, generated, stopped);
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
            .min(seq.output.left().saturating_sub(1))
            .min(seq.state.max_seq().saturating_sub(at + 1));
        room = self.residents.before_boundary(at, room + 1) - 1;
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
        generated: &mut Generated,
        stopped: &mut Stopped,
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
        generated: &mut Generated,
        stopped: &mut Stopped,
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
        if seq.picker.greedy() {
            greedy.extend_from_slice(self.pass.greedy(&self.stream, &self.model, rows)?);
        }
        let vocab = self.host_logits.len();
        let mut kept = 0usize;
        for row in 0..rows {
            let chosen = if seq.picker.greedy() {
                greedy[row]
            } else {
                Cuda::copy_to_host(
                    &self.stream,
                    self.pass.logits(),
                    row * vocab,
                    &mut self.host_logits,
                )?;
                seq.picker.pick(&mut self.host_logits, &mut self.scratch)
            };
            kept = row + 1;
            seq.output.emit(&self.eos, id, chosen, generated, stopped);
            if seq.output.finished() || window.get(row + 1) != Some(&chosen) {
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
        Self::checkpoint(&self.stream, &self.model, &mut self.residents, seq)
    }

    /// One step of sequences that all draft (`--spec-dflash-batched`):
    /// their blocks in one drafter pass, then every sequence's token and
    /// drafts in one verify pass on the tensor cores, each sequence's rows
    /// kept for as long as each row's choice is the draft the next was fed.
    fn step_batched(
        &mut self,
        group: &[(RequestId, i32)],
        generated: &mut Generated,
        stopped: &mut Stopped,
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
        generated: &mut Generated,
        stopped: &mut Stopped,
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
        if taken.iter().any(|(_, seq)| seq.picker.greedy()) {
            greedy.extend_from_slice(self.pass.greedy(&self.stream, &self.model, rows)?);
        }
        let vocab = self.host_logits.len();
        let mut kept = [0usize; MAX_BATCHED_DECODES];
        let mut first = 0;
        for (i, (id, seq)) in taken.iter_mut().enumerate() {
            let window = &windows[first..first + counts[i]];
            for row in 0..counts[i] {
                let chosen = if seq.picker.greedy() {
                    greedy[first + row]
                } else {
                    Cuda::copy_to_host(
                        &self.stream,
                        self.pass.logits(),
                        (first + row) * vocab,
                        &mut self.host_logits,
                    )?;
                    seq.picker.pick(&mut self.host_logits, &mut self.scratch)
                };
                kept[i] = row + 1;
                seq.output.emit(&self.eos, *id, chosen, generated, stopped);
                if seq.output.finished() || window.get(row + 1) != Some(&chosen) {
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
            Self::checkpoint(&self.stream, &self.model, &mut self.residents, seq)?;
        }
        Ok(())
    }
}

impl ModelRuntime for MuseRuntime {
    fn refuse(&self, what: &str) -> RuntimeError {
        RuntimeError::Muse(format!("muse-glimmer does not serve {what}"))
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
        if !images.is_empty() && self.vision.is_none() {
            return Err(RuntimeError::VisionNotEnabled);
        }
        check_prompt(&req, &prompt, self.vocab)?;
        let placements: Vec<ImagePlacement> = images.iter().map(|i| i.placement).collect();
        validate_placements(&placements, prompt.len()).map_err(RuntimeError::ImagePlacement)?;
        // The whole sequence's cache, reserved for its whole life.
        let full = req.full_seq_len() as usize;
        let resume = self.residents.find(
            Consumed {
                tokens: &prompt,
                images: &placements,
            },
            full,
            MuseState::max_seq,
        );
        // The images the prefill has still to read, encoded before any
        // cache is taken or made: an encoder on demand needs the room, and
        // a refusal here has nothing to undo. Their buffer is the one
        // device allocation they make.
        let resumed = resume.map_or(0, |found| found.position);
        let encoded = match self.vision.as_mut() {
            Some(vision) => vision.encode(&self.stream, &images, resumed)?,
            None => None,
        };
        let (state, checkpoints) = match resume {
            Some(found) => {
                let at = found.position;
                let (stream, model) = (&self.stream, &self.model);
                let resident = self.residents.take(found, |state, checkpoint| {
                    match checkpoint {
                        Some(checkpoint) => state.rewind(stream, model, checkpoint)?,
                        None if state.rewind_in_place(model, at) => {}
                        None => return Err(MuseError("a resume past the rings' slack".into())),
                    }
                    Ok(())
                })?;
                log_resume("muse-glimmer", req.id, at, prompt.len());
                (resident.state, resident.checkpoints)
            }
            None => {
                // A new sequence's caches take the place of the oldest kept.
                self.residents.make_room(self.sequences.len());
                // A kept sequence is made for a slot's whole share, so that
                // a later, longer request can take it over.
                let max_seq = self.residents.capacity(full);
                // The one device allocation a request can cause, here at
                // admission: its caches, and split workspace for a sequence
                // deeper than any before it.
                self.pass.reserve(&self.stream, &self.model, max_seq)?;
                let state = MuseState::new(&self.stream, &self.model, max_seq)?;
                (state, self.residents.no_checkpoints())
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
                output: Output::new(req.max_output_tokens),
                picker: TokenPicker::new(sampling, constraint),
                checkpoints,
                dflash,
                drafted: 0,
                accepted: 0,
                windows: 0,
                images: placements,
                image_rows: encoded,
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
            if let Some(token) = seq.output.next_token() {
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
                let fit = self.residents.before_boundary(seq.prefilled, left);
                let rows = fit.min(self.pass.width());
                let end = seq.prefilled + rows;
                // The prompt's last row yields the first output token.
                let first = end == seq.prompt_len && seq.output.wanted();
                self.pass_tokens.clear();
                self.pass_tokens
                    .extend(seq.tokens[seq.prefilled..end].iter().map(|&t| t as u32));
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
                            prefill_piece(
                                &mut self.pass,
                                self.vision.as_mut(),
                                stream,
                                model,
                                &mut seq.state,
                                &self.pass_tokens,
                                seq.image_rows.as_ref(),
                                seq.prefilled,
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
                    _ => prefill_piece(
                        &mut self.pass,
                        self.vision.as_mut(),
                        stream,
                        model,
                        &mut seq.state,
                        &self.pass_tokens,
                        seq.image_rows.as_ref(),
                        seq.prefilled,
                        first,
                        None,
                    )?,
                }
                seq.prefilled = end;
                // The rows of images now wholly behind the prefill are not
                // read again.
                if seq.image_rows.as_mut().is_some_and(|i| !i.keep_from(end)) {
                    seq.image_rows = None;
                }
                left -= rows;
                Self::checkpoint(&self.stream, &self.model, &mut self.residents, seq)?;
                if first {
                    let token = if seq.picker.greedy() {
                        self.pass.greedy(&self.stream, &self.model, 1)?[0]
                    } else {
                        Cuda::copy_to_host(
                            &self.stream,
                            self.pass.logits(),
                            0,
                            &mut self.host_logits,
                        )?;
                        seq.picker.pick(&mut self.host_logits, &mut self.scratch)
                    };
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
