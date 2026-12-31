//! Prompts: which passes a piece takes, and their last rows.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_sched::request::{PrefillItem, RequestId};
use smallvec::SmallVec;

use super::load::Qwen35MoeRuntime;
use super::sequence::{DFlashRuntime, DecisionSequence};
use crate::SequenceState;
use crate::cache::snapshots::SequenceSnapshot;
use crate::drafting::dflash::DFlashError;
use crate::image::{SequenceImage, chunk_overlaps_images, fill_mrope_triples, rope_delta_at};
use crate::models::qwen35moe::forward::Forward;
use crate::sampling::Sampler;
use crate::serving::runtime::RuntimeError;

pub(super) fn choose_prefill_width(
    position: usize,
    remaining: usize,
    prefill_chunk: usize,
    retention_interval: usize,
    tail_widths: impl DoubleEndedIterator<Item = usize>,
    max_batch: usize,
) -> usize {
    let to_boundary = if retention_interval == 0 {
        usize::MAX
    } else {
        retention_interval - position % retention_interval
    };
    if remaining >= prefill_chunk && prefill_chunk <= to_boundary {
        return prefill_chunk;
    }
    if retention_interval > 0
        && remaining >= retention_interval
        && position.is_multiple_of(retention_interval)
    {
        return retention_interval;
    }
    tail_widths
        .rev()
        .find(|&width| width <= remaining && width <= to_boundary)
        .unwrap_or_else(|| remaining.min(to_boundary).min(max_batch).max(1))
}

/// The widest prefill pass a worker can issue, which is the width its
/// prefill shape is built at.
///
/// [`choose_prefill_width`] never lets a piece straddle a retention boundary,
/// so above the interval a configured chunk is a shape nothing runs: on
/// K2-Horizon Q6_K the 4096-token default held 2.2 GiB of activations beside
/// the 2048-token pass that did the work. A decision prompt keeps no
/// snapshots and runs whole, so a decision model keeps its chunk.
pub(super) fn widest_prefill_pass(
    prefill_chunk: usize,
    retention_interval: usize,
    decisions: bool,
) -> usize {
    if decisions || retention_interval == 0 {
        prefill_chunk
    } else {
        prefill_chunk.min(retention_interval)
    }
}

/// The prebuilt pass for a `width`-token prefill piece — over split borrows
/// so a caller can hold other runtime fields (the MTP scratch, a sequence's
/// draft cache) at the same time. [`Qwen35MoeRuntime::prefill_pass`] is the
/// whole-`self` convenience over this.
pub(super) fn prefill_pass_in<'a>(
    prefill: &'a mut Forward,
    retention_prefill: &'a mut Option<Forward>,
    prefill_tails: &'a mut [(usize, Forward)],
    decode: &'a mut [Option<Forward>],
    prefill_chunk: usize,
    retention_interval: usize,
    width: usize,
) -> &'a mut Forward {
    if width == prefill_chunk {
        prefill
    } else if width == retention_interval && width != 1 {
        retention_prefill
            .as_mut()
            .expect("distinct retention shape was prebuilt")
    } else if let Some(index) = prefill_tails
        .iter()
        .position(|(tail_width, _)| *tail_width == width)
    {
        &mut prefill_tails[index].1
    } else {
        decode[width]
            .as_mut()
            .expect("narrow prefill width was prebuilt")
    }
}

impl Qwen35MoeRuntime {
    /// The embeddings of a request's images in one device buffer,
    /// concatenated in placement order, encoded where they were not before.
    /// Those of an image that ends by position `read`, where the prefill
    /// begins, are left as zeros: no pass reads them.
    ///
    /// This is the only per-request device allocation in the engine, and it
    /// happens at admission — never on the per-step path rule 6 governs.
    pub(super) fn encode_images(
        &mut self,
        images: &[SequenceImage],
        read: usize,
    ) -> Result<Option<cudarc::driver::CudaSlice<f32>>, RuntimeError> {
        if images.is_empty() {
            return Ok(None);
        }
        let vision = self.vision.as_mut().ok_or(RuntimeError::VisionNotEnabled)?;
        let merge = vision.config().spatial_merge;
        let hidden = vision.config().projection_dim as usize;
        let total: usize = images.iter().map(|i| i.placement.tokens()).sum();
        let mut embeds = Cuda::alloc_zeros::<f32>(&self.stream, total * hidden)?;
        let mut row = 0usize;
        for img in images {
            if !img.is_read_from(read) {
                row += img.placement.tokens();
                continue;
            }
            let (mh, mw) = (img.image.grid_h / merge, img.image.grid_w / merge);
            if (img.placement.grid_h, img.placement.grid_w) != (mh, mw) {
                return Err(RuntimeError::ImagePlacement(format!(
                    "placement grid {}x{} does not match the preprocessed {}x{}",
                    img.placement.grid_h, img.placement.grid_w, mh, mw
                )));
            }
            if let Some(known) = &img.rows {
                Cuda::copy_from_host(&self.stream, known, &mut embeds, row * hidden)?;
                row += img.placement.tokens();
                continue;
            }
            let out = vision
                .encode(&img.image)
                .map_err(|e| RuntimeError::Vision(e.to_string()))?;
            let n = img.placement.tokens() * hidden;
            // SAFETY: `out` holds at least `n` floats (the tower checked the
            // patch budget) and `embeds` was sized to the placement total.
            let src = unsafe { crate::device::cuda::viewslice::subslice(&self.stream, out, 0, n) };
            let mut dst = unsafe {
                crate::device::cuda::viewslice::subslice(&self.stream, &embeds, row * hidden, n)
            };
            Cuda::copy_all(&self.stream, &*src, &mut *dst)?;
            row += img.placement.tokens();
        }
        Ok(Some(embeds))
    }

    /// Score a fully prefilled decision request.
    fn run_decision_head(
        &mut self,
        prompt: &[i32],
        decision: &DecisionSequence,
    ) -> Result<Vec<f32>, RuntimeError> {
        let head = self
            .decision_head
            .as_mut()
            .expect("admit_decision checked the head");
        let mut scores = Vec::with_capacity(decision.spans.options.len());
        head.forward(
            &self.stream,
            &decision.hidden,
            prompt.len(),
            prompt,
            &decision.spans.questions,
            &decision.spans.options,
            self.prefill.lm_head_tensor(),
            &mut scores,
        )
        .map_err(|e| RuntimeError::Decision(e.to_string()))?;
        Ok(scores)
    }

    /// The narrowest prebuilt prefill pass at least `width` tokens wide, for
    /// a piece run as its prefix.
    ///
    /// A width with a pass of its own is its own answer, and so is one below
    /// the tensor-core tile (`MMA_SPLIT_TOKENS`): there a pass built for the
    /// piece takes the narrow GEMV kernels and a wider one would not, so the
    /// piece is decomposed into prebuilt widths as a generated prompt's is.
    /// At and above the tile a prefix run is bit-identical to a pass of the
    /// piece's own width (`tests/prefix_pass.rs`).
    fn prefix_pass_width(&self, width: usize) -> usize {
        if width < llmcuda_cuda::kernels::mma::MMA_SPLIT_TOKENS || width == self.prefill_chunk {
            return width;
        }
        let retention = (self.retention_prefill.is_some()).then_some(self.retention_interval);
        self.prefill_tails
            .iter()
            .map(|(w, _)| *w)
            .chain(retention)
            .chain(std::iter::once(self.prefill_chunk))
            .filter(|&w| w >= width)
            .min()
            .unwrap_or(self.prefill_chunk)
    }

    /// The prebuilt pass that just ran a prefill piece of `width` tokens —
    /// the same four-way choice the launch site makes, so the logits being
    /// read are the ones that pass produced.
    fn prefill_pass(&mut self, width: usize) -> &mut Forward {
        prefill_pass_in(
            &mut self.prefill,
            &mut self.retention_prefill,
            &mut self.prefill_tails,
            &mut self.decode,
            self.prefill_chunk,
            self.retention_interval,
            width,
        )
    }

    /// Run one prefill piece through the prebuilt pass of its shape,
    /// staging the DFlash tap rows from the pass's waypoints when the
    /// sequence has a draft cache to feed. The taps are the whole of the
    /// capture cost: one strided row copy per configured target layer,
    /// enqueued on the same stream mid-pass.
    fn run_prefill_piece(
        &mut self,
        width: usize,
        state: &mut SequenceState,
        piece: &[i32],
        wants_taps: bool,
    ) -> Result<(), RuntimeError> {
        let Self {
            prefill,
            retention_prefill,
            prefill_tails,
            decode,
            prefill_chunk,
            retention_interval,
            dflash,
            stream,
            ..
        } = self;
        let pass = prefill_pass_in(
            prefill,
            retention_prefill,
            prefill_tails,
            decode,
            *prefill_chunk,
            *retention_interval,
            width,
        );
        match dflash.as_mut() {
            Some(rt) if wants_taps => {
                let mut tap_err: Option<DFlashError> = None;
                let DFlashRuntime { fwd, tap_at, .. } = rt;
                pass.run(stream, state, piece, |layer, buf| {
                    if tap_err.is_some() {
                        return;
                    }
                    if let Some(l) = layer
                        && let Some(&Some(tap)) = tap_at.get(l as usize)
                        && let Err(e) = fwd.stage_tap(stream, tap, buf, piece.len())
                    {
                        tap_err = Some(e);
                    }
                })?;
                match tap_err {
                    Some(e) => Err(e.into()),
                    None => Ok(()),
                }
            }
            _ => Ok(pass.run(stream, state, piece, |_, _| {})?),
        }
    }

    /// Draw the next token from the logits `prefill_pass(width)` just
    /// produced, with `sampler`.
    fn sample_prefill_output(
        &mut self,
        sampler: &mut Sampler,
        width: usize,
    ) -> Result<i32, RuntimeError> {
        let stream = Arc::clone(&self.stream);
        let mut host = std::mem::take(&mut self.host_logits);
        let mut scratch = std::mem::take(&mut self.sample_scratch);
        let drawn = self
            .prefill_pass(width)
            .read_logits_into(&stream, &mut host)
            .map_err(RuntimeError::from)
            .and_then(|()| Ok(sampler.sample(host.as_mut_slice()?, &mut scratch)));
        self.host_logits = host;
        self.sample_scratch = scratch;
        drawn
    }

    /// Run the piece of a prompt that `item` grants. `paced`, its length is
    /// what the step limit left beside others' decodes, and the step is over
    /// the sooner the fewer passes the piece takes.
    pub(super) fn execute_prefill(
        &mut self,
        item: &PrefillItem,
        paced: bool,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        retained: &mut SmallVec<[(RequestId, Arc<SequenceSnapshot>); 8]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
        decisions: &mut SmallVec<[(RequestId, Vec<f32>); 2]>,
    ) -> Result<(), RuntimeError> {
        let id = item.id;
        let mut seq = self
            .sequences
            .remove(&id)
            .ok_or(RuntimeError::UnknownRequest(id))?;
        // Nothing of a draft head's reads a pass's rows by the pass's width.
        let prefixes = seq.decision.is_some()
            || paced && self.prefill.runs_prefixes() && seq.mtp.is_none() && seq.dflash.is_none();
        let end = seq.prefilled + item.tokens as usize;
        let work = &seq.prompt[seq.prefilled..end];
        let mut offset = 0usize;
        let mut last_shape = 1usize;
        while offset < work.len() {
            let position = seq
                .state
                .as_ref()
                .expect("resident sequence has state")
                .position();
            let remaining = work.len() - offset;
            // A piece may run whole, as a prefix of the narrowest pass that
            // holds it (`Forward::run_prefix`), rather than cut into the
            // prebuilt widths, each of which costs a pass's fixed part
            // again. A decision prompt does: it is scored once and never
            // resumed, so it has no retention boundary to stop at either.
            // So does a paced piece, whose length is hardly ever a prebuilt
            // width: of Qwen3.6's 128 ms for 256 tokens, 70 are that fixed
            // part. Any other keeps the prebuilt widths, and a prompt its
            // tokens with them, whoever else is there.
            //
            // A piece holding image rows takes the prebuilt widths always:
            // `run_prefix` refuses staged rows and per-token positions,
            // which have not been checked at a partial width.
            let whole = if seq.decision.is_some() {
                remaining.min(self.prefill_chunk)
            } else {
                let boundary = match self.retention_interval {
                    0 => usize::MAX,
                    interval => interval - position % interval,
                };
                remaining.min(self.prefill_chunk).min(boundary)
            };
            let (width, pass_width) = if prefixes
                && self.prefix_pass_width(whole) != whole
                && !chunk_overlaps_images(&seq.images, position, whole)
            {
                (whole, self.prefix_pass_width(whole))
            } else {
                let width = choose_prefill_width(
                    position,
                    remaining,
                    self.prefill_chunk,
                    self.retention_interval,
                    self.prefill_tails.iter().map(|(width, _)| *width),
                    self.max_batch,
                );
                (width, width)
            };
            let piece = &work[offset..offset + width];

            // Image-bearing sequences: fix the rotary base for this chunk,
            // and when the chunk overlaps a span, switch that one pass to
            // per-token rotary positions and stage the projector rows that
            // replace the placeholder embeddings. Text-only sequences set a
            // delta of 0 — the value the rotary scalar always carried — and
            // take neither branch.
            let stream = Arc::clone(&self.stream);
            seq.state
                .as_mut()
                .expect("resident sequence has state")
                .set_rope_delta(rope_delta_at(&seq.images, position));
            if chunk_overlaps_images(&seq.images, position, width) {
                let mut triples = std::mem::take(&mut self.mrope_host);
                fill_mrope_triples(&seq.images, position, width, &mut triples);
                let embeds = seq
                    .image_embeds
                    .as_ref()
                    .expect("overlapping spans imply encoded images");
                let fwd = self.prefill_pass(width);
                fwd.publish_mrope(&stream, &triples)?;
                let mut row_base = 0usize;
                for img in &seq.images {
                    let begin = img.start.max(position);
                    let end = img.end().min(position + width);
                    if begin < end {
                        fwd.stage_image_rows(
                            &stream,
                            embeds,
                            row_base + (begin - img.start),
                            begin - position,
                            end - begin,
                        )?;
                    }
                    row_base += img.tokens();
                }
                self.mrope_host = triples;
            }
            let wants_taps = seq.dflash.is_some();
            let run_result = if pass_width == width {
                self.run_prefill_piece(
                    width,
                    seq.state.as_mut().expect("resident sequence has state"),
                    piece,
                    wants_taps,
                )
            } else {
                let stream = Arc::clone(&self.stream);
                self.prefill_pass(pass_width)
                    .run_prefix(
                        &stream,
                        seq.state.as_mut().expect("resident sequence has state"),
                        piece,
                    )
                    .map_err(RuntimeError::from)
            };
            {
                let fwd = self.prefill_pass(pass_width);
                fwd.clear_mrope();
                fwd.clear_staged_image_rows();
            }
            run_result?;
            // A decision request keeps this chunk's final hidden states: the
            // pass's `final_norm` holds exactly these positions, first, until
            // the next chunk overwrites it.
            if let Some(decision) = seq.decision.as_mut() {
                let hidden = self.hidden;
                let rows = width * hidden;
                let stream = Arc::clone(&self.stream);
                Cuda::copy(
                    &stream,
                    self.prefill_pass(pass_width).final_norm(),
                    0,
                    &mut decision.hidden,
                    position * hidden,
                    rows,
                )?;
            }
            // Draft-head catch-up rides each chunk: the target's hidden
            // states for exactly these positions are sitting in the pass's
            // `final_norm` right now, and they are gone once the next chunk
            // overwrites it. `piece` borrows `seq.prompt` and the catch-up
            // state is `seq.mtp` — disjoint fields.
            if let Some(sm) = seq.mtp.as_mut() {
                self.mtp_catchup(width, piece, position, sm)?;
            }
            // Likewise the DFlash context: the tap rows this chunk's
            // waypoints just staged become draft-cache K/V now.
            if let Some(cache) = seq.dflash.as_mut() {
                let stream = Arc::clone(&self.stream);
                let rt = self
                    .dflash
                    .as_mut()
                    .expect("a sequence has draft caches only when DFlash is on");
                rt.fwd.inject_context(&stream, 0, width, cache, position)?;
            }
            offset += width;
            last_shape = pass_width;
            let position = seq
                .state
                .as_ref()
                .expect("resident sequence has state")
                .position();
            if seq.trail.due(position) {
                // Inside the prompt this token is a greedy *prediction*,
                // recorded so a full-prefix resume knows what followed. At a
                // boundary that is also the end of the prompt it is the first
                // emitted token, so a sampling sequence draws it instead —
                // and then it must not be recorded, for the same reason
                // decode-time snapshots of sampled sequences record nothing.
                let sample_here = position == seq.prompt.len() && seq.sampler.is_some();
                let next = if sample_here {
                    let mut sampler = seq.sampler.take().expect("sample_here checked it");
                    let drawn = self.sample_prefill_output(&mut sampler, pass_width);
                    seq.sampler = Some(sampler);
                    drawn?
                } else {
                    let stream = Arc::clone(&self.stream);
                    self.prefill_pass(pass_width).sample_argmax(&stream)?
                };
                seq.next_token = Some(next);
                let state = seq.state.as_ref().expect("resident sequence has state");
                let next = (!sample_here).then_some(next);
                let taken = seq
                    .trail
                    .take(state, &self.stream, &self.snapshot_arena, next)?;
                retained.extend(taken.map(|snapshot| (id, snapshot)));
            }
        }
        seq.prefilled = end;
        // The delta that decode inherits is the one past the last span; a
        // final chunk that *contained* a span set the base for that chunk's
        // start, which is stale now.
        seq.state
            .as_mut()
            .expect("resident sequence has state")
            .set_rope_delta(rope_delta_at(&seq.images, seq.prefilled));
        if let Some(spec) = &mut seq.spec {
            spec.observe_all(work);
        }
        if seq.prefilled == seq.prompt.len()
            && let Some(decision) = seq.decision.as_ref()
        {
            let scores = self.run_decision_head(&seq.prompt, decision)?;
            decisions.push((id, scores));
        }
        if seq.prefilled == seq.prompt.len() && seq.max_output > 0 {
            let at_retained_boundary = seq
                .state
                .as_ref()
                .is_some_and(|state| state.position() == seq.trail.position());
            let next = if work.is_empty() || at_retained_boundary {
                // For a sampled sequence this token was drawn at the boundary
                // above; the work-is-empty case cannot be a sampled sequence,
                // because placement refuses it a snapshot covering the whole
                // prompt.
                seq.next_token.ok_or(RuntimeError::SnapshotPrefix {
                    snapshot: seq.prefilled,
                    prompt: seq.prompt.len(),
                })?
            } else if seq.sampler.is_some() {
                let mut sampler = seq.sampler.take().expect("checked just above");
                let drawn = self.sample_prefill_output(&mut sampler, last_shape);
                seq.sampler = Some(sampler);
                drawn?
            } else {
                let stream = Arc::clone(&self.stream);
                self.prefill_pass(last_shape).sample_argmax(&stream)?
            };
            seq.next_token = Some(next);
            // The first output token, whether this pass drew it or a
            // whole-prompt snapshot supplied it. No mask is owed here — a
            // constraint has seen no output yet, so it cannot be armed — but
            // this is where it starts watching for its trigger.
            seq.observe(next);
            if self.eos_tokens.contains(&next) {
                seq.emitted = seq.max_output;
                stopped.push(id);
            } else {
                if let Some(spec) = &mut seq.spec {
                    spec.observe(next);
                }
                generated.push((id, next));
                seq.emitted += 1;
            }
        }
        self.sequences.insert(id, seq);
        Ok(())
    }
}
