//! What the device thread asks of it: admission, steps, snapshots.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_grammar::ToolConstraint;
use llmcuda_kernels::inkling_vision::PreprocessedInklingImage;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use llmcuda_sched::spec::SelfSpecFactory;
use smallvec::SmallVec;

use super::super::device::viewslice::subslice;
use super::super::device::{Buffer, Device};
use super::super::{GivenRows, InklingState, Segment};
use super::load::Inkling2LoopRuntime;
use super::policy::DraftPolicy;
use super::sequence::{Retained, Sequence};
use crate::cache::SequenceSave;
use crate::cache::snapshots::{SequenceSnapshot, SnapshotSlots};
use crate::cache::trail::Trail;
use crate::drafting::{Drafter, Kept};
use crate::image::{SequenceImage, validate_placements};
use crate::sampling::SamplingParams;
use crate::sampling::picker::{TokenPicker, argmax};
use crate::serving::runtime::{RuntimeError, RuntimeStep};
use crate::serving::{ModelRuntime, check_prompt};

impl Inkling2LoopRuntime {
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
        check_prompt(&req, &prompt, self.vocab)?;
        let (spans, image_rows) = self.encode_images(&images, prompt.len(), prefix)?;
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
                picker: TokenPicker::new(sampling, constraint),
                trail: Trail::new(self.retention_interval, req.prompt_tokens as usize),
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

    /// The rows of those of a request's images that a prefill from `read`
    /// reads, in one device buffer in placement order, encoded where they
    /// were not before, and where each span sits. The one device allocation
    /// a request makes, at admission.
    #[allow(clippy::type_complexity)]
    fn encode_images(
        &mut self,
        images: &[SequenceImage],
        prompt_len: usize,
        read: usize,
    ) -> Result<(SmallVec<[(usize, usize, usize); 2]>, Option<Buffer<f32>>), RuntimeError> {
        let mut spans = SmallVec::new();
        if images.is_empty() {
            return Ok((spans, None));
        }
        let vision = self.vision.as_mut().ok_or(RuntimeError::VisionNotEnabled)?;
        let placements: SmallVec<[_; 2]> = images.iter().map(|i| i.placement).collect();
        validate_placements(&placements, prompt_len).map_err(RuntimeError::ImagePlacement)?;
        let merge = vision.config().spatial_merge;
        let hidden = vision.config().projection_dim as usize;
        let needed = || images.iter().filter(|i| i.is_read_from(read));
        let total: usize = needed().map(|i| i.placement.tokens()).sum();
        if total == 0 {
            return Ok((spans, None));
        }
        let mut rows = Device::alloc_zeros::<f32>(&self.stream, total * hidden)?;
        let mut row = 0usize;
        for image in needed() {
            let (mh, mw) = (image.image.grid_h / merge, image.image.grid_w / merge);
            if (image.placement.grid_h, image.placement.grid_w) != (mh, mw) {
                return Err(RuntimeError::ImagePlacement(format!(
                    "placement grid {}x{} does not match the preprocessed {mh}x{mw}",
                    image.placement.grid_h, image.placement.grid_w
                )));
            }
            let tokens = image.placement.tokens();
            if let Some(known) = &image.rows {
                Device::copy_from_host(&self.stream, known, &mut rows, row * hidden)?;
                spans.push((image.placement.start, tokens, row));
                row += tokens;
                continue;
            }
            let out = vision
                .encode(&patches_of(image))
                .map_err(|e| RuntimeError::Vision(e.to_string()))?;
            // SAFETY: both views lie inside their buffers.
            let src = unsafe { subslice(&self.stream, out, 0, tokens * hidden) };
            let mut dst = unsafe { subslice(&self.stream, &rows, row * hidden, tokens * hidden) };
            Device::copy_all(&self.stream, &*src, &mut *dst)?;
            spans.push((image.placement.start, tokens, row));
            row += tokens;
        }
        Device::synchronize(&self.stream)?;
        vision.release();
        Ok((spans, Some(rows)))
    }
}

/// `image` as the tower takes it: the server preprocessed for this one, whose
/// patches are in raster order.
fn patches_of(image: &SequenceImage) -> PreprocessedInklingImage {
    PreprocessedInklingImage {
        patches: image.image.patches.clone(),
        grid_w: image.image.grid_w,
        grid_h: image.image.grid_h,
    }
}

impl ModelRuntime for Inkling2LoopRuntime {
    fn refuse(&self, what: &str) -> RuntimeError {
        RuntimeError::Model(
            llmcuda_model::inkling::ARCHITECTURE,
            format!("inkling2_loop does not serve {what}"),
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
    ) -> Result<bool, RuntimeError> {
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
        if let Err(error) = seq.state.restore((&self.stream, &self.model), &snapshot) {
            self.sequences.remove(&req.id);
            return Err(error.into());
        }
        seq.prefilled = prefix;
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
        seq.trail.resume(snapshot);
        Ok(true)
    }

    fn encode_image(&mut self, image: &SequenceImage) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        let vision = self.vision.as_mut().ok_or(RuntimeError::VisionNotEnabled)?;
        if !vision.is_resident() {
            return Ok(None);
        }
        let rows = vision.encode_to_host(&patches_of(image));
        let rows = rows.map_err(|e| RuntimeError::Vision(e.to_string()))?;
        Ok(Some(rows.into()))
    }

    fn remove(&mut self, id: RequestId) -> bool {
        let Some(seq) = self.sequences.remove(&id) else {
            return false;
        };
        self.log_drafts(id, &seq);
        self.keep_context(seq);
        true
    }

    fn settle(&self) -> Result<(), RuntimeError> {
        Ok(Device::synchronize(&self.stream)?)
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
                    seq.picker.observe(token);
                    Self::emit(&self.eos, item.id, token, seq, &mut generated, &mut stopped);
                }
            }
            while left > 0 {
                // A piece ends at a retention boundary, never across one.
                let reach = seq.trail.before_boundary(seq.prefilled, left);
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
                        let kept = Kept {
                            context,
                            first: 0,
                            rows,
                            position: seq.prefilled,
                        };
                        let trunk = (&self.stream, &*self.model);
                        dspark.keep(trunk, (planes, rows), &mut [kept])?;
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
                let boundary = seq.trail.due(seq.state.position());
                if !first && !boundary {
                    continue;
                }
                pass.logits(&self.stream, rows - 1, 1)?;
                let (token, record) = if first {
                    let record = seq.picker.greedy();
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
                    Device::copy_to_host(&self.stream, &*view, 0, &mut self.host_logits)?;
                    (argmax(&self.host_logits), true)
                };
                if boundary {
                    let next = record.then_some(token);
                    let with = (&self.stream, &*self.model);
                    let taken = seq.trail.take(&seq.state, with, &self.arena, next)?;
                    retained.extend(taken.map(|snapshot| (item.id, snapshot)));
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
