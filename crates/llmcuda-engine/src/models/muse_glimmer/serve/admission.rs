//! What the device thread asks of it: admission and steps.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use smallvec::SmallVec;

use super::super::device::{Buffer, Device, Stream};
use super::super::dflash2::MuseDflash2;
use super::super::images::{EncodedImages, MuseImages};
use super::super::{MAX_BATCHED_DECODES, MuseModel, MusePass, MuseState, Tap};
use super::load::MuseGlimmerRuntime;
use super::sequence::Sequence;
use crate::cache::residents::log_resume;
use crate::cache::snapshots::SnapshotSlots;
use crate::cache::{PrefixCache, Prompt};
use crate::drafting::{DraftTally, Drafter, Kept};
use crate::image::{ImagePlacement, SequenceImage, validate_placements};
use crate::sampling::SamplingParams;
use crate::sampling::picker::{Output, TokenPicker};
use crate::serving::runtime::{RuntimeError, RuntimeStep};
use crate::serving::{ModelRuntime, check_prompt};

/// A prefill piece whose first row is prompt position `from`, with the rows
/// of `images` in place of their positions' embeddings.
#[allow(clippy::too_many_arguments)]
fn prefill_piece(
    pass: &mut MusePass,
    vision: Option<&mut MuseImages>,
    stream: &Arc<Stream>,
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

impl MuseGlimmerRuntime {
    /// Have room on the card for all that a request takes of it: `rows` rows
    /// of its images, and the caches of a sequence of up to `new` positions
    /// unless it goes on with a kept one. Whether there is.
    ///
    /// The caches, the drafter's among them, take the place of the oldest kept
    /// sequences. Matrices that are kept in what nobody had asked for are room
    /// too, and go before one of those. None of them goes if there is no room
    /// for all of it, but for the sequence whose slot a request of no more than
    /// a share takes: the card was planned for that, and is not asked.
    fn make_way(&mut self, new: Option<usize>, rows: usize) -> Result<bool, RuntimeError> {
        let mut beside = self.model.row_bytes(rows);
        if let Some(max_seq) = new {
            let Some(sum) = beside.checked_add(self.pass.growth(&self.model, max_seq)) else {
                return Ok(false);
            };
            beside = sum;
            let live = self.sequences.values().map(|seq| seq.state.max_seq());
            let has = |_, bytes| self.model.has_free(&self.stream, bytes);
            let room = self.residents.make_room_for(max_seq, beside, live, has);
            if room.is_err() {
                return Ok(false);
            }
        }
        let drafter = self.dflash.as_ref();
        Ok((self.model).make_way(&self.stream, new, beside, drafter)?)
    }
}

impl ModelRuntime for MuseGlimmerRuntime {
    fn refuse(&self, what: &str) -> RuntimeError {
        RuntimeError::Model(
            llmcuda_model::muse::ARCHITECTURE,
            format!("muse-glimmer does not serve {what}"),
        )
    }

    fn slots(&self) -> SnapshotSlots {
        self.arena.slots()
    }

    fn kept_here(&self) -> Option<Arc<dyn PrefixCache + Send + Sync>> {
        Some(self.residents.index())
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
            Prompt {
                tokens: &prompt,
                images: &placements,
                blocks: &[],
            },
            full,
        );
        let resumed = resume.map_or(0, |found| found.position);
        // A kept sequence is made for a slot's whole share, so that a later,
        // longer request can take it over.
        let max_seq = self.residents.capacity(full);
        // The rows of the images and the caches of a new sequence are asked
        // for at once, and before either is made: what has gone for the one
        // would have gone for nothing if there were no room for the other.
        let read = images.iter().filter(|image| image.is_read_from(resumed));
        let rows = read.map(|image| image.placement.tokens()).sum();
        if !self.make_way(resume.is_none().then_some(max_seq), rows)? {
            return Err(RuntimeError::NoRoom { positions: full });
        }
        // The images the prefill has still to read, encoded before any cache
        // is taken or made: an encoder on demand needs the room. Their buffer
        // is the one device allocation they make.
        let encoded = match self.vision.as_mut() {
            Some(vision) => vision.encode(&self.stream, &images, resumed)?,
            None => None,
        };
        let (state, checkpoints, dflash) = match resume {
            Some(found) => {
                let at = found.position;
                let mut resident = self.residents.take(found, (&self.stream, &self.model))?;
                log_resume("muse-glimmer", req.id, at, prompt.len());
                // Its drafter's context goes back with it, which neither a
                // checkpoint nor the rings hold. Over images too: a row is
                // made of the tokens and the pictures up to its position,
                // and the two sequences have the same of both up to here.
                if let Some(context) = resident.drafter.as_mut() {
                    context.resume(at);
                }
                (resident.state, resident.checkpoints, resident.drafter)
            }
            None => {
                // The one device allocation a request can cause, here at
                // admission: its caches, its drafter's, and split workspace
                // for a sequence deeper than any before it.
                self.pass.reserve(&self.stream, &self.model, max_seq)?;
                let state = MuseState::new(&self.stream, &self.model, max_seq)?;
                let dflash = match &self.dflash {
                    Some(dflash) => Some(dflash.new_context(&self.stream)?),
                    None => None,
                };
                (state, self.residents.no_checkpoints(), dflash)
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
                output: Output::new(req.max_output_tokens),
                picker: TokenPicker::new(sampling, constraint),
                checkpoints,
                dflash,
                tally: DraftTally::default(),
                images: placements,
                image_rows: encoded,
            },
        );
        Ok(prefilled as u32)
    }

    fn encode_image(&mut self, image: &SequenceImage) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        let vision = self.vision.as_mut();
        let vision = vision.ok_or(RuntimeError::VisionNotEnabled)?;
        vision.encode_ahead(&self.stream, image)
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

    fn settle(&self) -> Result<(), RuntimeError> {
        Ok(Device::synchronize(&self.stream)?)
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
                            let mut tap = |layer: usize, h: &Buffer<f32>| {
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
                        let kept = Kept {
                            context,
                            first: 0,
                            rows: rows - skip,
                            position: seq.prefilled + skip,
                        };
                        dflash.keep((stream, model), (), &mut [kept])?;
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
                        let logits = self.host_logits.read(&self.stream, &self.pass, 0)?;
                        seq.picker.pick(logits, &mut self.scratch)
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
                seq.tally.log("muse-glimmer", *id);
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
