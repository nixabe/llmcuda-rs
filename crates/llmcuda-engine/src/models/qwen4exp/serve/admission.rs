//! What the device thread asks of it: admission and steps.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use smallvec::SmallVec;

use super::super::device::Device;
use super::super::share::Shared;
use super::super::{GROUP_MIN_ROWS, Qwen4Pass, Qwen4State, SERVING_GROUP_PASSES, next_piece};
use super::load::{PIECE_ROWS, Qwen4ExpRuntime};
use super::sequence::{Retained, Sequence};
use crate::cache::residents::{NoRoom, log_resume};
use crate::cache::snapshots::{SequenceSnapshot, SnapshotSlots};
use crate::cache::trail::Trail;
use crate::cache::{PrefixCache, Prompt, SequenceSave};
use crate::device::room::has_free;
use crate::drafting::DraftTally;
use crate::image::{ImagePlacement, SequenceImage, validate_placements};
use crate::sampling::SamplingParams;
use crate::sampling::picker::{Output, TokenPicker};
use crate::serving::runtime::{RuntimeError, RuntimeStep};
use crate::serving::{ModelRuntime, check_prompt};

impl Qwen4ExpRuntime {
    /// Admit a sequence, from `snapshot` if one holds the beginning of its
    /// prompt. How much of the prompt is computed already, and whether the
    /// caches of that were copied to this card for it.
    fn begin(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
        snapshot: Option<Arc<SequenceSnapshot>>,
    ) -> Result<(u32, bool), RuntimeError> {
        if self.sequences.contains_key(&req.id) {
            return Err(RuntimeError::DuplicateRequest(req.id));
        }
        check_prompt(&req, &prompt, self.vocab)?;
        let placements: Vec<ImagePlacement> = images.iter().map(|i| i.placement).collect();
        if !images.is_empty() {
            if self.tower.is_none() {
                return Err(RuntimeError::VisionNotEnabled);
            }
            validate_placements(&placements, prompt.len()).map_err(RuntimeError::ImagePlacement)?;
            // The n-gram embedding reads an image position as the token
            // the prompt holds there, which has to be the one it was
            // trained to see: another for a video's frames than for an
            // image.
            let engram = self
                .model
                .config()
                .get::<llmcuda_model::Qwen4Config>()
                .and_then(|q4| q4.engram);
            let held = |image: &SequenceImage| {
                engram.is_none_or(|engram| {
                    let token = if image.video {
                        engram.video_token
                    } else {
                        engram.image_token
                    };
                    let place = image.placement;
                    let held = &prompt[place.start..place.end()];
                    held.iter().all(|&t| t == token as i32)
                })
            };
            if !images.iter().all(held) {
                return Err(RuntimeError::ImagePlacement(
                    "an image's positions do not hold the model's token for one".into(),
                ));
            }
        }
        // The whole sequence's cache, reserved for its whole life.
        let full = req.full_seq_len() as usize;
        let asked = Prompt {
            tokens: &prompt,
            images: &placements,
            blocks: &[],
        };
        if snapshot
            .as_ref()
            .is_some_and(|s| s.position() > prompt.len())
        {
            return Err(RuntimeError::SnapshotPrefix {
                snapshot: snapshot.map_or(0, |s| s.position()),
                prompt: prompt.len(),
            });
        }
        let found = match &snapshot {
            Some(_) => None,
            None => self.residents.find(asked, full),
        };
        // What the prefill has still to read of the images, before any cache
        // is taken or made: a tower on demand needs the room, and a refusal
        // here has nothing to undo.
        let read = match (&snapshot, &found) {
            (Some(snapshot), _) => snapshot.position(),
            (None, Some(found)) => found.position,
            (None, None) => 0,
        };
        let image_rows = match &mut self.tower {
            Some(tower) => tower.encode(&self.ctx, &self.stream, &images, read)?,
            None => None,
        };
        let kept = match &snapshot {
            Some(snapshot) => self
                .residents
                .take_sharing(asked, snapshot.position(), full)
                .map(|resident| (snapshot.position(), resident)),
            None => match found {
                Some(found) => {
                    let at = found.position;
                    Some((at, self.residents.take(found, &self.stream)?))
                }
                None => None,
            },
        };
        let copied = snapshot.is_some() && kept.is_none();
        let (state, checkpoints, kept_context) = match kept {
            Some((at, mut resident)) => {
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
                // A kept sequence is made for a slot's whole share, so that
                // a later, longer request can take it over.
                let max_seq = self.residents.capacity(full);
                let live = self.sequences.values().map(|seq| seq.state.max_seq());
                let passes = self.passes.iter().map(|(_, pass)| pass);
                let growth = Qwen4Pass::growth(passes.chain(&self.batches), &self.model, max_seq);
                let has = |bytes| has_free::<Device>(&self.stream, bytes + growth);
                (self.residents.make_room_for(max_seq, live, has))
                    .map_err(|NoRoom| RuntimeError::NoRoom { positions: full })?;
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
        let mut trail = Trail::new(self.retention_interval, prompt.len());
        let mut first = None;
        if let Some(snapshot) = snapshot {
            let mut shared = Shared::new(&mut state, &self.model, &prompt);
            if copied {
                shared.restore(&self.stream, &snapshot)?;
                log_resume("qwen4exp", req.id, snapshot.position(), prompt.len());
            } else {
                shared.restore_in_place(&self.stream, &snapshot)?;
            }
            if snapshot.position() == prompt.len() {
                first = snapshot.next_token();
            }
            trail.resume(snapshot);
        }
        if placements.is_empty() {
            state.clear_images();
        } else {
            state.set_images(
                &self.stream,
                &self.model,
                placements.clone(),
                read,
                image_rows,
                self.passes[0].0,
            )?;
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
                trail,
                first,
                tally: DraftTally::default(),
                dflash,
            },
        );
        Ok((prefilled as u32, copied))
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
        self.begin(req, prompt, images, sampling, constraint, None)
            .map(|(prefilled, _)| prefilled)
    }

    /// From the caches this card still has of the same tokens, if it does,
    /// and else from the snapshot's own.
    fn admit_restored(
        &mut self,
        req: NewRequest,
        prompt: Vec<i32>,
        images: Vec<SequenceImage>,
        snapshot: Arc<SequenceSnapshot>,
        sampling: SamplingParams,
        constraint: Option<Box<ToolConstraint>>,
    ) -> Result<bool, RuntimeError> {
        self.begin(req, prompt, images, sampling, constraint, Some(snapshot))
            .map(|(_, copied)| copied)
    }

    fn encode_image(&mut self, image: &SequenceImage) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        let tower = self.tower.as_mut().ok_or(RuntimeError::VisionNotEnabled)?;
        tower.encode_ahead(image)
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
        let mut retained: Retained = SmallVec::new();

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
                self.step_alone(item.id, token, &mut generated, &mut stopped, &mut retained)?;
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
                self.dflash.as_mut(),
                &mut self.draft_tokens,
                &mut generated,
                &mut stopped,
            )?;
            Self::checkpoint(
                &self.stream,
                &self.model,
                &self.arena,
                &mut self.residents,
                item.id,
                seq,
                &mut retained,
            )?;
        }
        let widest = self.batches.len() + 1;
        for group in live.chunks(widest) {
            if let [(id, token)] = *group {
                self.step_alone(id, token, &mut generated, &mut stopped, &mut retained)?;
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
                        if let Err(e) = Device::copy_to_host(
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
                    seq.output
                        .emit(&self.eos, *id, chosen, &mut generated, &mut stopped);
                    let saved = Self::checkpoint(
                        &self.stream,
                        &self.model,
                        &self.arena,
                        &mut self.residents,
                        *id,
                        seq,
                        &mut retained,
                    );
                    if let Err(e) = saved {
                        outcome = Err(e);
                        break;
                    }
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
            // A whole prompt out of a snapshot has nothing to prefill.
            if let Some(token) = seq.first.take()
                && seq.output.wanted()
            {
                seq.picker.observe(token);
                seq.output
                    .emit(&self.eos, item.id, token, &mut generated, &mut stopped);
            }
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
                if let Some(token) = chosen {
                    seq.output
                        .emit(&self.eos, item.id, token, &mut generated, &mut stopped);
                }
                Self::checkpoint(
                    &self.stream,
                    &self.model,
                    &self.arena,
                    &mut self.residents,
                    item.id,
                    seq,
                    &mut retained,
                )?;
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
                seq.tally.log("qwen4exp", *id);
                self.retire(seq);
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
