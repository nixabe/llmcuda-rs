//! What the device thread asks of it: admission and steps.

use std::sync::Arc;

use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use smallvec::SmallVec;

use super::super::{NemoPass, NemoSequence};
use super::drafted::DRAFTS;
use super::images::{self, ImageRows};
use super::load::{NemoRuntime, Sequence};
use super::refuse;
use crate::cache::residents::{NoRoom, log_resume};
use crate::cache::snapshots::SnapshotSlots;
use crate::cache::{PrefixCache, Prompt};
use crate::drafting::DraftTally;
use crate::drafting::length::{Costs, Lengths};
use crate::image::{ImagePlacement, SequenceImage, validate_placements};
use crate::sampling::SamplingParams;
use crate::sampling::picker::{Generated, Output, Stopped, TokenPicker};
use crate::serving::runtime::{RuntimeError, RuntimeStep};
use crate::serving::{ModelRuntime, check_prompt};

impl NemoRuntime {
    /// Run `self.pass_tokens` through `seq`, and with `pick` choose the
    /// token after them. The MTP block, if there is one, goes behind.
    fn pass(&mut self, seq: &mut Sequence, pick: bool) -> Result<Option<i32>, RuntimeError> {
        // More than one row is unread where a sequence is resumed amid what
        // it had written.
        self.catch_up(seq, 1, 0)?;
        let (tokens, rows, state) = (&self.pass_tokens, usize::from(pick), &mut seq.state);
        let (from, hidden) = (state.position(), self.cards.hidden());
        let given = seq.image_rows.within(from, tokens.len(), hidden);
        // The block goes over the trunk's rows, picked from or not.
        match pick || self.drafting.is_some() {
            true => self.cards.run_given(state, tokens, &given, rows, None)?,
            false => self.cards.read_given(state, tokens, &given)?,
        }
        drop(given);
        seq.image_rows.keep_from(from + tokens.len(), hidden);
        let chosen = if !pick {
            None
        } else if seq.picker.greedy() {
            Some(self.cards.greedy(1)?[0])
        } else {
            let logits = self.cards.logits_on_host(0, &mut self.host_logits)?;
            Some(seq.picker.pick(logits, &mut self.scratch))
        };
        if let Some(drafting) = &self.drafting {
            let rows = self.pass_tokens.len();
            self.cards.follow(&drafting.mtp, &mut seq.state, rows)?;
        }
        self.residents
            .checkpoint(&seq.state, &self.cards, &mut seq.checkpoints)?;
        Ok(chosen)
    }

    /// The caches and states of a new sequence of up to `capacity` positions.
    ///
    /// Weights kept in binary16 make way for one that the cards were not
    /// planned for. One that they were finds its room, without a question that
    /// would wait for the passes under way; unless another program has taken
    /// that, and then they make way all the same. A request for `positions`
    /// that is refused costs none of them.
    fn new_sequence(
        &mut self,
        capacity: usize,
        positions: usize,
    ) -> Result<NemoSequence, RuntimeError> {
        let (cache, drafted) = (self.cache, self.drafting.is_some());
        let live = self.sequences.values().map(|seq| seq.state.capacity());
        let planned = self.residents.planned(capacity, live);
        if !planned && !self.cards.make_way(capacity, cache, drafted)? {
            return Err(RuntimeError::NoRoom { positions });
        }
        let made = self.cards.sequence(capacity, cache, drafted);
        if made.is_ok() || self.cards.kept_bytes().iter().all(|&kept| kept == 0) {
            return Ok(made?);
        }
        match self.cards.make_way(capacity, cache, drafted)? {
            true => Ok(self.cards.sequence(capacity, cache, drafted)?),
            false => Err(RuntimeError::NoRoom { positions }),
        }
    }

    /// One token of a sequence that decodes by itself, after `token`, or
    /// more where it drafts.
    fn decode(
        &mut self,
        id: RequestId,
        token: i32,
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        let seq = self.sequences.remove(&id);
        let mut seq = seq.ok_or(RuntimeError::UnknownRequest(id))?;
        let ran = self.decode_alone(id, token, &mut seq, generated, stopped);
        self.sequences.insert(id, seq);
        ran
    }

    fn decode_alone(
        &mut self,
        id: RequestId,
        token: i32,
        seq: &mut Sequence,
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        if self.drafting.is_some() {
            return self.decode_drafted(id, token, seq, generated, stopped);
        }
        self.pass_tokens.clear();
        self.pass_tokens.push(token as u32);
        let chosen = self.pass(seq, true)?;
        seq.tokens.push(token);
        if let Some(chosen) = chosen {
            seq.output.emit(&self.eos, id, chosen, generated, stopped);
        }
        Ok(())
    }

    /// `left` tokens more of a prompt, in pieces that end at retention
    /// boundaries: the state there is what a checkpoint holds.
    fn prefill(
        &mut self,
        id: RequestId,
        mut left: usize,
        seq: &mut Sequence,
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        while left > 0 {
            let fit = self.residents.before_boundary(seq.prefilled, left);
            let rows = fit.min(self.cards.width());
            let end = seq.prefilled + rows;
            self.pass_tokens.clear();
            let piece = &seq.tokens[seq.prefilled..end];
            self.pass_tokens.extend(piece.iter().map(|&t| t as u32));
            // The prompt's last row yields the first output token.
            let first = end == seq.prompt_len && seq.output.wanted();
            let chosen = self.pass(seq, first)?;
            seq.prefilled = end;
            left -= rows;
            if let Some(chosen) = chosen {
                seq.output.emit(&self.eos, id, chosen, generated, stopped);
            }
        }
        Ok(())
    }

    /// Keep an ended sequence for a request that begins as it did.
    fn retire(&mut self, id: RequestId, seq: Sequence) {
        seq.tally.log("nemochonk", id);
        self.residents.keep(
            self.sequences.len(),
            seq.state,
            seq.tokens,
            seq.images,
            seq.checkpoints,
            None,
        );
    }
}

impl ModelRuntime for NemoRuntime {
    fn refuse(&self, what: &str) -> RuntimeError {
        refuse(what)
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
        if !images.is_empty() && self.tower.is_none() {
            return Err(RuntimeError::VisionNotEnabled);
        }
        check_prompt(&req, &prompt, self.vocab)?;
        let placements: Vec<ImagePlacement> = images.iter().map(|i| i.placement).collect();
        validate_placements(&placements, prompt.len()).map_err(RuntimeError::ImagePlacement)?;
        // The whole sequence's caches, reserved for its whole life.
        let full = req.full_seq_len() as usize;
        let asked = Prompt {
            tokens: &prompt,
            images: &placements,
            blocks: &[],
        };
        let resume = self.residents.find(asked, full);
        // Before any cache is taken or made: a refusal here has nothing to
        // undo.
        let resumed = resume.map_or(0, |found| found.position);
        let image_rows = match &mut self.tower {
            Some(tower) => ImageRows::read(tower, &self.cards, &images, resumed)?,
            None => ImageRows::default(),
        };
        let (state, checkpoints) = match resume {
            Some(found) => {
                let at = found.position;
                let resident = self.residents.take(found, &self.cards)?;
                log_resume("nemochonk", req.id, at, prompt.len());
                (resident.state, resident.checkpoints)
            }
            None => {
                // A kept sequence is made for a slot's whole share, so that
                // a later, longer request can take it over.
                let capacity = self.residents.capacity(full);
                let live = self.sequences.values().map(|seq| seq.state.capacity());
                let has = |card, bytes| self.cards.has_free(card, bytes);
                (self.residents.make_room_for(capacity, 0, live, has))
                    .map_err(|NoRoom| RuntimeError::NoRoom { positions: full })?;
                let state = self.new_sequence(capacity, full)?;
                (state, self.residents.no_checkpoints())
            }
        };
        let prefilled = state.position();
        let prompt_len = prompt.len();
        let mut tokens = prompt;
        tokens.reserve(req.max_output_tokens as usize);
        let lengths = match &self.drafting {
            Some(drafting) => Lengths::new(&drafting.costs),
            None => Lengths::new(&Costs::new(DRAFTS)),
        };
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
                images: placements,
                image_rows,
                lengths,
                tally: DraftTally::default(),
            },
        );
        Ok(prefilled as u32)
    }

    fn encode_image(&mut self, image: &SequenceImage) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        let tower = self.tower.as_mut().ok_or(RuntimeError::VisionNotEnabled)?;
        images::encode(tower, &self.cards, image).map(Some)
    }

    fn remove(&mut self, id: RequestId) -> bool {
        match self.sequences.remove(&id) {
            Some(seq) => {
                self.retire(id, seq);
                true
            }
            None => false,
        }
    }

    fn settle(&self) -> Result<(), RuntimeError> {
        Ok(self.cards.synchronize()?)
    }

    fn steps_ahead(&self) -> usize {
        self.cards.steps_ahead()
    }

    fn mark(&mut self, slot: usize) -> Result<(), RuntimeError> {
        Ok(self.cards.mark(slot)?)
    }

    fn reach(&self, slot: usize) -> Result<(), RuntimeError> {
        Ok(self.cards.reach(slot)?)
    }

    fn execute(&mut self, scheduled: BatchDescription) -> Result<RuntimeStep, RuntimeError> {
        let mut generated = SmallVec::new();
        let mut stopped = SmallVec::new();
        let mut live: SmallVec<[(RequestId, i32); 8]> = SmallVec::new();
        for item in &scheduled.decodes {
            let seq = self.sequences.get(&item.id);
            let seq = seq.ok_or(RuntimeError::UnknownRequest(item.id))?;
            // Without a token to feed the request is finished, and this
            // step's sweep will collect it.
            if let Some(token) = seq.output.next_token() {
                live.push((item.id, token));
            }
        }
        // One that is left over, or alone, has the rows for drafts.
        for group in live.chunks(NemoPass::TOGETHER) {
            match *group {
                [(id, token)] => self.decode(id, token, &mut generated, &mut stopped)?,
                _ => self.decode_together(group, &mut generated, &mut stopped)?,
            }
        }
        // A sequence leaves the table for its pass, and returns to it
        // whether or not that ran.
        for item in &scheduled.prefills {
            let id = item.id;
            let mut seq = self
                .sequences
                .remove(&id)
                .ok_or(RuntimeError::UnknownRequest(id))?;
            let left = (item.tokens as usize).min(seq.prompt_len - seq.prefilled);
            let ran = self.prefill(id, left, &mut seq, &mut generated, &mut stopped);
            self.sequences.insert(id, seq);
            ran?;
        }
        let completed: SmallVec<[RequestId; 3]> = self
            .sequences
            .iter()
            .filter_map(|(&id, seq)| {
                (seq.prefilled == seq.prompt_len && seq.output.finished()).then_some(id)
            })
            .collect();
        for &id in &completed {
            if let Some(seq) = self.sequences.remove(&id) {
                self.retire(id, seq);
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
