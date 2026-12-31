//! What the device thread asks of it: admission and steps.

use std::sync::Arc;

use llmcuda_grammar::ToolConstraint;
use llmcuda_sched::request::{BatchDescription, NewRequest, RequestId};
use smallvec::SmallVec;

use super::super::cuda::{HyCheckpoint, HyError, HyModel, HyState, MAX_SEQUENCES};
use super::load::{HyFlashRuntime, refuse};
use crate::cache::residents::log_resume;
use crate::cache::snapshots::SnapshotSlots;
use crate::cache::{PrefixCache, Prompt, Saved, SequenceSave};
use crate::drafting::DraftTally;
use crate::drafting::length::Lengths;
use crate::image::{ImagePlacement, SequenceImage};
use crate::sampling::SamplingParams;
use crate::sampling::picker::{Generated, Output, Stopped, TokenPicker};
use crate::serving::runtime::{RuntimeError, RuntimeStep};
use crate::serving::{ModelRuntime, check_prompt};

/// What the runtime keeps of a sequence.
pub(super) struct Sequence {
    pub(super) state: HyState,
    /// The prompt, then every decoded token the state has consumed.
    pub(super) tokens: Vec<i32>,
    prompt_len: usize,
    pub(super) output: Output,
    pub(super) picker: TokenPicker,
    /// Where this sequence can be resumed, ascending.
    pub(super) checkpoints: Vec<HyCheckpoint>,
    pub(super) tally: DraftTally,
    /// How its drafts go.
    pub(super) lengths: Lengths,
}

impl SequenceSave for HyState {
    type With<'a> = &'a HyModel;
    type Saved = HyCheckpoint;
    type Error = HyError;

    fn position(&self) -> usize {
        HyState::position(self)
    }

    fn max_seq(&self) -> usize {
        HyState::max_seq(self)
    }

    fn save(&self, model: &HyModel, into: &mut HyCheckpoint) -> Result<(), HyError> {
        model.save(self, into)
    }

    fn restore(&mut self, model: &HyModel, from: &HyCheckpoint) -> Result<(), HyError> {
        model.restore(self, from)
    }

    /// To `position`, or a pool's few positions before it.
    fn go_back(&mut self, _: &HyModel, position: usize) -> Result<(), HyError> {
        match self.rewind_in_place(position) {
            true => Ok(()),
            false => Err(HyError("a resume past what the rings hold".into())),
        }
    }
}

impl Saved for HyCheckpoint {
    fn position(&self) -> usize {
        HyCheckpoint::position(self)
    }
}

impl From<HyError> for RuntimeError {
    fn from(e: HyError) -> Self {
        Self::Model(llmcuda_model::hy4::ARCHITECTURE, e.to_string())
    }
}

impl HyFlashRuntime {
    /// Keep an ended sequence for a request that begins as it did.
    fn retire(&mut self, id: RequestId, seq: Sequence) {
        seq.tally.log("hy_v4_flash", id);
        let images = seq.state.images().places().to_vec();
        self.residents.keep(
            self.sequences.len(),
            seq.state,
            seq.tokens,
            images,
            seq.checkpoints,
            None,
        );
    }

    /// The caches of a kept sequence that `prompt`, with its images where
    /// `images` has them, begins as, taken back to
    /// where the two part.
    fn resume(
        &mut self,
        id: RequestId,
        prompt: &[i32],
        images: &[ImagePlacement],
        full: usize,
    ) -> Option<(HyState, Vec<HyCheckpoint>)> {
        let found = self.residents.find(
            Prompt {
                tokens: prompt,
                images,
                blocks: &[],
            },
            full,
        )?;
        match self.residents.take_near(found, &self.model) {
            Ok(kept) => {
                log_resume("hy_v4_flash", id, kept.state.position(), prompt.len());
                Some((kept.state, kept.checkpoints))
            }
            // The rings were written past what goes back in place, and there
            // is no checkpoint before it: the prompt is read from its start.
            Err(e) => {
                tracing::debug!("hy_v4_flash: request {} does not resume: {e}", id.0);
                None
            }
        }
    }

    /// The next tokens of the last pass's output rows, one for each of
    /// `seqs`.
    fn pick(&mut self, seqs: &mut [&mut Sequence]) -> Result<SmallVec<[i32; 8]>, RuntimeError> {
        let mut chosen: SmallVec<[i32; 8]> = SmallVec::from_elem(0, seqs.len());
        if seqs.iter().any(|seq| seq.picker.greedy()) {
            self.model.greedy(&mut chosen)?;
        }
        for (row, seq) in seqs.iter_mut().enumerate() {
            if !seq.picker.greedy() {
                self.model.logits(row, &mut self.host_logits)?;
                chosen[row] = seq.picker.pick(&mut self.host_logits, &mut self.scratch);
            }
        }
        Ok(chosen)
    }

    /// One decode step of up to [`MAX_SEQUENCES`] sequences.
    fn decode(
        &mut self,
        group: &[(RequestId, i32)],
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        // They leave the table for the step, so that each can be borrowed
        // beside the others, and return to it after.
        let mut taken: SmallVec<[(RequestId, Sequence); 8]> = SmallVec::new();
        for &(id, token) in group {
            let mut seq = self.sequences.remove(&id).expect("looked up by the caller");
            seq.tokens.push(token);
            taken.push((id, seq));
        }
        let outcome = self.decode_taken(&mut taken, generated, stopped);
        for (id, seq) in taken {
            self.sequences.insert(id, seq);
        }
        outcome
    }

    fn decode_taken(
        &mut self,
        taken: &mut [(RequestId, Sequence)],
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        {
            let mut rows: SmallVec<[(&[i32], &mut HyState); 8]> = taken
                .iter_mut()
                .map(|(_, seq)| (&seq.tokens[..], &mut seq.state))
                .collect();
            let outputs = rows.len();
            self.model.forward(&mut rows, outputs)?;
        }
        let chosen = {
            let mut seqs: SmallVec<[&mut Sequence; 8]> =
                taken.iter_mut().map(|(_, seq)| seq).collect();
            self.pick(&mut seqs)?
        };
        for ((id, seq), token) in taken.iter_mut().zip(chosen) {
            self.residents
                .checkpoint(&seq.state, &self.model, &mut seq.checkpoints)?;
            seq.output.emit(&self.eos, *id, token, generated, stopped);
        }
        Ok(())
    }

    /// Read the next `tokens` of a sequence's prompt, and its first output
    /// token with the last of them.
    fn prefill(
        &mut self,
        id: RequestId,
        tokens: usize,
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        let mut seq = self
            .sequences
            .remove(&id)
            .ok_or(RuntimeError::UnknownRequest(id))?;
        let outcome = self.prefill_taken(id, &mut seq, tokens, generated, stopped);
        self.sequences.insert(id, seq);
        outcome
    }

    fn prefill_taken(
        &mut self,
        id: RequestId,
        seq: &mut Sequence,
        tokens: usize,
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        let mut left = tokens.min(seq.prompt_len - seq.state.position());
        while left > 0 {
            let at = seq.state.position();
            let rows = self
                .residents
                .before_boundary(at, left)
                .min(self.model.pass_rows());
            let end = at + rows;
            // The prompt's last row yields the first output token.
            let first = end == seq.prompt_len && seq.output.wanted();
            self.model.forward(
                &mut [(&seq.tokens[..end], &mut seq.state)],
                usize::from(first),
            )?;
            left -= rows;
            self.residents
                .checkpoint(&seq.state, &self.model, &mut seq.checkpoints)?;
            if first {
                let token = self.pick(&mut [seq])?[0];
                seq.output.emit(&self.eos, id, token, generated, stopped);
            }
        }
        Ok(())
    }
}

impl ModelRuntime for HyFlashRuntime {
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
        let places = self.place_images(&images, prompt.len())?;
        check_prompt(&req, &prompt, self.model.config().vocab_size)?;
        // The whole sequence's caches, reserved for its whole life.
        let full = req.full_seq_len() as usize;
        let holds = self.model.positions();
        if full > holds {
            return Err(RuntimeError::TooLong { needs: full, holds });
        }
        let (mut state, checkpoints) = match self.resume(req.id, &prompt, &places, full) {
            Some(kept) => kept,
            None => {
                // A new sequence's take the place of the oldest kept.
                self.residents.make_room(self.sequences.len());
                // A kept sequence is made for a slot's whole share, so that
                // a later, longer request can take it over.
                let state = self.model.new_state(self.residents.capacity(full))?;
                (state, self.residents.no_checkpoints())
            }
        };
        let resumed = state.position();
        state.set_images(self.encode_images(&images, resumed)?);
        let prompt_len = prompt.len();
        let mut tokens = prompt;
        tokens.reserve(req.max_output_tokens as usize);
        self.sequences.insert(
            req.id,
            Sequence {
                state,
                tokens,
                prompt_len,
                output: Output::new(req.max_output_tokens),
                picker: TokenPicker::new(sampling, constraint),
                checkpoints,
                tally: DraftTally::default(),
                lengths: Lengths::new(&self.costs),
            },
        );
        Ok(resumed as u32)
    }

    fn encode_image(&mut self, image: &SequenceImage) -> Result<Option<Arc<[f32]>>, RuntimeError> {
        self.place_images(core::slice::from_ref(image), image.placement.end())?;
        Ok(Some(self.model.encode(&image.image)?))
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
        Ok(self.model.synchronize()?)
    }

    fn steps_ahead(&self) -> usize {
        self.model.steps_ahead()
    }

    fn mark(&mut self, slot: usize) -> Result<(), RuntimeError> {
        Ok(self.model.mark(slot)?)
    }

    fn reach(&self, slot: usize) -> Result<(), RuntimeError> {
        Ok(self.model.reach(slot)?)
    }

    fn execute(&mut self, scheduled: BatchDescription) -> Result<RuntimeStep, RuntimeError> {
        let mut generated = SmallVec::new();
        let mut stopped = SmallVec::new();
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
        // Sequences beside one another share a pass a row each; one alone
        // has the pass's other rows for drafts.
        if let ([(id, token)], true) = (&live[..], self.drafts > 0) {
            self.decode_drafted(*id, *token, &mut generated, &mut stopped)?;
        } else {
            for group in live.chunks(MAX_SEQUENCES) {
                self.decode(group, &mut generated, &mut stopped)?;
            }
        }
        for item in &scheduled.prefills {
            self.prefill(item.id, item.tokens as usize, &mut generated, &mut stopped)?;
        }

        let done = |seq: &Sequence| seq.state.position() >= seq.prompt_len && seq.output.finished();
        let completed: SmallVec<[RequestId; 3]> = self
            .sequences
            .iter()
            .filter_map(|(&id, seq)| done(seq).then_some(id))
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
