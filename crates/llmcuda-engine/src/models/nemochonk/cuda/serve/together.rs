//! A decode step of several sequences: a token of each in one pass.

use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::{NemoPass, NemoState};
use super::load::{NemoRuntime, Sequence};
use crate::sampling::picker::{Generated, Stopped};
use crate::serving::runtime::RuntimeError;

/// Sequences out of the runtime's table for a step.
type Taken = SmallVec<[(RequestId, Sequence); NemoPass::TOGETHER]>;

impl NemoRuntime {
    /// One token of each sequence of `group`, at most
    /// [`NemoPass::TOGETHER`], after the one given with it.
    pub(super) fn decode_together(
        &mut self,
        group: &[(RequestId, i32)],
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        // They leave the table for the step, so that each can be borrowed
        // beside the others, and return to it whether or not it ran.
        let mut taken = Taken::new();
        for (id, _) in group {
            if let Some(seq) = self.sequences.remove(id) {
                taken.push((*id, seq));
            }
        }
        let ran = match taken.len() == group.len() {
            true => self.decode_taken(&mut taken, group, generated, stopped),
            false => Err(RuntimeError::UnknownRequest(group[0].0)),
        };
        self.sequences.extend(taken);
        ran
    }

    fn decode_taken(
        &mut self,
        taken: &mut Taken,
        group: &[(RequestId, i32)],
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        self.pass_tokens.clear();
        for ((_, seq), &(_, token)) in taken.iter_mut().zip(group) {
            seq.tokens.push(token);
            // The MTP block falls behind here, and drafts again from where
            // the trunk is once a sequence is alone.
            self.catch_up(seq, NemoPass::UNREAD)?;
            self.pass_tokens.push(token as u32);
        }
        let (stream, model) = (&self.stream, &self.model);
        let states = taken.iter_mut().map(|(_, seq)| &mut seq.state);
        let mut states: SmallVec<[&mut NemoState; NemoPass::TOGETHER]> = states.collect();
        self.pass
            .run_together(stream, model, &mut states, &self.pass_tokens)?;
        drop(states);
        let greedy = match taken.iter().any(|(_, seq)| seq.picker.greedy()) {
            true => self.pass.greedy(stream, model, taken.len())?,
            false => Vec::new(),
        };
        for (row, (id, seq)) in taken.iter_mut().enumerate() {
            let chosen = if seq.picker.greedy() {
                greedy[row]
            } else {
                let from = row * self.host_logits.len();
                let logits = self.pass.logits(stream);
                Cuda::copy_to_host(stream, &logits, from, &mut self.host_logits)?;
                seq.picker.pick(&mut self.host_logits, &mut self.scratch)
            };
            if self.drafting.is_some() {
                self.pass.note(stream, &mut seq.state, row, 1)?;
            }
            self.residents
                .checkpoint(&seq.state, stream, &mut seq.checkpoints)?;
            seq.output.emit(&self.eos, *id, chosen, generated, stopped);
        }
        Ok(())
    }
}
