//! A decode step of several sequences in one pass: a token of each and, where
//! they are two, what the MTP block drafts after it in the rows they leave
//! free.

use std::time::Instant;

use llmcuda_cuda::kernels::nemo::GEMV_MAX_ROWS;
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::{NemoPass, NemoState};
use super::drafted::since;
use super::load::{NemoRuntime, Sequence};
use crate::drafting::together::{Pace, SharedStep};
use crate::sampling::picker::{Generated, Stopped};
use crate::serving::runtime::RuntimeError;

/// Sequences out of the runtime's table for a step.
type Taken = SmallVec<[(RequestId, Sequence); NemoPass::TOGETHER]>;

/// For each sequence of a step, a token drafted after its own and how sure
/// the block is of it.
type Drafted = SmallVec<[Option<(u32, f32)>; NemoPass::TOGETHER]>;

/// Which of those are given a row.
type Verified = SmallVec<[bool; NemoPass::TOGETHER]>;

impl NemoRuntime {
    /// One token of each sequence of `group`, at most
    /// [`NemoPass::TOGETHER`], after the one given with it, or two where one
    /// is drafted and kept.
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

    /// Every row's token is chosen as its sequence would choose it alone, by
    /// the same arithmetic to the bit and, where it is sampled, with the same
    /// draws.
    fn decode_taken(
        &mut self,
        taken: &mut Taken,
        group: &[(RequestId, i32)],
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        for ((_, seq), &(_, token)) in taken.iter_mut().zip(group) {
            seq.tokens.push(token);
        }
        let began = Instant::now();
        let drafted = self.draft_beside(taken)?;
        let drafting = since(began);
        let verified = self.worth_a_row(taken, &drafted);
        let mut windows: SmallVec<[SmallVec<[i32; GEMV_MAX_ROWS]>; NemoPass::TOGETHER]> =
            SmallVec::new();
        for (i, (_, seq)) in taken.iter_mut().enumerate() {
            // The block falls behind a sequence that is not drafted for, and
            // drafts again from where the trunk is.
            self.catch_up(seq, NemoPass::UNREAD, 0)?;
            let draft = drafted[i].filter(|_| verified[i]);
            let token = core::iter::once(group[i].1);
            windows.push(token.chain(draft.map(|d| d.0 as i32)).collect());
        }

        let began = Instant::now();
        self.pass_tokens.clear();
        let tokens = windows.iter().flatten().map(|&t| t as u32);
        self.pass_tokens.extend(tokens);
        let rows = self.pass_tokens.len();
        let (stream, model, tokens) = (&self.stream, &self.model, &self.pass_tokens);
        let states = taken.iter_mut().map(|(_, seq)| &mut seq.state);
        let mut states: SmallVec<[&mut NemoState; NemoPass::TOGETHER]> = states.collect();
        if rows == states.len() {
            self.pass.run_together(stream, model, &mut states, tokens)?;
        } else {
            let each: SmallVec<[usize; NemoPass::TOGETHER]> =
                windows.iter().map(|w| w.len()).collect();
            self.pass
                .verify_together(stream, model, &mut states, &each, tokens)?;
        }
        drop(states);
        let greedy = match taken.iter().any(|(_, seq)| seq.picker.greedy()) {
            true => self.pass.greedy(stream, model, rows)?,
            false => Vec::new(),
        };
        let mut from = 0;
        let mut chosen: SmallVec<[(usize, i32); NemoPass::TOGETHER]> = SmallVec::new();
        for ((id, seq), window) in taken.iter_mut().zip(&windows) {
            chosen.push(self.choose(*id, seq, window, from, &greedy, generated, stopped)?);
            from += window.len();
        }
        let step = SharedStep {
            drafted: drafted.iter().flatten().count(),
            drafting,
            rows,
            // Each row's choice was waited for, so this is the pass's time.
            passing: since(began),
            tokens: chosen.iter().map(|c| c.0).sum(),
        };
        let mut from = 0;
        for (((_, seq), window), &(kept, _)) in taken.iter_mut().zip(&windows).zip(&chosen) {
            self.keep(seq, window, from, kept)?;
            from += window.len();
        }
        self.learn(taken, &drafted, &verified, &chosen, step);
        Ok(())
    }

    /// The next token of each sequence of `taken` that is to be drafted for,
    /// in one pass of the block. None is where there is no block, where they
    /// are more than drafts are worth a row beside, and where a sequence's
    /// text, its end or a retention boundary says so.
    fn draft_beside(&mut self, taken: &mut Taken) -> Result<Drafted, RuntimeError> {
        let mut drafted = Drafted::from_elem(None, taken.len());
        let Some(drafting) = self
            .drafting
            .as_ref()
            .filter(|_| taken.len() == Pace::TEXTS)
        else {
            return Ok(drafted);
        };
        let wanted = |(_, seq): &(RequestId, Sequence)| drafting.room(&self.residents, seq) > 0;
        let wanted: SmallVec<[bool; Pace::TEXTS]> = taken.iter().map(wanted).collect();
        let count = wanted.iter().filter(|w| **w).count();
        if count == 0 {
            return Ok(drafted);
        }
        for ((_, seq), _) in taken.iter_mut().zip(&wanted).filter(|(_, w)| **w) {
            self.catch_up(seq, GEMV_MAX_ROWS / count, 1)?;
        }
        let unread = |seq: &Sequence| -> SmallVec<[u32; GEMV_MAX_ROWS]> {
            let from = seq.state.position() + 1 - seq.state.unread();
            seq.tokens[from..].iter().map(|&t| t as u32).collect()
        };
        let of = || (0..wanted.len()).filter(|&i| wanted[i]);
        let tokens: SmallVec<[_; Pace::TEXTS]> = of().map(|i| unread(&taken[i].1)).collect();
        let tokens: SmallVec<[&[u32]; Pace::TEXTS]> = tokens.iter().map(|t| &t[..]).collect();
        let states = taken.iter_mut().zip(&wanted).filter(|(_, w)| **w);
        let mut states: SmallVec<[&mut NemoState; Pace::TEXTS]> =
            states.map(|((_, seq), _)| &mut seq.state).collect();
        let Some(drafting) = &self.drafting else {
            return Ok(drafted);
        };
        let (stream, model, mtp) = (&self.stream, &self.model, &drafting.mtp);
        let said = self
            .pass
            .draft_together(stream, model, mtp, &mut states, &tokens)?;
        for (i, said) in of().zip(said) {
            drafted[i] = Some(said);
        }
        Ok(drafted)
    }

    /// Which of the tokens `drafted` are verified.
    fn worth_a_row(&self, taken: &Taken, drafted: &Drafted) -> Verified {
        let mut verified = Verified::from_elem(false, taken.len());
        let Some(drafting) = &self.drafting else {
            return verified;
        };
        let chance = |((_, seq), said): (&(RequestId, Sequence), &Option<(u32, f32)>)| {
            let said = said.filter(|said| said.1 >= drafting.p_min);
            said.map(|(_, sure)| seq.lengths.agrees(&drafting.costs, sure))
        };
        let chances: SmallVec<[Option<f32>; NemoPass::TOGETHER]> =
            taken.iter().zip(drafted).map(chance).collect();
        if let Ok(chances) = chances[..].try_into() {
            let rows = drafting.pace.verified(&drafting.costs, chances);
            verified.copy_from_slice(&rows);
        }
        verified
    }

    /// What the step says of two texts' drafts and of what they cost.
    fn learn(
        &mut self,
        taken: &mut Taken,
        drafted: &Drafted,
        verified: &[bool],
        chosen: &[(usize, i32)],
        step: SharedStep,
    ) {
        let Some(drafting) = self
            .drafting
            .as_mut()
            .filter(|_| taken.len() == Pace::TEXTS)
        else {
            return;
        };
        let costs = &mut drafting.costs;
        let (draft, row) = drafting.pace.observe(costs, step);
        for (i, (_, seq)) in taken.iter_mut().enumerate() {
            let (kept, next) = chosen[i];
            let first = drafted[i].map(|(token, sure)| (sure, token as i32 == next));
            let lost = draft + if verified[i] { row } else { 0.0 };
            let gain = (kept - 1) as f32 - lost;
            seq.lengths.observe_shared(costs, first, gain);
        }
    }
}
