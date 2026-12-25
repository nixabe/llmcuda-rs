//! A decode step over a drafted window.

use std::time::Instant;

use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::cuda::{HyError, HyModel, HyState, MAX_SEQUENCES};
use super::load::HyFlashRuntime;
use super::runtime::Sequence;
use crate::drafting::length::{Costs, Lengths, Prior, Step};
use crate::drafting::{Drafter, Kept, Wanted, rows_kept};
use crate::sampling::picker::{Generated, Stopped};
use crate::serving::runtime::RuntimeError;

use llmcuda_cuda::kernels::hy4_dfly::{BLOCK, Drafted};

/// Before a step has been timed: `bench_hy4_dfly` on two Quadro RTX 8000, a
/// tensor split, after a short prompt.
///
/// The drafter claims too much: of the tokens it gives 0.75, the model chose
/// 0.48. It learned its confidence on the model as published and drafts here
/// for one of three bits. The line is a logistic fit of 6,000 tokens of
/// seven texts traced by `bench_hy4_dfly`, and holds about as well for a text
/// left out of it.
pub const DRAFTS: Prior = Prior {
    passes: &[14.0, 16.6, 18.4, 20.1, 22.8, 25.1, 27.7, 30.0],
    drafts: &[1.94, 2.07, 2.23, 2.55, 2.93, 3.26, 3.83],
    slope: 0.81,
    shift: -1.0,
};

/// The model with the drafter it was given, for one step. That drafter keeps
/// nothing of its own, and reads the caches of the sequence it drafts for.
struct Dfly<'a> {
    model: &'a mut HyModel,
    costs: &'a Costs,
    lengths: &'a Lengths,
    /// How many tokens it drafted, verified or not, and the first.
    drafted: usize,
    first: Option<Drafted>,
}

impl Drafter for Dfly<'_> {
    type Context = HyState;
    type Trunk<'a> = ();
    /// A pass leaves its last rows with the drafter as it runs.
    type Rows<'a> = ();

    /// As many tokens as are asked for are drafted, and those worth
    /// verifying proposed. A sequence whose last row the last pass did not
    /// have gets none.
    fn propose(
        &mut self,
        (): (),
        wanted: &mut [Wanted<'_, HyState>],
        p_min: f32,
    ) -> Result<(), RuntimeError> {
        for block in wanted {
            block.drafts.clear();
            let none = Drafted {
                token: 0,
                confidence: 0.0,
            };
            let mut drafted = [none; BLOCK];
            let drafted = &mut drafted[..block.most.min(BLOCK)];
            if self.model.draft(block.context, block.last, drafted)? {
                self.drafted = drafted.len();
                self.first = drafted.first().copied();
                let sure = drafted.iter().map(|d| d.confidence);
                let sure = sure.take_while(|&sure| sure >= p_min);
                let verified = &drafted[..self.lengths.verified(self.costs, sure)];
                block.drafts.extend(verified.iter().map(|d| d.token as i32));
            }
        }
        Ok(())
    }

    fn keep(&mut self, (): (), (): (), _: &mut [Kept<'_, HyState>]) -> Result<(), RuntimeError> {
        Ok(())
    }
}

/// Milliseconds since `then`.
fn since(then: Instant) -> f32 {
    then.elapsed().as_secs_f32() * 1e3
}

impl HyFlashRuntime {
    /// How many tokens are drafted for `seq` this step: as many as
    /// [`Lengths`] has it and were asked for, short of the request's last
    /// token, of the next retention boundary, which a pass never crosses,
    /// and of the sequence's end.
    fn draft_room(&self, seq: &Sequence) -> usize {
        let at = seq.state.position();
        let wanted = match seq.lengths.drafted() {
            0 => return 0,
            wanted => wanted.max(self.draft_n_min),
        };
        let room = self
            .drafts
            .min(wanted)
            .min(MAX_SEQUENCES - 1)
            .min(seq.output.left().saturating_sub(1))
            .min(seq.state.max_seq().saturating_sub(at + 1));
        let room = self.residents.before_boundary(at, room + 1) - 1;
        if room < self.draft_n_min { 0 } else { room }
    }

    /// One decode step of a sequence alone: its token and what is drafted
    /// after it in one pass, whose rows stand for as long as each one's
    /// choice is the draft the next was fed.
    ///
    /// Every row's token is chosen as it is without drafts, by the same
    /// arithmetic to the bit in a pass of up to eight rows and, where it is
    /// sampled, with the same draws.
    pub(super) fn decode_drafted(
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
        let at = seq.state.position();
        let most = self.draft_room(seq);
        let wanted = Wanted {
            most,
            context: &mut seq.state,
            last: token,
            position: at,
            drafts: &mut self.drafted,
        };
        let began = Instant::now();
        let mut dfly = Dfly {
            model: &mut self.model,
            costs: &self.costs,
            lengths: &seq.lengths,
            drafted: 0,
            first: None,
        };
        dfly.propose((), &mut [wanted], self.draft_p_min)?;
        let (drafted, first) = (dfly.drafted, dfly.first);
        let drafting = since(began);
        seq.tokens.push(token);
        seq.tokens.extend_from_slice(&self.drafted);
        let rows = 1 + self.drafted.len();
        let began = Instant::now();
        self.model
            .forward(&mut [(&seq.tokens[..], &mut seq.state)], rows)?;

        let mut greedy: SmallVec<[i32; MAX_SEQUENCES]> = SmallVec::new();
        if seq.picker.greedy() {
            greedy.resize(rows, 0);
            self.model.greedy(&mut greedy)?;
        }
        let window: SmallVec<[i32; MAX_SEQUENCES]> = seq.tokens[at..].into();
        let mut next = None;
        let kept = rows_kept(&window, |row| {
            let chosen = if seq.picker.greedy() {
                greedy[row]
            } else {
                self.model.logits(row, &mut self.host_logits)?;
                seq.picker.pick(&mut self.host_logits, &mut self.scratch)
            };
            next.get_or_insert(chosen);
            seq.output.emit(&self.eos, id, chosen, generated, stopped);
            Ok::<_, RuntimeError>((chosen, seq.output.finished()))
        })?;
        let step = Step {
            drafted,
            drafting,
            rows,
            // Each row's choice was waited for, so this is the pass's time.
            passing: since(began),
            tokens: kept,
            first: first.map(|d| (d.confidence, Some(d.token as i32) == next)),
        };
        seq.lengths.observe(&mut self.costs, step);
        seq.tokens.truncate(at + kept);
        if kept < rows
            && !(seq.state.rewind_in_place(at + kept) && seq.state.position() == at + kept)
        {
            return Err(HyError("a pass of drafts past what the rings hold".into()).into());
        }
        seq.tally.add(rows, kept);
        self.residents
            .checkpoint(&seq.state, &self.model, &mut seq.checkpoints)?;
        Ok(())
    }
}
