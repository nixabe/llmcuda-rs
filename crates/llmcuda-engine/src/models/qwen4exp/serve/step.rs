//! A sequence's step alone: drafted, or with a drafter to keep up.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::device::{Device, Stream};
use super::super::{Dflash2, Qwen4Model, Qwen4Pass};
use super::drafter::MtpBlock;
use super::load::{Qwen4ExpRuntime, window_rows};
use super::sequence::{Retained, Sequence};
use crate::drafting::{Drafter, Kept, Wanted, rows_kept};
use crate::sampling::picker::{Generated, Stopped};
use crate::serving::runtime::RuntimeError;

impl Qwen4ExpRuntime {
    /// Whether `seq` decodes on the one-row pass even when others step
    /// beside it: a batched row neither gives the MTP block its position
    /// nor rotates an image sequence's text by its own positions.
    pub(super) fn steps_alone(seq: &Sequence) -> bool {
        seq.state.mtp_live() || seq.dflash.is_some() || !seq.state.image_placements().is_empty()
    }

    /// Give `seq`'s drafter context the `rows` positions from `at` that
    /// pass `pass` of the group just run kept features of. Context that
    /// does not reach `at` starts over there: what is behind it was not
    /// kept.
    pub(super) fn inject(
        stream: &Arc<Stream>,
        model: &Qwen4Model,
        dflash: Option<&mut Dflash2>,
        seq: &mut Sequence,
        pass: usize,
        rows: usize,
        at: usize,
    ) -> Result<(), RuntimeError> {
        if let (Some(dflash), Some(context)) = (dflash, seq.dflash.as_mut()) {
            let kept = Kept {
                context,
                first: 0,
                rows,
                position: at,
            };
            dflash.keep((stream, model), pass, &mut [kept])?;
        }
        Ok(())
    }

    /// One decode step of one sequence, on the one-row pass.
    pub(super) fn step_alone(
        &mut self,
        id: RequestId,
        token: i32,
        generated: &mut Generated,
        stopped: &mut Stopped,
        retained: &mut Retained,
    ) -> Result<(), RuntimeError> {
        let seq = self
            .sequences
            .get_mut(&id)
            .ok_or(RuntimeError::UnknownRequest(id))?;
        let (_, step) = self.passes.last_mut().expect("the one-row pass");
        let at = seq.state.position();
        self.model.want_features(seq.dflash.is_some());
        let chosen = Self::advance(
            &self.stream,
            &self.model,
            step,
            &mut self.pass_tokens,
            &mut self.host_logits,
            &mut self.scratch,
            seq,
            &[token],
            true,
        );
        self.model.want_features(false);
        let chosen = chosen?.expect("asked to choose");
        Self::inject(
            &self.stream,
            &self.model,
            self.dflash.as_mut(),
            seq,
            0,
            1,
            at,
        )?;
        seq.tokens.push(token);
        seq.output.emit(&self.eos, id, chosen, generated, stopped);
        Self::checkpoint(
            &self.stream,
            &self.model,
            &self.arena,
            &mut self.residents,
            id,
            seq,
            retained,
        )
    }

    /// How many tokens are drafted for `seq` this step, by the MTP block or
    /// by a drafter with context up to the sequence's position: as many
    /// as asked for, short of the request's last token, of the next
    /// retention boundary (a pass never crosses one) and of the
    /// sequence's end, and one less than a pass's rows, the window being
    /// one pass. None for a sequence the block does not have every row of.
    pub(super) fn draft_room(&self, seq: &Sequence) -> usize {
        let at = seq.state.position();
        let most = if seq.state.mtp_live() {
            self.drafts
        } else if seq.dflash.as_ref().is_some_and(|c| c.reaches(at)) {
            self.dflash_drafts
        } else {
            0
        };
        if most == 0 {
            return 0;
        }
        let mut room = most
            .min(seq.output.left().saturating_sub(1))
            .min(seq.state.max_seq().saturating_sub(at + 1))
            .min(self.passes[0].0 - 1);
        room = self.residents.before_boundary(at, room + 1) - 1;
        // The widest window of a whole pass.
        let room = window_rows(&self.passes, room + 1) - 1;
        if room < self.draft_n_min { 0 } else { room }
    }

    /// A decode step with `drafts` tokens drafted: the chain, the window,
    /// and the sequence's choice at each of its rows.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_drafted(
        stream: &Arc<Stream>,
        model: &Qwen4Model,
        passes: &mut [(usize, Qwen4Pass)],
        pass_tokens: &mut Vec<u32>,
        host_logits: &mut [f32],
        scratch: &mut Vec<(f32, u32)>,
        eos: &[i32],
        id: RequestId,
        seq: &mut Sequence,
        token: i32,
        drafts: usize,
        p_min: f32,
        mut dflash: Option<&mut Dflash2>,
        drafted: &mut Vec<i32>,
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        let vocab = host_logits.len();
        let at = seq.state.position();
        // A drafter's block, or the MTP block's chain.
        let drafting = dflash.is_some() && seq.dflash.is_some();
        match (dflash.as_deref_mut(), seq.dflash.as_mut()) {
            (Some(dflash), Some(context)) => {
                let wanted = Wanted {
                    context,
                    last: token,
                    position: at,
                    most: drafts,
                    drafts: drafted,
                };
                dflash.propose((stream, model), &mut [wanted], p_min)?;
            }
            _ => {
                let wanted = Wanted {
                    context: &mut seq.state,
                    last: token,
                    position: at,
                    most: drafts,
                    drafts: drafted,
                };
                let mut block = MtpBlock {
                    passes,
                    host_logits,
                };
                block.propose((stream, model), &mut [wanted], p_min)?;
            }
        }
        let mut window: SmallVec<[i32; 8]> = SmallVec::new();
        window.push(token);
        window.extend_from_slice(drafted);
        // A window is a whole pass: the drafts past the widest are let go.
        // A chain stopped at its first link leaves a window of the token
        // alone, which the one-row pass runs.
        window.truncate(window_rows(passes, window.len()));

        // The trunk over the window, every row's logits kept.
        let (_, pass) = passes
            .iter_mut()
            .find(|(rows, _)| *rows == window.len())
            .expect("a window is a pass's rows");
        pass_tokens.clear();
        pass_tokens.extend(window.iter().map(|&t| t as u32));
        seq.state.hold(stream)?;
        model.want_features(drafting);
        let ran = pass.run_rows(stream, model, &mut seq.state, pass_tokens);
        model.want_features(false);
        ran?;
        // A greedy sequence's choices are made on the device, every row's
        // in one launch, as a batched step's are; a sampled or constrained
        // one has each row copied to the host.
        let mut greedy: SmallVec<[i32; 32]> = SmallVec::new();
        if seq.greedy() {
            greedy.resize(window.len(), 0);
            pass.greedy_batch(stream, &mut greedy)?;
        }
        let rows = pass.row_logits().ok_or_else(|| {
            RuntimeError::Model(
                llmcuda_model::qwen4::ARCHITECTURE,
                "the window left no logits".into(),
            )
        })?;

        // The sequence's own choice at each row, for as long as it is the
        // draft the next row was fed.
        let kept = rows_kept(&window, |row| {
            let chosen = if seq.greedy() {
                greedy[row]
            } else {
                Device::copy_to_host(stream, rows, row * vocab, host_logits)?;
                seq.picker.pick(host_logits, scratch)
            };
            seq.output.emit(eos, id, chosen, generated, stopped);
            Ok::<_, RuntimeError>((chosen, seq.output.finished()))
        })?;
        seq.tally.add(window.len(), kept);
        seq.tokens.extend_from_slice(&window[..kept]);

        if kept == window.len() {
            if drafting {
                Self::inject(stream, model, dflash, seq, 0, kept, at)?;
            } else {
                let run = Kept {
                    context: &mut seq.state,
                    first: 0,
                    rows: kept,
                    position: at,
                };
                let mut block = MtpBlock {
                    passes,
                    host_logits,
                };
                block.keep((stream, model), pass_tokens, &mut [run])?;
            }
        } else {
            // Back to before the window, and the kept rows again: these
            // are the sequence's for good, and the MTP block is given them.
            seq.state.take_back(stream)?;
            let mut done = 0usize;
            while done < kept {
                let (rows, pass) = passes
                    .iter_mut()
                    .find(|(rows, _)| *rows <= kept - done)
                    .expect("the narrowest pass is one row");
                model.want_features(drafting);
                let ran = pass.run(
                    stream,
                    model,
                    &mut seq.state,
                    &pass_tokens[done..done + *rows],
                );
                model.want_features(false);
                ran?;
                if drafting {
                    let dflash = dflash.as_deref_mut();
                    Self::inject(stream, model, dflash, seq, 0, *rows, at + done)?;
                }
                done += *rows;
            }
        }
        Ok(())
    }
}
