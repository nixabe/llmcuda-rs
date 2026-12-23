//! A sequence's step alone: drafted, or with a drafter to keep up.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::device::{Device, Stream};
use super::super::{Dflash2, Qwen4Model, Qwen4Pass};
use super::load::{Qwen4ExpRuntime, window_rows};
use super::sequence::Sequence;
use crate::sampling::picker::{Generated, Stopped, argmax};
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
            if context.end() != at {
                context.restart(at);
            }
            dflash.inject(stream, model, pass, rows, context, at)?;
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
        Self::checkpoint(&self.stream, &mut self.residents, seq)?;
        seq.output.emit(&self.eos, id, chosen, generated, stopped);
        Ok(())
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
        mut dflash: Option<(&mut Dflash2, &mut Vec<i32>)>,
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        let vocab = host_logits.len();
        let step = &mut passes.last_mut().expect("the narrowest pass is one row").1;
        let at = seq.state.position();
        let mut window: SmallVec<[i32; 8]> = SmallVec::new();
        window.push(token);
        // A drafter's block, or the MTP block's chain: each link's most
        // likely token is the next link's.
        let chain = match (dflash.as_mut(), seq.dflash.as_mut()) {
            (Some((dflash, block)), Some(context)) => {
                dflash.draft(stream, model, context, token, drafts, at, p_min, block)?;
                window.extend_from_slice(block);
                0
            }
            _ => drafts,
        };
        let drafting = dflash.is_some() && seq.dflash.is_some();
        for link in 0..chain {
            let fed = window[link] as u32;
            step.draft(stream, model, &mut seq.state, fed, link)?;
            // The block's most likely token. Where no probability is asked
            // of it the device chooses, and the row stays there.
            let draft = if Qwen4Pass::CHOOSES_GREEDY && p_min <= 0.0 {
                step.greedy(stream)?
            } else {
                Device::copy_to_host(stream, step.logits(), 0, host_logits)?;
                let draft = argmax(host_logits);
                // A link the block is unsure of ends the chain: what
                // follows it would be drafted from a guess.
                if p_min > 0.0 {
                    let top = host_logits[draft as usize];
                    let mass: f32 = host_logits.iter().map(|&l| (l - top).exp()).sum();
                    if mass.recip() < p_min {
                        break;
                    }
                }
                draft
            };
            window.push(draft);
        }
        if !drafting {
            step.end_draft(stream, &mut seq.state)?;
        }
        // A window is a whole pass: the drafts past the widest are let go.
        // A chain stopped at its first link leaves a window of the token
        // alone, which the one-row pass runs.
        window.truncate(window_rows(passes, window.len()));
        let drafts = window.len() - 1;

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
        let mut kept = 0usize;
        for row in 0..window.len() {
            let chosen = if seq.greedy() {
                greedy[row]
            } else {
                Device::copy_to_host(stream, rows, row * vocab, host_logits)?;
                seq.picker.pick(host_logits, scratch)
            };
            kept = row + 1;
            seq.output.emit(eos, id, chosen, generated, stopped);
            if seq.output.finished() || window.get(row + 1) != Some(&chosen) {
                break;
            }
        }
        seq.drafted += drafts as u32;
        seq.accepted += kept as u32 - 1;
        seq.windows += 1;
        seq.tokens.extend_from_slice(&window[..kept]);

        if kept == window.len() {
            if drafting {
                let dflash = dflash.as_mut().map(|(dflash, _)| &mut **dflash);
                Self::inject(stream, model, dflash, seq, 0, kept, at)?;
            } else {
                pass.catch_up(stream, model, &mut seq.state, pass_tokens)?;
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
                    let dflash = dflash.as_mut().map(|(dflash, _)| &mut **dflash);
                    Self::inject(stream, model, dflash, seq, 0, *rows, at + done)?;
                }
                done += *rows;
            }
        }
        Ok(())
    }
}
