//! Decode steps, plain and over drafted windows.

use llmcuda_backend::Backend;
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::device::{Buffer, Device};
use super::super::dflash2::{DraftBlock, Injection};
use super::super::{MAX_BATCHED_DECODES, MAX_VERIFY_ROWS, MuseError, MuseState};
use super::load::MuseGlimmerRuntime;
use super::sequence::Sequence;
use crate::sampling::picker::{Generated, Stopped};
use crate::serving::runtime::RuntimeError;

impl MuseGlimmerRuntime {
    /// One decode step for a group of at most [`MAX_BATCHED_DECODES`]
    /// sequences.
    pub(super) fn step_group(
        &mut self,
        group: &[(RequestId, i32)],
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        // The sequences leave the table for the step, so that each can be
        // borrowed beside the others, and return to it after.
        let mut taken: SmallVec<[(RequestId, Sequence); 8]> = group
            .iter()
            .map(|(id, _)| {
                (
                    *id,
                    self.sequences.remove(id).expect("looked up by the caller"),
                )
            })
            .collect();
        self.pass_tokens.clear();
        self.pass_tokens
            .extend(group.iter().map(|&(_, t)| t as u32));
        let mut at = [0usize; MAX_BATCHED_DECODES];
        for ((_, seq), at) in taken.iter().zip(&mut at) {
            *at = seq.state.position();
        }
        let ran = {
            let mut states: SmallVec<[&mut MuseState; 8]> =
                taken.iter_mut().map(|(_, seq)| &mut seq.state).collect();
            let (stream, model) = (&self.stream, &self.model);
            match self.dflash.as_mut() {
                // Each row's taps keep its sequence's drafter context going,
                // for when it next decodes alone.
                Some(dflash) => {
                    let rows = group.len();
                    let mut tap = |layer: usize, h: &Buffer<f32>| {
                        dflash.tap(stream, model, layer, h, 0, rows)
                    };
                    self.pass.decode_tapped(
                        stream,
                        model,
                        &mut states,
                        &self.pass_tokens,
                        Some(&mut tap),
                    )
                }
                None => self
                    .pass
                    .decode(stream, model, &mut states, &self.pass_tokens),
            }
        };
        let mut outcome: Result<(), RuntimeError> = ran.map_err(RuntimeError::from);
        if outcome.is_ok()
            && let Some(dflash) = self.dflash.as_mut()
        {
            let mut runs: SmallVec<[Injection<'_>; MAX_BATCHED_DECODES]> = SmallVec::new();
            for (row, (_, seq)) in taken.iter_mut().enumerate() {
                if let Some(ctx) = seq.dflash.as_mut() {
                    if ctx.end() != at[row] {
                        ctx.restart(at[row]);
                    }
                    runs.push(Injection {
                        ctx,
                        first: row,
                        rows: 1,
                        pos: at[row],
                    });
                }
            }
            if let Err(e) = dflash.inject_many(&self.stream, &self.model, &mut runs) {
                outcome = Err(e.into());
            }
        }
        let mut greedy: SmallVec<[i32; 8]> = SmallVec::new();
        if outcome.is_ok() && taken.iter().any(|(_, seq)| seq.picker.greedy()) {
            match self.pass.greedy(&self.stream, &self.model, taken.len()) {
                Ok(ids) => greedy.extend_from_slice(ids),
                Err(e) => outcome = Err(e.into()),
            }
        }
        if outcome.is_ok() {
            let vocab = self.host_logits.len();
            for (row, ((id, seq), &(_, token))) in taken.iter_mut().zip(group).enumerate() {
                let chosen = if seq.picker.greedy() {
                    greedy[row]
                } else {
                    if let Err(e) = Device::copy_to_host(
                        &self.stream,
                        self.pass.logits(),
                        row * vocab,
                        &mut self.host_logits,
                    ) {
                        outcome = Err(e.into());
                        break;
                    }
                    seq.picker.pick(&mut self.host_logits, &mut self.scratch)
                };
                seq.tokens.push(token);
                if let Err(e) =
                    Self::checkpoint(&self.stream, &self.model, &mut self.residents, seq)
                {
                    outcome = Err(e);
                    break;
                }
                seq.output.emit(&self.eos, *id, chosen, generated, stopped);
            }
        }
        for (id, seq) in taken {
            self.sequences.insert(id, seq);
        }
        outcome
    }

    /// How many tokens are drafted for `seq` this step: as many as asked
    /// for, short of the request's last token, of the next retention
    /// boundary (a pass never crosses one) and of the sequence's end. None
    /// when its drafter's context does not reach its position, or when
    /// fewer than are worth a verify pass.
    fn draft_room(&self, seq: &Sequence) -> usize {
        let at = seq.state.position();
        if !seq.dflash.as_ref().is_some_and(|c| c.reaches(at)) {
            return 0;
        }
        let mut room = self
            .dflash_drafts
            .min(seq.output.left().saturating_sub(1))
            .min(seq.state.max_seq().saturating_sub(at + 1));
        room = self.residents.before_boundary(at, room + 1) - 1;
        if room < self.draft_n_min { 0 } else { room }
    }

    /// One decode step of a sequence with a drafter: its token and the
    /// block drafted after it as one verify pass, the rows kept for as long
    /// as each row's choice is the draft the next row was fed, and the kept
    /// rows given to the drafter's context. With nothing drafted the pass
    /// is the token's alone, which is still tapped.
    pub(super) fn step_drafted(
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
        let drafts = self.draft_room(seq);
        let at = seq.state.position();
        let dflash = self
            .dflash
            .as_mut()
            .expect("a sequence with a context has a drafter");
        let context = seq
            .dflash
            .as_mut()
            .expect("a drafted sequence has a context");
        self.draft_tokens.clear();
        if drafts > 0 {
            dflash.draft(
                &self.stream,
                &self.model,
                context,
                token,
                drafts,
                at,
                self.draft_p_min,
                &mut self.draft_tokens,
            )?;
        }
        let mut window: SmallVec<[i32; MAX_BATCHED_DECODES]> = SmallVec::new();
        window.push(token);
        window.extend(
            self.draft_tokens
                .iter()
                .copied()
                .take(MAX_BATCHED_DECODES - 1),
        );
        let rows = window.len();
        self.pass_tokens.clear();
        self.pass_tokens.extend(window.iter().map(|&t| t as u32));
        {
            let (stream, model) = (&self.stream, &self.model);
            let mut tap =
                |layer: usize, h: &Buffer<f32>| dflash.tap(stream, model, layer, h, 0, rows);
            self.pass.verify(
                stream,
                model,
                &mut seq.state,
                &self.pass_tokens,
                Some(&mut tap),
            )?;
        }
        // A greedy sequence's choices are made on the device, every row's
        // in one launch; a sampled or constrained one has each row copied
        // to the host.
        let mut greedy: SmallVec<[i32; MAX_BATCHED_DECODES]> = SmallVec::new();
        if seq.picker.greedy() {
            greedy.extend_from_slice(self.pass.greedy(&self.stream, &self.model, rows)?);
        }
        let vocab = self.host_logits.len();
        let mut kept = 0usize;
        for row in 0..rows {
            let chosen = if seq.picker.greedy() {
                greedy[row]
            } else {
                Device::copy_to_host(
                    &self.stream,
                    self.pass.logits(),
                    row * vocab,
                    &mut self.host_logits,
                )?;
                seq.picker.pick(&mut self.host_logits, &mut self.scratch)
            };
            kept = row + 1;
            seq.output.emit(&self.eos, id, chosen, generated, stopped);
            if seq.output.finished() || window.get(row + 1) != Some(&chosen) {
                break;
            }
        }
        seq.tokens.extend_from_slice(&window[..kept]);
        if kept < rows && !seq.state.rewind_in_place(&self.model, at + kept) {
            return Err(MuseError("a verify pass wider than the rings' slack".into()).into());
        }
        seq.drafted += (rows - 1) as u32;
        seq.accepted += (kept - 1) as u32;
        seq.windows += u32::from(rows > 1);
        // The kept rows' taps become the drafter's context there. Context
        // that does not reach the window starts over at it.
        let context = seq
            .dflash
            .as_mut()
            .expect("a drafted sequence has a context");
        if context.end() != at {
            context.restart(at);
        }
        dflash.inject(&self.stream, &self.model, context, kept, at)?;
        Self::checkpoint(&self.stream, &self.model, &mut self.residents, seq)
    }

    /// One step of sequences that all draft (`--spec-dflash-batched`):
    /// their blocks in one drafter pass, then every sequence's token and
    /// drafts in one verify pass on the tensor cores, each sequence's rows
    /// kept for as long as each row's choice is the draft the next was fed.
    pub(super) fn step_batched(
        &mut self,
        group: &[(RequestId, i32)],
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        let mut taken: SmallVec<[(RequestId, Sequence); 8]> = group
            .iter()
            .map(|(id, _)| {
                (
                    *id,
                    self.sequences.remove(id).expect("looked up by the caller"),
                )
            })
            .collect();
        let outcome = self.verify_batched(group, &mut taken, generated, stopped);
        for (id, seq) in taken {
            self.sequences.insert(id, seq);
        }
        outcome
    }

    fn verify_batched(
        &mut self,
        group: &[(RequestId, i32)],
        taken: &mut [(RequestId, Sequence)],
        generated: &mut Generated,
        stopped: &mut Stopped,
    ) -> Result<(), RuntimeError> {
        let m = group.len();
        // Each sequence's drafts, within an even share of the rows of the
        // verify pass and of the drafter's block, both of which hold them
        // all.
        let block = self
            .dflash
            .as_ref()
            .map_or(0, |dflash| dflash.max_drafts() + 1);
        let share = (MAX_VERIFY_ROWS.min(block) / m).saturating_sub(1);
        let mut rooms = [0usize; MAX_BATCHED_DECODES];
        let mut at = [0usize; MAX_BATCHED_DECODES];
        for (i, (_, seq)) in taken.iter().enumerate() {
            rooms[i] = self.draft_room(seq).min(share);
            at[i] = seq.state.position();
        }
        let dflash = self
            .dflash
            .as_mut()
            .expect("batched drafting has a drafter");
        {
            let mut blocks: SmallVec<[DraftBlock<'_>; MAX_BATCHED_DECODES]> = taken
                .iter_mut()
                .zip(group)
                .enumerate()
                .map(|(i, ((_, seq), &(_, token)))| DraftBlock {
                    ctx: seq
                        .dflash
                        .as_mut()
                        .expect("a drafted sequence has a context"),
                    id_last: token,
                    position: at[i],
                    n_draft: rooms[i],
                })
                .collect();
            dflash.draft_many(
                &self.stream,
                &self.model,
                &mut blocks,
                self.draft_p_min,
                &mut self.draft_outs[..m],
            )?;
        }
        // One verify pass: each sequence's token and its drafts.
        let mut windows: SmallVec<[i32; MAX_VERIFY_ROWS]> = SmallVec::new();
        let mut counts = [0usize; MAX_BATCHED_DECODES];
        for (i, &(_, token)) in group.iter().enumerate() {
            windows.push(token);
            let drafts = &self.draft_outs[i][..self.draft_outs[i].len().min(rooms[i])];
            windows.extend_from_slice(drafts);
            counts[i] = 1 + drafts.len();
        }
        let rows = windows.len();
        self.pass_tokens.clear();
        self.pass_tokens.extend(windows.iter().map(|&t| t as u32));
        {
            let (stream, model) = (&self.stream, &self.model);
            let mut tap =
                |layer: usize, h: &Buffer<f32>| dflash.tap(stream, model, layer, h, 0, rows);
            let mut states: SmallVec<[&mut MuseState; MAX_BATCHED_DECODES]> =
                taken.iter_mut().map(|(_, seq)| &mut seq.state).collect();
            self.pass.verify_many(
                stream,
                model,
                &mut states,
                &self.pass_tokens,
                &counts[..m],
                Some(&mut tap),
            )?;
        }
        let mut greedy: SmallVec<[i32; MAX_VERIFY_ROWS]> = SmallVec::new();
        if taken.iter().any(|(_, seq)| seq.picker.greedy()) {
            greedy.extend_from_slice(self.pass.greedy(&self.stream, &self.model, rows)?);
        }
        let vocab = self.host_logits.len();
        let mut kept = [0usize; MAX_BATCHED_DECODES];
        let mut first = 0;
        for (i, (id, seq)) in taken.iter_mut().enumerate() {
            let window = &windows[first..first + counts[i]];
            for row in 0..counts[i] {
                let chosen = if seq.picker.greedy() {
                    greedy[first + row]
                } else {
                    Device::copy_to_host(
                        &self.stream,
                        self.pass.logits(),
                        (first + row) * vocab,
                        &mut self.host_logits,
                    )?;
                    seq.picker.pick(&mut self.host_logits, &mut self.scratch)
                };
                kept[i] = row + 1;
                seq.output.emit(&self.eos, *id, chosen, generated, stopped);
                if seq.output.finished() || window.get(row + 1) != Some(&chosen) {
                    break;
                }
            }
            seq.tokens.extend_from_slice(&window[..kept[i]]);
            if kept[i] < counts[i] && !seq.state.rewind_in_place(&self.model, at[i] + kept[i]) {
                return Err(MuseError("a verify pass wider than the rings' slack".into()).into());
            }
            seq.drafted += (counts[i] - 1) as u32;
            seq.accepted += (kept[i] - 1) as u32;
            seq.windows += u32::from(counts[i] > 1);
            first += counts[i];
        }
        // Each sequence's kept rows become its drafter's context.
        {
            let mut runs: SmallVec<[Injection<'_>; MAX_BATCHED_DECODES]> = SmallVec::new();
            let mut first = 0;
            for (i, (_, seq)) in taken.iter_mut().enumerate() {
                let ctx = seq
                    .dflash
                    .as_mut()
                    .expect("a drafted sequence has a context");
                if ctx.end() != at[i] {
                    ctx.restart(at[i]);
                }
                runs.push(Injection {
                    ctx,
                    first,
                    rows: kept[i],
                    pos: at[i],
                });
                first += counts[i];
            }
            dflash.inject_many(&self.stream, &self.model, &mut runs)?;
        }
        for (_, seq) in taken.iter_mut() {
            Self::checkpoint(&self.stream, &self.model, &mut self.residents, seq)?;
        }
        Ok(())
    }
}
