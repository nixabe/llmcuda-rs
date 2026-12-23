//! Decode steps, plain and over drafted windows.

use std::sync::Arc;

use llmcuda_backend::Backend;
use llmcuda_sched::request::RequestId;
use smallvec::SmallVec;

use super::super::InklingState;
use super::super::device::viewslice::subslice;
use super::super::device::{Buffer, Device, Stream};
use super::load::Inkling2LoopRuntime;
use super::sequence::{Retained, Sequence};
use crate::drafting::{Drafter, Kept, Wanted, rows_kept};
use crate::serving::runtime::RuntimeError;

impl Inkling2LoopRuntime {
    /// Keep a leaving sequence's drafter context and the tokens it was
    /// made from, in place of the one kept before.
    pub(super) fn keep_context(&mut self, seq: Sequence) {
        let Sequence {
            dspark,
            mut prompt,
            emitted_tokens,
            ..
        } = seq;
        if let Some(context) = dspark {
            prompt.extend_from_slice(&emitted_tokens);
            prompt.truncate(context.end());
            // The one before goes first: the card may not hold three.
            self.spare_dspark = None;
            self.spare_dspark = Some((context, prompt));
        }
    }

    /// What drafting did for a sequence as it leaves, and what blocks
    /// cost a step of one sequence by then.
    pub(super) fn log_drafts(&self, id: RequestId, seq: &Sequence) {
        seq.log_drafts(id);
        if seq.drafted > 0
            && let Some(costs) = self.step_costs.first().and_then(|c| c.learned)
        {
            tracing::debug!(
                "a block of drafts costs {:.2} of a plain step and {:.2} a token",
                costs.draft,
                costs.row
            );
        }
    }

    /// Copy one row of logits to the host and let the sequence choose.
    pub(super) fn choose_from(
        stream: &Arc<Stream>,
        logits: &Buffer<f32>,
        row: usize,
        host: &mut [f32],
        scratch: &mut Vec<(f32, u32)>,
        seq: &mut Sequence,
    ) -> Result<i32, RuntimeError> {
        let vocab = host.len();
        // SAFETY: the row lies inside `logits`, which outlives the view.
        let view = unsafe { subslice(stream, logits, row * vocab, vocab) };
        Device::copy_to_host(stream, &*view, 0, host)?;
        Ok(seq.picker.pick(host, scratch))
    }

    /// Record a chosen token: an end-of-sequence token ends the request and
    /// is not emitted; anything else is, and feeds the next step.
    pub(super) fn emit(
        eos: &[i32],
        id: RequestId,
        token: i32,
        seq: &mut Sequence,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
    ) {
        if eos.contains(&token) {
            seq.emitted = seq.max_output;
            seq.next_token = None;
            stopped.push(id);
        } else {
            generated.push((id, token));
            seq.emitted += 1;
            seq.next_token = Some(token);
            if seq.dspark.is_some() {
                seq.emitted_tokens.push(token);
            }
            if let Some(spec) = seq.spec.as_mut() {
                spec.observe(token);
            }
        }
    }

    /// Draft for every sequence of the step, and whether any drafted.
    ///
    /// A draft is cut to what the sequence may still emit, to the rows left
    /// before its next retention boundary (a window may land on one, never
    /// cross it), and dropped when shorter than `draft_n_min`. Then the
    /// longest drafts give up tokens until the step's rows fit.
    pub(super) fn draft(&mut self) -> Result<bool, RuntimeError> {
        let widest = self.decode.len();
        let mut rows = self.stepping.len();
        self.step_drafting = 0.0;
        let step_costs = &mut self.step_costs[rows - 1];
        let costs = step_costs.costs();
        for (_, seq) in &mut self.stepping {
            seq.draft.clear();
            let mut room = (seq.max_output - seq.emitted).saturating_sub(1) as usize;
            room = seq.trail.before_boundary(seq.state.position(), room + 1) - 1;
            if let Some(spec) = seq.spec.as_mut() {
                spec.propose_into(&mut seq.draft);
            } else if let (Some(dspark), Some(context)) =
                (self.dspark.as_mut(), seq.dspark.as_mut())
            {
                let wanted = seq
                    .policy
                    .choose(self.draft_n_min, self.dspark_drafts, costs)
                    .min(room);
                if wanted > 0 && wanted >= self.draft_n_min {
                    // The draft reads its tokens back, so this is the
                    // drafter's whole time and not its enqueueing.
                    let started = std::time::Instant::now();
                    let block = Wanted {
                        context,
                        last: seq.next_token.expect("a stepping sequence has a token"),
                        position: seq.state.position(),
                        most: wanted,
                        drafts: &mut seq.draft,
                    };
                    let trunk = (&self.stream, &*self.model);
                    dspark.propose(trunk, &mut [block], 0.0)?;
                    let seconds = started.elapsed().as_secs_f64();
                    seq.draft_seconds += seconds;
                    self.step_drafting += seconds;
                    step_costs
                        .drafter
                        .add(seq.draft.len() as f64, 1e3 * seconds);
                    tracing::trace!(
                        "draft after position {}: {:?}",
                        seq.state.position(),
                        seq.draft
                    );
                }
            } else {
                continue;
            }
            seq.draft.truncate(room);
            if seq.draft.len() < self.draft_n_min {
                seq.draft.clear();
            }
            rows += seq.draft.len();
        }
        while rows > widest {
            let longest = self
                .stepping
                .iter_mut()
                .map(|(_, seq)| &mut seq.draft)
                .max_by_key(|draft| draft.len())
                .expect("a step has sequences");
            longest.pop();
            rows -= 1;
        }
        Ok(rows > self.stepping.len())
    }

    /// One step over `self.stepping` with at least one draft: every
    /// sequence's next token and its drafts as a window, and from each
    /// window the tokens the model itself chooses, for as long as they are
    /// the drafted ones.
    fn step_windows(
        &mut self,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
        retained: &mut Retained,
    ) -> Result<(), RuntimeError> {
        self.window_lens.clear();
        self.step_tokens.clear();
        for (_, seq) in &self.stepping {
            self.window_lens.push(1 + seq.draft.len());
            self.step_tokens
                .push(seq.next_token.expect("a stepping sequence has a token"));
            self.step_tokens.extend(&seq.draft);
        }
        let rows = self.step_tokens.len();
        let decode = &mut self.decode[rows - 1];
        {
            let mut states: SmallVec<[&mut InklingState; 8]> = self
                .stepping
                .iter_mut()
                .map(|(_, s)| &mut s.state)
                .collect();
            decode.step_windows(
                &self.stream,
                &mut states,
                &self.window_lens,
                &self.step_tokens,
            )?;
        }
        decode.logits(&self.stream)?;

        // Row j of a window is the model after the next token and j
        // drafts. Its choice is emitted; the row after it stands only if
        // that choice is the draft it was computed from.
        self.window_keep.clear();
        self.window_chosen.clear();
        let mut row = 0;
        for (_, seq) in &mut self.stepping {
            let len = 1 + seq.draft.len();
            let window = &self.step_tokens[row..row + len];
            let kept = rows_kept(window, |j| {
                let token = Self::choose_from(
                    &self.stream,
                    decode.head_logits(),
                    row + j,
                    &mut self.host_logits,
                    &mut self.scratch,
                    seq,
                )?;
                self.window_chosen.push(token);
                Ok::<_, RuntimeError>((token, self.eos.contains(&token)))
            })?;
            if let Some(spec) = seq.spec.as_mut()
                && !seq.draft.is_empty()
            {
                spec.accept(kept - 1);
            }
            seq.steps += 1;
            seq.drafted += seq.draft.len() as u32;
            seq.accepted += kept as u32 - 1;
            if seq.dspark.is_some() && !seq.draft.is_empty() {
                seq.policy.observe(seq.draft.len(), kept - 1);
            }
            self.window_keep.push(kept);
            row += len;
        }
        {
            let mut states: SmallVec<[&mut InklingState; 8]> = self
                .stepping
                .iter_mut()
                .map(|(_, s)| &mut s.state)
                .collect();
            decode.commit(&self.stream, &mut states, &self.window_keep)?;
        }
        // The rows each sequence kept are context now.
        if let (Some(dspark), Some(planes)) = (self.dspark.as_mut(), decode.features()) {
            let mut row = 0;
            for (((_, seq), kept), len) in self
                .stepping
                .iter_mut()
                .zip(&self.window_keep)
                .zip(&self.window_lens)
            {
                if let Some(context) = seq.dspark.as_mut() {
                    let run = Kept {
                        context,
                        first: row,
                        rows: *kept,
                        position: seq.state.position() - kept,
                    };
                    let trunk = (&self.stream, &*self.model);
                    dspark.keep(trunk, (planes, rows), &mut [run])?;
                }
                row += len;
            }
        }
        let mut at = 0;
        for ((id, seq), kept) in self.stepping.iter_mut().zip(&self.window_keep) {
            let chosen = &self.window_chosen[at..at + kept];
            at += kept;
            let last = *chosen.last().expect("a window keeps a row");
            if seq.trail.due(seq.state.position()) {
                let next = (!seq.picker.samples()).then_some(last);
                let with = (&self.stream, &*self.model);
                let taken = seq.trail.take(&seq.state, with, &self.arena, next)?;
                retained.extend(taken.map(|snapshot| (*id, snapshot)));
            }
            for token in chosen {
                Self::emit(&self.eos, *id, *token, seq, generated, stopped);
            }
        }
        Ok(())
    }

    /// One decode step over `self.stepping`, and a token chosen for each.
    pub(super) fn step_decodes(
        &mut self,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
        retained: &mut Retained,
    ) -> Result<(), RuntimeError> {
        let width = self.stepping.len();
        if width == 0 {
            return Ok(());
        }
        if width > self.decode.len() {
            return Err(RuntimeError::BatchTooWide {
                requested: width,
                maximum: self.decode.len(),
            });
        }
        // The step's time but the drafter's, for the costs of the next
        // blocks; a step that took a snapshot also copied it out, which is
        // not what a block costs.
        let started = std::time::Instant::now();
        let snapshots = retained.len();
        let rows = if self.draft()? {
            self.step_windows(generated, stopped, retained)?;
            self.window_lens.iter().sum()
        } else {
            self.step_plain(generated, stopped, retained)?;
            width
        };
        if self.dspark.is_some() && retained.len() == snapshots {
            let seconds = started.elapsed().as_secs_f64() - self.step_drafting;
            self.step_costs[width - 1]
                .model
                .add((rows - width) as f64, 1e3 * seconds);
        }
        Ok(())
    }

    /// [`Self::step_decodes`]' step when no sequence drafted: a row each.
    fn step_plain(
        &mut self,
        generated: &mut SmallVec<[(RequestId, i32); 16]>,
        stopped: &mut SmallVec<[RequestId; 3]>,
        retained: &mut Retained,
    ) -> Result<(), RuntimeError> {
        let width = self.stepping.len();
        let decode = &mut self.decode[width - 1];
        {
            let mut states: SmallVec<[&mut InklingState; 8]> = self
                .stepping
                .iter_mut()
                .map(|(_, s)| &mut s.state)
                .collect();
            decode.step(&self.stream, &mut states, &self.step_tokens)?;
        }
        if let (Some(dspark), Some(planes)) = (self.dspark.as_mut(), decode.features()) {
            for (row, (_, seq)) in self.stepping.iter_mut().enumerate() {
                if let Some(context) = seq.dspark.as_mut() {
                    let run = Kept {
                        context,
                        first: row,
                        rows: 1,
                        position: seq.state.position() - 1,
                    };
                    let trunk = (&self.stream, &*self.model);
                    dspark.keep(trunk, (planes, width), &mut [run])?;
                }
            }
        }
        decode.logits(&self.stream)?;
        for (row, (id, seq)) in self.stepping.iter_mut().enumerate() {
            seq.steps += 1;
            let token = Self::choose_from(
                &self.stream,
                decode.head_logits(),
                row,
                &mut self.host_logits,
                &mut self.scratch,
                seq,
            )?;
            // The token just chosen is what follows the prefix the state
            // now holds.
            if seq.trail.due(seq.state.position()) {
                let next = (!seq.picker.samples()).then_some(token);
                let with = (&self.stream, &*self.model);
                let taken = seq.trail.take(&seq.state, with, &self.arena, next)?;
                retained.extend(taken.map(|snapshot| (*id, snapshot)));
            }
            Self::emit(&self.eos, *id, token, seq, generated, stopped);
        }
        Ok(())
    }
}
