//! A narrow pass whose rows are drafts, of one sequence or of several: its
//! logits a row each, and going back to the last of them that stands.
//!
//! Attention rows past a sequence's position are written over before they
//! are read. A recurrent layer has the one state, so such a pass leaves a
//! copy of it after every row but the last, and going back is copying one
//! into place.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::nemo::{DeltaKept, GEMV_MAX_ROWS, SURE_PART, SurePart, surest};
use smallvec::SmallVec;

use super::layer::Turn;
use super::model::NemoModel;
use super::pass::{NemoPass, Wanted};
use super::state::{NemoCheckpoint, NemoState};
use super::weights::is_narrow;
use super::{Res, err};
use crate::drafting::together::Pace;

/// Rows of a pass that may be taken back, of all its sequences together.
pub(super) const DRAFTED: usize = 3;
/// Sequences the MTP block drafts for in one pass.
pub(super) const DRAFTED_TOGETHER: usize = Pace::MOST;

/// What a pass has for drafts beside its scratch.
pub(super) struct DraftParts {
    /// The recurrent layers' states after each row but a sequence's last,
    /// `[DRAFTED][..]` in the order of a checkpoint.
    kept: CudaSlice<f32>,
    /// Rows of each of the last pass's sequences.
    each: SmallVec<[usize; GEMV_MAX_ROWS]>,
    /// What the drafter's choice is read from, on the card and here.
    sure: CudaSlice<u32>,
    parts: Vec<u32>,
}

impl DraftParts {
    /// A pass begins over so many rows of `each` of its sequences.
    pub(super) fn begin(&mut self, each: impl Iterator<Item = usize>) {
        self.each.clear();
        self.each.extend(each);
    }

    /// Where the layer whose floats start at `at` of a checkpoint leaves
    /// its states.
    pub(super) fn kept_at(&mut self, at: usize) -> DeltaKept<'_> {
        DeltaKept {
            apart: self.kept.len() / DRAFTED,
            floats: &mut self.kept,
            at,
        }
    }
}

impl NemoPass {
    /// Rows of a [`Self::verify`] that may be taken back, of all its
    /// sequences together.
    pub const DRAFTED: usize = DRAFTED;

    /// This pass, for drafting and verifying too.
    pub fn with_drafts(mut self, stream: &Arc<CudaStream>, model: &NemoModel) -> Res<Self> {
        let floats = DRAFTED * NemoCheckpoint::floats(model);
        let sure = DRAFTED_TOGETHER * 4 * model.vocab().div_ceil(SURE_PART);
        self.drafts = Some(DraftParts {
            kept: Cuda::alloc_zeros::<f32>(stream, floats).map_err(err)?,
            each: SmallVec::new(),
            sure: Cuda::alloc_zeros::<u32>(stream, sure).map_err(err)?,
            parts: vec![0; sure],
        });
        Ok(self)
    }

    /// Bytes on the card that takes, for a sequence with so many floats of
    /// recurrent states.
    pub(in crate::models::nemochonk) const fn drafts_bytes(states: usize) -> usize {
        4 * DRAFTED * states
    }

    /// [`Self::run`] of a token and at most [`Self::DRAFTED`] behind it with
    /// every row's logits, of which any but the first may be taken back by
    /// [`Self::stand`].
    pub fn verify(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        state: &mut NemoState,
        tokens: &[u32],
    ) -> Res<()> {
        self.verify_together(stream, model, &mut [state], &[tokens.len()], tokens)
    }

    /// [`Self::verify`] of rows of several sequences, `rows` of them each,
    /// one's after another's in `tokens`: the first of each stands.
    pub fn verify_together(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        states: &mut [&mut NemoState],
        rows: &[usize],
        tokens: &[u32],
    ) -> Res<()> {
        let few = is_narrow(tokens.len()) && tokens.len() <= rows.len() + DRAFTED;
        if self.drafts.is_none() || !few || states.len() != rows.len() {
            return Err(err("a pass that keeps no rows' states"));
        }
        let turns = states.iter_mut().zip(rows);
        let turns = turns.map(|(state, &rows)| Turn { state, rows });
        let mut turns: SmallVec<[Turn<'_>; GEMV_MAX_ROWS]> = turns.collect();
        let wanted = Wanted::Rows(tokens.len());
        self.advance(
            stream,
            model,
            &mut turns,
            tokens,
            &[],
            wanted,
            None,
            true,
            None,
        )
    }

    /// Of the `rows` rows of the last pass that are `state`'s, from its row
    /// `from` on, only the first `stand` do. The pass was a
    /// [`Self::verify`], or one of several sequences.
    pub fn stand(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut NemoState,
        from: usize,
        rows: usize,
        stand: usize,
    ) -> Res<()> {
        let parts = self.drafts.as_ref().filter(|_| (1..=rows).contains(&stand));
        let Some(parts) = parts else {
            return Err(err(format!("{stand} of {rows} rows to stand")));
        };
        if stand == rows {
            return Ok(());
        }
        // Of each sequence before this one there is a row less.
        let mut end = 0;
        let ends = parts.each.iter().map(|rows| {
            end += rows;
            end
        });
        let before = ends.take_while(|&end| end <= from).count();
        let at = (from - before + stand - 1) * (parts.kept.len() / DRAFTED);
        let position = state.position - rows + stand;
        state.go_back_to(stream, &parts.kept, at, position)
    }

    /// The likeliest token of each of the first `rows` rows of logits, at
    /// most [`DRAFTED_TOGETHER`], and how likely.
    pub(super) fn surest(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        rows: usize,
    ) -> Res<SmallVec<[(u32, f32); DRAFTED_TOGETHER]>> {
        let logits = self.scratch.get(stream, &self.parts.logits);
        let parts = self
            .drafts
            .as_mut()
            .ok_or_else(|| err("a pass without drafts"))?;
        let k = &model.nemo_kernels;
        k.sure(stream, &logits, &mut parts.sure, rows, model.vocab())?;
        let each = parts.parts.len() / DRAFTED_TOGETHER;
        let host = &mut parts.parts[..rows * each];
        Cuda::copy_to_host(stream, &parts.sure, 0, host).map_err(err)?;
        let of = |row: &[u32]| {
            let of: &[SurePart] = row.as_chunks().0;
            surest(of)
        };
        Ok(host.chunks(each).map(of).collect())
    }
}
