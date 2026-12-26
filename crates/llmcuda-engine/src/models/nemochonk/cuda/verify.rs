//! A narrow pass whose rows are drafts: its logits a row each, and going
//! back to the last of them that stands.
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

use super::model::NemoModel;
use super::pass::{NemoPass, Turn};
use super::state::{NemoCheckpoint, NemoState};
use super::weights::is_narrow;
use super::{Res, err};

/// Rows of a pass that may be taken back.
const DRAFTED: usize = GEMV_MAX_ROWS - 1;

/// What a pass has for drafts beside its scratch.
pub(super) struct DraftParts {
    /// The recurrent layers' states after each row but the last,
    /// `[DRAFTED][..]` in the order of a checkpoint.
    kept: CudaSlice<f32>,
    /// What the drafter's choice is read from, on the card and here.
    sure: CudaSlice<u32>,
    parts: Vec<u32>,
}

impl DraftParts {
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
    /// This pass, for drafting and verifying too.
    pub fn with_drafts(mut self, stream: &Arc<CudaStream>, model: &NemoModel) -> Res<Self> {
        let floats = DRAFTED * NemoCheckpoint::floats(model);
        let sure = 4 * model.vocab().div_ceil(SURE_PART);
        self.drafts = Some(DraftParts {
            kept: Cuda::alloc_zeros::<f32>(stream, floats).map_err(err)?,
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

    /// [`Self::run`] of at most [`GEMV_MAX_ROWS`] tokens with every row's
    /// logits, of which any but the first may be taken back by
    /// [`Self::stand`].
    pub fn verify(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        state: &mut NemoState,
        tokens: &[u32],
    ) -> Res<()> {
        if self.drafts.is_none() || !is_narrow(tokens.len()) {
            return Err(err("a pass that keeps no rows' states"));
        }
        let rows = tokens.len();
        let turns = &mut [Turn { state, rows }];
        self.advance(stream, model, turns, tokens, &[], rows, None, true)
    }

    /// Of the `rows` of the last pass, a [`Self::verify`] of `state`, only
    /// the first `stand` do.
    pub fn stand(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut NemoState,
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
        let at = (stand - 1) * (parts.kept.len() / DRAFTED);
        let position = state.position - rows + stand;
        state.go_back_to(stream, &parts.kept, at, position)
    }

    /// The likeliest token of the first row of logits, and how likely.
    pub(super) fn surest(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
    ) -> Res<(u32, f32)> {
        let logits = self.scratch.get(stream, &self.parts.logits);
        let parts = self
            .drafts
            .as_mut()
            .ok_or_else(|| err("a pass without drafts"))?;
        let k = &model.nemo_kernels;
        k.sure(stream, &logits, &mut parts.sure, 1, model.vocab())?;
        Cuda::copy_to_host(stream, &parts.sure, 0, &mut parts.parts).map_err(err)?;
        let of: &[SurePart] = parts.parts.as_chunks().0;
        Ok(surest(of))
    }
}
