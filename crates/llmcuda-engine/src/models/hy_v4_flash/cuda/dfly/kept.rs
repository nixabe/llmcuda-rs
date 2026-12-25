//! What the host knows of the rows the drafters kept.

use llmcuda_cuda::kernels::hy4_dfly::{BLOCK, Drafted};
use llmcuda_model::DflyConfig;
use smallvec::SmallVec;

use super::super::Res;
use super::super::found::Found;
use super::super::state::HyState;

/// Drafting, from the side of the thread that asks for it.
pub(in super::super) struct Drafting {
    /// Whose rows the last pass ended with, and at which positions, in the
    /// order the cards keep them.
    rows: SmallVec<[(u64, usize); BLOCK]>,
    /// Where each card sends what it drafted.
    pub found: Vec<Found>,
    most: usize,
}

impl Drafting {
    pub fn new(found: Vec<Found>, config: &DflyConfig) -> Self {
        Self {
            rows: SmallVec::new(),
            found,
            most: config.max_draft_tokens() as usize,
        }
    }

    /// Most tokens a draft has.
    pub fn most(&self) -> usize {
        self.most
    }

    /// Note the pass of `sequences`, each one's tokens and its state before
    /// them.
    pub fn keep(&mut self, sequences: &[(&[i32], &mut HyState)]) {
        self.rows.clear();
        let last = sequences.iter().rev().flat_map(|(tokens, state)| {
            let rows = state.position()..tokens.len();
            rows.rev().map(|at| (state.id, at))
        });
        self.rows.extend(last.take(BLOCK));
        self.rows.reverse();
    }

    /// Which kept row is `state`'s last.
    ///
    /// The last pass is the last to have written any state, so a row of it
    /// before a state's end is that state's still, wherever the state was
    /// taken back to since.
    pub fn row_of(&self, state: &HyState) -> Option<usize> {
        let last = state.position().checked_sub(1)?;
        self.rows.iter().position(|&row| row == (state.id, last))
    }

    /// Wait for the last draft.
    pub fn read(&self, out: &mut [Drafted]) -> Res<()> {
        // The head is on the last card, if not on every one.
        let found = self.found.last().expect("a model has a card");
        found.wait()?;
        found.drafted(out)
    }
}
