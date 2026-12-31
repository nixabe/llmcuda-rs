//! A pass over the next token of each of several sequences.
//!
//! The weights are read once for all of them. A row reads and writes its own
//! sequence's caches and states alone, and no product's row depends on the
//! ones beside it, so each has the bits of a pass of its own.

use std::sync::Arc;

use cudarc::driver::CudaStream;
use llmcuda_cuda::kernels::nemo::GEMV_MAX_ROWS;
use smallvec::SmallVec;

use super::layer::Turn;
use super::model::NemoModel;
use super::pass::{NemoPass, Wanted};
use super::state::NemoState;
use super::{Res, err};

impl NemoPass {
    /// The most sequences of a [`Self::run_together`].
    pub const TOGETHER: usize = GEMV_MAX_ROWS;

    /// Run the next token of each of `states`, at most [`Self::TOGETHER`],
    /// and leave their logits, a row each in the same order.
    pub fn run_together(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        states: &mut [&mut NemoState],
        tokens: &[u32],
    ) -> Res<()> {
        let rows = tokens.len();
        if states.len() != rows || rows > Self::TOGETHER {
            return Err(err(format!(
                "{rows} tokens for {} sequences together",
                states.len()
            )));
        }
        let turns = states.iter_mut().map(|state| Turn { state, rows: 1 });
        let mut turns: SmallVec<[Turn<'_>; GEMV_MAX_ROWS]> = turns.collect();
        self.advance(
            stream,
            model,
            &mut turns,
            tokens,
            &[],
            Wanted::Rows(rows),
            None,
            false,
            None,
        )
    }
}
