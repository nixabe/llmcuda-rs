//! A prompt through the passes `qwen4exp`'s serving runtime would hold and
//! the pieces it would cut it into.

use std::error::Error;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_engine::models::qwen4exp::cuda::{
    MIN_PARTIAL_ROWS, Qwen4Model, Qwen4Pass, Qwen4State, next_piece,
};

/// A wide pass that runs any piece of [`MIN_PARTIAL_ROWS`] rows or more, and
/// under that a pass at every power of two.
pub struct PromptPasses {
    /// The widest first.
    passes: Vec<Qwen4Pass>,
    /// The one that ran the last piece.
    last: usize,
}

impl PromptPasses {
    /// For sequences of up to `max_seq` positions, in pieces of up to
    /// `width`.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        width: usize,
        max_seq: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let narrow = (0..MIN_PARTIAL_ROWS.ilog2()).rev().map(|n| 1 << n);
        let mut passes = Vec::new();
        for rows in [width].into_iter().chain(narrow.filter(|&n| n < width)) {
            let mut pass = Qwen4Pass::new(ctx, stream, model, rows)?;
            pass.reserve(stream, model, max_seq)?;
            passes.push(pass);
        }
        Ok(Self { passes, last: 0 })
    }

    /// The pass of `width` rows.
    pub fn widest(&mut self) -> &mut Qwen4Pass {
        &mut self.passes[0]
    }

    /// Run `state` to `depth`, `tokens` giving so many of its tokens from a
    /// position on, and return how many that was. The logits of `depth`'s
    /// last position are left ([`Self::greedy`]), and with `every_head`
    /// those of each piece made on the way.
    pub fn reach(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &Qwen4Model,
        state: &mut Qwen4State,
        depth: usize,
        every_head: bool,
        tokens: impl Fn(usize, usize) -> Vec<u32>,
    ) -> Result<usize, Box<dyn Error>> {
        let from = state.position();
        while state.position() < depth {
            let at = state.position();
            let rows = next_piece(depth - at, self.passes[0].tokens());
            let pass = self.passes.iter().position(|pass| pass.takes(rows));
            self.last = pass.ok_or_else(|| format!("no pass runs {rows} rows"))?;
            let asked = every_head || at + rows == depth;
            let piece = tokens(at, rows);
            self.passes[self.last].run_piece(stream, model, state, &piece, asked)?;
        }
        Ok(state.position().saturating_sub(from))
    }

    /// The likeliest token after what [`Self::reach`] last ran.
    #[allow(dead_code)]
    pub fn greedy(&mut self, stream: &Arc<CudaStream>) -> Result<i32, Box<dyn Error>> {
        Ok(self.passes[self.last].greedy(stream)?)
    }
}
