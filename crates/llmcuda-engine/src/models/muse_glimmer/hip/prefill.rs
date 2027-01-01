//! A piece of one prompt.

use std::sync::Arc;

use llmcuda_hip::HipStream;

use super::super::{Res, err};
use super::model::MuseModel;
use super::pass::{MusePass, Tap, prefill_spans};
use super::state::MuseState;

impl MusePass {
    /// Run `tokens` through `state` as one prefill piece; with `logits`, the
    /// last row's logits into [`Self::logits`]. Without, as for every piece
    /// of a prompt but its last, the state is left the same and the last
    /// layer is run only as far as its caches. `tap`, if given, sees the
    /// residual stream after each layer, the last among them.
    pub fn prefill(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        logits: bool,
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.prefill_with_rows(stream, model, state, tokens, &[], logits, tap)
    }

    /// [`Self::prefill`], the embeddings of the piece's rows `rows` names
    /// given in place of their tokens': an image's rows, from its tower.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_with_rows(
        &mut self,
        stream: &Arc<HipStream>,
        model: &MuseModel,
        state: &mut MuseState,
        tokens: &[u32],
        rows: &[(usize, &[f32])],
        logits: bool,
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.begin(model)?;
        let n = tokens.len();
        if n == 0 {
            return Ok(());
        }
        if n > self.width {
            return Err(err(format!(
                "a piece of {n} rows in a pass of {}",
                self.width
            )));
        }
        if state.position + n > state.max_seq {
            return Err(err(format!(
                "{} positions past a sequence of {}",
                state.position + n,
                state.max_seq
            )));
        }
        let first = state.position;
        self.table(stream, model, &[&*state])?;
        self.segments(stream, &[(0, first)])?;
        self.layers(
            stream,
            model,
            tokens,
            rows,
            1,
            prefill_spans(self.width),
            logits,
            tap,
        )?;
        state.advance(n);
        if logits {
            self.head(stream, model, n - 1, 1, n == 1)?;
        }
        Ok(())
    }
}
