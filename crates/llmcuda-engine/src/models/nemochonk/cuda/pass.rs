//! A pass over consecutive positions of one sequence, or a narrow one over a
//! few of each of several.

use core::cell::Cell;
use core::ops::Deref;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::nemo::{GEMV_MAX_ROWS, LastProduct, Made};
use smallvec::{SmallVec, smallvec};

use super::ends::Ends;
use super::experts::ExpertPass;
use super::joint::Joint;
use super::layer::{Run, Share, Turn};
use super::mixer::MixerPass;
use super::model::NemoModel;
use super::plan::Kept;
use super::scratch::Scratch;
use super::share::Aid;
use super::state::NemoState;
use super::verify::DraftParts;
use super::weights::{Input, Products};
use super::{NemoError, Res, err};
use crate::device::cuda::beside::Beside;
use crate::device::cuda::library::LibraryGemm;

/// What a pass shows of itself as it runs: a node's name, its layer, and
/// its rows. `l_out` is the three streams after a layer, `[rows][3]
/// [hidden]`; `read` what its mixer reads out, before the output
/// projection.
pub type Tap<'a> = &'a mut dyn FnMut(&str, usize, &CudaSlice<f32>) -> Result<(), NemoError>;

/// Rows that take the place of a pass's tokens' embeddings from row `at` on,
/// `[..][hidden]`: an image's.
#[derive(Debug, Clone, Copy)]
pub(in crate::models::nemochonk) struct Given<'a> {
    pub(in crate::models::nemochonk) at: usize,
    pub(in crate::models::nemochonk) rows: &'a [f32],
}

/// A token for each row of a narrow pass.
pub type Chosen = SmallVec<[i32; GEMV_MAX_ROWS]>;

/// What is wanted of a pass's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Wanted {
    /// What the ones after them read of them: the caches and the states.
    Cache,
    /// The head's input of each too, and the logits of the last so many.
    Rows(usize),
}

impl Wanted {
    pub(super) const fn logits(self) -> usize {
        match self {
            Self::Cache => 0,
            Self::Rows(logits) => logits,
        }
    }
}

/// The memory of passes of up to a width, and the last one's results.
pub struct NemoPass {
    pub(super) width: usize,
    pub(super) scratch: Scratch,
    pub(super) parts: Kept,
    pub(super) mixer: MixerPass,
    pub(super) experts: ExpertPass,
    /// The feed-forward block's activations.
    pub(super) inner: Input,
    /// What the block about to run reads.
    pub(super) x: Input,
    /// What the layer's routed experts read.
    pub(super) routed: Input,
    /// The head's input.
    pub(super) last: Input,
    /// For passes wide enough for it.
    pub(super) library: Option<LibraryGemm>,
    /// Those of the last pass's tokens, `[rows][hidden]`.
    pub(super) embeddings: Vec<f32>,
    pub(super) hidden: usize,
    /// For a pass that goes on over another card's layers.
    pub(super) ends: Ends,
    /// The other card, where two have half of every layer each.
    pub(super) joint: Option<Joint>,
    /// Where the shared expert of a narrow pass runs, beside the routed ones.
    pub(super) beside: Arc<Beside>,
    /// For a pass that drafts and verifies.
    pub(super) drafts: Option<DraftParts>,
    /// A narrow pass's last product of a block, which the step that takes it
    /// launches, and what the routed experts make meanwhile.
    pub(super) later: Cell<Option<LastProduct>>,
    pub(super) made: Option<Made>,
    /// Rows of logits written by the last pass (zero before any pass or after
    /// one that did not run the head or reused the scratch).
    pub(super) logits_rows: Cell<usize>,
}

impl NemoPass {
    /// Rows of the widest pass.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The memory a pass works in. Between passes it is anyone's, and what
    /// the last one left there, its logits among it, is gone then.
    pub(super) fn scratch(&self) -> &Scratch {
        self.logits_rows.set(0);
        &self.scratch
    }

    /// Run `tokens` at `state`'s next positions, and leave the logits of
    /// the last `logits` of them, at most [`GEMV_MAX_ROWS`].
    pub fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        state: &mut NemoState,
        tokens: &[u32],
        logits: usize,
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        self.run_given(stream, model, state, tokens, &[], logits, tap)
    }

    /// [`Self::run`] with some rows' embeddings `given`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_given(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        state: &mut NemoState,
        tokens: &[u32],
        given: &[Given<'_>],
        logits: usize,
        tap: Option<Tap<'_>>,
    ) -> Res<()> {
        let rows = tokens.len();
        let turns = &mut [Turn { state, rows }];
        let wanted = Wanted::Rows(logits);
        self.advance(
            stream, model, turns, tokens, given, wanted, tap, false, None,
        )
    }

    /// Run `tokens`, those of `turns` one's after another's, each at its
    /// sequence's next positions, over the layers of `model`. Of tokens whose
    /// rows come from the card before only the number matters. With an `aid`
    /// another card does some of a narrow pass.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        turns: &mut [Turn<'_>],
        tokens: &[u32],
        given: &[Given<'_>],
        wanted: Wanted,
        mut tap: Option<Tap<'_>>,
        keep: bool,
        mut aid: Option<Aid<'_>>,
    ) -> Res<()> {
        let (rows, logits) = (tokens.len(), wanted.logits());
        self.open(model, turns, tokens, logits)?;
        self.embed(model, tokens, given)?;
        let embeddings = core::mem::take(&mut self.embeddings);
        let begun = self.begin(stream, model, &embeddings, rows);
        self.embeddings = embeddings;
        begun?;
        self.enter(stream, model, 0, rows, aid.as_mut())?;
        let mut at = 0;
        for l in 0..model.layers.len() {
            let run = Run::of_turns(model, turns, l, keep.then_some(at), wanted);
            at += run.recurrent_floats();
            self.layer(stream, model, run, rows, &mut tap, aid.as_mut())?;
        }
        self.close(stream, model, turns, rows, logits, aid.as_mut())
    }

    /// The checks before a pass.
    pub(super) fn open(
        &mut self,
        model: &NemoModel,
        turns: &[Turn<'_>],
        tokens: &[u32],
        logits: usize,
    ) -> Res<()> {
        let rows = tokens.len();
        if rows == 0 || rows > self.width || logits > rows.min(GEMV_MAX_ROWS) {
            return Err(err(format!(
                "a pass of {rows} rows, {logits} of them to the head, in one of {}",
                self.width
            )));
        }
        let shared = turns.len() > 1;
        if shared && rows > GEMV_MAX_ROWS || turns.iter().map(|t| t.rows).sum::<usize>() != rows {
            return Err(err(format!("{rows} rows of {} sequences", turns.len())));
        }
        for Turn { state, rows } in turns {
            if *rows == 0 || state.position + rows > state.capacity {
                return Err(err(format!(
                    "{rows} rows from {} of a sequence of {}",
                    state.position, state.capacity
                )));
            }
        }
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= model.vocab()) {
            return Err(err(format!("token {t} is outside the vocabulary")));
        }
        if let Some(drafts) = &mut self.drafts {
            drafts.begin(turns.iter().map(|turn| turn.rows));
        }
        self.logits_rows.set(0);
        Ok(())
    }

    /// The end of a pass: its sequences moved on, and its logits.
    pub(super) fn close(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        turns: &mut [Turn<'_>],
        rows: usize,
        logits: usize,
        aid: Option<&mut Aid<'_>>,
    ) -> Res<()> {
        for turn in turns {
            turn.state.position += turn.rows;
        }
        self.end(stream, model, rows, logits, aid)
    }

    /// The head's input of every row of the last pass, `[rows][hidden]`.
    pub fn hidden(&self, stream: &Arc<CudaStream>) -> impl Deref<Target = CudaSlice<f32>> + '_ {
        self.scratch.get(stream, &self.x.full)
    }

    /// The logits the last pass left, a row of the vocabulary each.
    pub fn logits(&self, stream: &Arc<CudaStream>) -> impl Deref<Target = CudaSlice<f32>> + '_ {
        self.scratch.get(stream, &self.parts.logits)
    }

    /// Rows of logits written by the last pass.
    pub(super) fn logits_rows(&self) -> usize {
        self.logits_rows.get()
    }

    /// The likeliest token of each of the first `rows` rows of logits.
    pub fn greedy(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        rows: usize,
    ) -> Res<Chosen> {
        if rows > self.logits_rows.get() {
            return Err(err(format!(
                "asked for {rows} greedy rows, and the last pass left {}",
                self.logits_rows.get()
            )));
        }
        let mut host = Chosen::from_elem(0, rows);
        let logits = self.scratch.get(stream, &self.parts.logits);
        let mut ids = self.scratch.get(stream, &self.parts.ids);
        model
            .muse_kernels
            .argmax(stream, &logits, rows, model.vocab(), &mut ids)
            .map_err(err)?;
        Cuda::copy_to_host(stream, &ids, 0, &mut host).map_err(err)?;
        Ok(host)
    }

    /// Run layer `l` of those here alone over `streams` `[rows][3][hidden]` at positions
    /// `first ..`, and return the streams after it: what a test holds to
    /// another implementation's layer, from that one's own input. `state`
    /// does not move.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_from(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        state: &mut NemoState,
        l: usize,
        streams: &[f32],
        first: usize,
        mut tap: Option<Tap<'_>>,
    ) -> Res<Vec<f32>> {
        let rows = self.enter_from(stream, model, state, l, streams, first)?;
        let shares = smallvec![Share {
            state: &mut state.layers[l],
            first,
            rows,
        }];
        let run = Run::of(model, shares, l, None);
        self.layer(stream, model, run, rows, &mut tap, None)?;
        let mut after = vec![0.0; streams.len()];
        Cuda::copy_to_host(stream, &self.streams(stream), 0, &mut after).map_err(err)?;
        Ok(after)
    }

    /// What layer `l` reads of `streams`, for [`Self::layer_from`]. Returns
    /// how many rows they are.
    pub(super) fn enter_from(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        state: &NemoState,
        l: usize,
        streams: &[f32],
        first: usize,
    ) -> Res<usize> {
        let rows = streams.len() / (3 * model.hidden());
        if rows == 0 || rows > self.width || first + rows > state.capacity {
            return Err(err(format!("a layer over {rows} rows")));
        }
        self.logits_rows.set(0);
        let mut h = self.scratch.get(stream, &self.parts.h);
        Cuda::copy_from_host(stream, streams, &mut h, 0).map_err(err)?;
        self.enter(stream, model, l, rows, None)?;
        Ok(rows)
    }

    /// The streams after the last layer run, `[rows][3][hidden]`.
    pub(super) fn streams(
        &self,
        stream: &Arc<CudaStream>,
    ) -> impl Deref<Target = CudaSlice<f32>> + '_ {
        self.scratch.get(stream, &self.parts.h)
    }

    /// The logits of rows of the head's input `[rows][hidden]`, at most
    /// [`GEMV_MAX_ROWS`]: for a caller that wants those of every row
    /// [`Self::hidden`] has.
    pub fn head_of(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        hidden: &[f32],
    ) -> Res<Vec<f32>> {
        let rows = hidden.len() / model.hidden();
        if rows == 0 || rows > GEMV_MAX_ROWS {
            return Err(err(format!("{rows} rows to the head")));
        }
        let mut last = self.scratch.get(stream, &self.last.full);
        Cuda::copy_from_host(stream, hidden, &mut last, 0).map_err(err)?;
        self.head(stream, model, rows, None)?;
        let mut logits = vec![0.0; rows * model.vocab()];
        Cuda::copy_to_host(stream, &self.logits(stream), 0, &mut logits).map_err(err)?;
        Ok(logits)
    }

    /// The positions the last attention layer run read, `[rows][budget]`,
    /// ascending, for its rows past the budget.
    pub fn selected(&self) -> &CudaSlice<i32> {
        &self.mixer.selected
    }

    /// The logits of the first `rows` rows of `self.last`.
    pub(super) fn head(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        rows: usize,
        aid: Option<&mut Aid<'_>>,
    ) -> Res<()> {
        self.logits_rows.set(0);
        let head = model.head.as_ref();
        let head = head.ok_or_else(|| err("the head is on another card"))?;
        let n = model.hidden();
        let shared = match aid.filter(|aid| aid.has_head()) {
            Some(aid) => {
                let sent = aid.there(rows * n);
                let last = self.scratch.get(stream, &self.last.full);
                // SAFETY: a message from this card, as long as those rows.
                unsafe { (model.nemo_kernels).leave(stream, &last, sent.leave, rows * n) }?;
                Some(aid.head(sent.take, rows)?)
            }
            None => None,
        };
        self.last.quantize(stream, model, &self.scratch, rows, n)?;
        let (scratch, parts) = (&self.scratch, &self.parts);
        let library = &mut self.library;
        let mut p = Products::new(stream, model, scratch, library, parts, rows);
        p.shared = shared;
        p.join(self.joint.as_ref());
        match shared {
            Some(_) => p.run_all(&self.last, &[(&head.output, &self.parts.logits)]),
            None => p.run(&head.output, &self.last, &self.parts.logits),
        }?;
        self.logits_rows.set(rows);
        Ok(())
    }
}
