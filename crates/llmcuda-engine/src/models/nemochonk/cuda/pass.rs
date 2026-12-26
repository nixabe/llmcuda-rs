//! A pass over consecutive positions of one sequence, or a narrow one over a
//! few of each of several.

use core::ops::Deref;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::moe_low::LowExperts;
use llmcuda_cuda::kernels::muse::Act22;
use llmcuda_cuda::kernels::nemo::{GEMV_MAX_ROWS, StreamRead, StreamWrite};
use smallvec::{SmallVec, smallvec};

use super::experts::ExpertPass;
use super::fp32::Fp32Gemm;
use super::mixer::MixerPass;
use super::model::{Experts, FeedForward, Layer, Mixer, NemoModel, Read};
use super::plan::Kept;
use super::scratch::Scratch;
use super::state::{LayerState, NemoState};
use super::verify::DraftParts;
use super::weights::{Input, Products, is_narrow};
use super::{NemoError, Res, err};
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
    pub(super) fp32: Fp32Gemm,
    /// For passes wide enough for it.
    pub(super) library: Option<LibraryGemm>,
    pub(super) embeddings: Vec<f32>,
    /// For a pass that drafts and verifies.
    pub(super) drafts: Option<DraftParts>,
}

/// What follows a block's write to the streams.
pub(super) enum Then<'a> {
    /// The mixer of a layer, and its routed experts.
    Layer(&'a Layer),
    /// The feed-forward block.
    Block(&'a FeedForward),
    /// The head.
    Head(&'a Read),
}

/// A sequence, and how many of a pass's rows are its next.
pub(super) struct Turn<'a> {
    pub(super) state: &'a mut NemoState,
    pub(super) rows: usize,
}

/// The same of one layer: what it keeps of the sequence, and the position of
/// the first of the rows.
pub(super) struct Share<'a> {
    pub(super) state: &'a mut LayerState,
    pub(super) first: usize,
    pub(super) rows: usize,
}

/// A pass's rows, one sequence's after another's. A wide pass has one.
pub(super) type Shares<'a> = SmallVec<[Share<'a>; GEMV_MAX_ROWS]>;

/// A layer to run: its weights, what it keeps of the sequences, and what
/// comes after it.
pub(super) struct Run<'a> {
    pub(super) layer: &'a Layer,
    pub(super) experts: &'a LowExperts,
    pub(super) shares: Shares<'a>,
    pub(super) then: Then<'a>,
    /// Which one it is, for a tap.
    pub(super) l: usize,
    /// Where among the kept states ([`DraftParts::kept`]) a recurrent layer
    /// leaves its own after each row.
    pub(super) kept: Option<usize>,
}

impl<'a> Then<'a> {
    /// The inputs it reads, and whether a wide pass wants each in fp32 too.
    fn reads(&self) -> ((&'a Read, bool), Option<(&'a Read, bool)>) {
        match *self {
            Self::Layer(l) => {
                let routed = |e: &'a Experts| {
                    let fp32 = e.router.in_fp32() || e.narrow.in_fp32();
                    (&e.read, fp32)
                };
                ((&l.read, l.mixer.reads_fp32()), l.experts().map(routed))
            }
            Self::Block(f) => ((&f.read, f.up.in_fp32()), None),
            // The head has the last rows only, and takes them from fp32.
            Self::Head(read) => ((read, true), None),
        }
    }
}

impl<'a> Run<'a> {
    /// Layer `l` of the trunk.
    fn of(model: &'a NemoModel, shares: Shares<'a>, l: usize, kept: Option<usize>) -> Self {
        Self {
            layer: &model.layers[l],
            experts: &model.experts,
            shares,
            then: match model.layers.get(l + 1) {
                Some(next) => Then::Layer(next),
                None => Then::Head(&model.head),
            },
            l,
            kept,
        }
    }
}

impl NemoPass {
    /// Rows of the widest pass.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The memory a pass works in. Between passes it is anyone's, and what
    /// the last one left there, its logits among it, is gone then.
    pub(super) fn scratch(&self) -> &Scratch {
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
        self.advance(stream, model, turns, tokens, given, logits, tap, false)
    }

    /// Run `tokens`, those of `turns` one's after another's, each at its
    /// sequence's next positions.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn advance(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        turns: &mut [Turn<'_>],
        tokens: &[u32],
        given: &[Given<'_>],
        logits: usize,
        mut tap: Option<Tap<'_>>,
        keep: bool,
    ) -> Res<()> {
        let (rows, n) = (tokens.len(), model.hidden());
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
        for Turn { state, rows } in &*turns {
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
        self.embeddings.clear();
        for &t in tokens {
            model.embedding(t, &mut self.embeddings);
        }
        for some in given {
            let from = some.at * n;
            let place = self.embeddings.get_mut(from..from + some.rows.len());
            let place = place.ok_or_else(|| err("given rows past the pass"))?;
            place.copy_from_slice(some.rows);
        }
        let mut embedded = self.scratch.get(stream, &self.parts.embedded);
        Cuda::copy_from_host(stream, &self.embeddings, &mut embedded, 0).map_err(err)?;
        let mut h = self.scratch.get(stream, &self.parts.h);
        let k = &model.nemo_kernels;
        k.fan_out(stream, &embedded, &mut h, rows, n).map_err(err)?;
        self.enter(stream, model, 0, rows)?;
        let mut at = 0;
        for l in 0..model.layers.len() {
            let shares = turns.iter_mut().map(|turn| Share {
                first: turn.state.position,
                state: &mut turn.state.layers[l],
                rows: turn.rows,
            });
            let shares: Shares<'_> = shares.collect();
            let floats = shares[0].state.recurrent_floats();
            let run = Run::of(model, shares, l, keep.then_some(at));
            at += floats;
            self.layer(stream, model, run, rows, &mut tap)?;
        }
        for turn in turns {
            turn.state.position += turn.rows;
        }
        if logits > 0 {
            let from = (rows - logits) * n;
            let hidden = self.scratch.get(stream, &self.x.full);
            let mut last = self.scratch.get(stream, &self.last.full);
            Cuda::copy(stream, &hidden, from, &mut last, 0, logits * n).map_err(err)?;
            self.head(stream, model, logits)?;
        }
        Ok(())
    }

    /// The head's input of every row of the last pass, `[rows][hidden]`.
    pub fn hidden(&self, stream: &Arc<CudaStream>) -> impl Deref<Target = CudaSlice<f32>> + '_ {
        self.scratch.get(stream, &self.x.full)
    }

    /// The logits the last pass left, a row of the vocabulary each.
    pub fn logits(&self, stream: &Arc<CudaStream>) -> impl Deref<Target = CudaSlice<f32>> + '_ {
        self.scratch.get(stream, &self.parts.logits)
    }

    /// The likeliest token of each of the first `rows` rows of logits.
    pub fn greedy(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        rows: usize,
    ) -> Res<Vec<i32>> {
        let mut host = vec![0i32; rows];
        let logits = self.scratch.get(stream, &self.parts.logits);
        let mut ids = self.scratch.get(stream, &self.parts.ids);
        model
            .muse_kernels
            .argmax(stream, &logits, rows, model.vocab(), &mut ids)
            .map_err(err)?;
        Cuda::copy_to_host(stream, &ids, 0, &mut host).map_err(err)?;
        Ok(host)
    }

    /// Run one layer alone over `streams` `[rows][3][hidden]` at positions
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
        let rows = streams.len() / (3 * model.hidden());
        if rows == 0 || rows > self.width || first + rows > state.capacity {
            return Err(err(format!("a layer over {rows} rows")));
        }
        let mut h = self.scratch.get(stream, &self.parts.h);
        Cuda::copy_from_host(stream, streams, &mut h, 0).map_err(err)?;
        self.enter(stream, model, l, rows)?;
        let shares = smallvec![Share {
            state: &mut state.layers[l],
            first,
            rows,
        }];
        let run = Run::of(model, shares, l, None);
        self.layer(stream, model, run, rows, &mut tap)?;
        let mut after = vec![0.0; streams.len()];
        Cuda::copy_to_host(stream, &h, 0, &mut after).map_err(err)?;
        Ok(after)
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
        self.head(stream, model, rows)?;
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
    ) -> Res<()> {
        self.last
            .quantize(stream, model, &self.scratch, rows, model.hidden())?;
        let mut p = Products {
            stream,
            model,
            scratch: &self.scratch,
            fp32: &mut self.fp32,
            library: &mut self.library,
            workspace: &self.parts.workspace,
            rows,
        };
        p.run(&model.output, &self.last, &self.parts.logits)
    }

    /// What layer `l` reads of the streams as they stand.
    fn enter(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        l: usize,
        rows: usize,
    ) -> Res<()> {
        self.step(stream, model, None, Then::Layer(&model.layers[l]), rows)
    }

    /// A layer whose inputs are read, and the inputs of what follows it.
    pub(super) fn layer(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        run: Run<'_>,
        rows: usize,
        tap: &mut Option<Tap<'_>>,
    ) -> Res<()> {
        let Run {
            layer,
            experts,
            mut shares,
            then: next,
            l,
            kept,
        } = run;
        let mut p = Products {
            stream,
            model,
            scratch: &self.scratch,
            fp32: &mut self.fp32,
            library: &mut self.library,
            workspace: &self.parts.workspace,
            rows,
        };
        let (x, out) = (&self.x, &self.parts.out);
        match &layer.mixer {
            Mixer::Recurrent(w) => {
                let parts = self.drafts.as_mut().zip(kept);
                let kept = parts.map(|(parts, at)| parts.kept_at(at));
                self.mixer.recurrent(&mut p, w, &mut shares, x, out, kept)?;
            }
            Mixer::Attention(w) => {
                self.mixer.attention(&mut p, w, &mut shares, x, out)?;
            }
        }
        if let Some(tap) = tap {
            tap("read", l, &self.scratch.get(stream, &self.mixer.read))?;
        }
        if let Some(f) = &layer.ffn {
            let mixed = Some((&layer.write, false));
            self.step(stream, model, mixed, Then::Block(f), rows)?;
            let mut p = Products {
                stream,
                model,
                scratch: &self.scratch,
                fp32: &mut self.fp32,
                library: &mut self.library,
                workspace: &self.parts.workspace,
                rows,
            };
            if let Some(e) = &f.experts {
                self.experts
                    .run(&mut p, (e, experts), &self.routed, &self.parts.out2)?;
            }
            p.run(&f.up, &self.x, &self.parts.up)?;
            let narrow = is_narrow(rows);
            let mut half = p.get(&self.inner.half);
            model
                .nemo_kernels
                .activate(
                    stream,
                    &p.get(&self.parts.up),
                    (!narrow).then_some(&mut *half),
                    None,
                    narrow.then_some(&mut self.inner.planes),
                    rows,
                    f.up.rows,
                )
                .map_err(err)?;
            p.run(&f.down, &self.inner, &self.parts.out)?;
            let wrote = Some((&f.write, f.experts.is_some()));
            self.step(stream, model, wrote, next, rows)?;
        } else {
            self.step(stream, model, Some((&layer.write, false)), next, rows)?;
        }
        if let Some(tap) = tap {
            tap("l_out", l, &self.scratch.get(stream, &self.parts.h))?;
        }
        Ok(())
    }

    /// Write a block's output to the streams, with the routed experts'
    /// where it says so, and read what comes next.
    pub(super) fn step(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        write: Option<(&StreamWrite, bool)>,
        then: Then<'_>,
        rows: usize,
    ) -> Res<()> {
        self.exchange(stream, model, write, then.reads(), rows)
    }

    /// [`Self::step`], with what is read next into `x` and `routed`, and
    /// whether each is wanted in fp32 of a wide pass too.
    pub(super) fn exchange(
        &mut self,
        stream: &Arc<CudaStream>,
        model: &NemoModel,
        write: Option<(&StreamWrite, bool)>,
        (first, second): ((&Read, bool), Option<(&Read, bool)>),
        rows: usize,
    ) -> Res<()> {
        let n = model.hidden();
        let narrow = is_narrow(rows);
        let get = |part| self.scratch.get(stream, part);
        let (mut h, out, out2) = (
            get(&self.parts.h),
            get(&self.parts.out),
            get(&self.parts.out2),
        );
        let write = write.map(|(w, both)| (w, &*out, both.then_some(&*out2)));
        let floats = |x: &Input| {
            let half = self.scratch.get(stream, &x.half);
            (half, self.scratch.get(stream, &x.full))
        };
        let (mut to, mut routed) = (floats(&self.x), floats(&self.routed));
        let (planes, routed_planes) = (&mut self.x.planes, &mut self.routed.planes);
        let reads = [
            Some(read_into(first, &mut to.0, &mut to.1, planes, narrow)),
            second.map(|r| read_into(r, &mut routed.0, &mut routed.1, routed_planes, narrow)),
        ];
        let eps = model.nemo.rms_eps();
        model
            .nemo_kernels
            .step(stream, &mut h, write, reads, rows, n, eps)
            .map_err(err)
    }
}

fn read_into<'a>(
    (read, fp32): (&'a Read, bool),
    half: &'a mut CudaSlice<u16>,
    full: &'a mut CudaSlice<f32>,
    planes: &'a mut Act22,
    narrow: bool,
) -> StreamRead<'a> {
    StreamRead {
        weight: read.weight,
        norm: &read.norm,
        out16: (!narrow).then_some(half),
        out32: (narrow || fp32).then_some(full),
        planes: narrow.then_some(planes),
    }
}
