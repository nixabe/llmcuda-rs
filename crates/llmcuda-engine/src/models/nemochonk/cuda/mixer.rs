//! A layer's mixer: the recurrence, or attention over the positions its
//! indexer keeps. Each reads the pass's normed rows and leaves its output.

use core::ops::Range;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::{Backend, Collective};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::nemo::{
    Attend, DELTA_KEY, DELTA_STEPS, DELTA_VALUE, DeltaCarried, DeltaGate, DeltaInputs, DeltaKept,
    DeltaRates, DeltaRun, DeltaWeights, GEMV_MAX_ROWS, HEAD_DIM, INDEX_DIM, INDEX_HEADS, KeyValue,
    NemoKernels, Q_HEADS, RowAt,
};
use smallvec::SmallVec;

use super::dims::Dims;
use super::joint::Joint;
use super::layer::Share;
use super::model::{Attention, Recurrent};
use super::scratch::{Layout, Part};
use super::state::LayerState;
use super::weights::{Input, InputPlan, Products, is_narrow};
use super::{Res, err};
use crate::device::cuda::viewslice::subslice;

/// Floats of scores a pass scores positions into: as many of its rows at a
/// time as fit, and at least one.
const SCORES: usize = 16 << 20;
/// Rows of them picked from at a time.
const PICK_ROWS: usize = 256;
/// The widest row a mixer reads for its output projection.
const OUT_WIDTH: usize = Q_HEADS * HEAD_DIM;

/// Where a recurrence works.
struct RecurrentParts {
    q: Part<f32>,
    k: Part<f32>,
    v: Part<f32>,
    gate: Part<f32>,
    alpha: Part<f32>,
    beta: Part<f32>,
    /// What a wide pass's chain of chunks reads.
    chunks: Part<f32>,
}

/// Where an attention works.
struct AttentionParts {
    q: Part<f32>,
    k: Part<f32>,
    v: Part<f32>,
    q16: Part<u16>,
    index_k: Part<f32>,
    index_q: Part<f32>,
    index_weight: Part<f32>,
    scores: Part<f32>,
    splits: Part<f32>,
}

/// Where the mixers of passes of up to a width work, one at a time.
pub(super) struct MixerPass {
    /// What the last one read out.
    pub(super) read: Part<f32>,
    /// The same as the output projection reads it.
    out: Input,
    recurrent: RecurrentParts,
    attention: AttentionParts,
    index_in: Input,
    /// `[rows][budget]`: the positions each row of the last attention read.
    pub(super) selected: CudaSlice<i32>,
    /// What picking them counts in, zero between picks.
    pick: CudaSlice<u32>,
    /// What a narrow pass's attention reads, from [`Self::seek`] on.
    sought: Option<Reads>,
}

/// [`MixerPass`] before it is allocated.
pub(super) struct MixerPlan {
    read: Part<f32>,
    out: InputPlan,
    recurrent: RecurrentParts,
    attention: AttentionParts,
    index_in: InputPlan,
    selected: usize,
    pick: usize,
}

impl MixerPlan {
    /// For passes of up to `width` rows over sequences of up to `capacity`
    /// positions.
    pub(super) fn new(to: &mut Layout, dims: &Dims, width: usize, capacity: usize) -> Res<Self> {
        let (h, n, budget) = (dims.heads, dims.hidden, dims.budget);
        let chunks = NemoKernels::delta_workspace(width, h)?;
        // No list is read, and no score made, while every position is.
        let sparse = capacity > budget;
        let read = to.part(width * OUT_WIDTH);
        let out = InputPlan::new(to, width, 0, OUT_WIDTH);
        let recurrent = to.over(|to| RecurrentParts {
            q: to.part(width * h * DELTA_KEY),
            k: to.part(width * h * DELTA_STEPS * DELTA_KEY),
            v: to.part(width * h * DELTA_STEPS * DELTA_VALUE),
            gate: to.part(width * h * DELTA_VALUE),
            alpha: to.part(width * h),
            beta: to.part(width * h * DELTA_STEPS),
            chunks: to.part(chunks),
        });
        let (attention, index_in) = to.over(|to| {
            let parts = AttentionParts {
                q: to.part(width * OUT_WIDTH),
                k: to.part(width * HEAD_DIM),
                v: to.part(width * HEAD_DIM),
                q16: to.part(width * OUT_WIDTH),
                index_k: to.part(width * INDEX_DIM),
                index_q: to.part(width * INDEX_HEADS * INDEX_DIM),
                index_weight: to.part(width * INDEX_HEADS),
                // The lists of a narrow pass's rows go there too.
                scores: to.part(if sparse { SCORES.max(capacity) } else { 1 }),
                splits: to.part(NemoKernels::attention_workspace(1)),
            };
            (parts, InputPlan::new(to, width, width, n))
        });
        let pick = if sparse { width.min(PICK_ROWS) } else { 0 };
        Ok(Self {
            read,
            out,
            recurrent,
            attention,
            index_in,
            selected: if sparse { width * budget } else { 1 },
            pick: NemoKernels::pick_workspace(pick).max(1),
        })
    }

    /// Bytes allocated beside the layout's.
    pub(super) fn own_bytes(&self) -> usize {
        size_of::<i32>() * (self.selected + self.pick)
    }

    pub(super) fn make(self, stream: &Arc<CudaStream>) -> Res<MixerPass> {
        Ok(MixerPass {
            read: self.read,
            out: self.out.make(stream)?,
            recurrent: self.recurrent,
            attention: self.attention,
            index_in: self.index_in.make(stream)?,
            selected: Cuda::alloc_zeros::<i32>(stream, self.selected).map_err(err)?,
            pick: Cuda::alloc_zeros::<u32>(stream, self.pick).map_err(err)?,
            sought: None,
        })
    }
}

impl MixerPass {
    /// The recurrence over the pass's rows `x`, from and into the states of
    /// `shares`, and its output to `u`. Without a `u` a wide pass goes as far as
    /// the states.
    pub(super) fn recurrent(
        &mut self,
        p: &mut Products<'_>,
        w: &Recurrent,
        shares: &mut [Share<'_>],
        (x, u): (&Input, Option<&Part<f32>>),
        kept: Option<DeltaKept<'_>>,
        meanwhile: impl FnOnce(&mut Products<'_>) -> Res<()>,
    ) -> Res<()> {
        let runs = shares.iter_mut().map(|share| match share.state {
            LayerState::Recurrent { history, state } => Ok(DeltaRun {
                of: DeltaCarried {
                    hist: history,
                    state,
                },
                rows: share.rows,
            }),
            LayerState::Attention { .. } => Err(err("a recurrent layer without its state")),
        });
        let mut runs: SmallVec<[DeltaRun<'_>; GEMV_MAX_ROWS]> = runs.collect::<Res<_>>()?;
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let to = &self.recurrent;
        let (q, keys, v) = ((&w.q, &to.q), (&w.k, &to.k), (&w.v, &to.v));
        let (alpha, beta) = ((&w.alpha, &to.alpha), (&w.beta, &to.beta));
        match u {
            Some(_) => p.run_all(x, &[q, keys, v, (&w.gate, &to.gate), alpha, beta]),
            // The gate is on the way out.
            None => p.run_all(x, &[q, keys, v, alpha, beta]),
        }?;
        let k = &model.nemo_kernels;
        let (q, keys, v) = (p.get(&to.q), p.get(&to.k), p.get(&to.v));
        let projected = DeltaInputs {
            q: &q,
            k: &keys,
            v: &v,
        };
        let (alpha, beta, gate) = (p.get(&to.alpha), p.get(&to.beta), p.get(&to.gate));
        let rates = DeltaRates {
            alpha: &alpha,
            beta: &beta,
        };
        let weights = DeltaWeights {
            conv: &w.conv,
            dt: &w.dt,
            a: &w.a,
            decay_min: model.nemo.decay_min(),
        };
        let gate = DeltaGate {
            gate: &gate,
            norm: &w.norm,
            eps: model.nemo.rms_eps(),
        };
        let heads = model.heads();
        if is_narrow(rows) {
            let planes = Some(&mut self.out.planes);
            k.delta_narrow(
                stream, projected, rates, weights, gate, &mut runs, kept, None, planes, heads,
            )
            .map_err(err)?;
        } else {
            let alone = runs.pop().filter(|_| runs.is_empty());
            let carried = alone
                .ok_or_else(|| err("a wide pass of several sequences"))?
                .of;
            let DeltaCarried { hist, state } = carried;
            let (mut chunks, mut read) = (p.get(&to.chunks), p.get(&self.read));
            k.delta_chunks(
                stream,
                projected,
                rates,
                weights,
                hist,
                &mut chunks,
                rows,
                heads,
            )?;
            meanwhile(p)?;
            k.delta_chain(stream, &chunks, state, &mut read, rows, heads)?;
            if u.is_none() {
                return Ok(());
            }
            let mut half = p.get(&self.out.half);
            k.gated_norm(
                stream,
                &read,
                gate,
                Some(&mut half),
                None,
                None,
                rows,
                heads,
            )
            .map_err(err)?;
        }
        let u = u.ok_or_else(|| err("a narrow pass's output has a place"))?;
        p.run_to_sum(&w.out, &self.out, u)
    }

    /// The first part of [`Self::attention`] of a narrow pass: its rows go to
    /// the caches, and the positions that each reads are picked. Two cards
    /// that each look through half of them wait for each other in the last
    /// launch of it.
    pub(super) fn seek(
        &mut self,
        p: &mut Products<'_>,
        w: &Attention,
        shares: &mut [Share<'_>],
        x: &Input,
    ) -> Res<()> {
        let read = self.look(p, w, shares, x)?;
        self.sought = Some(read);
        Ok(())
    }

    /// What the pass's rows `x` read, which go to the caches of `shares`, and
    /// the queries they read it with.
    fn look(
        &mut self,
        p: &mut Products<'_>,
        w: &Attention,
        shares: &mut [Share<'_>],
        x: &Input,
    ) -> Res<Reads> {
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let to = &self.attention;
        // Two cards that divide a wide pass's rows both write all of them to
        // the caches; a narrow pass both do whole.
        let mine = p.own_rows();
        let of_all = [(&w.k, &to.k), (&w.v, &to.v), (&w.index_k, &to.index_k)];
        let of_mine = [(&w.q, &to.q), (&w.index_weight, &to.index_weight)];
        if mine.len() == rows {
            let [k, v, index_k] = of_all;
            let [q, index_weight] = of_mine;
            p.run_all(x, &[q, k, v, index_k, index_weight])?;
        } else {
            p.run_all(x, &of_all)?;
            (p.from, p.rows) = (mine.start, mine.len());
            p.run_all(x, &of_mine)?;
            (p.from, p.rows) = (0, rows);
        }
        let read = Reads::append(p, w, shares, to)?.within(&mine);
        (p.from, p.rows) = (mine.start, mine.len());
        let at = mine.start * OUT_WIDTH;
        let q16 = p.get(&to.q16.past(at));
        let q16_at = Cuda::address(&*q16, stream).raw();
        // SAFETY: `q16` holds a pass's queries, which nothing reads before
        // the attention does.
        unsafe {
            (model.nemo_kernels).put16(stream, &p.get(&to.q.past(at)), q16_at, p.rows * OUT_WIDTH)
        }?;
        if read.listed(model.budget()) {
            self.select(p, w, x, &read)?;
        }
        (p.from, p.rows) = (0, rows);
        Ok(read)
    }

    /// Attention of the pass's rows `x`, which it appends to the caches of
    /// `shares`, or of a narrow pass's the rest of it, after [`Self::seek`].
    pub(super) fn attention(
        &mut self,
        p: &mut Products<'_>,
        w: &Attention,
        shares: &mut [Share<'_>],
        x: &Input,
        u: &Part<f32>,
    ) -> Res<()> {
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let kernels = &model.nemo_kernels;
        let read = match self.sought.take().filter(|_| is_narrow(rows)) {
            Some(read) => read,
            None => self.look(p, w, shares, x)?,
        };
        let mine = p.own_rows();
        (p.from, p.rows) = (mine.start, mine.len());
        let at = mine.start * OUT_WIDTH;
        let q16 = p.get(&self.attention.q16.past(at));
        let budget = model.budget();
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let mut out = p.get(&self.read.past(at));
        let mut splits = p.get(&self.attention.splits);
        let sel = &self.selected;
        // SAFETY: the caches hold every row's position and those before it,
        // the pass's own just written, and `select` lists positions before
        // each row's own.
        unsafe {
            match &read {
                Reads::One(kv, at) => {
                    kernels.attend(stream, &q16, *kv, sel, &mut out, &mut splits, *at, scale)
                }
                Reads::Each(of) => {
                    kernels.attend_each(stream, &q16, of, sel, &mut out, &mut splits, budget, scale)
                }
            }
        }?;
        if is_narrow(rows) {
            kernels.quantize(stream, &out, &mut self.out.planes, rows, OUT_WIDTH)?;
        } else {
            let to = Cuda::address(&*p.get(&self.out.half.past(at)), stream).raw();
            // SAFETY: `out` holds a pass of such rows, and nothing else
            // uses it until the product below.
            unsafe { kernels.put16(stream, &out, to, p.rows * OUT_WIDTH) }?;
        }
        if !p.is_later(&w.out, &self.out)? {
            p.run(&w.out, &self.out, u)?;
        }
        (p.from, p.rows) = (0, rows);
        // Where the cards divide the pass's streams too, that is all they need.
        match p.joint.filter(|_| mine.len() < rows && p.divided.is_none()) {
            Some(joint) => {
                // As many rows of each card's; the second may have one fewer.
                let each = rows.div_ceil(2) * model.hidden();
                (joint.comm)
                    .all_gather(&mut *p.get(u), 0, each)
                    .map_err(err)
            }
            None => Ok(()),
        }
    }

    /// Of [`Self::attention`] only what the rows after these read of them:
    /// their keys, values and index keys in the caches.
    pub(super) fn remember(
        &mut self,
        p: &mut Products<'_>,
        w: &Attention,
        shares: &mut [Share<'_>],
        x: &Input,
    ) -> Res<()> {
        let to = &self.attention;
        let all = [(&w.k, &to.k), (&w.v, &to.v), (&w.index_k, &to.index_k)];
        p.run_all(x, &all)?;
        Reads::append(p, w, shares, to).map(drop)
    }

    /// The positions each row past the budget reads.
    fn select(&mut self, p: &mut Products<'_>, w: &Attention, x: &Input, read: &Reads) -> Res<()> {
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let kernels = &model.nemo_kernels;
        let norm = &w.index_q_norm;
        let at = p.from * model.hidden();
        let mut half = p.get(&self.index_in.half.past(at));
        kernels.layer_norm(
            stream,
            &p.get(&x.full.past(at)),
            &norm.weight,
            &norm.bias,
            Some(&mut half),
            Some(&mut p.get(&self.index_in.full.past(at))),
            rows,
            model.hidden(),
            model.nemo.layer_norm_eps(),
        )?;
        if is_narrow(rows) {
            self.index_in
                .quantize(stream, model, p.scratch, rows, model.hidden())?;
        }
        let to = &self.attention;
        p.run(&w.index_q, &self.index_in, &to.index_q)?;
        let scale = 1.0 / ((INDEX_HEADS * INDEX_DIM) as f32).sqrt();
        let (q, weight, mut scores) = (
            p.get(&to.index_q.past(p.from * INDEX_HEADS * INDEX_DIM)),
            p.get(&to.index_weight.past(p.from * INDEX_HEADS)),
            p.get(&to.scores),
        );
        let (scores, pick, sel) = (&mut scores, &mut self.pick, &mut self.selected);
        // SAFETY: every row's sequence has its index keys up to the row's
        // own, which the caller wrote.
        unsafe {
            match read {
                Reads::One(kv, at) => {
                    // The indexer's input, which its product has read.
                    let q16 = &mut half;
                    kernels.select(stream, &q, q16, &weight, *kv, scores, pick, sel, *at, scale)
                }
                Reads::Each(of) => {
                    let budget = model.budget();
                    let halves = NemoKernels::worth_halves(of, budget);
                    let half = p.joint.filter(|_| halves).map(Joint::half_walk);
                    kernels.select_each(stream, &q, &weight, of, scores, sel, budget, scale, half)
                }
            }
        }
        .map_err(err)
    }
}

/// The caches an attention reads, the pass's own rows in them.
// Made on the stack for a launch, and gone behind it.
#[allow(clippy::large_enum_variant)]
enum Reads {
    /// Of a wide pass: one sequence's.
    One(KeyValue, Attend),
    /// Of a narrow one: each row's.
    Each(SmallVec<[RowAt; GEMV_MAX_ROWS]>),
}

impl Reads {
    /// Write the keys, the values and the index keys of a pass, which `from`
    /// has, at the ends of the caches of `shares`.
    fn append(
        p: &Products<'_>,
        w: &Attention,
        shares: &mut [Share<'_>],
        from: &AttentionParts,
    ) -> Res<Self> {
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let kernels = &model.nemo_kernels;
        let (k, v, index_k) = (p.get(&from.k), p.get(&from.v), p.get(&from.index_k));
        let (norm, eps) = (&w.index_k_norm, model.nemo.layer_norm_eps());
        if is_narrow(rows) {
            let mut each = SmallVec::new();
            for share in shares {
                let kv = share.state.key_value(stream)?;
                each.extend((share.first..share.first + share.rows).map(|at| RowAt { kv, at }));
            }
            // SAFETY: the caches are the shares' own, borrowed for this
            // sequence of launches on the one stream; the kernels check each
            // position against its cache's capacity.
            unsafe {
                kernels.append_each(stream, &k, &v, &each)?;
                kernels.index_each(stream, &index_k, &norm.weight, &norm.bias, &each, eps)?;
            }
            return Ok(Self::Each(each));
        }
        let [Share { state, first, .. }] = shares else {
            return Err(err("a wide pass of several sequences"));
        };
        let (kv, first) = (state.key_value(stream)?, *first);
        if first + rows > kv.capacity {
            return Err(err("a pass past the end of the caches"));
        }
        let at = (first * kv.row.bytes()) as u64;
        // SAFETY: the caches hold rows up to `first + rows`, checked above,
        // and are borrowed for this sequence of launches on the one stream.
        unsafe {
            kernels.append(stream, &k, kv.row, kv.keys + at, rows)?;
            kernels.append(stream, &v, kv.row, kv.values + at, rows)?;
        }
        let LayerState::Attention { index, .. } = &mut **state else {
            return Err(err("an attention layer without its caches"));
        };
        // SAFETY: rows of the cache below its capacity, checked above; the
        // view is gone before the cache is used again.
        let mut into = unsafe { subslice(stream, index, first * INDEX_DIM, rows * INDEX_DIM) };
        let (weight, bias, to) = (&norm.weight, &norm.bias, Some(&mut *into));
        kernels.layer_norm(
            stream, &index_k, weight, bias, to, None, rows, INDEX_DIM, eps,
        )?;
        let budget = model.budget();
        Ok(Self::One(
            kv,
            Attend {
                first,
                rows,
                budget,
            },
        ))
    }

    /// Of the pass's rows only `mine`, of a wide one.
    fn within(mut self, mine: &Range<usize>) -> Self {
        if let Self::One(_, at) = &mut self {
            (at.first, at.rows) = (at.first + mine.start, mine.len());
        }
        self
    }

    /// Whether a row has more than `budget` positions to read.
    fn listed(&self, budget: usize) -> bool {
        match self {
            Self::One(_, at) => at.dense_rows() < at.rows,
            Self::Each(rows) => rows.iter().any(|row| row.at + 1 > budget),
        }
    }
}
