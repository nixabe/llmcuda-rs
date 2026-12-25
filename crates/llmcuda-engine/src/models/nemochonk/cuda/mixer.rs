//! A layer's mixer: the recurrence, or attention over the positions its
//! indexer keeps. Each reads the pass's normed rows and leaves its output.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::nemo::{
    Attend, DELTA_KEY, DELTA_STEPS, DELTA_VALUE, DeltaCarried, DeltaGate, DeltaInputs, DeltaKept,
    DeltaRates, DeltaWeights, HEAD_DIM, INDEX_DIM, INDEX_HEADS, NemoKernels, Q_HEADS,
};

use super::dims::Dims;
use super::model::{Attention, Recurrent};
use super::scratch::{Layout, Part};
use super::state::{LayerState, key_value};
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
    /// The convolved inputs.
    mixed: Part<f32>,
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
    pub(super) fn new(to: &mut Layout, dims: &Dims, width: usize, capacity: usize) -> Self {
        let (h, n, budget) = (dims.heads, dims.hidden, dims.budget);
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
            mixed: to.part(NemoKernels::delta_workspace(width, h)),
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
                scores: to.part(if sparse { SCORES.max(capacity) } else { 1 }),
                splits: to.part(NemoKernels::attention_workspace(1)),
            };
            (parts, InputPlan::new(to, width, width, n))
        });
        let pick = if sparse { width.min(PICK_ROWS) } else { 0 };
        Self {
            read,
            out,
            recurrent,
            attention,
            index_in,
            selected: if sparse { width * budget } else { 1 },
            pick: NemoKernels::pick_workspace(pick).max(1),
        }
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
        })
    }
}

impl MixerPass {
    /// The recurrence over the pass's rows `x`, from and into `state`.
    pub(super) fn recurrent(
        &mut self,
        p: &mut Products<'_>,
        w: &Recurrent,
        state: &mut LayerState,
        x: &Input,
        u: &Part<f32>,
        kept: Option<DeltaKept<'_>>,
    ) -> Res<()> {
        let LayerState::Recurrent { history, state } = state else {
            return Err(err("a recurrent layer without its state"));
        };
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let to = &self.recurrent;
        p.run_all(
            x,
            &[
                (&w.q, &to.q),
                (&w.k, &to.k),
                (&w.v, &to.v),
                (&w.gate, &to.gate),
                (&w.alpha, &to.alpha),
                (&w.beta, &to.beta),
            ],
        )?;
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
        let carried = DeltaCarried {
            hist: history,
            state,
        };
        let heads = model.heads();
        if is_narrow(rows) {
            let planes = Some(&mut self.out.planes);
            k.delta_narrow(
                stream, projected, rates, weights, gate, carried, kept, None, planes, rows, heads,
            )
            .map_err(err)?;
        } else {
            let (mut mixed, mut read) = (p.get(&to.mixed), p.get(&self.read));
            k.delta(
                stream, projected, rates, weights, carried, &mut mixed, &mut read, rows, heads,
            )
            .map_err(err)?;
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
        p.run(&w.out, &self.out, u)
    }

    /// Attention of the pass's rows `x`, the first at position `first`,
    /// which it appends to the caches in `state`.
    pub(super) fn attention(
        &mut self,
        p: &mut Products<'_>,
        w: &Attention,
        state: &mut LayerState,
        x: &Input,
        u: &Part<f32>,
        first: usize,
    ) -> Res<()> {
        let LayerState::Attention {
            row,
            keys,
            values,
            index,
        } = state
        else {
            return Err(err("an attention layer without its caches"));
        };
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let kernels = &model.nemo_kernels;
        let kv = key_value(stream, *row, keys, values, index);
        if first + rows > kv.capacity {
            return Err(err("a pass past the end of the caches"));
        }
        let to = &self.attention;
        p.run_all(
            x,
            &[
                (&w.q, &to.q),
                (&w.k, &to.k),
                (&w.v, &to.v),
                (&w.index_k, &to.index_k),
                (&w.index_weight, &to.index_weight),
            ],
        )?;
        let q16 = p.get(&to.q16);
        let q16_at = Cuda::address(&*q16, stream).raw();
        let from = (first * row.bytes()) as u64;
        // SAFETY: `q16` holds a pass's queries, and the caches rows up to
        // `first + rows`, checked above; all three are borrowed for this
        // sequence alone, on the one stream.
        unsafe {
            kernels.put16(stream, &p.get(&to.q), q16_at, rows * OUT_WIDTH)?;
            kernels.append(stream, &p.get(&to.k), *row, kv.keys + from, rows)?;
            kernels.append(stream, &p.get(&to.v), *row, kv.values + from, rows)?;
        }
        // SAFETY: rows of the cache below its capacity, checked above; the
        // view is gone before the cache is used again.
        let mut into = unsafe { subslice(stream, index, first * INDEX_DIM, rows * INDEX_DIM) };
        let eps = model.nemo.layer_norm_eps();
        let norm = &w.index_k_norm;
        kernels.layer_norm(
            stream,
            &p.get(&to.index_k),
            &norm.weight,
            &norm.bias,
            Some(&mut into),
            None,
            rows,
            INDEX_DIM,
            eps,
        )?;
        let at = Attend {
            first,
            rows,
            budget: model.budget(),
        };
        if at.dense_rows() < rows {
            self.select(p, w, x, kv.index, at)?;
        }
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let mut read = p.get(&self.read);
        // SAFETY: the caches hold `first + rows` positions, just written,
        // and `select` lists positions before each row's own.
        unsafe {
            kernels.attend(
                stream,
                &q16,
                kv,
                &self.selected,
                &mut read,
                &mut p.get(&self.attention.splits),
                at,
                scale,
            )
        }?;
        if is_narrow(rows) {
            kernels.quantize(stream, &read, &mut self.out.planes, rows, OUT_WIDTH)?;
        } else {
            let to = Cuda::address(&*p.get(&self.out.half), stream).raw();
            // SAFETY: `out` holds a pass of such rows, and nothing else
            // uses it until the product below.
            unsafe { kernels.put16(stream, &read, to, rows * OUT_WIDTH) }?;
        }
        p.run(&w.out, &self.out, u)
    }

    /// The positions each row past the budget reads.
    fn select(
        &mut self,
        p: &mut Products<'_>,
        w: &Attention,
        x: &Input,
        index: u64,
        at: Attend,
    ) -> Res<()> {
        let (stream, model, rows) = (p.stream, p.model, p.rows);
        let kernels = &model.nemo_kernels;
        let norm = &w.index_q_norm;
        let mut half = p.get(&self.index_in.half);
        kernels.layer_norm(
            stream,
            &p.get(&x.full),
            &norm.weight,
            &norm.bias,
            Some(&mut half),
            Some(&mut p.get(&self.index_in.full)),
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
        // SAFETY: `index` is this sequence's index keys, written up to
        // `at.first + at.rows` by the caller.
        unsafe {
            kernels.select(
                stream,
                &p.get(&to.index_q),
                // The indexer's input, which its product has read.
                &mut half,
                &p.get(&to.index_weight),
                index,
                &mut p.get(&to.scores),
                &mut self.pick,
                &mut self.selected,
                at,
                scale,
            )
        }
        .map_err(err)
    }
}
