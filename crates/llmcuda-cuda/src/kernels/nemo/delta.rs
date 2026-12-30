//! The recurrent layer: its launches for a wide pass, and the one for a
//! narrow pass.

use std::sync::Arc;

use cudarc::driver::DeviceRepr;
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::super::muse::{Act22, need_planes, push_planes};
use super::each::NOWHERE;
use super::kernels::NemoKernels;
use super::products::GEMV_MAX_ROWS;
use super::rows::address;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// The recurrent layer's weights that are not matrices.
#[derive(Debug, Clone, Copy)]
pub struct DeltaWeights<'a> {
    /// `[channels][4]`, the current token's tap last.
    pub conv: &'a CudaSlice<f32>,
    /// `[heads]`: the offset and the factor of the log decay.
    pub dt: &'a CudaSlice<f32>,
    pub a: &'a CudaSlice<f32>,
    /// Bounds the log decay from below when it is negative.
    pub decay_min: f32,
}

/// What the rule's output goes through: the gate's projection
/// `[rows][heads * 64]`, and the norm's weight `[heads * 64]`.
#[derive(Debug, Clone, Copy)]
pub struct DeltaGate<'a> {
    pub gate: &'a CudaSlice<f32>,
    pub norm: &'a CudaSlice<f32>,
    pub eps: f32,
}

/// What a sequence keeps of a recurrent layer: the convolution's last three
/// rows `[3][channels]`, and the state `[heads][64][128]`.
pub struct DeltaCarried<'a> {
    pub hist: &'a mut CudaSlice<f32>,
    pub state: &'a mut CudaSlice<f32>,
}

/// One sequence's rows of a narrow pass, which follow each other, and what it
/// carries from one to the next.
pub struct DeltaRun<'a> {
    pub of: DeltaCarried<'a>,
    pub rows: usize,
}

/// `NdRuns` of `turn.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct RunsArg {
    hist: [u64; GEMV_MAX_ROWS],
    state: [u64; GEMV_MAX_ROWS],
    end: [i32; GEMV_MAX_ROWS],
}

// SAFETY: `repr(C)`, with the field order and sizes of `turn.cuh`'s
// `NdRuns`, whose addresses are 64-bit.
unsafe impl DeviceRepr for RunsArg {}

/// Where a narrow pass leaves what is carried as it is after each row but a
/// sequence's last: the history and then the state of the `i`th such row of
/// the pass at `at + i * apart` of `floats`.
pub struct DeltaKept<'a> {
    pub floats: &'a mut CudaSlice<f32>,
    pub at: usize,
    pub apart: usize,
}

/// A recurrent head's widths, which the kernels are built for: its keys,
/// its values and the updates a token makes.
pub const DELTA_KEY: usize = 128;
pub const DELTA_VALUE: usize = 64;
pub const DELTA_STEPS: usize = 3;
/// Floats a token leaves a head after the convolution. Mirrors `ND_REC`.
pub const DELTA_RECORD: usize = DELTA_KEY + DELTA_STEPS * (DELTA_KEY + DELTA_VALUE);
/// What the scan has beside a record: `ND_GATE`.
const DELTA_GATES: usize = 12;
/// Columns of a head's state that a warp of the scan has. Mirrors
/// `ND_COLS`.
const SCAN_COLS: usize = 8;
/// Warps of a block of it: half of a head's.
const SCAN_WARPS: usize = 4;
/// Rows of a head that a block of the convolution walks down. Mirrors
/// `ND_RUN`.
const CONV_RUN: usize = 16;

/// The three projections of a pass's rows, as computed: the queries
/// `[rows][heads * 128]`, the keys and the values `[rows][3][heads][..]`.
#[derive(Debug, Clone, Copy)]
pub struct DeltaInputs<'a> {
    pub q: &'a CudaSlice<f32>,
    pub k: &'a CudaSlice<f32>,
    pub v: &'a CudaSlice<f32>,
}

/// The decay's projection `[rows][heads]` and the rates' `[rows][3][heads]`.
#[derive(Debug, Clone, Copy)]
pub struct DeltaRates<'a> {
    pub alpha: &'a CudaSlice<f32>,
    pub beta: &'a CudaSlice<f32>,
}

impl DeltaInputs<'_> {
    fn check(&self, heads: usize, rows: usize) -> Result<(), InklingError> {
        need("delta q", self.q.len(), rows * heads * DELTA_KEY)?;
        need(
            "delta k",
            self.k.len(),
            rows * heads * DELTA_STEPS * DELTA_KEY,
        )?;
        need(
            "delta v",
            self.v.len(),
            rows * heads * DELTA_STEPS * DELTA_VALUE,
        )
    }
}

impl DeltaGate<'_> {
    fn check(&self, rows: usize, heads: usize) -> Result<(), InklingError> {
        let n = heads * DELTA_VALUE;
        need("delta gate", self.gate.len(), rows * n)?;
        need("delta norm", self.norm.len(), n)
    }
}

impl DeltaCarried<'_> {
    fn check(&self, heads: usize) -> Result<(), InklingError> {
        need("delta history", self.hist.len(), 3 * heads * DELTA_RECORD)?;
        let state = heads * DELTA_KEY * DELTA_VALUE;
        need("delta state", self.state.len(), state)
    }
}

fn check(
    x: DeltaInputs<'_>,
    r: DeltaRates<'_>,
    w: DeltaWeights<'_>,
    rows: usize,
    heads: usize,
) -> Result<(), InklingError> {
    let channels = heads * DELTA_RECORD;
    x.check(heads, rows)?;
    need("delta conv", w.conv.len(), 4 * channels)?;
    need("delta dt", w.dt.len(), heads)?;
    need("delta a", w.a.len(), heads)?;
    need("delta alpha", r.alpha.len(), rows * heads)?;
    need("delta beta", r.beta.len(), rows * heads * DELTA_STEPS)
}

impl NemoKernels {
    /// Floats [`Self::delta`] works in for `rows` rows: a record a head of
    /// each, and its gates and products of keys.
    pub fn delta_workspace(rows: usize, heads: usize) -> usize {
        rows * heads * (DELTA_RECORD + DELTA_GATES)
    }

    /// The recurrent layer from its projections to its output projection's
    /// input, advancing one sequence's convolution history `[3][channels]`
    /// and state `[heads][64][128]`:
    /// `conv::causal_depthwise_conv1d`, SiLU, `nemochonk::delta_product` a
    /// token, then the gated norm a head.
    ///
    /// `mixed` is scratch of [`Self::delta_workspace`] floats and `out` of
    /// `rows * heads *` [`DELTA_VALUE`], which is left holding the rule's own
    /// output.
    #[allow(clippy::too_many_arguments)]
    pub fn delta(
        &self,
        stream: &Arc<CudaStream>,
        x: DeltaInputs<'_>,
        r: DeltaRates<'_>,
        w: DeltaWeights<'_>,
        of: DeltaCarried<'_>,
        mixed: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
    ) -> Result<(), InklingError> {
        let DeltaCarried { hist, state } = of;
        self.delta_records(stream, x, r, w, hist, mixed, rows, heads)?;
        self.delta_scan(stream, mixed, state, out, rows, heads)
    }

    /// The first part of [`Self::delta`]: what the rule reads of every row,
    /// into `mixed`, and the history moved on.
    #[allow(clippy::too_many_arguments)]
    pub fn delta_records(
        &self,
        stream: &Arc<CudaStream>,
        x: DeltaInputs<'_>,
        r: DeltaRates<'_>,
        w: DeltaWeights<'_>,
        hist: &mut CudaSlice<f32>,
        mixed: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
    ) -> Result<(), InklingError> {
        let channels = heads * DELTA_RECORD;
        check(x, r, w, rows, heads)?;
        need("delta history", hist.len(), 3 * channels)?;
        need(
            "delta mixed",
            mixed.len(),
            Self::delta_workspace(rows, heads),
        )?;
        if rows == 0 {
            return Ok(());
        }
        let (heads_i, rows_i) = (heads as i32, rows as i32);
        let gates = Cuda::address(&*mixed, stream).raw() + (4 * rows * channels) as u64;
        let mut l = Cuda::launch(stream, &self.conv);
        l.arg(x.q)
            .arg(x.k)
            .arg(x.v)
            .arg(w.conv)
            .arg(&*hist)
            .arg(r.alpha)
            .arg(r.beta)
            .arg(w.dt)
            .arg(w.a)
            .arg(&mut *mixed)
            .arg(&gates)
            .arg(&heads_i)
            .arg(&rows_i)
            .arg(&w.decay_min);
        // SAFETY: a block a run of rows of a head, and the gates behind the
        // records in `mixed`, lengths checked above.
        unsafe { l.launch(cfg((heads, rows.div_ceil(CONV_RUN), 1), 192, 0)) }?;
        let mut l = Cuda::launch(stream, &self.carry);
        l.arg(x.q)
            .arg(x.k)
            .arg(x.v)
            .arg(&mut *hist)
            .arg(&heads_i)
            .arg(&rows_i);
        // SAFETY: a thread a channel, after the convolution on `stream`.
        unsafe { l.launch(cfg((channels.div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// The rest of it: the rule over the rows, one after another.
    ///
    /// It takes its time for the order of the rows and not for the card, most
    /// of which is free for a kernel that begins behind it on another stream.
    pub fn delta_scan(
        &self,
        stream: &Arc<CudaStream>,
        mixed: &CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
    ) -> Result<(), InklingError> {
        need(
            "delta mixed",
            mixed.len(),
            Self::delta_workspace(rows, heads),
        )?;
        need("delta state", state.len(), heads * DELTA_KEY * DELTA_VALUE)?;
        need("delta out", out.len(), rows * heads * DELTA_VALUE)?;
        if rows == 0 {
            return Ok(());
        }
        let (heads_i, rows_i) = (heads as i32, rows as i32);
        let records = 4 * rows * heads * DELTA_RECORD;
        let gates = Cuda::address(mixed, stream).raw() + records as u64;
        let mut l = Cuda::launch(stream, &self.scan);
        l.arg(mixed)
            .arg(&gates)
            .arg(state)
            .arg(out)
            .arg(&heads_i)
            .arg(&rows_i);
        // SAFETY: a block its own columns of the state; every length checked
        // above.
        let blocks = DELTA_VALUE / (SCAN_COLS * SCAN_WARPS);
        unsafe { l.launch(cfg((heads, blocks, 1), 32 * SCAN_WARPS as u32, 0)) }?;
        Ok(())
    }

    /// `rms_norm(x * silu(gate), norm, eps)` a head of `[rows][heads][64]`,
    /// into binary16 and/or the planes.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        g: DeltaGate<'_>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        planes: Option<&mut Act22>,
        rows: usize,
        heads: usize,
    ) -> Result<(), InklingError> {
        let n = heads * DELTA_VALUE;
        need("gated norm x", x.len(), rows * n)?;
        g.check(rows, heads)?;
        if let Some(o) = &out16 {
            need("gated norm out16", o.len(), rows * n)?;
        }
        if let Some(o) = &out32 {
            need("gated norm out32", o.len(), rows * n)?;
        }
        need_planes(&planes, rows * n, n)?;
        if rows == 0 {
            return Ok(());
        }
        let (a16, a32) = (
            address(out16.as_deref(), stream),
            address(out32.as_deref(), stream),
        );
        let (heads_i, rows_i, null) = (heads as i32, rows as i32, 0u64);
        let mut l = Cuda::launch(stream, &self.gated_norm);
        l.arg(x).arg(g.gate).arg(g.norm).arg(&a16).arg(&a32);
        push_planes(&mut l, &planes, &null);
        l.arg(&heads_i).arg(&rows_i).arg(&g.eps);
        // SAFETY: a warp a head of a row, lengths checked above; the
        // outputs are borrowed to here.
        unsafe { l.launch(cfg(((rows * heads).div_ceil(8), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// [`Self::delta`] and [`Self::gated_norm`] in one launch, the same bits,
    /// for a pass so narrow that each of their four is over before the next
    /// has begun, of the rows of one sequence or of several, `runs`, one's
    /// after the other's; and `kept`, what is carried after each row.
    #[allow(clippy::too_many_arguments)]
    pub fn delta_narrow(
        &self,
        stream: &Arc<CudaStream>,
        x: DeltaInputs<'_>,
        r: DeltaRates<'_>,
        w: DeltaWeights<'_>,
        g: DeltaGate<'_>,
        runs: &mut [DeltaRun<'_>],
        kept: Option<DeltaKept<'_>>,
        out32: Option<&mut CudaSlice<f32>>,
        planes: Option<&mut Act22>,
        heads: usize,
    ) -> Result<(), InklingError> {
        if runs.is_empty() || runs.len() > GEMV_MAX_ROWS {
            return Err(InklingError::Shape("the rows of a few sequences"));
        }
        let (mut arg, mut rows) = (RunsArg::default(), 0);
        for (i, run) in runs.iter_mut().enumerate() {
            run.of.check(heads)?;
            rows += run.rows;
            arg.hist[i] = Cuda::address(&*run.of.hist, stream).raw();
            arg.state[i] = Cuda::address(&*run.of.state, stream).raw();
            arg.end[i] = rows as i32;
        }
        check(x, r, w, rows, heads)?;
        g.check(rows, heads)?;
        let (mut kept_at, mut apart) = (0u64, 0i64);
        let count = rows - runs.len().min(rows);
        if let Some(k) = &kept
            && count > 0
        {
            let one = heads * (3 * DELTA_RECORD + DELTA_VALUE * DELTA_KEY);
            if count > 1 && k.apart < one {
                return Err(InklingError::Shape("kept rows apart from each other"));
            }
            let end = k.at + (count - 1) * k.apart + one;
            need("delta kept", k.floats.len(), end)?;
            let floats = Cuda::address(&*k.floats, stream);
            (kept_at, apart) = (floats.element::<f32>(k.at).raw(), k.apart as i64);
        }
        let n = heads * DELTA_VALUE;
        if let Some(o) = &out32 {
            need("delta out32", o.len(), rows * n)?;
        }
        need_planes(&planes, rows * n, n)?;
        if rows == 0 {
            return Ok(());
        }
        let a32 = address(out32.as_deref(), stream);
        let (heads_i, null) = (heads as i32, 0u64);
        let mut l = Cuda::launch(stream, &self.turn);
        l.arg(x.q)
            .arg(x.k)
            .arg(x.v)
            .arg(w.conv)
            .arg(&NOWHERE)
            .value(&arg)
            .arg(r.alpha)
            .arg(r.beta)
            .arg(w.dt)
            .arg(w.a)
            .arg(g.gate)
            .arg(g.norm)
            .arg(&a32);
        push_planes(&mut l, &planes, &null);
        l.arg(&heads_i).arg(&w.decay_min).arg(&g.eps);
        l.arg(&kept_at).arg(&apart);
        // SAFETY: a block a head of a sequence, of its state, its history and
        // its rows, and of what is kept of each; the sequences' are not each
        // other's, being borrowed apart. Lengths checked above, and the
        // outputs borrowed to here.
        unsafe { l.launch(cfg((heads, runs.len(), 1), 256, 0)) }?;
        Ok(())
    }
}
