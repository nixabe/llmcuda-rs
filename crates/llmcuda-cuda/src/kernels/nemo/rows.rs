//! What runs a row at a time: the streams, the activation, the norms, the
//! router and the recurrent layer.

use std::sync::Arc;

use cudarc::driver::DeviceRepr;
use llmcuda_backend::{Backend, Element, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::super::muse::{Act22, need_planes, push_planes};
use super::kernels::NemoKernels;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// Threads of a row kernel, and the widest row one takes. Mirror
/// `NEMO_THREADS` and `NEMO_PER`.
const ROW_THREADS: u32 = 1024;
pub const MAX_ROW: usize = 4096;

/// Experts the router picks among, at most, and picks.
const MAX_EXPERTS: usize = 512;
const MAX_USED: usize = 32;

/// How a block's output enters the three residual streams: a row of `mix` a
/// stream over the streams as they were, and the output's weight in it.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamWrite {
    pub mix: [f32; 9],
    pub weight: [f32; 3],
}

/// A block's end: how its output enters the streams, the output, and a
/// second one added to it.
pub type BlockOutput<'a> = (
    &'a StreamWrite,
    &'a CudaSlice<f32>,
    Option<&'a CudaSlice<f32>>,
);

/// What a block reads of the streams: a weight a stream, then an RMS norm.
pub struct StreamRead<'a> {
    pub weight: [f32; 3],
    pub norm: &'a CudaSlice<f32>,
    pub out16: Option<&'a mut CudaSlice<u16>>,
    pub out32: Option<&'a mut CudaSlice<f32>>,
}

/// `NemoRead` of `rows.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct ReadArg {
    weight: [f32; 3],
    pad: i32,
    norm: u64,
    out16: u64,
    out32: u64,
}

// SAFETY: `repr(C)`, with the field order and sizes of `rows.cuh`'s
// `NemoWrite` and `NemoRead`, whose pointers are 64-bit addresses.
unsafe impl DeviceRepr for StreamWrite {}
// SAFETY: as above.
unsafe impl DeviceRepr for ReadArg {}

impl ReadArg {
    const NONE: Self = Self {
        weight: [0.0; 3],
        pad: 0,
        norm: 0,
        out16: 0,
        out32: 0,
    };

    fn of(
        read: Option<&StreamRead<'_>>,
        stream: &Arc<CudaStream>,
        rows: usize,
        n: usize,
    ) -> Result<Self, InklingError> {
        let Some(r) = read else {
            return Ok(Self::NONE);
        };
        need("stream read norm", r.norm.len(), n)?;
        let address = |len: Option<usize>| match len {
            Some(len) => need("stream read output", len, rows * n),
            None => Ok(()),
        };
        address(r.out16.as_ref().map(|o| o.len()))?;
        address(r.out32.as_ref().map(|o| o.len()))?;
        Ok(Self {
            weight: r.weight,
            pad: 0,
            norm: Cuda::address(r.norm, stream).raw(),
            out16: r
                .out16
                .as_ref()
                .map_or(0, |o| Cuda::address(&**o, stream).raw()),
            out32: r
                .out32
                .as_ref()
                .map_or(0, |o| Cuda::address(&**o, stream).raw()),
        })
    }
}

fn address<T: Element>(slice: Option<&CudaSlice<T>>, stream: &Arc<CudaStream>) -> u64 {
    slice.map_or(0, |s| Cuda::address(s, stream).raw())
}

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

/// A recurrent head's widths, which the kernels are built for: its keys,
/// its values and the updates a token makes.
pub const DELTA_KEY: usize = 128;
pub const DELTA_VALUE: usize = 64;
pub const DELTA_STEPS: usize = 3;
/// Floats a token leaves a head after the convolution. Mirrors `ND_REC`.
pub const DELTA_RECORD: usize = DELTA_KEY + DELTA_STEPS * (DELTA_KEY + DELTA_VALUE);
/// Warps a block of the scan; four columns a warp.
const SCAN_WARPS: usize = 4;

/// The three projections of a pass's rows, as computed: the queries
/// `[rows][heads * 128]`, the keys and the values `[rows][3][heads][..]`.
#[derive(Debug, Clone, Copy)]
pub struct DeltaInputs<'a> {
    pub q: &'a CudaSlice<f32>,
    pub k: &'a CudaSlice<f32>,
    pub v: &'a CudaSlice<f32>,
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

impl NemoKernels {
    /// The streams a row enters with: `x` `[rows][n]` three times, into `h`
    /// `[rows][3][n]`.
    pub fn fan_out(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        h: &mut CudaSlice<f32>,
        rows: usize,
        n: usize,
    ) -> Result<(), InklingError> {
        need("fan out x", x.len(), rows * n)?;
        need("fan out h", h.len(), 3 * rows * n)?;
        if rows == 0 {
            return Ok(());
        }
        let (rows_i, n_i) = (rows as i64, n as i32);
        let mut l = Cuda::launch(stream, &self.fan_out);
        l.arg(x).arg(&mut *h).arg(&rows_i).arg(&n_i);
        // SAFETY: a thread an element below `rows * n`, lengths checked.
        unsafe { l.launch(cfg(((rows * n).div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// The end of a block and the start of the next: with `write`, `h`
    /// `[rows][3][n]` takes in the block's output `u` (plus `u2`)
    /// (`nemochonk::stream_write`); then each of `reads` is one block's
    /// input (`nemochonk::stream_read`, then an RMS norm).
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        stream: &Arc<CudaStream>,
        h: &mut CudaSlice<f32>,
        write: Option<BlockOutput<'_>>,
        reads: [Option<StreamRead<'_>>; 2],
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), InklingError> {
        if n > MAX_ROW {
            return Err(InklingError::Shape("a row the stream kernel holds"));
        }
        need("step h", h.len(), 3 * rows * n)?;
        let none = StreamWrite {
            mix: [0.0; 9],
            weight: [0.0; 3],
        };
        let (w, u, u2) = write.map_or((&none, None, None), |(w, u, u2)| (w, Some(u), u2));
        for u in u.iter().chain(u2.iter()) {
            need("step output", u.len(), rows * n)?;
        }
        if rows == 0 {
            return Ok(());
        }
        let r0 = ReadArg::of(reads[0].as_ref(), stream, rows, n)?;
        let r1 = ReadArg::of(reads[1].as_ref(), stream, rows, n)?;
        let (u, u2) = (address(u, stream), address(u2, stream));
        let n_i = n as i32;
        let mut l = Cuda::launch(stream, &self.step);
        l.arg(&mut *h)
            .arg(&u)
            .arg(&u2)
            .value(w)
            .value(&r0)
            .value(&r1)
            .arg(&n_i)
            .arg(&eps);
        // SAFETY: a block a row; every buffer holds `rows` rows, checked
        // above, and the ones reached by address are borrowed until the
        // launch is on `stream`, which orders it.
        unsafe { l.launch(cfg((rows, 1, 1), ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// `relu(16 tanh(x / 16))^2` of `[rows][n]`, into binary16, fp32 and/or
    /// the planes (`nemochonk::activation`).
    #[allow(clippy::too_many_arguments)]
    pub fn activate(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        planes: Option<&mut Act22>,
        rows: usize,
        n: usize,
    ) -> Result<(), InklingError> {
        need("activation x", x.len(), rows * n)?;
        if let Some(o) = &out16 {
            need("activation out16", o.len(), rows * n)?;
        }
        if let Some(o) = &out32 {
            need("activation out32", o.len(), rows * n)?;
        }
        need_planes(&planes, rows * n, n)?;
        if rows == 0 {
            return Ok(());
        }
        let (a16, a32) = (
            address(out16.as_deref(), stream),
            address(out32.as_deref(), stream),
        );
        let (count, null) = ((rows * n) as i64, 0u64);
        let mut l = Cuda::launch(stream, &self.act);
        l.arg(x).arg(&a16).arg(&a32);
        push_planes(&mut l, &planes, &null);
        l.arg(&count);
        // SAFETY: a thread an element, whole warps for the planes, every
        // length checked above; the outputs are borrowed to here.
        unsafe { l.launch(cfg(((rows * n).div_ceil(256), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// Route `rows` rows of `logits` `[rows][n]`: `used` experts each into
    /// `ids` and their weights, best first (`nemochonk::route`).
    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        stream: &Arc<CudaStream>,
        logits: &CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        ids: &mut CudaSlice<i32>,
        weights: &mut CudaSlice<f32>,
        rows: usize,
        n: usize,
        used: usize,
        scale: f32,
        bias_on_logits: bool,
    ) -> Result<(), InklingError> {
        if n > MAX_EXPERTS || used > MAX_USED.min(n) {
            return Err(InklingError::Shape("at most 512 experts, 32 of them used"));
        }
        need("route logits", logits.len(), rows * n)?;
        need("route bias", bias.len(), n)?;
        need("route ids", ids.len(), rows * used)?;
        need("route weights", weights.len(), rows * used)?;
        if rows == 0 {
            return Ok(());
        }
        let (n_i, used_i, on) = (n as i32, used as i32, i32::from(bias_on_logits));
        let mut l = Cuda::launch(stream, &self.route);
        l.arg(logits)
            .arg(bias)
            .arg(&mut *ids)
            .arg(&mut *weights)
            .arg(&n_i)
            .arg(&used_i)
            .arg(&scale)
            .arg(&on);
        // SAFETY: a block a row, lengths checked above.
        unsafe { l.launch(cfg((rows, 1, 1), MAX_EXPERTS as u32, 0)) }?;
        Ok(())
    }

    /// The routed experts' outputs `y` `[rows][used][n]` summed at
    /// `weights`, then an RMS norm, into binary16 and/or fp32.
    #[allow(clippy::too_many_arguments)]
    pub fn combine(
        &self,
        stream: &Arc<CudaStream>,
        y: &CudaSlice<f32>,
        weights: &CudaSlice<f32>,
        norm: &CudaSlice<f32>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        rows: usize,
        used: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), InklingError> {
        if n > ROW_THREADS as usize {
            return Err(InklingError::Shape("a latent row of a thread a value"));
        }
        need("combine y", y.len(), rows * used * n)?;
        need("combine weights", weights.len(), rows * used)?;
        need("combine norm", norm.len(), n)?;
        if let Some(o) = &out16 {
            need("combine out16", o.len(), rows * n)?;
        }
        if let Some(o) = &out32 {
            need("combine out32", o.len(), rows * n)?;
        }
        if rows == 0 {
            return Ok(());
        }
        let (a16, a32) = (
            address(out16.as_deref(), stream),
            address(out32.as_deref(), stream),
        );
        let (used_i, n_i) = (used as i32, n as i32);
        let mut l = Cuda::launch(stream, &self.combine);
        l.arg(y)
            .arg(weights)
            .arg(norm)
            .arg(&a16)
            .arg(&a32)
            .arg(&used_i)
            .arg(&n_i)
            .arg(&eps);
        // SAFETY: a block a row, lengths checked above; the outputs are
        // borrowed to here.
        unsafe { l.launch(cfg((rows, 1, 1), ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// The recurrent layer from its projections to its output projection's
    /// input, advancing one sequence's convolution history `[3][channels]`
    /// and state `[heads][64][128]`:
    /// `conv::causal_depthwise_conv1d`, SiLU, `nemochonk::delta_product` a
    /// token, then the gated norm a head.
    ///
    /// `mixed` is scratch of `rows * heads *` [`DELTA_RECORD`] and `out` of
    /// `rows * heads *` [`DELTA_VALUE`] floats, which is left holding the
    /// rule's own output.
    #[allow(clippy::too_many_arguments)]
    pub fn delta(
        &self,
        stream: &Arc<CudaStream>,
        x: DeltaInputs<'_>,
        alpha: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        w: DeltaWeights<'_>,
        hist: &mut CudaSlice<f32>,
        state: &mut CudaSlice<f32>,
        mixed: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        heads: usize,
    ) -> Result<(), InklingError> {
        let channels = heads * DELTA_RECORD;
        x.check(heads, rows)?;
        need("delta conv", w.conv.len(), 4 * channels)?;
        need("delta dt", w.dt.len(), heads)?;
        need("delta a", w.a.len(), heads)?;
        need("delta alpha", alpha.len(), rows * heads)?;
        need("delta beta", beta.len(), rows * heads * DELTA_STEPS)?;
        need("delta history", hist.len(), 3 * channels)?;
        need("delta state", state.len(), heads * DELTA_KEY * DELTA_VALUE)?;
        need("delta mixed", mixed.len(), rows * channels)?;
        need("delta out", out.len(), rows * heads * DELTA_VALUE)?;
        if rows == 0 {
            return Ok(());
        }
        let (heads_i, rows_i) = (heads as i32, rows as i32);
        let mut l = Cuda::launch(stream, &self.conv);
        l.arg(x.q)
            .arg(x.k)
            .arg(x.v)
            .arg(w.conv)
            .arg(&*hist)
            .arg(&mut *mixed)
            .arg(&heads_i)
            .arg(&rows_i);
        // SAFETY: a block a head of a row, lengths checked above.
        unsafe { l.launch(cfg((heads, rows, 1), 192, 0)) }?;
        let mut l = Cuda::launch(stream, &self.carry);
        l.arg(x.q)
            .arg(x.k)
            .arg(x.v)
            .arg(&mut *hist)
            .arg(&heads_i)
            .arg(&rows_i);
        // SAFETY: a thread a channel, after the convolution on `stream`.
        unsafe { l.launch(cfg((channels.div_ceil(256), 1, 1), 256, 0)) }?;
        let mut l = Cuda::launch(stream, &self.scan);
        l.arg(&*mixed)
            .arg(alpha)
            .arg(beta)
            .arg(w.dt)
            .arg(w.a)
            .arg(&mut *state)
            .arg(&mut *out)
            .arg(&heads_i)
            .arg(&rows_i)
            .arg(&w.decay_min);
        let blocks = DELTA_VALUE / (4 * SCAN_WARPS);
        // SAFETY: a lane its own rows of a column of the state; every
        // length checked above.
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
        gate: &CudaSlice<f32>,
        norm: &CudaSlice<f32>,
        out16: Option<&mut CudaSlice<u16>>,
        out32: Option<&mut CudaSlice<f32>>,
        planes: Option<&mut Act22>,
        rows: usize,
        heads: usize,
        eps: f32,
    ) -> Result<(), InklingError> {
        let n = heads * DELTA_VALUE;
        need("gated norm x", x.len(), rows * n)?;
        need("gated norm gate", gate.len(), rows * n)?;
        need("gated norm weight", norm.len(), n)?;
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
        l.arg(x).arg(gate).arg(norm).arg(&a16).arg(&a32);
        push_planes(&mut l, &planes, &null);
        l.arg(&heads_i).arg(&rows_i).arg(&eps);
        // SAFETY: a warp a head of a row, lengths checked above; the
        // outputs are borrowed to here.
        unsafe { l.launch(cfg(((rows * heads).div_ceil(8), 1, 1), 256, 0)) }?;
        Ok(())
    }
}
