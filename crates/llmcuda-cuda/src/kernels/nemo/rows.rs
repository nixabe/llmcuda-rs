//! What runs a row at a time: the streams, the activation and the router.

use std::sync::Arc;

use cudarc::driver::DeviceRepr;
use llmcuda_backend::{Backend, Element, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::super::moe_low::Quantized;
use super::super::muse::{Act22, need_planes, push_planes};
use super::kernels::NemoKernels;
use super::products::GEMV_MAX_ROWS;
use super::step::Between;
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
    pub planes: Option<&'a mut Act22>,
}

/// `NemoRead` of `rows.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct ReadArg {
    weight: [f32; 3],
    pad: i32,
    norm: u64,
    out16: u64,
    out32: u64,
    planes: [u64; 5],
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
        planes: [0; 5],
    };

    pub(super) fn of(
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
        need_planes(&r.planes, rows * n, n)?;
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
            planes: r.planes.as_ref().map_or([0; 5], |p| p.addresses(stream)),
        })
    }
}

pub(super) fn address<T: Element>(slice: Option<&CudaSlice<T>>, stream: &Arc<CudaStream>) -> u64 {
    slice.map_or(0, |s| Cuda::address(s, stream).raw())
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
        if rows <= GEMV_MAX_ROWS {
            let write = write.map(|(w, u, u2)| (w, Some(u), u2));
            // SAFETY: there are no messages.
            return unsafe {
                self.step_between(stream, h, write, reads, rows, n, eps, Between::NONE)
            };
        }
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

    /// `rms_norm(x, w, eps)` a row of `n`, a multiple of 32, in fp32 and in
    /// the planes [`Self::gemv`] reads.
    #[allow(clippy::too_many_arguments)]
    pub fn norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out32: &mut CudaSlice<f32>,
        planes: &mut Act22,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), InklingError> {
        if n > MAX_ROW {
            return Err(InklingError::Shape("a norm of at most 4,096 values"));
        }
        need("norm x", x.len(), rows * n)?;
        need("norm weight", w.len(), n)?;
        need("norm out32", out32.len(), rows * n)?;
        let planes = Some(planes);
        need_planes(&planes, rows * n, n)?;
        if rows == 0 {
            return Ok(());
        }
        let (n_i, null) = (n as i32, 0u64);
        let mut l = Cuda::launch(stream, &self.norm);
        l.arg(x).arg(w).arg(out32);
        push_planes(&mut l, &planes, &null);
        l.arg(&n_i).arg(&eps);
        // SAFETY: a block a row, lengths checked above.
        unsafe { l.launch(cfg((rows, 1, 1), ROW_THREADS, 0)) }?;
        Ok(())
    }

    /// Route `rows` rows of `logits` `[rows][n]`: `used` experts each into
    /// `ids` and their weights, best first (`nemochonk::route`). `beside` is
    /// quantized in the same launch: a narrow pass's rows for the experts.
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
        beside: Option<Quantized<'_>>,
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
        let kernel = if beside.is_some() {
            &self.route_quant
        } else {
            &self.route
        };
        let mut l = Cuda::launch(stream, kernel);
        l.arg(logits)
            .arg(bias)
            .arg(&mut *ids)
            .arg(&mut *weights)
            .arg(&n_i)
            .arg(&used_i)
            .arg(&scale)
            .arg(&on);
        let Some(q) = &beside else {
            // SAFETY: a block a row, lengths checked above.
            unsafe { l.launch(cfg((rows, 1, 1), MAX_EXPERTS as u32, 0)) }?;
            return Ok(());
        };
        need("route x", q.x.len(), rows * q.width)?;
        if !q.width.is_multiple_of(32) || q.rows < rows {
            return Err(InklingError::Shape("planes of whole blocks for every row"));
        }
        let k_i = q.width as i32;
        l.arg(q.x);
        q.planes.iter().for_each(|p| {
            l.arg(p);
        });
        l.arg(&k_i);
        let blocks = 1 + q.width.div_ceil(MAX_EXPERTS);
        // SAFETY: a block a row for the router and the rest for the planes,
        // which have the rows, as `Quantized`'s maker vouches; lengths
        // checked above.
        unsafe { l.launch(cfg((blocks, rows, 1), MAX_EXPERTS as u32, 0)) }?;
        Ok(())
    }
}
