//! The product that makes a block's output with the streams' step that takes
//! it, in one launch (`last.cuh`).

use std::sync::Arc;

use cudarc::driver::DeviceRepr;
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::super::muse::Act22;
use super::kernels::NemoKernels;
use super::plain::PLAIN_ROWS;
use super::products::{GEMV_MAX_ROWS, NemoWeight, TILE, WARPS, int};
use super::rows::{MAX_ROW, ReadArg, StreamRead, StreamWrite, address};
use super::stack::{StackWeight, WiredRun};
use super::step::{BLOCKS, Between, THREADS};
use crate::comm::WireOut;
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// A product with a matrix in Q8_0 that is still to be launched: with what
/// takes it, by [`NemoKernels::last`].
#[derive(Debug, Clone, Copy)]
pub struct LastProduct {
    /// Of the codes, their scales, and the activations' planes and scales.
    w: [u64; 2],
    x: [u64; 4],
    k: i32,
}

/// A product `[rows][n]`: one that a step takes as it is made, word by word
/// ([`NemoKernels::made`]), or one that is there already.
#[derive(Debug, Clone, Copy)]
pub struct Made {
    at: u64,
    /// Of its words, or zero for floats.
    turn: u32,
}

impl Made {
    /// One that is done before what takes it begins.
    pub fn before(stream: &Arc<CudaStream>, product: &CudaSlice<f32>) -> Self {
        let at = Cuda::address(product, stream).raw();
        Self { at, turn: 0 }
    }
}

/// `NemoLast` of `last.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct LastArg {
    w: [u64; 2],
    x: [u64; 4],
    made: u64,
    u2: u64,
    turn: u32,
    turn2: u32,
    k: i32,
    pad: i32,
}

// SAFETY: `repr(C)`, with the field order and sizes of `last.cuh`'s, whose
// pointers are 64-bit addresses.
unsafe impl DeviceRepr for LastArg {}

impl LastProduct {
    /// `y[r][n] = sum_k x[r][k] w[n][k]` for `rows` rows in `planes` and a
    /// matrix `[n_rows][k]`, if there is a kernel for it.
    pub fn new(
        stream: &Arc<CudaStream>,
        w: NemoWeight<'_>,
        planes: &Act22,
        rows: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<Option<Self>, InklingError> {
        let NemoWeight::Q8_0 { q, scales } = w else {
            return Ok(None);
        };
        w.format(n_rows, k)?;
        need("last planes", planes.elements, rows * k)?;
        let fits = k.is_multiple_of(256) && n_rows.is_multiple_of(TILE) && n_rows <= MAX_ROW;
        let (k_i, [hi, mid, lo, d, _]) = (int(k)?, planes.addresses(stream));
        Ok(fits.then(|| Self {
            w: [
                Cuda::address(q, stream).raw(),
                Cuda::address(scales, stream).raw(),
            ],
            x: [hi, mid, lo, d],
            k: k_i,
        }))
    }
}

impl NemoKernels {
    /// [`Self::gemv`] with a matrix in Q8_0, for a [`Self::last`] on another
    /// stream to take as it is made. There is room for one such product at a
    /// time.
    pub fn made(
        &self,
        stream: &Arc<CudaStream>,
        w: NemoWeight<'_>,
        planes: &Act22,
        rows: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<Made, InklingError> {
        w.format(n_rows, k)?;
        need("made planes", planes.elements, rows * k)?;
        if rows == 0 || rows > GEMV_MAX_ROWS || n_rows > MAX_ROW {
            return Err(InklingError::Shape("a few rows of a block's output"));
        }
        let made = Made {
            at: self.meet.made(stream, true),
            turn: self.meet.next(stream).1,
        };
        let run = core::iter::once(WiredRun {
            w: StackWeight::Nemo(w),
            rows: n_rows,
            some: n_rows,
            out: 0,
            apart: n_rows,
            to: WireOut::here(made.at, made.turn),
        });
        // SAFETY: the words are this one's until the next is launched.
        unsafe {
            match PLAIN_ROWS.contains(&rows) {
                true => self.plain(stream, planes, None, run, &[], rows, k),
                false => self.stack_formats(stream, planes, None, run, &[], rows, k),
            }
        }?;
        Ok(made)
    }

    /// `product`, which makes a block's output, and [`Self::step_between`]
    /// with it: the bits of the two one after the other. `beside` it are the
    /// routed experts' part of the output, if any.
    ///
    /// # Safety
    /// What `product` is to be made of is still there, on `stream`'s device,
    /// for `rows` rows of `n` products; `beside` was launched before this and
    /// is of as many.
    /// The messages are as [`Self::step_between`]'s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn last(
        &self,
        stream: &Arc<CudaStream>,
        product: LastProduct,
        h: &mut CudaSlice<f32>,
        write: &StreamWrite,
        beside: Option<Made>,
        reads: [Option<StreamRead<'_>>; 2],
        rows: usize,
        n: usize,
        eps: f32,
        between: Between,
    ) -> Result<(), InklingError> {
        if n > MAX_ROW || !(1..=GEMV_MAX_ROWS).contains(&rows) {
            return Err(InklingError::Shape("a few rows the stream kernel holds"));
        }
        need("last h", h.len(), 3 * rows * n)?;
        let r0 = ReadArg::of(reads[0].as_ref(), stream, rows, n)?;
        let r1 = ReadArg::of(reads[1].as_ref(), stream, rows, n)?;
        let (meet, turn) = self.meet.next(stream);
        let of = LastArg {
            w: product.w,
            x: product.x,
            made: self.meet.made(stream, false),
            u2: beside.map_or(0, |beside| beside.at),
            turn,
            turn2: beside.map_or(0, |beside| beside.turn),
            k: product.k,
            pad: 0,
        };
        let h = address(Some(&*h), stream);
        let n_i = n as i32;
        let blocks = n.div_ceil(TILE * WARPS) + rows * BLOCKS;
        let mut l = Cuda::launch(stream, &self.last[rows - 1]);
        l.value(&of)
            .arg(&h)
            .value(write)
            .value(&r0)
            .value(&r1)
            .arg(&n_i)
            .arg(&eps)
            .arg(&meet)
            .arg(&turn)
            .value(&between);
        // SAFETY: the product's blocks have their tiles of the matrix, whose
        // rows are the output's columns, and the step's are `step_between`'s;
        // the words are this launch's, for the one before it on the stream is
        // done with them. The rest is the caller's to vouch for.
        unsafe { l.launch(cfg((blocks, 1, 1), THREADS, 0)) }?;
        Ok(())
    }
}
