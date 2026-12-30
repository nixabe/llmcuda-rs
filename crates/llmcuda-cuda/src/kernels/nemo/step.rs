//! The streams' step of a narrow pass, and what of it is between two cards
//! that work on the pass.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use cudarc::driver::DeviceRepr;
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg, need};
use super::super::muse::{Act22, need_planes, push_planes};
use super::kernels::NemoKernels;
use super::products::GEMV_MAX_ROWS;
use super::rows::{MAX_ROW, ReadArg, StreamRead, StreamWrite, address};
use crate::comm::{WireIn, WireOut};
use crate::dev::{Cuda, CudaContext, CudaSlice, CudaStream};

/// Threads of a block, and blocks of a row. Mirror `NX_THREADS`, and
/// `NEMO_WARPS / NX_WARPS`.
pub(super) const THREADS: u32 = 128;
pub(super) const BLOCKS: usize = 8;
/// Words a row's blocks have for each other: two sums of 32 warps.
const MEET: usize = 2 * 32;
/// Launches that have words of their own, whatever streams they are on.
const LAUNCHES: usize = 4;

/// Where a row's blocks leave their sums for each other.
pub(super) struct Meet {
    words: CudaSlice<u64>,
    turn: AtomicU32,
    /// Where the products of a pass's streams, two, leave what a step behind
    /// them takes, `[2][rows][n]`.
    made: CudaSlice<u64>,
}

impl Meet {
    pub(super) fn new(ctx: &Arc<CudaContext>) -> Result<Self, InklingError> {
        let stream = Cuda::default_stream(ctx);
        let words = Cuda::alloc_zeros(&stream, LAUNCHES * GEMV_MAX_ROWS * MEET)?;
        let made = Cuda::alloc_zeros(&stream, 2 * GEMV_MAX_ROWS * MAX_ROW)?;
        // Of any stream's launches from here on.
        Cuda::synchronize(&stream)?;
        Ok(Self {
            words,
            turn: AtomicU32::new(0),
            made,
        })
    }

    /// Where a product of the pass's first stream leaves its output, or one of
    /// its second.
    pub(super) fn made(&self, stream: &Arc<CudaStream>, second: bool) -> u64 {
        let at = usize::from(second) * GEMV_MAX_ROWS * MAX_ROW;
        Cuda::address(&self.made, stream).element::<u64>(at).raw()
    }

    /// The next launch's words, and its number.
    pub(super) fn next(&self, stream: &Arc<CudaStream>) -> (u64, u32) {
        // Zero is what the words start with.
        let turn = self.turn.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let turn = turn.max(1);
        let slot = turn as usize % LAUNCHES * GEMV_MAX_ROWS * MEET;
        let at = Cuda::address(&self.words, stream).raw();
        (at + (slot * size_of::<u64>()) as u64, turn)
    }
}

/// A block's end where some or all of its output may be another card's.
pub type WiredOutput<'a> = (
    &'a StreamWrite,
    Option<&'a CudaSlice<f32>>,
    Option<&'a CudaSlice<f32>>,
);

/// What of a step or a norm two cards have for each other: `NemoBetween` of
/// `step.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Between {
    /// A block's output, or what is to be added to the one here.
    pub take: WireIn,
    /// The one here, for the other card to add to its own.
    pub part: WireOut,
    /// The first read's rows.
    pub leave: WireOut,
}

// SAFETY: `repr(C)` with the fields of `step.cuh`'s.
unsafe impl DeviceRepr for Between {}

impl Between {
    pub const NONE: Self = Self {
        take: WireIn::NONE,
        part: WireOut::NONE,
        leave: WireOut::NONE,
    };
}

impl NemoKernels {
    /// [`Self::step`] of at most [`GEMV_MAX_ROWS`] rows, of two cards that
    /// share a pass. The block's output is `u`, what the other sends, or the
    /// sum of both.
    ///
    /// # Safety
    /// The message taken is to this stream's card and those left to the
    /// other, all `[rows][n]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn step_between(
        &self,
        stream: &Arc<CudaStream>,
        h: &mut CudaSlice<f32>,
        write: Option<WiredOutput<'_>>,
        reads: [Option<StreamRead<'_>>; 2],
        rows: usize,
        n: usize,
        eps: f32,
        between: Between,
    ) -> Result<(), InklingError> {
        if n > MAX_ROW || rows > GEMV_MAX_ROWS {
            return Err(InklingError::Shape("a few rows the stream kernel holds"));
        }
        need("step h", h.len(), 3 * rows * n)?;
        let none = StreamWrite {
            mix: [0.0; 9],
            weight: [0.0; 3],
        };
        let (w, u, u2) = write.unwrap_or((&none, None, None));
        for u in u.iter().chain(u2.iter()) {
            need("step output", u.len(), rows * n)?;
        }
        if rows == 0 {
            return Ok(());
        }
        let r0 = ReadArg::of(reads[0].as_ref(), stream, rows, n)?;
        let r1 = ReadArg::of(reads[1].as_ref(), stream, rows, n)?;
        let (u, u2) = (address(u, stream), address(u2, stream));
        let (meet, turn) = self.meet.next(stream);
        let n_i = n as i32;
        let mut l = Cuda::launch(stream, &self.step_narrow);
        l.arg(&mut *h)
            .arg(&u)
            .arg(&u2)
            .value(w)
            .value(&r0)
            .value(&r1)
            .arg(&n_i)
            .arg(&eps)
            .arg(&meet)
            .arg(&turn)
            .value(&between);
        // SAFETY: `BLOCKS` blocks a row; every buffer holds `rows` rows,
        // checked above, and the ones reached by address are borrowed until
        // the launch is on `stream`, which orders it. The words the blocks
        // meet at are this launch's: the last to have them was `LAUNCHES`
        // ago. The messages are the caller's to vouch for.
        unsafe { l.launch(cfg((BLOCKS, rows, 1), THREADS, 0)) }?;
        Ok(())
    }

    /// [`Self::norm`] of the sum of `x` and what the other card sends, to
    /// which `x` goes.
    ///
    /// # Safety
    /// As [`Self::step_between`]'s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn norm_between(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        w: &CudaSlice<f32>,
        out32: &mut CudaSlice<f32>,
        planes: &mut Act22,
        rows: usize,
        n: usize,
        eps: f32,
        between: Between,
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
        let mut l = Cuda::launch(stream, &self.norm_sum);
        l.arg(x).arg(w).arg(out32);
        push_planes(&mut l, &planes, &null);
        l.arg(&n_i).arg(&eps).value(&between);
        // SAFETY: a block a row, lengths checked above; the messages are the
        // caller's to vouch for.
        unsafe { l.launch(cfg((rows, 1, 1), 1024, 0)) }?;
        Ok(())
    }
}
