//! Several matrices times the same few rows, in one launch.

use std::sync::Arc;

use cudarc::driver::DeviceRepr;
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::hgemm::LowBit;
use super::super::inkling::{InklingError, cfg, need};
use super::super::muse::Act22;
use super::kernels::NemoKernels;
use super::plain::is_plain_for;
use super::products::{GEMV_MAX_ROWS, NemoWeight, TILE, WARPS, int};
use super::rows::address;
use crate::comm::{WireIn, WireOut};
use crate::dev::{Cuda, CudaFunction, CudaSlice, CudaStream};

/// Most matrices a launch multiplies by, and most whose rows it takes from
/// another card.
pub const STACK_RUNS: usize = 6;
pub const TAKEN_RUNS: usize = 4;
/// `NK_RUNS`, `NK_TAKE` and `NK_WORDS`.
pub(super) const RUNS: usize = STACK_RUNS + TAKEN_RUNS;
const TAKE: i32 = 10;
const TAKEN_WORDS: usize = 4;
/// `NK_FLOAT_ROWS`.
const FLOAT_ROWS: usize = 1;

/// Bytes of a superblock of 256 weights.
const Q4K_BYTES: usize = 144;
const IQ4XS_BYTES: usize = 136;

/// A matrix in any format a narrow pass contracts with.
#[derive(Debug, Clone, Copy)]
pub enum StackWeight<'a> {
    Nemo(NemoWeight<'a>),
    /// As the file stores it.
    Q4K(&'a CudaSlice<u8>),
    /// Its indices in sequence order (`hgemm::iq4xs_sequential`).
    Iq4Xs(&'a CudaSlice<u8>),
    Bf16(&'a CudaSlice<u8>),
    F32(&'a CudaSlice<f32>),
}

impl StackWeight<'_> {
    /// Whether it meets the activations in their planes, and not in fp32.
    fn is_blocks(self) -> bool {
        !matches!(self, Self::Bf16(_) | Self::F32(_))
    }

    /// Whether it is contracted as it is read: Q8_0 and the floats.
    fn is_plain(self) -> bool {
        !self.is_blocks() || matches!(self, Self::Nemo(NemoWeight::Q8_0 { .. }))
    }

    fn is_low_bit(self, q6k: bool) -> bool {
        let format = match self {
            Self::Nemo(NemoWeight::LowBit { format, .. }) => format,
            _ => return false,
        };
        (format == LowBit::Q6K) == q6k
    }

    /// The kernel's name for the format, and where the elements and what
    /// goes with them are, once it is known to hold `[rows][k]`.
    fn parts(
        self,
        stream: &Arc<CudaStream>,
        rows: usize,
        k: usize,
    ) -> Result<(i32, [u64; 2]), InklingError> {
        let blocks = rows * k / 256;
        let of = |b: &CudaSlice<u8>, bytes| -> Result<[u64; 2], InklingError> {
            need("stack weights", b.len(), bytes)?;
            Ok([Cuda::address(b, stream).raw(), 0])
        };
        Ok(match self {
            Self::Nemo(w) => (w.format(rows, k)? as i32, w.addresses(stream)),
            Self::Q4K(b) => (6, of(b, blocks * Q4K_BYTES)?),
            Self::Iq4Xs(b) => (7, of(b, blocks * IQ4XS_BYTES)?),
            Self::Bf16(b) => (8, of(b, 2 * rows * k)?),
            Self::F32(w) => {
                need("stack weights", w.len(), rows * k)?;
                (9, [Cuda::address(w, stream).raw(), 0])
            }
        })
    }
}

/// One matrix `[rows][k]` of a [`NemoKernels::stack`], and where its
/// products go, `[positions][rows]`.
pub struct StackRun<'a> {
    pub w: StackWeight<'a>,
    pub out: &'a mut CudaSlice<f32>,
    pub rows: usize,
}

/// One matrix of a [`NemoKernels::stack_wired`], and the first of its rows,
/// which are what this card contracts with.
#[derive(Debug, Clone, Copy)]
pub struct WiredRun<'a> {
    pub w: StackWeight<'a>,
    /// Rows of the matrix, and those contracted with: as many, or a multiple
    /// of [`STACK_BLOCK`].
    pub rows: usize,
    pub some: usize,
    /// Where the products go here: the address of `[positions][apart]`
    /// floats, a row's from the first of them on; or null.
    pub out: u64,
    pub apart: usize,
    /// Where they go for the other card, `[positions][some]` words, or
    /// [`WireOut::NONE`]. All of a launch's are of one message.
    pub to: WireOut,
}

/// Rows of a matrix that the other card contracts with.
#[derive(Debug, Clone, Copy)]
pub struct TakenRun {
    /// Its products, `[positions][rows]` words. All of a launch's are of one
    /// message.
    pub from: WireIn,
    pub rows: usize,
    /// As a [`WiredRun`]'s.
    pub out: u64,
    pub apart: usize,
}

/// Rows a block takes at most: those that some of a matrix are in wholes of.
pub const STACK_BLOCK: usize = WARPS * TILE;

/// `NemoStack` of `stack.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(super) struct StackArg {
    w: [u64; RUNS],
    aux: [u64; RUNS],
    out: [u64; RUNS],
    to: [u64; RUNS],
    format: [i32; RUNS],
    rows: [i32; RUNS],
    apart: [i32; RUNS],
    sent: [i32; RUNS],
    pub(super) end: [i32; RUNS],
    from: WireIn,
    turn: u32,
    pad: u32,
}

// SAFETY: `repr(C)`, with the field order and sizes of `stack.cuh`'s
// `NemoStack`, whose pointers are 64-bit addresses.
unsafe impl DeviceRepr for StackArg {}

impl NemoKernels {
    /// `out[t][n] = sum_k x[t][k] w[n][k]` for every run and `positions` (at
    /// most [`GEMV_MAX_ROWS`]) rows of activations: `planes` for the block
    /// formats, `x` `[positions][k]` for the rest. Each product has the bits
    /// of its own launch ([`Self::gemv`], `muse`'s, [`Self::gemv_bf16`]).
    /// `k` is a multiple of 512, and the rows of a run in a block format of
    /// four.
    pub fn stack(
        &self,
        stream: &Arc<CudaStream>,
        planes: &Act22,
        x: &CudaSlice<f32>,
        runs: &mut [StackRun<'_>],
        positions: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        if runs.is_empty() {
            return Err(InklingError::Shape("one to six matrices"));
        }
        for run in &*runs {
            need("stack out", run.out.len(), positions * run.rows)?;
        }
        let wired = runs.iter().map(|run| WiredRun {
            w: run.w,
            rows: run.rows,
            some: run.rows,
            out: Cuda::address(&*run.out, stream).raw(),
            apart: run.rows,
            to: WireOut::NONE,
        });
        // SAFETY: the outputs hold what is written, checked above, and are
        // borrowed until the launch is on `stream`, which orders it.
        unsafe { self.stack_of(stream, planes, Some(x), wired, &[], positions, k) }
    }

    /// [`Self::stack`] of two cards, each with some rows of every matrix:
    /// `runs` are this one's and `taken` what comes of the other's.
    ///
    /// # Safety
    /// Every `out` holds the products of its rows, on `stream`'s device and in
    /// its order. The wires are this stream's, and what is taken is left by
    /// the other card in as many rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stack_wired(
        &self,
        stream: &Arc<CudaStream>,
        planes: &Act22,
        x: Option<&CudaSlice<f32>>,
        runs: &[WiredRun<'_>],
        taken: &[TakenRun],
        positions: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        // SAFETY: the caller's contract.
        unsafe { self.stack_of(stream, planes, x, runs.iter().copied(), taken, positions, k) }
    }

    /// # Safety
    /// As [`Self::stack_wired`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn stack_of<'a>(
        &self,
        stream: &Arc<CudaStream>,
        planes: &Act22,
        x: Option<&CudaSlice<f32>>,
        runs: impl ExactSizeIterator<Item = WiredRun<'a>> + Clone,
        taken: &[TakenRun],
        positions: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        if runs.len() > STACK_RUNS || taken.len() > TAKEN_RUNS || positions > GEMV_MAX_ROWS {
            return Err(InklingError::Shape(
                "at most six matrices, four taken, a few rows",
            ));
        }
        let mut each = runs.clone();
        let whole = each.all(|r| {
            let some = r.some < r.rows && r.some.is_multiple_of(STACK_BLOCK);
            (r.rows.is_multiple_of(TILE) || !r.w.is_blocks()) && (r.some == r.rows || some)
        });
        if !k.is_multiple_of(512) || !whole {
            return Err(InklingError::Shape(
                "block formats in fours of rows, k a multiple of 512",
            ));
        }
        if positions == 0 {
            return Ok(());
        }
        if runs.clone().any(|r| r.w.is_blocks()) {
            need("stack planes", planes.elements, positions * k)?;
        }
        if runs.clone().any(|r| !r.w.is_blocks()) {
            need("stack x", x.map_or(0, |x| x.len()), positions * k)?;
        }
        let plain = runs.clone().all(|r| r.w.is_plain());
        if plain && is_plain_for(runs.len(), positions, k) {
            // SAFETY: the caller's contract, and the lengths checked above.
            return unsafe { self.plain(stream, planes, x, runs, taken, positions, k) };
        }
        // SAFETY: as above.
        unsafe { self.stack_formats(stream, planes, x, runs, taken, positions, k) }
    }

    /// [`Self::stack_wired`] on the kernels that have every format: for a
    /// bench to time beside [`Self::plain`].
    ///
    /// # Safety
    /// As [`Self::stack_wired`]'s, and the planes and `x` hold the rows.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn stack_formats<'a>(
        &self,
        stream: &Arc<CudaStream>,
        planes: &Act22,
        x: Option<&CudaSlice<f32>>,
        runs: impl Iterator<Item = WiredRun<'a>> + Clone,
        taken: &[TakenRun],
        positions: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        // No kernel has Q6_K and the codebook formats, so a stack with both
        // is two launches. What is taken goes with the last.
        let q6k = runs.clone().any(|r| r.w.is_low_bit(true));
        for (with_q6k, kernels) in [false, true].into_iter().zip(&self.stack) {
            let here = |r: &WiredRun<'_>| (q6k && !r.w.is_low_bit(false)) == with_q6k;
            let taken = if with_q6k == q6k { taken } else { &[] };
            let of = StackArg::new(stream, runs.clone().filter(here), taken, positions, k)?;
            launch(&kernels[positions - 1], stream, planes, x, &of, k)?;
        }
        Ok(())
    }
}

impl StackArg {
    /// `runs`, in formats one kernel has, and then `taken`.
    pub(super) fn new<'a>(
        stream: &Arc<CudaStream>,
        runs: impl Iterator<Item = WiredRun<'a>>,
        taken: &[TakenRun],
        positions: usize,
        k: usize,
    ) -> Result<Self, InklingError> {
        // A block past the last run is none.
        let mut of = Self {
            w: [0; RUNS],
            aux: [0; RUNS],
            out: [0; RUNS],
            to: [0; RUNS],
            format: [0; RUNS],
            rows: [1; RUNS],
            apart: [0; RUNS],
            sent: [0; RUNS],
            end: [0; RUNS],
            from: taken.first().map_or(WireIn::NONE, |t| t.from),
            turn: 0,
            pad: 0,
        };
        let (mut blocks, mut i) = (0, 0);
        for run in runs {
            let (format, [w, aux]) = run.w.parts(stream, run.rows, k)?;
            let tile = if run.w.is_blocks() { TILE } else { FLOAT_ROWS };
            blocks += run.some.div_ceil(WARPS * tile);
            (of.w[i], of.aux[i], of.format[i]) = (w, aux, format);
            (of.out[i], of.to[i]) = (run.out, run.to.address());
            of.rows[i] = int(run.rows)?;
            of.apart[i] = run.apart as i32;
            of.sent[i] = run.some as i32;
            of.end[i] = blocks as i32;
            of.turn = of.turn.max(run.to.turn());
            i += 1;
        }
        for run in taken {
            blocks += (positions * run.rows).div_ceil(TAKEN_WORDS * WARPS * 32);
            (of.w[i], of.out[i], of.format[i]) = (run.from.address(), run.out, TAKE);
            (of.rows[i], of.apart[i]) = (run.rows as i32, run.apart as i32);
            of.end[i] = blocks as i32;
            i += 1;
        }
        of.end[i..].fill(blocks as i32);
        Ok(of)
    }
}

/// One launch of `kernel` over the runs of `of`, if they have any rows.
fn launch(
    kernel: &CudaFunction,
    stream: &Arc<CudaStream>,
    planes: &Act22,
    x: Option<&CudaSlice<f32>>,
    of: &StackArg,
    k: usize,
) -> Result<(), InklingError> {
    let blocks = of.end[RUNS - 1] as usize;
    if blocks == 0 {
        return Ok(());
    }
    let (k_i, x) = (int(k)?, address(x, stream));
    let mut l = Cuda::launch(stream, kernel);
    l.value(of)
        .arg(&planes.hi)
        .arg(&planes.mid)
        .arg(&planes.lo)
        .arg(&planes.d)
        .arg(&planes.sum)
        .arg(&x)
        .arg(&k_i);
    // SAFETY: a warp its rows of one run, all inside the lengths checked by
    // the callers; the runs' matrices and outputs, reached by address, are
    // borrowed until the launch is on `stream`, which orders it.
    unsafe { l.launch(cfg((blocks, 1, 1), 32 * WARPS as u32, 0)) }?;
    Ok(())
}
