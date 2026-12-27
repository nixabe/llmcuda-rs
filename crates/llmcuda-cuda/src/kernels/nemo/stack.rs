//! Several matrices times the same few rows, in one launch.

use std::sync::Arc;

use cudarc::driver::DeviceRepr;
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::hgemm::LowBit;
use super::super::inkling::{InklingError, cfg, need};
use super::super::muse::Act22;
use super::kernels::NemoKernels;
use super::products::{GEMV_MAX_ROWS, NemoWeight, TILES, WARPS};
use crate::dev::{Cuda, CudaFunction, CudaSlice, CudaStream};

/// Most matrices a launch multiplies by. Mirrors `NK_RUNS`.
pub const STACK_RUNS: usize = 6;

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

/// `NemoStack` of `stack.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct StackArg {
    w: [u64; STACK_RUNS],
    aux: [u64; STACK_RUNS],
    out: [u64; STACK_RUNS],
    format: [i32; STACK_RUNS],
    rows: [i32; STACK_RUNS],
    end: [i32; STACK_RUNS],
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
    /// eight.
    pub fn stack(
        &self,
        stream: &Arc<CudaStream>,
        planes: &Act22,
        x: &CudaSlice<f32>,
        runs: &mut [StackRun<'_>],
        positions: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        if runs.is_empty() || runs.len() > STACK_RUNS || positions > GEMV_MAX_ROWS {
            return Err(InklingError::Shape(
                "one to six matrices, at most four rows",
            ));
        }
        let whole = |r: &StackRun<'_>| r.rows.is_multiple_of(8) || !r.w.is_blocks();
        if !k.is_multiple_of(512) || !runs.iter().all(whole) {
            return Err(InklingError::Shape(
                "block formats in eights of rows, k a multiple of 512",
            ));
        }
        if positions == 0 {
            return Ok(());
        }
        if runs.iter().any(|r| r.w.is_blocks()) {
            need("stack planes", planes.elements, positions * k)?;
        }
        if runs.iter().any(|r| !r.w.is_blocks()) {
            need("stack x", x.len(), positions * k)?;
        }
        // No kernel has Q6_K and the codebook formats, so a stack with both
        // is two launches.
        let q6k = runs.iter().any(|r| r.w.is_low_bit(true));
        for (with_q6k, kernels) in [false, true].into_iter().zip(&self.stack) {
            let here = |r: &&StackRun<'_>| (q6k && !r.w.is_low_bit(false)) == with_q6k;
            let here = runs.iter().filter(here);
            let kernel = &kernels[positions - 1];
            launch(kernel, stream, planes, x, here, positions, k)?;
        }
        Ok(())
    }
}

/// One launch of `kernel` over `runs`, if there are any, in formats it has.
fn launch<'a, 'b: 'a>(
    kernel: &CudaFunction,
    stream: &Arc<CudaStream>,
    planes: &Act22,
    x: &CudaSlice<f32>,
    runs: impl Iterator<Item = &'a StackRun<'b>>,
    positions: usize,
    k: usize,
) -> Result<(), InklingError> {
    let block = WARPS * TILES[positions - 1];
    let mut of = StackArg {
        w: [0; STACK_RUNS],
        aux: [0; STACK_RUNS],
        out: [0; STACK_RUNS],
        format: [0; STACK_RUNS],
        rows: [0; STACK_RUNS],
        end: [i32::MAX; STACK_RUNS],
    };
    let mut blocks = 0;
    for (i, run) in runs.enumerate() {
        need("stack out", run.out.len(), positions * run.rows)?;
        let (format, [w, aux]) = run.w.parts(stream, run.rows, k)?;
        blocks += run.rows.div_ceil(block);
        (of.w[i], of.aux[i], of.format[i]) = (w, aux, format);
        of.out[i] = Cuda::address(&*run.out, stream).raw();
        of.rows[i] = run.rows as i32;
        of.end[i] = blocks as i32;
    }
    if blocks == 0 {
        return Ok(());
    }
    // A block past the last run is none.
    let k_i = k as i32;
    let mut l = Cuda::launch(stream, kernel);
    l.value(&of)
        .arg(&planes.hi)
        .arg(&planes.mid)
        .arg(&planes.lo)
        .arg(&planes.d)
        .arg(&planes.sum)
        .arg(x)
        .arg(&k_i);
    // SAFETY: a warp its rows of one run, all inside the lengths checked here
    // and by the caller; the runs' matrices and outputs, reached by address,
    // are borrowed until the launch is on `stream`, which orders it.
    unsafe { l.launch(cfg((blocks, 1, 1), 32 * WARPS as u32, 0)) }?;
    Ok(())
}
