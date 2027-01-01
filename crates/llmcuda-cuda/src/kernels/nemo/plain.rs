//! Matrices in Q8_0 and in floats alone times a few rows, in one launch
//! (`plain.cuh`).

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::super::inkling::{InklingError, cfg};
use super::super::muse::Act22;
use super::kernels::NemoKernels;
use super::products::{SINGLE_ROWS, WARPS, int};
use super::rows::address;
use super::stack::{RUNS, StackArg, TakenRun, WiredRun};
use crate::dev::{Cuda, CudaSlice, CudaStream};

/// How many rows of activations there are kernels for. Those of any format
/// are as fast with two rows, and faster with three.
pub const PLAIN_ROWS: [usize; 4] = [1, 4, 5, 6];

/// Whether these kernels are the ones for `matrices` of `k` columns, all in
/// their formats, and so many rows of activations. The others give the same
/// bits, so it is which is faster (`bench_nemo_gemv`): a single matrix's own
/// launch is for one row and where it is narrow.
pub(super) fn is_plain_for(matrices: usize, positions: usize, k: usize) -> bool {
    let own = matrices == 1 && positions <= SINGLE_ROWS && (positions == 1 || k <= 1024);
    PLAIN_ROWS.contains(&positions) && !own
}

impl NemoKernels {
    /// [`Self::stack_wired`] of matrices that are all in Q8_0, bf16 or fp32:
    /// the same bits, for one of [`PLAIN_ROWS`]. `k` is a multiple of 256.
    ///
    /// # Safety
    /// As [`Self::stack_wired`]'s.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn plain<'a>(
        &self,
        stream: &Arc<CudaStream>,
        planes: &Act22,
        x: Option<&CudaSlice<f32>>,
        runs: impl Iterator<Item = WiredRun<'a>>,
        taken: &[TakenRun],
        positions: usize,
        k: usize,
    ) -> Result<(), InklingError> {
        let kernel = PLAIN_ROWS.iter().position(|&rows| rows == positions);
        let Some(kernel) = kernel.map(|at| &self.plain[at]) else {
            return Err(InklingError::Shape("rows that there is a kernel for"));
        };
        if !k.is_multiple_of(256) {
            return Err(InklingError::Shape("rows of whole superblocks"));
        }
        let of = StackArg::new(stream, runs, taken, positions, k)?;
        let blocks = of.end[RUNS - 1] as usize;
        if blocks == 0 {
            return Ok(());
        }
        let (k_i, x) = (int(k)?, address(x, stream));
        let mut l = Cuda::launch(stream, kernel);
        l.value(&of)
            .arg(&planes.hi)
            .arg(&planes.mid)
            .arg(&planes.lo)
            .arg(&planes.d)
            .arg(&x)
            .arg(&k_i);
        // SAFETY: a warp its rows of a run, all inside the lengths the callers
        // checked; the runs' matrices and outputs, reached by address, are
        // borrowed until the launch is on `stream`, which orders it.
        unsafe { l.launch(cfg((blocks, 1, 1), 32 * WARPS as u32, 0)) }?;
        Ok(())
    }
}
