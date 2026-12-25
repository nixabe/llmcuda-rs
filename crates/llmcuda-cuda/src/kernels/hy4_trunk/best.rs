//! The largest logit of each row.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::{Res, TrunkKernels, grid, need};
use crate::backend::Cuda;
use cudarc::driver::{CudaSlice, CudaStream};

/// Parts a row is searched in. Mirrors `H4_BEST_SLICES`.
const SLICES: usize = 64;

/// The largest of a row and its index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Best {
    pub value: f32,
    pub index: u32,
}

impl Best {
    /// A row of what the search leaves: the value's bits, and the index.
    pub fn from_raw(raw: [i32; 2]) -> Self {
        Self {
            value: f32::from_bits(raw[0] as u32),
            index: raw[1] as u32,
        }
    }
}

/// Where [`TrunkKernels::best`] works, and what it leaves.
pub struct BestScratch {
    values: CudaSlice<f32>,
    indices: CudaSlice<i32>,
    /// `[rows][2]`.
    out: CudaSlice<i32>,
    rows: usize,
}

impl BestScratch {
    /// For up to `rows` rows.
    pub fn new(stream: &Arc<CudaStream>, rows: usize) -> Res<Self> {
        Ok(Self {
            values: Cuda::alloc_zeros(stream, rows * SLICES)?,
            indices: Cuda::alloc_zeros(stream, rows * SLICES)?,
            out: Cuda::alloc_zeros(stream, rows * 2)?,
            rows,
        })
    }

    /// Copy what the last search of `rows` rows found to page-locked memory,
    /// behind it on the stream: [`Best::from_raw`] of each pair.
    pub fn send(
        &self,
        stream: &Arc<CudaStream>,
        rows: usize,
        into: &mut <Cuda as Backend>::HostBuffer<i32>,
    ) -> Res<()> {
        need("best rows", rows, self.rows)?;
        need("best results", rows * 2, Cuda::host_len(into))?;
        Cuda::copy_to_pinned(stream, &self.out, 0, into, 0, rows * 2)?;
        Ok(())
    }

    /// What the last search of `out.len()` rows found. Waits for it.
    pub fn read(&self, stream: &Arc<CudaStream>, out: &mut [Best]) -> Res<()> {
        let mut raw = [0i32; 32];
        for (first, out) in out.chunks_mut(raw.len() / 2).enumerate() {
            let raw = &mut raw[..2 * out.len()];
            need("best rows", 32 * first + raw.len(), self.out.len())?;
            Cuda::copy_to_host(stream, &self.out, 32 * first, raw)?;
            for (best, raw) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *best = Best::from_raw(*raw);
            }
        }
        Ok(())
    }
}

impl TrunkKernels {
    /// Find the largest of each of `rows` rows of `n`, the first of equals,
    /// for [`BestScratch::read`].
    pub fn best(
        &self,
        stream: &Arc<CudaStream>,
        logits: &CudaSlice<f32>,
        scratch: &mut BestScratch,
        n: usize,
        rows: usize,
    ) -> Res<()> {
        need("best logits", rows * n, logits.len())?;
        need("best scratch", rows, scratch.rows)?;
        if rows == 0 {
            return Ok(());
        }
        let n_i = n as i32;
        let mut l = Cuda::launch(stream, &self.best[0]);
        l.arg(logits)
            .arg(&mut scratch.values)
            .arg(&mut scratch.indices)
            .arg(&n_i);
        // SAFETY: a block a slice of a row, each reading its own strided part
        // of `n` and writing its own entry of the scratch, checked above.
        unsafe { l.launch(grid(SLICES, rows, 256)) }?;
        let mut l = Cuda::launch(stream, &self.best[1]);
        l.arg(&scratch.values)
            .arg(&scratch.indices)
            .arg(&mut scratch.out);
        // SAFETY: a warp a row, inside the scratch.
        unsafe { l.launch(grid(rows, 1, 32)) }?;
        Ok(())
    }
}
