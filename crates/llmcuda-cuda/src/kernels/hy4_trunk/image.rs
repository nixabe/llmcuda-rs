//! What an image adds to a pass.

use std::sync::Arc;

use half::f16;
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::{Res, TrunkKernels, grid, need};
use crate::backend::Cuda;
use cudarc::driver::{CudaSlice, CudaStream};

impl TrunkKernels {
    /// Write `count` fp32 rows of `n`, from row `from` of `rows` on, to the
    /// positions from `at` on, all of the `copies` streams of each:
    /// `out[at + t][s] = rows[from + t]`.
    #[allow(clippy::too_many_arguments)]
    pub fn place(
        &self,
        stream: &Arc<CudaStream>,
        rows: &CudaSlice<f32>,
        from: usize,
        out: &mut CudaSlice<f32>,
        at: usize,
        n: usize,
        copies: usize,
        count: usize,
    ) -> Res<()> {
        need("placed rows", (from + count) * n, rows.len())?;
        need("place out", (at + count) * copies * n, out.len())?;
        if count == 0 {
            return Ok(());
        }
        let rows = Cuda::address(rows, stream).element::<f32>(from * n);
        let out = Cuda::address(out, stream).element::<f32>(at * copies * n);
        let (n_i, c_i) = (n as i32, copies as i32);
        let mut l = Cuda::launch(stream, &self.place);
        l.arg(&rows).arg(&out).arg(&n_i).arg(&c_i);
        // SAFETY: a block a row below `count`, inside the lengths checked
        // above.
        unsafe { l.launch(grid(count, 1, 512)) }?;
        Ok(())
    }

    /// `out[t] = x[t] / rms(x[t]) * weight` over binary16 rows of `n`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_half(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f16>,
        weight: &CudaSlice<f32>,
        out: &mut CudaSlice<f16>,
        n: usize,
        rows: usize,
        eps: f32,
    ) -> Res<()> {
        need("norm_half x", rows * n, x.len())?;
        need("norm_half weight", n, weight.len())?;
        need("norm_half out", rows * n, out.len())?;
        if rows == 0 {
            return Ok(());
        }
        let n_i = n as i32;
        let mut l = Cuda::launch(stream, &self.norm_half);
        l.arg(x).arg(weight).arg(out).arg(&n_i).arg(&eps);
        // SAFETY: a block a row below `rows`, inside the lengths checked
        // above.
        unsafe { l.launch(grid(rows, 1, 256)) }?;
        Ok(())
    }
}
