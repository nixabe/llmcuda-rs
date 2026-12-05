//! The dense products: the activations' q8_1 copy, a quantized or float
//! weight against a pass's columns, and the elementwise SwiGLU.

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{
    FLOAT_ROWS_PER_BLOCK, GqError, GqKernels, MMA_ROWS, MMA_TOKENS, Matrix, Q8_1_BLOCK,
    block_lanes, dense_waves, grid,
};
use crate::dev::{Cuda, CudaStream};

impl GqKernels {
    /// q8_1 blocks a column of `k` values takes.
    pub fn q8_blocks(k: usize) -> usize {
        k / Q8_1_BLOCK
    }

    /// Quantize `ncols` columns of `k` fp32 values, a column every `ldx`
    /// values from `x`, into q8_1 at `y`, a column every `k / 32` blocks.
    ///
    /// # Safety
    /// `x` covers `(ncols - 1) * ldx + k` floats and `y` `ncols * k / 32`
    /// blocks of [`Q8_1_BYTES`].
    pub unsafe fn quantize(
        &self,
        stream: &Arc<CudaStream>,
        x: DeviceAddress,
        ldx: usize,
        k: usize,
        ncols: usize,
        y: DeviceAddress,
    ) -> Result<(), GqError> {
        if !k.is_multiple_of(Q8_1_BLOCK) {
            return Err(GqError::Shape(format!(
                "quantize: {k} values is not a whole number of q8_1 blocks"
            )));
        }
        if ncols == 0 {
            return Ok(());
        }
        let blocks = ncols * k / Q8_1_BLOCK;
        let (k32, ldx64, nc) = (k as i32, ldx as i64, ncols as i32);
        let mut l = Cuda::launch(stream, &self.quantize);
        l.arg(&x).arg(&y).arg(&k32).arg(&ldx64).arg(&nc);
        // SAFETY: five arguments in the kernel's order; extents are the
        // caller's.
        unsafe { l.launch(grid(blocks.div_ceil(8), 1, 1, 256, 0)) }?;
        Ok(())
    }

    /// `dst[c][r] (+)= sum_k w[r][k] x[c][k]` for the `ncols` columns of a
    /// quantized `w`, with `y` the columns' q8_1 (from [`Self::quantize`],
    /// a column every `w.cols / 32` blocks). `dst` holds a column every
    /// `dst_stride` floats. `add` accumulates.
    ///
    /// # Safety
    /// `w` covers its rows, `y` `ncols` columns, `dst` `(ncols - 1) *
    /// dst_stride + w.rows` floats.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_q8(
        &self,
        stream: &Arc<CudaStream>,
        w: &Matrix,
        y: DeviceAddress,
        ncols: usize,
        dst: DeviceAddress,
        dst_stride: usize,
        add: bool,
    ) -> Result<(), GqError> {
        let code = w
            .ty
            .quantized()
            .ok_or_else(|| GqError::Format(format!("{} is not a quantized format", w.ty.name())))?;
        let qk = w.ty.block_size();
        if !w.cols.is_multiple_of(qk) || !w.cols.is_multiple_of(Q8_1_BLOCK) {
            return Err(GqError::Shape(format!(
                "{} rows of {} values are not whole blocks",
                w.ty.name(),
                w.cols
            )));
        }
        if ncols == 0 || w.rows == 0 {
            return Ok(());
        }
        let nc = if ncols == 1 { 1 } else { 8 };
        // One column against rows too short for a block of waves: a group of
        // lanes a row, several rows a block.
        let waves = dense_waves(code, nc);
        let lanes = (w.cols / qk) * block_lanes(code);
        if nc == 1 && waves > 1 && lanes < 32 * waves {
            let g = if lanes <= 16 { 16 } else { 32 };
            if let Some(f) = self.rows.get(&(code, g)) {
                let (row_bytes, nrows, kblocks, add32) = (
                    w.row_bytes() as i64,
                    w.rows as i32,
                    (w.cols / qk) as i32,
                    i32::from(add),
                );
                let mut l = Cuda::launch(stream, f);
                l.arg(&w.at)
                    .arg(&row_bytes)
                    .arg(&y)
                    .arg(&dst)
                    .arg(&nrows)
                    .arg(&kblocks)
                    .arg(&add32);
                // SAFETY: seven arguments in the kernel's order; extents are
                // the caller's.
                unsafe { l.launch(grid(w.rows.div_ceil(256 / g), 1, 1, 256, 0)) }?;
                return Ok(());
            }
        }
        let f = self.dense.get(&(code, nc)).ok_or_else(|| {
            GqError::Format(format!(
                "the set was not built for dense {} weights",
                w.ty.name()
            ))
        })?;
        let (row_bytes, y_stride) = (w.row_bytes() as i64, (w.cols / Q8_1_BLOCK) as i64);
        let (ncols32, ds, nrows, kblocks, add32) = (
            ncols as i32,
            dst_stride as i64,
            w.rows as i32,
            (w.cols / qk) as i32,
            i32::from(add),
        );
        let mut l = Cuda::launch(stream, f);
        l.arg(&w.at)
            .arg(&row_bytes)
            .arg(&y)
            .arg(&y_stride)
            .arg(&ncols32)
            .arg(&dst)
            .arg(&ds)
            .arg(&nrows)
            .arg(&kblocks)
            .arg(&add32);
        let threads = 32 * dense_waves(code, nc);
        // SAFETY: ten arguments in the kernel's order; extents are the
        // caller's.
        unsafe { l.launch(grid(w.rows, ncols.div_ceil(nc), 1, threads, 0)) }?;
        Ok(())
    }

    /// As [`Self::matmul_q8`] for a float weight, with fp32 activations
    /// `x`, a column every `ldx` floats.
    ///
    /// # Safety
    /// As [`Self::matmul_q8`], `x` covering `(ncols - 1) * ldx + w.cols`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_float(
        &self,
        stream: &Arc<CudaStream>,
        w: &Matrix,
        x: DeviceAddress,
        ldx: usize,
        ncols: usize,
        dst: DeviceAddress,
        dst_stride: usize,
        add: bool,
    ) -> Result<(), GqError> {
        let name =
            w.ty.float()
                .ok_or_else(|| GqError::Format(format!("{} is not a float format", w.ty.name())))?;
        if ncols == 0 || w.rows == 0 {
            return Ok(());
        }
        // One column: a block a row with sixteen-byte loads, when the rows
        // are whole sixteen-byte pieces and the column is aligned to them.
        let es = if name == "f32" { 4 } else { 2 };
        if ncols == 1
            && (w.cols * es).is_multiple_of(16)
            && w.at.raw().is_multiple_of(16)
            && x.raw().is_multiple_of(16)
        {
            let (k32, add32) = (w.cols as i32, i32::from(add));
            let mut l = Cuda::launch(stream, &self.float_row[name]);
            l.arg(&w.at).arg(&x).arg(&dst).arg(&k32).arg(&add32);
            // SAFETY: five arguments in the kernel's order; extents are the
            // caller's, the alignment checked above.
            unsafe { l.launch(grid(w.rows, 1, 1, 256, 0)) }?;
            return Ok(());
        }
        let nc = if ncols == 1 { 1 } else { 8 };
        let f = &self.float[&(name, nc)];
        let (ldx64, ncols32, ds, nrows, k32, add32) = (
            ldx as i64,
            ncols as i32,
            dst_stride as i64,
            w.rows as i32,
            w.cols as i32,
            i32::from(add),
        );
        let mut l = Cuda::launch(stream, f);
        l.arg(&w.at)
            .arg(&x)
            .arg(&ldx64)
            .arg(&ncols32)
            .arg(&dst)
            .arg(&ds)
            .arg(&nrows)
            .arg(&k32)
            .arg(&add32);
        // SAFETY: nine arguments in the kernel's order; extents are the
        // caller's.
        unsafe {
            l.launch(grid(
                w.rows.div_ceil(FLOAT_ROWS_PER_BLOCK),
                ncols.div_ceil(nc),
                1,
                32 * FLOAT_ROWS_PER_BLOCK,
                0,
            ))
        }?;
        Ok(())
    }

    /// Whether `w` has a wave-matrix product in this set.
    pub fn has_mma(&self, w: &Matrix) -> bool {
        w.ty.quantized()
            .is_some_and(|code| self.mma_dense.contains_key(&code))
    }

    /// `dst[c][r] (+)= sum_k x[c][k] w[r][k]` on the wave matrix multiply:
    /// `ncols` columns of fp32 activations, one every `ldx` floats, rounded
    /// to binary16 with each weight; `dst` a column every `dst_stride`.
    /// For passes of more than a few columns ([`Self::matmul_q8`] for the
    /// rest).
    ///
    /// # Safety
    /// `x` covers `ncols` columns of `w.cols`, `dst` `ncols` columns of
    /// `w.rows`; `w.at` is a whole matrix of `w.ty`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_mma(
        &self,
        stream: &Arc<CudaStream>,
        w: &Matrix,
        x: DeviceAddress,
        ldx: usize,
        ncols: usize,
        dst: DeviceAddress,
        dst_stride: usize,
        add: bool,
    ) -> Result<(), GqError> {
        let code = w.ty.quantized().unwrap_or(u32::MAX);
        let f = self.mma_dense.get(&code).ok_or_else(|| {
            GqError::Format(format!(
                "the set has no wave-matrix product for {} weights",
                w.ty.name()
            ))
        })?;
        if !w.cols.is_multiple_of(w.ty.block_size()) || !w.cols.is_multiple_of(16) {
            return Err(GqError::Shape(format!(
                "{} rows of {} values are not whole blocks",
                w.ty.name(),
                w.cols
            )));
        }
        if ncols == 0 || w.rows == 0 {
            return Ok(());
        }
        let (rb, ldx, ldd, m, n, k, add) = (
            w.row_bytes() as i64,
            ldx as i64,
            dst_stride as i64,
            ncols as i32,
            w.rows as i32,
            w.cols as i32,
            i32::from(add),
        );
        let mut l = Cuda::launch(stream, f);
        l.arg(&w.at)
            .arg(&rb)
            .arg(&x)
            .arg(&ldx)
            .arg(&dst)
            .arg(&ldd)
            .arg(&m)
            .arg(&n)
            .arg(&k)
            .arg(&add);
        // SAFETY: ten arguments in the kernel's order; four waves a block.
        unsafe {
            l.launch(grid(
                w.rows.div_ceil(MMA_ROWS),
                ncols.div_ceil(MMA_TOKENS),
                1,
                128,
                0,
            ))
        }?;
        Ok(())
    }

    /// `out = silu(gate) * up` over `n` values.
    ///
    /// # Safety
    /// Each buffer covers `n` floats.
    pub unsafe fn swiglu(
        &self,
        stream: &Arc<CudaStream>,
        gate: DeviceAddress,
        up: DeviceAddress,
        out: DeviceAddress,
        n: usize,
    ) -> Result<(), GqError> {
        if n == 0 {
            return Ok(());
        }
        let n64 = n as i64;
        let mut l = Cuda::launch(stream, &self.swiglu);
        l.arg(&gate).arg(&up).arg(&out).arg(&n64);
        // SAFETY: four arguments in the kernel's order.
        unsafe { l.launch(grid(n.div_ceil(256), 1, 1, 256, 0)) }?;
        Ok(())
    }
}
