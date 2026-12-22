//! The dense products: the activations' q8_1 copy, a quantized or float
//! weight against a pass's columns, and the elementwise SwiGLU.

use std::sync::Arc;

use llmcuda_backend::{Backend, DeviceAddress, KernelLaunch, PushArg};

use super::{
    FLOAT_ROWS_PER_BLOCK, GqError, GqKernels, MMA_NT, MMA_RW, MMA_TOKENS, MMA_TW, Matrix,
    Q8_1_BLOCK, Q8_1_BYTES, Span, WIDE_WAVES, block_lanes, dense_waves, grid, strided,
};
use crate::dev::{Cuda, CudaStream};

/// The activations a wave-matrix product reads.
#[derive(Clone, Copy, Debug)]
pub enum Activations<'a> {
    /// binary16, a column every `cols` values: [`GqKernels::to_half`]'s.
    Half(Span<'a>),
    /// fp32, a column every `stride` floats, rounded to binary16 as they
    /// are read. For a matrix of no more than [`MMA_ROWS`] rows, which no
    /// wave reads twice.
    F32 { x: Span<'a>, stride: usize },
}

impl GqKernels {
    /// q8_1 blocks a column of `k` values takes.
    pub fn q8_blocks(k: usize) -> usize {
        k / Q8_1_BLOCK
    }

    /// Quantize `ncols` columns of `k` fp32 values, a column every `ldx`
    /// values from `x`, into q8_1 at `y`, a column every `k / 32` blocks
    /// of [`Q8_1_BYTES`].
    pub fn quantize(
        &self,
        stream: &Arc<CudaStream>,
        x: Span<'_>,
        ldx: usize,
        k: usize,
        ncols: usize,
        y: Span<'_>,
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
        let x = x.floats("quantize: the activations", strided(ncols, ldx, k))?;
        let y = y.hold::<u8>("quantize: the q8_1 blocks", blocks * Q8_1_BYTES)?;
        let (k32, ldx64, nc) = (k as i32, ldx as i64, ncols as i32);
        let mut l = Cuda::launch(stream, &self.quantize);
        l.arg(&x).arg(&y).arg(&k32).arg(&ldx64).arg(&nc);
        // SAFETY: five arguments in the kernel's order. A wave reads the 32
        // floats of its block of a column and writes that block, within
        // the extents checked above.
        unsafe { l.launch(grid(blocks.div_ceil(8), 1, 1, 256, 0)) }?;
        Ok(())
    }

    /// `dst[c][r] (+)= sum_k w[r][k] x[c][k]` for the `ncols` columns of a
    /// quantized `w`, with `y` the columns' q8_1 (from [`Self::quantize`],
    /// a column every `w.cols / 32` blocks). `dst` holds a column every
    /// `dst_stride` floats. `add` accumulates.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_q8(
        &self,
        stream: &Arc<CudaStream>,
        w: &Matrix<'_>,
        y: Span<'_>,
        ncols: usize,
        dst: Span<'_>,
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
        let at = w.whole()?;
        let y = y.hold::<u8>(
            "the q8_1 activations",
            ncols * (w.cols / Q8_1_BLOCK) * Q8_1_BYTES,
        )?;
        let dst = dst.floats("a product's output", strided(ncols, dst_stride, w.rows))?;
        let nc = super::fit_width(ncols);
        // One column against rows too short for a block of waves: a group of
        // lanes a row, several rows a block.
        let waves = dense_waves(code, 1);
        let lanes = (w.cols / qk) * block_lanes(code);
        // Of the formats the wide product reads, rows of under sixteen
        // superblocks.
        let short = waves > 1
            && lanes < 32 * waves
            && (w.cols < 16 * 256 || super::wide_rows(self.wide_formats, code, nc).is_none());
        if nc == 1 && short {
            let g = if lanes <= 16 { 16 } else { 32 };
            if let Some(f) = self.rows.get(&(code, g)) {
                let (row_bytes, nrows, kblocks, add32) = (
                    w.row_bytes() as i64,
                    w.rows as i32,
                    (w.cols / qk) as i32,
                    i32::from(add),
                );
                let mut l = Cuda::launch(stream, f);
                l.arg(&at)
                    .arg(&row_bytes)
                    .arg(&y)
                    .arg(&dst)
                    .arg(&nrows)
                    .arg(&kblocks)
                    .arg(&add32);
                // SAFETY: seven arguments in the kernel's order. A group of
                // lanes reads one row below `nrows` and the one column, and
                // writes that row's output: the extents checked above.
                unsafe { l.launch(grid(w.rows.div_ceil(256 / g), 1, 1, 256, 0)) }?;
                return Ok(());
            }
        }
        // Such a row is not the wide product's at more columns either: that
        // one sums in an order of its own, and a row's bits are to be the
        // same whatever the width of its pass.
        let wide = self
            .wide
            .get(&(code, nc))
            .zip(super::wide_rows(self.wide_formats, code, nc))
            .filter(|_| !short);
        let f = match wide {
            Some((f, _)) => f,
            None => self.dense.get(&(code, nc)).ok_or_else(|| {
                GqError::Format(format!(
                    "the set was not built for dense {} weights",
                    w.ty.name()
                ))
            })?,
        };
        let (row_bytes, y_stride) = (w.row_bytes() as i64, (w.cols / Q8_1_BLOCK) as i64);
        let (ncols32, ds, nrows, kblocks, add32) = (
            ncols as i32,
            dst_stride as i64,
            w.rows as i32,
            (w.cols / qk) as i32,
            i32::from(add),
        );
        let mut l = Cuda::launch(stream, f);
        l.arg(&at)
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
        // SAFETY: ten arguments in the kernel's order, the two kernels'
        // alike. A block, or a wave of the wide product's, reads its rows
        // below `nrows` and its group's columns below `ncols` (one past
        // them reads column 0 and stores nothing), and writes those
        // columns' element of the row: the extents checked above.
        let (blocks, threads) = match wide {
            Some((_, rows)) => (w.rows.div_ceil(rows * WIDE_WAVES), 32 * WIDE_WAVES),
            None => (w.rows, threads),
        };
        unsafe { l.launch(grid(blocks, ncols.div_ceil(nc), 1, threads, 0)) }?;
        Ok(())
    }

    /// As [`Self::matmul_q8`] for a float weight, with fp32 activations
    /// `x`, a column every `ldx` floats.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_float(
        &self,
        stream: &Arc<CudaStream>,
        w: &Matrix<'_>,
        x: Span<'_>,
        ldx: usize,
        ncols: usize,
        dst: Span<'_>,
        dst_stride: usize,
        add: bool,
    ) -> Result<(), GqError> {
        let name =
            w.ty.float()
                .ok_or_else(|| GqError::Format(format!("{} is not a float format", w.ty.name())))?;
        if ncols == 0 || w.rows == 0 {
            return Ok(());
        }
        let at = w.whole()?;
        let x = x.floats("a product's activations", strided(ncols, ldx, w.cols))?;
        let dst = dst.floats("a product's output", strided(ncols, dst_stride, w.rows))?;
        // One column: a block a row with sixteen-byte loads, when the rows
        // are whole sixteen-byte pieces and the column is aligned to them.
        let es = if name == "f32" { 4 } else { 2 };
        if ncols == 1
            && (w.cols * es).is_multiple_of(16)
            && at.raw().is_multiple_of(16)
            && x.raw().is_multiple_of(16)
        {
            let (k32, add32) = (w.cols as i32, i32::from(add));
            let mut l = Cuda::launch(stream, &self.float_row[name]);
            l.arg(&at).arg(&x).arg(&dst).arg(&k32).arg(&add32);
            // SAFETY: five arguments in the kernel's order. A block reads
            // its row and the column in sixteen-byte pieces, whole and
            // aligned by the test above, and writes the row's output: the
            // extents checked above.
            unsafe { l.launch(grid(w.rows, 1, 1, 256, 0)) }?;
            return Ok(());
        }
        let nc = super::fit_width(ncols);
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
        l.arg(&at)
            .arg(&x)
            .arg(&ldx64)
            .arg(&ncols32)
            .arg(&dst)
            .arg(&ds)
            .arg(&nrows)
            .arg(&k32)
            .arg(&add32);
        // SAFETY: nine arguments in the kernel's order. A wave reads one
        // row below `nrows` and its group's columns below `ncols`, and
        // writes those columns' element of the row: the extents checked
        // above.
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
    pub fn has_mma(&self, w: &Matrix<'_>) -> bool {
        w.ty.quantized()
            .is_some_and(|code| self.mma_dense.contains_key(&code))
    }

    /// `ncols` columns of `k` fp32 values, one every `ldx` floats from `x`,
    /// rounded to binary16 into `h`, a column every `k` values: what the
    /// wave-matrix products read, made once for all of an input's products.
    pub fn to_half(
        &self,
        stream: &Arc<CudaStream>,
        x: Span<'_>,
        ldx: usize,
        k: usize,
        ncols: usize,
        h: Span<'_>,
    ) -> Result<(), GqError> {
        if !k.is_multiple_of(8) {
            return Err(GqError::Shape(format!(
                "to_half: {k} values is not a whole number of eights"
            )));
        }
        if ncols == 0 || k == 0 {
            return Ok(());
        }
        let x = x.floats("to_half: the activations", strided(ncols, ldx, k))?;
        let h = h.hold::<u16>("to_half: the binary16 activations", ncols * k)?;
        let (ldx64, k32, nc) = (ldx as i64, k as i32, ncols as i64);
        let mut l = Cuda::launch(stream, &self.to_half);
        l.arg(&x).arg(&ldx64).arg(&k32).arg(&nc).arg(&h);
        // SAFETY: five arguments in the kernel's order. A thread reads
        // eight floats of a column below `ncols` and writes their eight
        // halves, within the extents checked above.
        unsafe { l.launch(grid((ncols * k / 8).div_ceil(256), 1, 1, 256, 0)) }?;
        Ok(())
    }

    /// `dst[c][r] (+)= sum_k x[c][k] w[r][k]` on the wave matrix multiply:
    /// `ncols` columns of activations, in binary16 or as the fp32 they are
    /// rounded from ([`Activations`]: the same product either way); `dst` a
    /// column every `dst_stride`. For passes of more than a few columns
    /// ([`Self::matmul_q8`] for the rest).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_mma(
        &self,
        stream: &Arc<CudaStream>,
        w: &Matrix<'_>,
        x: Activations<'_>,
        ncols: usize,
        dst: Span<'_>,
        dst_stride: usize,
        add: bool,
    ) -> Result<(), GqError> {
        let code = w.ty.quantized().unwrap_or(u32::MAX);
        let set = match x {
            Activations::Half(_) => &self.mma_dense,
            Activations::F32 { .. } => &self.mma_dense_f32,
        };
        let f = set.get(&code).ok_or_else(|| {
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
        let at = w.whole()?;
        let (x, ldx) = match x {
            Activations::Half(x) => (
                x.hold::<u16>("a product's binary16 activations", ncols * w.cols)?,
                w.cols,
            ),
            Activations::F32 { x, stride } => (
                x.floats("a product's activations", strided(ncols, stride, w.cols))?,
                stride,
            ),
        };
        let dst = dst.floats("a product's output", strided(ncols, dst_stride, w.rows))?;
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
        l.arg(&at)
            .arg(&rb)
            .arg(&x)
            .arg(&ldx)
            .arg(&dst)
            .arg(&ldd)
            .arg(&m)
            .arg(&n)
            .arg(&k)
            .arg(&add);
        // SAFETY: ten arguments in the kernel's order; a block its
        // tiles of tokens and of rows, over the rows below `n` and the columns below
        // `m`: the extents checked above.
        unsafe {
            l.launch(grid(
                w.rows.div_ceil(16 * MMA_NT * MMA_RW),
                ncols.div_ceil(MMA_TOKENS * MMA_TW),
                1,
                32 * MMA_TW * MMA_RW,
                0,
            ))
        }?;
        Ok(())
    }

    /// `gate = silu(gate) * up` in place over `rows` rows of `k`, a row
    /// every `stride` floats of `x` with its gate first and its up after
    /// it: what a gate and an up projection stacked into one matrix leave.
    /// With `quantized`, the result's q8_1 as well, as [`Self::quantize`]
    /// makes it.
    pub fn swiglu_rows(
        &self,
        stream: &Arc<CudaStream>,
        x: Span<'_>,
        k: usize,
        stride: usize,
        rows: usize,
        quantized: Option<Span<'_>>,
    ) -> Result<(), GqError> {
        if !k.is_multiple_of(Q8_1_BLOCK) || stride < 2 * k {
            return Err(GqError::Shape(format!(
                "swiglu: rows of {k} and {k} every {stride}"
            )));
        }
        if rows == 0 || k == 0 {
            return Ok(());
        }
        let x = x.floats("swiglu: the gate and up", strided(rows, stride, 2 * k))?;
        let blocks = rows * k / Q8_1_BLOCK;
        let y = match quantized {
            Some(y) => y.hold::<u8>("swiglu: the q8_1 output", blocks * Q8_1_BYTES)?,
            None => DeviceAddress::from_raw(0),
        };
        let (k32, stride64, rows32) = (k as i32, stride as i64, rows as i32);
        let mut l = Cuda::launch(stream, &self.swiglu_rows);
        l.arg(&x).arg(&k32).arg(&stride64).arg(&rows32).arg(&y);
        // SAFETY: five arguments in the kernel's order. A wave reads the 32
        // gates and ups of its block of a row and writes that block, here
        // and in `y`, within the extents checked above.
        unsafe { l.launch(grid(blocks.div_ceil(8), 1, 1, 256, 0)) }?;
        Ok(())
    }

    /// `out = silu(gate) * up` over `n` values; `out` may be `gate` or `up`.
    pub fn swiglu(
        &self,
        stream: &Arc<CudaStream>,
        gate: Span<'_>,
        up: Span<'_>,
        out: Span<'_>,
        n: usize,
    ) -> Result<(), GqError> {
        if n == 0 {
            return Ok(());
        }
        let gate = gate.floats("swiglu: the gate", n)?;
        let up = up.floats("swiglu: the up projection", n)?;
        let out = out.floats("swiglu: the output", n)?;
        let n64 = n as i64;
        let mut l = Cuda::launch(stream, &self.swiglu);
        l.arg(&gate).arg(&up).arg(&out).arg(&n64);
        // SAFETY: four arguments in the kernel's order; a thread an element
        // below `n`, checked above. An output that is an input is read and
        // written by the thread of its element only.
        unsafe { l.launch(grid(n.div_ceil(256), 1, 1, 256, 0)) }?;
        Ok(())
    }
}
