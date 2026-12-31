//! What the `pixtral` vision tower needs beside
//! [`super::vision_attention`]: its Q8_0 weights as binary16 for a library
//! GEMM, straight from the file's layout, its rotary, its norm with the sum
//! before it, and its feed-forward's activation in a unit that binary16
//! holds.
//!
//! CUDA only, as `nemochonk`, whose tower it is.

use std::sync::Arc;

use half::f16;
use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::inkling::{InklingError, cfg, need};
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream};

const SRC: &str = concat!(
    "\n",
    include_str!("../muse/planes.cuh"),
    include_str!("ops.cuh"),
);

/// Dimensions of a head.
pub const HEAD_DIM: usize = 128;

/// Weights a Q8_0 block, and its bytes as the file stores it.
const BLOCK: (usize, usize) = (32, 34);

/// What [`PixtralKernels::swiglu`] divides by, for the product after it to
/// multiply by. A noisy screenshot's largest activations in the last block are
/// past binary16's 65,504, and one infinity there is a prompt without a
/// likeliest token. This leaves room to 4.2 million, and a power of two costs
/// nothing but what is under 0.004, which keeps steps of 4e-6.
pub const SWIGLU_UNIT: f32 = 64.0;

/// The widest row [`PixtralKernels::norm`] takes.
const NORM_MAX: usize = 2048;
/// Rows a block of the activation takes.
const SWIGLU_ROWS: usize = 16;

/// The tower's kernels.
pub struct PixtralKernels {
    q8_half: CudaFunction,
    rope: CudaFunction,
    swiglu: CudaFunction,
    norm: CudaFunction,
}

impl PixtralKernels {
    /// Compile and load.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, InklingError> {
        let ptx = Cuda::compile(ctx, SRC, "pixtral").map_err(|why| {
            tracing::error!("pixtral kernels: {why}");
            InklingError::Shape("the pixtral kernels failed to compile")
        })?;
        let m = Cuda::load(ctx, &ptx)?;
        Ok(Self {
            q8_half: Cuda::kernel(&m, "pixtral_q8_half")?,
            rope: Cuda::kernel(&m, "pixtral_rope")?,
            swiglu: Cuda::kernel(&m, "pixtral_swiglu")?,
            norm: Cuda::kernel(&m, "pixtral_norm")?,
        })
    }

    /// `n` weights of whole Q8_0 blocks, as the file stores them, as
    /// binary16.
    pub fn q8_half(
        &self,
        stream: &Arc<CudaStream>,
        w: &CudaSlice<u8>,
        out: &mut CudaSlice<u16>,
        n: usize,
    ) -> Result<(), InklingError> {
        if !n.is_multiple_of(BLOCK.0) {
            return Err(InklingError::Shape("whole Q8_0 blocks"));
        }
        let blocks = n / BLOCK.0;
        need("q8 half w", w.len(), blocks * BLOCK.1)?;
        need("q8 half out", out.len(), n)?;
        if blocks == 0 {
            return Ok(());
        }
        let count = blocks as i64;
        let mut l = Cuda::launch(stream, &self.q8_half);
        l.arg(w).arg(&mut *out).arg(&count);
        // SAFETY: a warp a block below `blocks`, reading its 34 bytes and
        // writing its 32 weights, inside the lengths checked above.
        unsafe { l.launch(cfg((blocks.div_ceil(8), 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// Turn the queries and keys of `rows` rows `[queries, keys, values]`,
    /// `hidden` values each, in cell order over a grid `grid_w` patches
    /// wide: `llmcuda_kernels::pixtral_vision::rope_rows` in that order.
    pub fn rope(
        &self,
        stream: &Arc<CudaStream>,
        qkv: &mut CudaSlice<f16>,
        rows: usize,
        hidden: usize,
        grid_w: usize,
        theta: f32,
    ) -> Result<(), InklingError> {
        if !hidden.is_multiple_of(HEAD_DIM) || grid_w == 0 || !grid_w.is_multiple_of(2) {
            return Err(InklingError::Shape("heads of 128, cells two patches wide"));
        }
        need("pixtral rope qkv", qkv.len(), rows * 3 * hidden)?;
        if rows == 0 {
            return Ok(());
        }
        let (hidden, grid_w) = (hidden as i32, grid_w as i32);
        let mut l = Cuda::launch(stream, &self.rope);
        l.arg(&mut *qkv).arg(&hidden).arg(&grid_w).arg(&theta);
        // SAFETY: a block a row below `rows`, reading and writing its own
        // queries and keys, inside the length checked above.
        unsafe { l.launch(cfg((rows, 1, 1), 256, 0)) }?;
        Ok(())
    }

    /// `silu(gu[:, :n]) * gu[:, n:]` a row in units of [`SWIGLU_UNIT`], `gu`
    /// `[rows][2 n]`, both in binary16; `n` even.
    pub fn swiglu(
        &self,
        stream: &Arc<CudaStream>,
        gu: &CudaSlice<f16>,
        out: &mut CudaSlice<f16>,
        rows: usize,
        n: usize,
    ) -> Result<(), InklingError> {
        if !n.is_multiple_of(2) {
            return Err(InklingError::Shape("an even number of columns"));
        }
        need("pixtral swiglu gu", gu.len(), rows * 2 * n)?;
        need("pixtral swiglu out", out.len(), rows * n)?;
        if rows * n == 0 {
            return Ok(());
        }
        let (rows_i, n_i, scale) = (rows as i32, n as i32, 1.0 / SWIGLU_UNIT);
        let mut l = Cuda::launch(stream, &self.swiglu);
        l.arg(gu).arg(&mut *out).arg(&rows_i).arg(&n_i);
        l.arg(&scale);
        let grid = ((n / 2).div_ceil(256), rows.div_ceil(SWIGLU_ROWS), 1);
        // SAFETY: a thread two columns below `n` of sixteen rows below
        // `rows`, inside the lengths checked above.
        unsafe { l.launch(cfg(grid, 256, 0)) }?;
        Ok(())
    }

    /// `rms_norm(x, w, eps)` a row into `out16` (binary16) and/or `out32`;
    /// with `add` `(y, unit)`, of `x + y * unit`, which is left in `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm(
        &self,
        stream: &Arc<CudaStream>,
        x: &mut CudaSlice<f32>,
        add: Option<(&CudaSlice<f32>, f32)>,
        w: &CudaSlice<f32>,
        out16: Option<&mut CudaSlice<f16>>,
        out32: Option<&mut CudaSlice<f32>>,
        rows: usize,
        n: usize,
        eps: f32,
    ) -> Result<(), InklingError> {
        if !n.is_multiple_of(4) || n > NORM_MAX {
            return Err(InklingError::Shape("a row the norm holds, whole fours"));
        }
        need("pixtral norm x", x.len(), rows * n)?;
        need("pixtral norm w", w.len(), n)?;
        let mut to = [0u64; 3];
        if let Some((y, _)) = add {
            need("pixtral norm y", y.len(), rows * n)?;
            to[0] = Cuda::address(y, stream).raw();
        }
        if let Some(out) = out16 {
            need("pixtral norm out16", out.len(), rows * n)?;
            to[1] = Cuda::address(&*out, stream).raw();
        }
        if let Some(out) = out32 {
            need("pixtral norm out32", out.len(), rows * n)?;
            to[2] = Cuda::address(&*out, stream).raw();
        }
        if rows == 0 {
            return Ok(());
        }
        let (n, unit) = (n as i32, add.map_or(1.0, |(_, unit)| unit));
        let mut l = Cuda::launch(stream, &self.norm);
        l.arg(&mut *x).arg(&to[0]).arg(&unit).arg(w);
        l.arg(&to[1]).arg(&to[2]).arg(&n).arg(&eps);
        // SAFETY: a block a row below `rows`, inside the lengths checked
        // above; what is not given is null, which the kernel skips.
        unsafe { l.launch(cfg((rows, 1, 1), 256, 0)) }?;
        Ok(())
    }
}
