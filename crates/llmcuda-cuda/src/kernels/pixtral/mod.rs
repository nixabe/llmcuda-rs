//! What the `pixtral` vision tower needs beside [`super::vision`]'s
//! attention and [`super::muse`]'s norms: its Q8_0 weights as binary16 for a
//! library GEMM, straight from the file's layout, and its rotary.
//!
//! CUDA only, as `nemochonk`, whose tower it is.

use std::sync::Arc;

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

/// The tower's kernels.
pub struct PixtralKernels {
    q8_half: CudaFunction,
    rope: CudaFunction,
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
        qkv: &mut CudaSlice<u16>,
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
}
