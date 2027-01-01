//! What a wide `qwen4exp` pass runs in one launch where [`super::qwen4`] has
//! two, and without the fp32 intermediates only the next of them reads.
//!
//! At 2,048 positions these launches are bound by their traffic, so what is
//! not written is time.
//!
//! - [`Qwen4WideKernels::norm_sigmoid_half`]: the Gated DeltaNet's gated
//!   norm as the binary16 its output projection reads,
//!   [`super::qwen4::Qwen4Kernels`]'s result to the bit.
//!
//! CUDA C++, compiled at load.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::qwen4::Qwen4Error;
use crate::backend::Cuda;

const WIDE_SRC: &str = include_str!("qwen4_wide.cuh");

/// Width of a row [`Qwen4WideKernels::norm_sigmoid_half`] takes: four
/// elements a lane.
pub const GATED_ROW: usize = 128;

/// Rows, a warp each, one of its blocks has.
const GATED_WARPS: usize = 8;

fn need(what: &'static str, needed: usize, len: usize) -> Result<(), Qwen4Error> {
    if len < needed {
        return Err(Qwen4Error::TooShort {
            what,
            needed,
            got: len,
        });
    }
    Ok(())
}

/// The compiled kernels.
pub struct Qwen4WideKernels {
    norm_sigmoid_half: CudaFunction,
}

impl Qwen4WideKernels {
    /// Compile the kernels.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, Qwen4Error> {
        let ptx = Cuda::compile(ctx, WIDE_SRC, "qwen4_wide").map_err(|_| {
            Qwen4Error::UnsupportedShape {
                what: "qwen4 wide-pass kernels (compilation failed)",
                value: 0,
            }
        })?;
        let module = Cuda::load(ctx, &ptx)?;
        Ok(Self {
            norm_sigmoid_half: Cuda::kernel(&module, "q4w_norm_sigmoid_half")?,
        })
    }

    /// [`super::qwen4::Qwen4Kernels::rms_norm_sigmoid`] over `rows` rows of
    /// [`GATED_ROW`], rounded to binary16 and written nowhere in fp32.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_sigmoid_half(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        out_half: &mut CudaSlice<u16>,
        rows: usize,
        eps: f32,
    ) -> Result<(), Qwen4Error> {
        let n = rows * GATED_ROW;
        need("gated norm x", n, x.len())?;
        need("gated norm weight", GATED_ROW, weight.len())?;
        need("gated norm gate", n, gate.len())?;
        need("gated norm binary16", n, out_half.len())?;
        if rows == 0 {
            return Ok(());
        }
        let cfg = LaunchDims {
            grid_dim: (rows.div_ceil(GATED_WARPS) as u32, 1, 1),
            block_dim: ((GATED_WARPS * 32) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let r = rows as i32;
        let mut builder = Cuda::launch(stream, &self.norm_sigmoid_half);
        builder
            .arg(x)
            .arg(weight)
            .arg(gate)
            .arg(out_half)
            .arg(&r)
            .arg(&eps);
        // SAFETY: a warp a row, returning past `rows`, over buffers of at
        // least that many rows, checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}
