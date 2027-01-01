//! What a wide `qwen4exp` pass runs in one launch where [`super::qwen4`] has
//! two or three, and without the fp32 intermediates only the next of them
//! read.
//!
//! At 2,048 positions these launches are bound by their traffic, so what is
//! not written is time: the normalized streams are 64 MiB a mixer in fp32,
//! and there are 81 mixers.
//!
//! - [`Qwen4WideKernels::combine_norm`]: a block's output into the residual,
//!   and the next mixer's norm of it as binary16, which its projections
//!   read. The norm's factors are kept in place of its fp32 rows.
//! - [`Qwen4WideKernels::mix_gate`]: that mixer's output, from the residual
//!   and those factors.
//! - [`Qwen4WideKernels::norm_sigmoid_half`]: the Gated DeltaNet's gated
//!   norm as the binary16 its output projection reads.
//!
//! The last two leave [`super::qwen4::Qwen4Kernels`]'s results to the bit.
//! CUDA C++, compiled at load.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::qwen4::{Qwen4Error, Streams};
use crate::backend::Cuda;

const WIDE_SRC: &str = include_str!("qwen4_wide.cuh");

/// Streams [`Qwen4WideKernels::mix_gate`] carries weights for.
const MIX_STREAMS: usize = 4;

/// Positions one of its blocks walks. Mirrors `Q4W_MIX_POSITIONS`.
const MIX_POSITIONS: usize = 4;

/// Its threads, four channels each.
const MIX_THREADS: usize = 256;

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
    combine_norm: CudaFunction,
    mix_gate: CudaFunction,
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
            combine_norm: Cuda::kernel(&module, "q4w_combine_norm")?,
            mix_gate: Cuda::kernel(&module, "q4w_mix_gate")?,
            norm_sigmoid_half: Cuda::kernel(&module, "q4w_norm_sigmoid_half")?,
        })
    }

    /// Whether the mixer kernels serve this geometry: a thread of a block of
    /// at most 1,024 holds four of a row's floats.
    pub fn serves(g: Streams) -> bool {
        g.hidden.is_multiple_of(4) && g.hidden <= 4096 && g.streams <= MIX_STREAMS
    }

    /// [`super::qwen4::Qwen4Kernels::combine_norm`] with the normalized rows
    /// written as binary16, into `out_half`, and not in fp32. `inv_rms` is
    /// left with a factor a (position, stream) row, for [`Self::mix_gate`].
    ///
    /// The residual is added to with a fused multiply-add, where that kernel
    /// rounds twice.
    #[allow(clippy::too_many_arguments)]
    pub fn combine_norm(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        residual: &mut CudaSlice<f32>,
        output: &CudaSlice<f32>,
        inject: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        inv_rms: &mut CudaSlice<f32>,
        out_half: &mut CudaSlice<u16>,
        positions: usize,
        eps: f32,
    ) -> Result<(), Qwen4Error> {
        Self::check(g)?;
        let (rows, elems) = (positions * g.streams, positions * g.wide());
        need("wide combine residual", elems, residual.len())?;
        need("wide combine output", positions * g.hidden, output.len())?;
        need(
            "wide combine inject",
            positions * g.bottleneck_row(),
            inject.len(),
        )?;
        need("wide combine weight", g.wide(), weight.len())?;
        need("wide combine factors", rows, inv_rms.len())?;
        need("wide combine binary16", elems, out_half.len())?;
        if rows == 0 {
            return Ok(());
        }
        let block = (g.hidden / 4).next_multiple_of(32);
        let cfg = LaunchDims {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (block / 32 * size_of::<f32>()) as u32,
        };
        let (width, streams) = (g.hidden as i32, g.streams as i32);
        let (stride, offset) = (g.bottleneck_row() as i32, g.rank as i32);
        let mut builder = Cuda::launch(stream, &self.combine_norm);
        builder
            .arg(residual)
            .arg(output)
            .arg(inject)
            .arg(weight)
            .arg(inv_rms)
            .arg(out_half)
            .arg(&width)
            .arg(&streams)
            .arg(&stride)
            .arg(&offset)
            .arg(&eps);
        // SAFETY: a block a row of buffers that cover `positions` rows of
        // their geometry, checked above, with a shared word a warp.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`super::qwen4::Qwen4Kernels::mix_gate`] over the normalized rows
    /// [`Self::combine_norm`] left as the residual, its `weight` and
    /// `inv_rms`, none of which may have changed since. `mixed_half` is given
    /// the output rounded to binary16 as well.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_gate(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        residual: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        inv_rms: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        mixed: &mut CudaSlice<f32>,
        mixed_half: Option<&mut CudaSlice<u16>>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        Self::check(g)?;
        let elems = positions * g.wide();
        if let Some(half) = &mixed_half {
            need("wide mix binary16", positions * g.hidden, half.len())?;
        }
        need("wide mix residual", elems, residual.len())?;
        need("wide mix weight", g.wide(), weight.len())?;
        need("wide mix factors", positions * g.streams, inv_rms.len())?;
        need("wide mix gate", elems, gate.len())?;
        need("wide mix output", positions * g.hidden, mixed.len())?;
        if positions == 0 {
            return Ok(());
        }
        let cfg = LaunchDims {
            grid_dim: (
                g.hidden.div_ceil(4 * MIX_THREADS) as u32,
                positions.div_ceil(MIX_POSITIONS) as u32,
                1,
            ),
            block_dim: (MIX_THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (p, hidden, streams) = (positions as i32, g.hidden as i32, g.streams as i32);
        let inv = 1.0 / g.streams as f32;
        let mut builder = Cuda::launch(stream, &self.mix_gate);
        builder
            .arg(residual)
            .arg(weight)
            .arg(inv_rms)
            .arg(gate)
            .arg(mixed);
        match mixed_half {
            Some(half) => builder.arg(half),
            None => builder.arg(&0u64),
        };
        builder.arg(&p).arg(&hidden).arg(&streams).arg(&inv);
        // SAFETY: a thread returns past `hidden` and past `positions`, and
        // otherwise reads and writes inside the rows checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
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

    fn check(g: Streams) -> Result<(), Qwen4Error> {
        if Self::serves(g) {
            return Ok(());
        }
        Err(Qwen4Error::UnsupportedShape {
            what: "hidden width of the wide mixer kernels",
            value: g.hidden,
        })
    }
}
