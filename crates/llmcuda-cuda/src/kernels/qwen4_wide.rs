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

use super::extent::{elements, int, planes};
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

/// What a mixer launch over so many positions covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Extent {
    positions: i32,
    /// A row a position and stream.
    rows: i32,
    /// Elements of the residual, of a row of one stream's width a position,
    /// and of the bottleneck with its weights.
    wide: usize,
    hidden: usize,
    inject: usize,
    /// Length of the last's rows, and where a row's weights start.
    stride: i32,
    offset: i32,
}

impl Extent {
    /// Of a geometry [`Qwen4WideKernels::serves`]; anything else is refused.
    fn of(g: Streams, positions: usize) -> Result<Self, Qwen4Error> {
        if !Qwen4WideKernels::serves(g) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "hidden width of the wide mixer kernels",
                value: g.hidden,
            });
        }
        const WHAT: &str = "bottleneck of the wide mixer kernels";
        let row = (g.rank.checked_add(g.streams)).ok_or(Qwen4Error::UnsupportedShape {
            what: WHAT,
            value: g.rank,
        })?;
        const POSITIONS: &str = "positions of a wide mixer launch";
        Ok(Self {
            positions: int(POSITIONS, positions)?,
            rows: int(POSITIONS, elements(POSITIONS, &[positions, g.streams])?)?,
            wide: elements(POSITIONS, &[positions, g.streams, g.hidden])?,
            hidden: elements(POSITIONS, &[positions, g.hidden])?,
            inject: elements(POSITIONS, &[positions, row])?,
            stride: int(WHAT, row)?,
            offset: int(WHAT, g.rank)?,
        })
    }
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
        g.hidden.is_multiple_of(4)
            && (4..=4096).contains(&g.hidden)
            && (1..=MIX_STREAMS).contains(&g.streams)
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
        let n = Extent::of(g, positions)?;
        need("wide combine residual", n.wide, residual.len())?;
        need("wide combine output", n.hidden, output.len())?;
        need("wide combine inject", n.inject, inject.len())?;
        need("wide combine weight", g.wide(), weight.len())?;
        need("wide combine factors", n.rows as usize, inv_rms.len())?;
        need("wide combine binary16", n.wide, out_half.len())?;
        if positions == 0 {
            return Ok(());
        }
        let block = (g.hidden / 4).next_multiple_of(32);
        let cfg = LaunchDims {
            grid_dim: (n.rows as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (block / 32 * size_of::<f32>()) as u32,
        };
        let (width, streams) = (g.hidden as i32, g.streams as i32);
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
            .arg(&n.stride)
            .arg(&n.offset)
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
        let n = Extent::of(g, positions)?;
        let blocks = positions.div_ceil(MIX_POSITIONS);
        let blocks = planes("blocks of positions of a wide mix", blocks)?;
        if let Some(half) = &mixed_half {
            need("wide mix binary16", n.hidden, half.len())?;
        }
        need("wide mix residual", n.wide, residual.len())?;
        need("wide mix weight", g.wide(), weight.len())?;
        need("wide mix factors", n.rows as usize, inv_rms.len())?;
        need("wide mix gate", n.wide, gate.len())?;
        need("wide mix output", n.hidden, mixed.len())?;
        if positions == 0 {
            return Ok(());
        }
        let cfg = LaunchDims {
            grid_dim: (g.hidden.div_ceil(4 * MIX_THREADS) as u32, blocks, 1),
            block_dim: (MIX_THREADS as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (hidden, streams) = (g.hidden as i32, g.streams as i32);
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
        builder
            .arg(&n.positions)
            .arg(&hidden)
            .arg(&streams)
            .arg(&inv);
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
        let r = int("rows of a gated norm", rows)?;
        let n = elements("rows of a gated norm", &[rows, GATED_ROW])?;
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

#[cfg(test)]
mod tests {
    use super::{Extent, Qwen4WideKernels, Streams};

    const SHIPPED: Streams = Streams {
        hidden: 2048,
        streams: 4,
        rank: 256,
    };

    #[test]
    fn a_wide_launch_is_told_its_own_sizes() {
        let n = Extent::of(SHIPPED, 2048).unwrap();
        assert_eq!((n.positions, n.rows), (2048, 8192));
        assert_eq!((n.wide, n.hidden), (2048 * 8192, 2048 * 2048));
        assert_eq!((n.inject, n.stride, n.offset), (2048 * 260, 260, 256));
        assert_eq!(Extent::of(SHIPPED, 0).unwrap().wide, 0);
    }

    #[test]
    fn a_rank_an_int_does_not_hold_is_refused() {
        let of = |rank| Extent::of(Streams { rank, ..SHIPPED }, 1);
        let most = i32::MAX as usize - SHIPPED.streams;
        assert_eq!(of(most).unwrap().stride, i32::MAX);
        // The row wraps to three, and the offset to minus one.
        for rank in [most + 1, 1 << 32, usize::MAX - 3, usize::MAX] {
            assert!(of(rank).is_err(), "{rank}");
        }
    }

    #[test]
    fn positions_whose_products_wrap_are_refused() {
        // Of the streams' rows, an int; of the residual, a `usize`.
        let most = i32::MAX as usize / SHIPPED.streams;
        assert!(Extent::of(SHIPPED, most).is_ok());
        for positions in [
            most + 1,
            1 << 32,
            usize::MAX / SHIPPED.wide() + 1,
            usize::MAX / SHIPPED.streams + 1,
            usize::MAX,
        ] {
            assert!(Extent::of(SHIPPED, positions).is_err(), "{positions}");
        }
    }

    #[test]
    fn a_geometry_no_thread_of_a_block_has_is_not_served() {
        assert!(Qwen4WideKernels::serves(SHIPPED));
        for (hidden, streams) in [
            (0, 4),
            (2046, 4),
            (4100, 4),
            (usize::MAX - 3, 4),
            (2048, 0),
            (2048, 5),
            (2048, usize::MAX),
        ] {
            let g = Streams {
                hidden,
                streams,
                ..SHIPPED
            };
            assert!(!Qwen4WideKernels::serves(g), "{hidden} x {streams}");
            assert!(Extent::of(g, 1).is_err(), "{hidden} x {streams}");
        }
    }
}
