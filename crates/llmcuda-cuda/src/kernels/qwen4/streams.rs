//! The kernels, and the residual streams' mixing and combining.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, PushArg};

use super::error::{Qwen4Error, need};
use super::shape::{Streams, elementwise_cfg, row_cfg};
use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream};

/// The compiled Qwen4 kernels.
pub struct Qwen4Kernels {
    stream_norm: CudaFunction,
    mix_bottleneck: CudaFunction,
    mix_gate: CudaFunction,
    combine: CudaFunction,
    combine_norm: CudaFunction,
    rms_norm_sigmoid: CudaFunction,
    pub(super) engram_gather: CudaFunction,
    pub(super) engram_gate: CudaFunction,
    pub(super) engram_conv: CudaFunction,
    pub(super) engram_advance: CudaFunction,
    pub(super) index_pool: CudaFunction,
    pub(super) index_query: CudaFunction,
    pub(super) index_select: CudaFunction,
    pub(super) gather_rows: CudaFunction,
}

impl Qwen4Kernels {
    /// Load the kernels from [`RUST_KERNELS_PTX`](super::super::RUST_KERNELS_PTX).
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, Qwen4Error> {
        let rust = super::super::load_rust_kernels(ctx)?;
        Ok(Self {
            stream_norm: Cuda::kernel(&rust, "q4_stream_norm")?,
            mix_bottleneck: Cuda::kernel(&rust, "q4_mix_bottleneck")?,
            mix_gate: Cuda::kernel(&rust, "q4_mix_gate")?,
            combine: Cuda::kernel(&rust, "q4_combine")?,
            combine_norm: Cuda::kernel(&rust, "q4_combine_norm")?,
            rms_norm_sigmoid: Cuda::kernel(&rust, "q4_rms_norm_sigmoid_rows")?,
            engram_gather: Cuda::kernel(&rust, "q4_engram_gather")?,
            engram_gate: Cuda::kernel(&rust, "q4_engram_gate")?,
            engram_conv: Cuda::kernel(&rust, "q4_engram_conv")?,
            engram_advance: Cuda::kernel(&rust, "q4_engram_advance")?,
            index_pool: Cuda::kernel(&rust, "q4_index_pool")?,
            index_query: Cuda::kernel(&rust, "q4_index_query")?,
            index_select: Cuda::kernel(&rust, "q4_index_select")?,
            gather_rows: Cuda::kernel(&rust, "q4_gather_rows")?,
        })
    }

    /// Normalize every stream of `positions` positions: `out[p][s] =
    /// rms_norm(residual[p][s]) * weight[s]`.
    ///
    /// `weight` is `[streams][hidden]`, the converter's `1 + w` gains.
    #[allow(clippy::too_many_arguments)]
    pub fn stream_norm(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        residual: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        positions: usize,
        eps: f32,
    ) -> Result<(), Qwen4Error> {
        let n = positions * g.wide();
        need("stream norm residual", n, residual.len())?;
        need("stream norm weight", g.wide(), weight.len())?;
        need("stream norm out", n, out.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (width, streams) = (g.hidden as i32, g.streams as i32);
        let mut builder = Cuda::launch(stream, &self.stream_norm);
        builder
            .arg(residual)
            .arg(weight)
            .arg(out)
            .arg(&width)
            .arg(&streams)
            .arg(&eps);
        // SAFETY: one block per (position, stream) row of `hidden` floats,
        // `positions * streams` rows, all inside the lengths checked above;
        // the gains are indexed by `row % streams` and hold `streams` rows.
        unsafe { builder.launch(row_cfg(positions * g.streams, g.hidden)) }?;
        Ok(())
    }

    /// The mixer's bottleneck, in place: scale every element of
    /// `[positions][row]` by `1 / streams` and apply a SiLU to the first
    /// `rank` of each row.
    ///
    /// `row` is [`Streams::bottleneck_row`] for a layer's mixers and `rank`
    /// for the head's, which has no injection weights.
    pub fn mix_bottleneck(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        lo: &mut CudaSlice<f32>,
        positions: usize,
        row: usize,
    ) -> Result<(), Qwen4Error> {
        if row < g.rank {
            return Err(Qwen4Error::UnsupportedShape {
                what: "bottleneck row narrower than the rank",
                value: row,
            });
        }
        let n = positions * row;
        need("mix bottleneck", n, lo.len())?;
        if n == 0 {
            return Ok(());
        }
        let (n_i64, width, rank) = (n as i64, row as i32, g.rank as i32);
        let inv = 1.0 / g.streams as f32;
        let mut builder = Cuda::launch(stream, &self.mix_bottleneck);
        builder.arg(lo).arg(&n_i64).arg(&width).arg(&rank).arg(&inv);
        // SAFETY: the grid-stride loop is bounded by `n`, checked above.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// The mixer's output: `mixed[p] = mean over s of normalized[p][s] *
    /// sigmoid(gate[p][s])`.
    pub fn mix_gate(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        normalized: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        mixed: &mut CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        need(
            "mix gate normalized",
            positions * g.wide(),
            normalized.len(),
        )?;
        need("mix gate gate", positions * g.wide(), gate.len())?;
        let n = positions * g.hidden;
        need("mix gate mixed", n, mixed.len())?;
        if n == 0 {
            return Ok(());
        }
        let (n_i64, hidden, streams) = (n as i64, g.hidden as i32, g.streams as i32);
        let inv = 1.0 / g.streams as f32;
        let mut builder = Cuda::launch(stream, &self.mix_gate);
        builder
            .arg(normalized)
            .arg(gate)
            .arg(mixed)
            .arg(&n_i64)
            .arg(&hidden)
            .arg(&streams)
            .arg(&inv);
        // SAFETY: element `i < n` reads `streams` elements of the two wide
        // buffers inside position `i / hidden`, checked above.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// [`Self::combine`], then [`Self::stream_norm`] of the residual it
    /// leaves into `out`, in one launch: the two kernels' arithmetic in
    /// their order, a block a stream's row.
    #[allow(clippy::too_many_arguments)]
    pub fn combine_norm(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        residual: &mut CudaSlice<f32>,
        output: &CudaSlice<f32>,
        bottleneck: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        positions: usize,
        eps: f32,
    ) -> Result<(), Qwen4Error> {
        let n = positions * g.wide();
        need("combine residual", n, residual.len())?;
        need("combine output", positions * g.hidden, output.len())?;
        need(
            "combine bottleneck",
            positions * g.bottleneck_row(),
            bottleneck.len(),
        )?;
        need("stream norm weight", g.wide(), weight.len())?;
        need("stream norm out", n, out.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (width, streams) = (g.hidden as i32, g.streams as i32);
        let (stride, offset) = (g.bottleneck_row() as i32, g.rank as i32);
        let mut builder = Cuda::launch(stream, &self.combine_norm);
        builder
            .arg(residual)
            .arg(output)
            .arg(bottleneck)
            .arg(weight)
            .arg(out)
            .arg(&width)
            .arg(&streams)
            .arg(&stride)
            .arg(&offset)
            .arg(&eps);
        // SAFETY: one block per (position, stream) row of `hidden` floats,
        // as `stream_norm`; a row reads its position's `hidden` outputs and
        // one of its `streams` weights at `rank..rank + streams` of a
        // `rank + streams` row, as `combine`. All checked above.
        unsafe { builder.launch(row_cfg(positions * g.streams, g.hidden)) }?;
        Ok(())
    }

    /// Add a block's output to every stream: `residual[p][s] += output[p] *
    /// 2 * sigmoid(w)`, with `w` the `s`-th injection weight in the tail of
    /// position `p`'s bottleneck row.
    pub fn combine(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        residual: &mut CudaSlice<f32>,
        output: &CudaSlice<f32>,
        bottleneck: &CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        let n = positions * g.wide();
        need("combine residual", n, residual.len())?;
        need("combine output", positions * g.hidden, output.len())?;
        need(
            "combine bottleneck",
            positions * g.bottleneck_row(),
            bottleneck.len(),
        )?;
        if n == 0 {
            return Ok(());
        }
        let (n_i64, hidden, streams) = (n as i64, g.hidden as i32, g.streams as i32);
        let (stride, offset) = (g.bottleneck_row() as i32, g.rank as i32);
        let mut builder = Cuda::launch(stream, &self.combine);
        builder
            .arg(residual)
            .arg(output)
            .arg(bottleneck)
            .arg(&n_i64)
            .arg(&hidden)
            .arg(&streams)
            .arg(&stride)
            .arg(&offset);
        // SAFETY: element `i < n` of the residual reads one output element of
        // its position and one of that position's `streams` weights, at
        // `rank..rank + streams` of a `rank + streams` row; all checked above.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// RMSNorm over `[rows][width]`, then `out = sigmoid(gate) * normed`: the
    /// Gated DeltaNet output gate, which Qwen3.6 computes with `silu(gate)`
    /// (`LayerOpsKernels::rms_norm_swiglu`). The normed intermediate is
    /// written too.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_sigmoid(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        gate: &CudaSlice<f32>,
        normed: &mut CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), Qwen4Error> {
        if width == 0 {
            return Err(Qwen4Error::UnsupportedShape {
                what: "row width",
                value: width,
            });
        }
        let n = rows * width;
        need("norm sigmoid x", n, x.len())?;
        need("norm sigmoid weight", width, weight.len())?;
        need("norm sigmoid gate", n, gate.len())?;
        need("norm sigmoid normed", n, normed.len())?;
        need("norm sigmoid out", n, out.len())?;
        if rows == 0 {
            return Ok(());
        }
        let width_i32 = width as i32;
        let mut builder = Cuda::launch(stream, &self.rms_norm_sigmoid);
        builder
            .arg(x)
            .arg(weight)
            .arg(gate)
            .arg(normed)
            .arg(out)
            .arg(&width_i32)
            .arg(&eps);
        // SAFETY: one block per row of `width` floats over buffers of at
        // least `rows * width`; `weight` is indexed below `width`.
        unsafe { builder.launch(row_cfg(rows, width)) }?;
        Ok(())
    }
}
