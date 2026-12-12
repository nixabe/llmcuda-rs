//! `qwen4exp`'s own operations: the stream mixers, the sigmoid-gated Gated
//! DeltaNet tail, and the n-gram hash embedding (Engram).
//!
//! Everything else a Qwen4 layer runs is a kernel Qwen3.6 already launches:
//! the projections, the delta rule, attention, the MoE. These are the nine
//! that are new, each with a scalar reference in `llmcuda_kernels::qwen4` and
//! a differential test against it
//! (`crates/llmcuda-engine/tests/qwen4_kernels_differential.rs`).
//!
//! # Shapes
//!
//! The residual is `[positions][streams][hidden]`, `streams * hidden` wide.
//! A mixer's bottleneck row is `rank + streams` long: the bottleneck, then
//! one injection weight per stream — one projection writes both, and
//! [`Qwen4Kernels::combine`] reads the weights from where it left them.
//!
//! Every buffer may be longer than the launch needs: a pass over fewer
//! positions than a buffer was sized for reads and writes its leading rows.
//!
//! # One language
//!
//! Every kernel here is Rust, compiled ahead of time
//! ([`RUST_KERNELS_PTX`](super::RUST_KERNELS_PTX)); the source is
//! `device-kernels/src/qwen4.rs`.

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use std::sync::Arc;

/// Largest block the row kernels launch: one thread per element up to this,
/// a strided walk beyond it.
const MAX_BLOCK: usize = 1024;

/// Bytes of one IQ4_NL block: an fp16 scale and sixteen index bytes.
const BLOCK_IQ4_NL_BYTES: usize = 18;

/// Something went wrong loading or launching a Qwen4 kernel.
#[derive(Debug)]
pub enum Qwen4Error {
    /// The driver failed.
    Driver(DriverError),
    /// A geometry the kernels cannot service.
    UnsupportedShape { what: &'static str, value: usize },
    /// A buffer is shorter than the declared geometry requires.
    TooShort {
        what: &'static str,
        needed: usize,
        got: usize,
    },
}

impl std::fmt::Display for Qwen4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::UnsupportedShape { what, value } => write!(f, "unsupported {what}: {value}"),
            Self::TooShort { what, needed, got } => {
                write!(
                    f,
                    "{what} must hold at least {needed} elements, holds {got}"
                )
            }
        }
    }
}

impl std::error::Error for Qwen4Error {}

impl From<DriverError> for Qwen4Error {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

fn need(what: &'static str, needed: usize, got: usize) -> Result<(), Qwen4Error> {
    if got >= needed {
        Ok(())
    } else {
        Err(Qwen4Error::TooShort { what, needed, got })
    }
}

/// One block per row, a thread per element up to [`MAX_BLOCK`], and one float
/// of shared memory per warp for the block reduction.
fn row_cfg(rows: usize, width: usize) -> LaunchDims {
    let block = width.next_multiple_of(32).clamp(32, MAX_BLOCK);
    LaunchDims {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (block as u32, 1, 1),
        shared_mem_bytes: (block.div_ceil(32) * size_of::<f32>()) as u32,
    }
}

/// A grid-stride launch over `n` elements, capped so the shape does not
/// track a host-side length (`AGENTS.md` rule 5).
fn elementwise_cfg(n: usize) -> LaunchDims {
    const BLOCK: usize = 256;
    LaunchDims {
        grid_dim: (n.div_ceil(BLOCK).clamp(1, 1024) as u32, 1, 1),
        block_dim: (BLOCK as u32, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// The residual's geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Streams {
    /// Width of one stream, the model's hidden size.
    pub hidden: usize,
    /// Parallel streams.
    pub streams: usize,
    /// Bottleneck width of the mixers.
    pub rank: usize,
}

impl Streams {
    /// Width of the residual: every stream side by side.
    pub const fn wide(&self) -> usize {
        self.hidden * self.streams
    }

    /// Length of one position's bottleneck row for a mixer that feeds its
    /// block's output back: the bottleneck, then one weight per stream.
    pub const fn bottleneck_row(&self) -> usize {
        self.rank + self.streams
    }
}

/// The n-gram embedding's geometry at its layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngramShape {
    /// Width of one table row.
    pub row_dim: usize,
    /// Hash heads, the rows one position gathers.
    pub heads: usize,
    /// Taps of the convolution.
    pub kernel: usize,
    /// Positions between taps: the n-gram size.
    pub dilation: usize,
}

impl EngramShape {
    /// Width of one position's gathered embedding.
    pub const fn embedding(&self) -> usize {
        self.row_dim * self.heads
    }

    /// Positions of convolution history a sequence carries.
    pub const fn history(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    /// Bytes of one IQ4_NL table row.
    pub const fn row_bytes(&self) -> usize {
        self.row_dim / 32 * BLOCK_IQ4_NL_BYTES
    }
}

/// The sparse-attention indexer's geometry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Indexer {
    /// Query heads, over one shared key head.
    pub heads: usize,
    /// Width of a head.
    pub dim: usize,
    /// Positions per block.
    pub block: usize,
    /// Most blocks a query reads whole.
    pub keep: usize,
    /// Rotated dimensions of a head, even and at most `dim`.
    pub rope_dim: usize,
    /// Rotary base.
    pub theta: f32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

impl Indexer {
    /// Complete blocks visible to the query at `position`.
    pub const fn visible(&self, position: usize) -> usize {
        (position + 1) / self.block
    }

    /// Whole blocks the query at `position` reads.
    pub const fn blocks_read(&self, position: usize) -> usize {
        let visible = self.visible(position);
        if visible < self.keep {
            visible
        } else {
            self.keep
        }
    }

    /// First position of the open block the query at `position` reads to
    /// its own position.
    pub const fn tail_start(&self, position: usize) -> usize {
        self.visible(position) * self.block
    }

    /// Positions the query at `position` reads.
    pub const fn rows_read(&self, position: usize) -> usize {
        self.blocks_read(position) * self.block + position + 1 - self.tail_start(position)
    }

    /// Most positions any query reads.
    pub const fn max_rows_read(&self) -> usize {
        (self.keep + 1) * self.block - 1
    }

    /// Whether the query at `position` reads every position before it.
    pub const fn is_dense(&self, position: usize) -> bool {
        self.visible(position) <= self.keep
    }

    fn check(&self) -> Result<(), Qwen4Error> {
        for (what, value, ok) in [
            ("indexer head width", self.dim, self.dim > 0),
            ("indexer heads", self.heads, self.heads > 0),
            ("indexer block", self.block, self.block > 0),
            ("indexer blocks kept", self.keep, self.keep > 0),
            (
                "indexer rotary width",
                self.rope_dim,
                self.rope_dim.is_multiple_of(2) && self.rope_dim <= self.dim,
            ),
        ] {
            if !ok {
                return Err(Qwen4Error::UnsupportedShape { what, value });
            }
        }
        Ok(())
    }
}

/// The compiled Qwen4 kernels.
pub struct Qwen4Kernels {
    stream_norm: CudaFunction,
    mix_bottleneck: CudaFunction,
    mix_gate: CudaFunction,
    combine: CudaFunction,
    combine_norm: CudaFunction,
    rms_norm_sigmoid: CudaFunction,
    engram_gather: CudaFunction,
    engram_gate: CudaFunction,
    engram_conv: CudaFunction,
    engram_advance: CudaFunction,
    index_pool: CudaFunction,
    index_query: CudaFunction,
    index_select: CudaFunction,
    gather_rows: CudaFunction,
}

impl Qwen4Kernels {
    /// Load the kernels from [`RUST_KERNELS_PTX`](super::RUST_KERNELS_PTX).
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, Qwen4Error> {
        let rust = super::load_rust_kernels(ctx)?;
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

    /// Gather and dequantize `rows.len()`-many rows of the IQ4_NL n-gram
    /// table resident on the device: `out[i] = table[rows[i]]`.
    ///
    /// `count` rows are gathered; `table_rows` is how many the table holds,
    /// and bounds nothing here — the caller hashes into the head ranges,
    /// which the config checked against the table.
    pub fn engram_gather(
        &self,
        stream: &Arc<CudaStream>,
        e: EngramShape,
        table: &CudaSlice<u8>,
        rows: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        count: usize,
    ) -> Result<(), Qwen4Error> {
        if e.row_dim == 0 || !e.row_dim.is_multiple_of(32) || e.row_dim > MAX_BLOCK {
            return Err(Qwen4Error::UnsupportedShape {
                what: "n-gram table row width",
                value: e.row_dim,
            });
        }
        if !table.len().is_multiple_of(e.row_bytes()) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "n-gram table bytes (not whole rows)",
                value: table.len(),
            });
        }
        need("engram gather rows", count, rows.len())?;
        need("engram gather out", count * e.row_dim, out.len())?;
        if count == 0 {
            return Ok(());
        }
        let row_dim = e.row_dim as i32;
        let mut builder = Cuda::launch(stream, &self.engram_gather);
        builder.arg(table).arg(rows).arg(out).arg(&row_dim);
        let cfg = LaunchDims {
            grid_dim: (count as u32, 1, 1),
            block_dim: (e.row_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one block per gathered row, one thread per element. The
        // table is whole rows; a row index inside it is the caller's
        // contract, as a token id is the embedding gather's.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// The n-gram embedding's gate.
    ///
    /// `key` is `[positions][wide]` and `value` `[positions][hidden]`, both
    /// projected from the gathered embedding; `residual` is the layer's
    /// input. Writes one `gate` per position and stream, `gated =
    /// value * gate` per stream, and `normalized`, the convolution's input.
    #[allow(clippy::too_many_arguments)]
    pub fn engram_gate(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        key: &CudaSlice<f32>,
        value: &CudaSlice<f32>,
        residual: &CudaSlice<f32>,
        norm_key: &CudaSlice<f32>,
        norm_query: &CudaSlice<f32>,
        norm_conv: &CudaSlice<f32>,
        gate: &mut CudaSlice<f32>,
        gated: &mut CudaSlice<f32>,
        normalized: &mut CudaSlice<f32>,
        positions: usize,
        eps: f32,
    ) -> Result<(), Qwen4Error> {
        let n = positions * g.wide();
        need("engram gate key", n, key.len())?;
        need("engram gate value", positions * g.hidden, value.len())?;
        need("engram gate residual", n, residual.len())?;
        need("engram gate key gains", g.wide(), norm_key.len())?;
        need("engram gate query gains", g.wide(), norm_query.len())?;
        need("engram gate conv gains", g.wide(), norm_conv.len())?;
        need("engram gate gate", positions * g.streams, gate.len())?;
        need("engram gate gated", n, gated.len())?;
        need("engram gate normalized", n, normalized.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (width, streams) = (g.hidden as i32, g.streams as i32);
        let mut builder = Cuda::launch(stream, &self.engram_gate);
        builder
            .arg(key)
            .arg(value)
            .arg(residual)
            .arg(norm_key)
            .arg(norm_query)
            .arg(norm_conv)
            .arg(gate)
            .arg(gated)
            .arg(normalized)
            .arg(&width)
            .arg(&streams)
            .arg(&eps);
        // SAFETY: one block per (position, stream) row; every buffer was
        // checked above against the extent that row indexing reaches.
        unsafe { builder.launch(row_cfg(positions * g.streams, g.hidden)) }?;
        Ok(())
    }

    /// The n-gram embedding's convolution and its residual add:
    /// `residual += gated + silu(conv(normalized))`, with `history` standing
    /// for the positions before this launch. `conv_out` receives the SiLU.
    ///
    /// `weight` is `[wide][kernel]`, oldest tap first. Does not advance the
    /// history; see [`Self::engram_advance`].
    #[allow(clippy::too_many_arguments)]
    pub fn engram_conv(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        e: EngramShape,
        normalized: &CudaSlice<f32>,
        history: &CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        gated: &CudaSlice<f32>,
        residual: &mut CudaSlice<f32>,
        conv_out: &mut CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        let n = positions * g.wide();
        need("engram conv normalized", n, normalized.len())?;
        need("engram conv history", e.history() * g.wide(), history.len())?;
        need("engram conv weight", g.wide() * e.kernel, weight.len())?;
        need("engram conv gated", n, gated.len())?;
        need("engram conv residual", n, residual.len())?;
        need("engram conv out", n, conv_out.len())?;
        if n == 0 {
            return Ok(());
        }
        let (n_i64, wide) = (n as i64, g.wide() as i32);
        let (kernel, dilation) = (e.kernel as i32, e.dilation as i32);
        let mut builder = Cuda::launch(stream, &self.engram_conv);
        builder
            .arg(normalized)
            .arg(history)
            .arg(weight)
            .arg(gated)
            .arg(residual)
            .arg(conv_out)
            .arg(&n_i64)
            .arg(&wide)
            .arg(&kernel)
            .arg(&dilation);
        // SAFETY: element `i < n` reads taps at or before its own position,
        // from `normalized` or from the `history` rows checked above.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// Advance a sequence's convolution history past `positions` positions
    /// of `normalized`.
    pub fn engram_advance(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        e: EngramShape,
        history: &mut CudaSlice<f32>,
        normalized: &CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        need(
            "engram advance history",
            e.history() * g.wide(),
            history.len(),
        )?;
        need(
            "engram advance normalized",
            positions * g.wide(),
            normalized.len(),
        )?;
        if positions == 0 || e.history() == 0 {
            return Ok(());
        }
        let (tokens, wide, rows) = (positions as i32, g.wide() as i32, e.history() as i32);
        let mut builder = Cuda::launch(stream, &self.engram_advance);
        builder
            .arg(history)
            .arg(normalized)
            .arg(&tokens)
            .arg(&wide)
            .arg(&rows);
        // SAFETY: a thread owns one channel of the `rows`-long history and
        // reads `normalized` below `positions`, both checked above.
        unsafe { builder.launch(elementwise_cfg(g.wide())) }?;
        Ok(())
    }

    /// Fold a pass's raw indexer keys into the sequence's block keys.
    ///
    /// `raw` is `[positions][dim]`, the pass's positions from
    /// `first_position[0]` on. `pooled` receives the key of every block the
    /// pass completes, at its block index; `partial` (`[dim]`) carries the
    /// open block's sum between passes and must be zero for a new sequence.
    /// `host_position` is the same position on the host, which sizes the
    /// checks and the launch only.
    #[allow(clippy::too_many_arguments)]
    pub fn index_pool(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        raw: &CudaSlice<f32>,
        partial: &mut CudaSlice<f32>,
        pooled: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        first_position: &CudaSlice<i32>,
        host_position: usize,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        ix.check()?;
        let end = host_position + positions;
        need("indexer raw keys", positions * ix.dim, raw.len())?;
        need("indexer carry", ix.dim, partial.len())?;
        need("indexer norm weight", ix.dim, weight.len())?;
        need("indexer block keys", end / ix.block * ix.dim, pooled.len())?;
        need("indexer position", 1, first_position.len())?;
        if positions == 0 {
            return Ok(());
        }
        let threads = end / ix.block - host_position / ix.block + 1;
        if threads > MAX_BLOCK {
            return Err(Qwen4Error::UnsupportedShape {
                what: "blocks completed by one indexer pass",
                value: threads - 1,
            });
        }
        let (t, d, block, rotated) = (
            positions as i32,
            ix.dim as i32,
            ix.block as i32,
            ix.rope_dim as i32,
        );
        let mut builder = Cuda::launch(stream, &self.index_pool);
        builder
            .arg(raw)
            .arg(partial)
            .arg(pooled)
            .arg(weight)
            .arg(first_position)
            .arg(&t)
            .arg(&d)
            .arg(&block)
            .arg(&ix.eps)
            .arg(&rotated)
            .arg(&ix.theta);
        let cfg = LaunchDims {
            grid_dim: (1, 1, 1),
            block_dim: (threads as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one thread per block the pass touches, each writing its
        // own block key inside `pooled` (checked above against the pass's
        // last complete block) and the last one the carry.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Normalize and rotate a pass's indexer queries in place:
    /// `[positions][heads][dim]`, row `r` at position `first_position[0] + r`.
    pub fn index_query(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        q: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        first_position: &CudaSlice<i32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        ix.check()?;
        need("indexer queries", positions * ix.heads * ix.dim, q.len())?;
        need("indexer norm weight", ix.dim, weight.len())?;
        need("indexer position", 1, first_position.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (d, rotated) = (ix.dim as i32, ix.rope_dim as i32);
        let mut builder = Cuda::launch(stream, &self.index_query);
        builder
            .arg(q)
            .arg(weight)
            .arg(first_position)
            .arg(&d)
            .arg(&ix.eps)
            .arg(&rotated)
            .arg(&ix.theta);
        let cfg = LaunchDims {
            grid_dim: (positions as u32, ix.heads as u32, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one block per position and head, each owning its row.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Choose the blocks each query of a pass reads: `out` is
    /// `[positions][keep]`, row `r` the ascending block indices for the
    /// query at `first_position[0] + r` — [`Indexer::blocks_read`] of them,
    /// the rest of the row untouched.
    ///
    /// `scores` is scratch, `[positions][stride]` with `stride` at least the
    /// blocks the pass's last query sees; `host_position` sizes that check.
    #[allow(clippy::too_many_arguments)]
    pub fn index_select(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        queries: &CudaSlice<f32>,
        pooled: &CudaSlice<f32>,
        scores: &mut CudaSlice<f32>,
        out: &mut CudaSlice<i32>,
        first_position: &CudaSlice<i32>,
        host_position: usize,
        positions: usize,
        stride: usize,
    ) -> Result<(), Qwen4Error> {
        ix.check()?;
        if positions == 0 {
            return Ok(());
        }
        let visible = ix.visible(host_position + positions - 1);
        need(
            "indexer queries",
            positions * ix.heads * ix.dim,
            queries.len(),
        )?;
        need("indexer block keys", visible * ix.dim, pooled.len())?;
        need("indexer score stride", visible, stride)?;
        need("indexer scores", positions * stride, scores.len())?;
        need("indexer selection", positions * ix.keep, out.len())?;
        need("indexer position", 1, first_position.len())?;
        let (heads, d, block, keep, stride) = (
            ix.heads as i32,
            ix.dim as i32,
            ix.block as i32,
            ix.keep as i32,
            stride as i32,
        );
        let mut builder = Cuda::launch(stream, &self.index_select);
        builder
            .arg(queries)
            .arg(pooled)
            .arg(scores)
            .arg(out)
            .arg(first_position)
            .arg(&heads)
            .arg(&d)
            .arg(&block)
            .arg(&keep)
            .arg(&stride);
        let cfg = LaunchDims {
            grid_dim: (positions as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one block per query, 256 threads as the kernel's counters
        // are sized; every row's scores and selection lie inside the buffers
        // checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Copy the cache rows one query reads into a dense run of `dst`:
    /// the members of the first `n_blocks` blocks of `blocks`, then
    /// `rows - n_blocks * block` positions from `tail_start` on.
    ///
    /// `src` and `dst` are rows of `row_words` 16-bit words, a cache half in
    /// whatever format it is kept.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<u16>,
        dst: &mut CudaSlice<u16>,
        blocks: &CudaSlice<i32>,
        row_words: usize,
        n_blocks: usize,
        block: usize,
        tail_start: usize,
        rows: usize,
    ) -> Result<(), Qwen4Error> {
        if rows == 0 {
            return Ok(());
        }
        if row_words == 0 || block == 0 || rows < n_blocks * block {
            return Err(Qwen4Error::UnsupportedShape {
                what: "gathered rows",
                value: rows,
            });
        }
        let tail = rows - n_blocks * block;
        need("gather blocks", n_blocks, blocks.len())?;
        need("gather source", (tail_start + tail) * row_words, src.len())?;
        need("gather destination", rows * row_words, dst.len())?;
        let (words, n, b, start) = (
            row_words as i32,
            n_blocks as i32,
            block as i32,
            tail_start as i32,
        );
        let mut builder = Cuda::launch(stream, &self.gather_rows);
        builder
            .arg(src)
            .arg(dst)
            .arg(blocks)
            .arg(&words)
            .arg(&n)
            .arg(&b)
            .arg(&start);
        let cfg = LaunchDims {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (row_words.clamp(32, 256) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: one block per gathered row. A selected block lies before
        // the tail, which the source was checked to hold; that the indices
        // are such blocks is the selection kernel's output contract.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}
