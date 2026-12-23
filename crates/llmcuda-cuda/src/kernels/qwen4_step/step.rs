//! The stream mixer on the CUDA forward's own products, and the indexer beside it.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::qwen4::{Indexer, Qwen4Error, Streams};
use super::select::{launch_index_query, need};
use crate::backend::Cuda;

/// Output rows one block of `q4s_mix_down` (Q8_0) owns. Mirrors `Q4S_DOWN_ROWS_Q8`.
pub(super) const DOWN_ROWS_Q8: usize = 1;

/// Output rows one block of `q4s_mix_down_bf16` owns. Mirrors `Q4S_DOWN_ROWS_BF16`.
pub(super) const DOWN_ROWS_BF16: usize = 2;

/// Warps of a `mix_down` block, each an equal slice of the inputs.
pub(super) const DOWN_WARPS: usize = 4;

/// Warps of a `q4s_mix_up` (Q8_0) block, a channel each.
const UP_WARPS_Q8: usize = 4;

/// Warps of a `q4s_mix_up_bf16` block, a channel each.
const UP_WARPS_BF16: usize = 8;

/// Most streams `q4s_mix_up` carries a sum for. Mirrors `Q4S_UP_STREAMS`.
pub(super) const UP_STREAMS: usize = 4;

/// Positions a mixer block contracts at once. Mirrors `Q4S_TOKENS`.
pub(super) const MIX_TOKENS: usize = 4;

/// Threads the indexer kernels split a rotation across.
pub(super) const INDEX_THREADS: usize = 128;

/// Most positions [`Qwen4StepKernels::index_pool`] takes: it walks the
/// blocks a pass completes one after another, which is the right shape for
/// the one a decode step completes and the wrong one for a prefill pass's
/// hundred.
pub const INDEX_POOL_MAX_POSITIONS: usize = 8;

pub(super) const STEP_SRC: &str = concat!(
    "\n",
    include_str!("mix.cuh"),
    include_str!("index.cuh"),
    include_str!("pick.cuh"),
    include_str!("score.cuh"),
    include_str!("batch.cuh"),
);

/// A Q8_0 matrix in the split layout: quants `[rows][k]`, scales
/// `[rows][k / 32]`.
#[derive(Clone, Copy)]
pub struct SplitMatrix<'a> {
    pub quants: &'a CudaSlice<i8>,
    pub scales: &'a CudaSlice<u16>,
}

/// The compiled kernels.
pub struct Qwen4StepKernels {
    /// A block of up to four positions, of one, and of up to three.
    mix_down: [CudaFunction; 3],
    mix_up: [CudaFunction; 3],
    /// The same fused mixers over bfloat16 weights.
    mix_down_bf16: [CudaFunction; 3],
    mix_up_bf16: [CudaFunction; 3],
    index_pool: CudaFunction,
    index_query: CudaFunction,
}

impl Qwen4StepKernels {
    /// Compile the kernels.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, Qwen4Error> {
        let ptx = Cuda::compile(ctx, STEP_SRC, "qwen4_step").map_err(|_| {
            Qwen4Error::UnsupportedShape {
                what: "qwen4 step kernels (compilation failed)",
                value: 0,
            }
        })?;
        let module = Cuda::load(ctx, &ptx)?;
        Ok(Self {
            mix_down: [
                Cuda::kernel(&module, "q4s_mix_down")?,
                Cuda::kernel(&module, "q4s_mix_down_t1")?,
                Cuda::kernel(&module, "q4s_mix_down_t3")?,
            ],
            mix_up: [
                Cuda::kernel(&module, "q4s_mix_up")?,
                Cuda::kernel(&module, "q4s_mix_up_t1")?,
                Cuda::kernel(&module, "q4s_mix_up_t3")?,
            ],
            mix_down_bf16: [
                Cuda::kernel(&module, "q4s_mix_down_bf16")?,
                Cuda::kernel(&module, "q4s_mix_down_bf16_t1")?,
                Cuda::kernel(&module, "q4s_mix_down_bf16_t3")?,
            ],
            mix_up_bf16: [
                Cuda::kernel(&module, "q4s_mix_up_bf16")?,
                Cuda::kernel(&module, "q4s_mix_up_bf16_t1")?,
                Cuda::kernel(&module, "q4s_mix_up_bf16_t3")?,
            ],
            index_pool: Cuda::kernel(&module, "q4s_index_pool")?,
            index_query: Cuda::kernel(&module, "q4s_index_query")?,
        })
    }

    /// Whether the mixer kernels serve a residual of this shape: the wide
    /// input in whole 32-element blocks dealt equally to eight warps, and a
    /// bottleneck a warp's lanes share out in whole words with one scale a
    /// lane.
    pub fn serves(g: Streams) -> bool {
        g.wide().is_multiple_of(256)
            && g.rank.is_multiple_of(128)
            && g.rank > 0
            && g.rank <= 1024
            && g.streams <= UP_STREAMS
    }

    /// The bottleneck and the injection weights of `positions` rows of
    /// `normalized` (`[positions][wide]`): `bottleneck` is
    /// `[positions][rank]` with its SiLU applied, `inject` is
    /// `[positions][streams]`; both carry the mixer's `1 / streams`.
    ///
    /// `down` is `[rank][wide]`. `inject_rows` is `[streams][wide]`, or
    /// `None` for the head's mixer, which then writes no `inject`.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_down(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        down: SplitMatrix<'_>,
        inject_rows: Option<SplitMatrix<'_>>,
        normalized: &CudaSlice<f32>,
        bottleneck: &mut CudaSlice<f32>,
        inject: &mut CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        if !Self::serves(g) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "mixer width for the fused step",
                value: g.wide(),
            });
        }
        let (wide, kblocks) = (g.wide(), g.wide() / 32);
        let streams = if inject_rows.is_some() { g.streams } else { 0 };
        need("mix down quants", g.rank * wide, down.quants.len())?;
        need("mix down scales", g.rank * kblocks, down.scales.len())?;
        need("mix down input", positions * wide, normalized.len())?;
        need("mix down bottleneck", positions * g.rank, bottleneck.len())?;
        if let Some(rows) = inject_rows {
            need("mix inject quants", streams * wide, rows.quants.len())?;
            need("mix inject scales", streams * kblocks, rows.scales.len())?;
            need("mix inject out", positions * streams, inject.len())?;
        }
        if positions == 0 {
            return Ok(());
        }
        // Never dereferenced when `streams` is zero: the kernel indexes the
        // injection rows only for output rows past `rank`.
        let rows = inject_rows.unwrap_or(down);
        let (wide_i, rank, streams_i) = (wide as i32, g.rank as i32, streams as i32);
        let positions_i = positions as i32;
        let inv = 1.0 / g.streams as f32;
        let (kernel, group) = if positions == 1 {
            (&self.mix_down[1], 1)
        } else if positions <= 3 {
            (&self.mix_down[2], 3)
        } else {
            (&self.mix_down[0], MIX_TOKENS)
        };
        let cfg = LaunchDims {
            grid_dim: (
                (g.rank + streams).div_ceil(DOWN_ROWS_Q8) as u32,
                positions.div_ceil(group) as u32,
                1,
            ),
            block_dim: ((DOWN_WARPS * 32) as u32, 1, 1),
            shared_mem_bytes: (DOWN_WARPS * DOWN_ROWS_Q8 * group * size_of::<f32>()) as u32,
        };
        let mut builder = Cuda::launch(stream, kernel);
        builder
            .arg(down.quants)
            .arg(down.scales)
            .arg(rows.quants)
            .arg(rows.scales)
            .arg(normalized)
            .arg(bottleneck)
            .arg(inject)
            .arg(&wide_i)
            .arg(&rank)
            .arg(&streams_i)
            .arg(&inv)
            .arg(&positions_i);
        // SAFETY: a block owns four output rows of up to four positions and
        // reads those positions' `wide` inputs against the rows' quants and
        // scales, all inside the lengths checked above; rows past
        // `rank + streams` and positions past `positions` are neither read
        // nor written.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// The mixer's output, `[positions][hidden]`: the mean over streams of
    /// `normalized * sigmoid(up . bottleneck)`.
    ///
    /// `up` is `[wide][rank]`; `bottleneck` is [`Self::mix_down`]'s.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_up(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        up: SplitMatrix<'_>,
        bottleneck: &CudaSlice<f32>,
        normalized: &CudaSlice<f32>,
        mixed: &mut CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        if !Self::serves(g) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "mixer width for the fused step",
                value: g.wide(),
            });
        }
        let wide = g.wide();
        need("mix up quants", wide * g.rank, up.quants.len())?;
        need("mix up scales", wide * g.rank / 32, up.scales.len())?;
        need("mix up bottleneck", positions * g.rank, bottleneck.len())?;
        need("mix up input", positions * wide, normalized.len())?;
        need("mix up mixed", positions * g.hidden, mixed.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (hidden, streams, rank) = (g.hidden as i32, g.streams as i32, g.rank as i32);
        let positions_i = positions as i32;
        let inv = 1.0 / g.streams as f32;
        let (kernel, group) = if positions == 1 {
            (&self.mix_up[1], 1)
        } else if positions <= 3 {
            (&self.mix_up[2], 3)
        } else {
            (&self.mix_up[0], MIX_TOKENS)
        };
        let cfg = LaunchDims {
            grid_dim: (
                g.hidden.div_ceil(UP_WARPS_Q8) as u32,
                positions.div_ceil(group) as u32,
                1,
            ),
            block_dim: ((UP_WARPS_Q8 * 32) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, kernel);
        builder
            .arg(up.quants)
            .arg(up.scales)
            .arg(bottleneck)
            .arg(normalized)
            .arg(mixed)
            .arg(&hidden)
            .arg(&streams)
            .arg(&rank)
            .arg(&inv)
            .arg(&positions_i);
        // SAFETY: a warp owns one channel of one position: `streams` rows
        // of `up`, one element of each stream of `normalized`, one of
        // `mixed`, all inside the lengths checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`Self::mix_down`] over little-endian bfloat16 weights: `down` is
    /// `[rank][wide]` (`2` bytes per element) and `inject_rows` is
    /// `[streams][wide]` (or `None` for the head's mixer).
    #[allow(clippy::too_many_arguments)]
    pub fn mix_down_bf16(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        down: &CudaSlice<u8>,
        inject_rows: Option<&CudaSlice<u8>>,
        normalized: &CudaSlice<f32>,
        bottleneck: &mut CudaSlice<f32>,
        inject: &mut CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        if !Self::serves(g) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "mixer width for the fused step",
                value: g.wide(),
            });
        }
        let wide = g.wide();
        let streams = if inject_rows.is_some() { g.streams } else { 0 };
        need("mix down bf16", g.rank * wide * 2, down.len())?;
        need("mix down input", positions * wide, normalized.len())?;
        need("mix down bottleneck", positions * g.rank, bottleneck.len())?;
        if let Some(rows) = inject_rows {
            need("mix inject bf16", streams * wide * 2, rows.len())?;
            need("mix inject out", positions * streams, inject.len())?;
        }
        if positions == 0 {
            return Ok(());
        }
        let rows = inject_rows.unwrap_or(down);
        let (wide_i, rank, streams_i) = (wide as i32, g.rank as i32, streams as i32);
        let positions_i = positions as i32;
        let inv = 1.0 / g.streams as f32;
        let (kernel, group) = if positions == 1 {
            (&self.mix_down_bf16[1], 1)
        } else if positions <= 3 {
            (&self.mix_down_bf16[2], 3)
        } else {
            (&self.mix_down_bf16[0], MIX_TOKENS)
        };
        let cfg = LaunchDims {
            grid_dim: (
                (g.rank + streams).div_ceil(DOWN_ROWS_BF16) as u32,
                positions.div_ceil(group) as u32,
                1,
            ),
            block_dim: ((DOWN_WARPS * 32) as u32, 1, 1),
            shared_mem_bytes: (DOWN_WARPS * DOWN_ROWS_BF16 * group * size_of::<f32>()) as u32,
        };
        let mut builder = Cuda::launch(stream, kernel);
        builder
            .arg(down)
            .arg(rows)
            .arg(normalized)
            .arg(bottleneck)
            .arg(inject)
            .arg(&wide_i)
            .arg(&rank)
            .arg(&streams_i)
            .arg(&inv)
            .arg(&positions_i);
        // SAFETY: `wide` is a multiple of 256 (`serves`), so every row is a
        // multiple of 512 bytes and 16-byte aligned for `uint4` loads; every
        // accessed row and position is inside the lengths checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`Self::mix_up`] over little-endian bfloat16 weights: `up` is
    /// `[wide][rank]` (`2` bytes per element).
    #[allow(clippy::too_many_arguments)]
    pub fn mix_up_bf16(
        &self,
        stream: &Arc<CudaStream>,
        g: Streams,
        up: &CudaSlice<u8>,
        bottleneck: &CudaSlice<f32>,
        normalized: &CudaSlice<f32>,
        mixed: &mut CudaSlice<f32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        if !Self::serves(g) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "mixer width for the fused step",
                value: g.wide(),
            });
        }
        let wide = g.wide();
        need("mix up bf16", wide * g.rank * 2, up.len())?;
        need("mix up bottleneck", positions * g.rank, bottleneck.len())?;
        need("mix up input", positions * wide, normalized.len())?;
        need("mix up mixed", positions * g.hidden, mixed.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (hidden, streams, rank) = (g.hidden as i32, g.streams as i32, g.rank as i32);
        let positions_i = positions as i32;
        let inv = 1.0 / g.streams as f32;
        let (kernel, group) = if positions == 1 {
            (&self.mix_up_bf16[1], 1)
        } else if positions <= 3 {
            (&self.mix_up_bf16[2], 3)
        } else {
            (&self.mix_up_bf16[0], MIX_TOKENS)
        };
        let cfg = LaunchDims {
            grid_dim: (
                g.hidden.div_ceil(UP_WARPS_BF16) as u32,
                positions.div_ceil(group) as u32,
                1,
            ),
            block_dim: ((UP_WARPS_BF16 * 32) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, kernel);
        builder
            .arg(up)
            .arg(bottleneck)
            .arg(normalized)
            .arg(mixed)
            .arg(&hidden)
            .arg(&streams)
            .arg(&rank)
            .arg(&inv)
            .arg(&positions_i);
        // SAFETY: `rank` is a multiple of 128 (`serves`), so every row is a
        // multiple of 256 bytes and 16-byte aligned for `uint4` loads; every
        // accessed row and position is inside the lengths checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`super::super::qwen4::Qwen4Kernels::index_pool`] for a pass of at most
    /// [`INDEX_POOL_MAX_POSITIONS`] positions, with the same contract.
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
        if positions > INDEX_POOL_MAX_POSITIONS || ix.block == 0 {
            return Err(Qwen4Error::UnsupportedShape {
                what: "positions in a step's indexer pass",
                value: positions,
            });
        }
        let end = host_position + positions;
        need("indexer raw keys", positions * ix.dim, raw.len())?;
        need("indexer carry", ix.dim, partial.len())?;
        need("indexer norm weight", ix.dim, weight.len())?;
        need("indexer block keys", end / ix.block * ix.dim, pooled.len())?;
        need("indexer position", 1, first_position.len())?;
        if positions == 0 {
            return Ok(());
        }
        let (t, d, block, rotated) = (
            positions as i32,
            ix.dim as i32,
            ix.block as i32,
            ix.rope_dim as i32,
        );
        let cfg = LaunchDims {
            grid_dim: (1, 1, 1),
            block_dim: (INDEX_THREADS as u32, 1, 1),
            shared_mem_bytes: size_of::<f32>() as u32,
        };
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
        // SAFETY: one block; it writes the keys of the blocks the pass
        // completes, inside `pooled` as checked above, and the carry.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`super::super::qwen4::Qwen4Kernels::index_query`], with the same contract.
    pub fn index_query(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        q: &mut CudaSlice<f32>,
        weight: &CudaSlice<f32>,
        first_position: &CudaSlice<i32>,
        positions: usize,
    ) -> Result<(), Qwen4Error> {
        launch_index_query(
            &self.index_query,
            stream,
            ix,
            q,
            weight,
            first_position,
            positions,
        )
    }
}
