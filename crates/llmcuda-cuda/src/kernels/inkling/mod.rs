//! Launchers for the `inkling2_loop` kernels (Inkling 2 Mini).
//!
//! Every kernel here is Rust (`device-kernels/src/inkling.rs`); the
//! contractions run on [`super::hgemm`]. The CPU reference is
//! `llmcuda_kernels::inkling`, and each method names the piece of it that it
//! computes. Shapes are row-major `[tokens][width]` unless said otherwise.
//!
//! Nothing here sizes a launch from routed data: grids come from the pass's
//! token count and the dispatch capacity, and a tile no expert owns exits on
//! the device ([`InkDispatch`]).

use crate::dev::{Cuda, CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use std::sync::Arc;

mod decode;
mod decode_attn;
mod decode_ffn;
mod decode_gemm;
mod prefill;
mod prefill_attn;
pub use decode_attn::*;

/// Slots per dispatch tile: the token tile of the fp16 GEMM.
pub const INK_TILE: usize = super::hgemm::HGEMM_BM;

/// The most residual states [`InklingKernels::mix`] blends.
pub const MIX_MAX_STATES: usize = 8;
/// The most queries [`InklingKernels::mix`] answers in one launch.
pub const MIX_MAX_QUERIES: usize = 4;

/// Errors from the Inkling kernels.
#[derive(Debug)]
pub enum InklingError {
    /// The driver refused a load or a launch.
    Driver(DriverError),
    /// A buffer is shorter than the launch shape reads or writes.
    Length {
        /// Which operand.
        what: &'static str,
        /// Elements required.
        need: usize,
        /// Elements supplied.
        got: usize,
    },
    /// A shape the kernels are not built for.
    Shape(&'static str),
}

impl core::fmt::Display for InklingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "driver: {e}"),
            Self::Length { what, need, got } => {
                write!(f, "{what}: {got} elements, the launch needs {need}")
            }
            Self::Shape(s) => write!(f, "unsupported shape: {s}"),
        }
    }
}

impl core::error::Error for InklingError {}

impl From<DriverError> for InklingError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

pub(super) fn need(what: &'static str, got: usize, need: usize) -> Result<(), InklingError> {
    if got < need {
        return Err(InklingError::Length { what, need, got });
    }
    Ok(())
}

pub(super) fn cfg(grid: (usize, usize, usize), block: u32, shared: u32) -> LaunchDims {
    LaunchDims {
        grid_dim: (grid.0 as u32, grid.1 as u32, grid.2 as u32),
        block_dim: (block, 1, 1),
        shared_mem_bytes: shared,
    }
}

/// Dynamic shared memory of the block reductions: one f32 per warp.
const REDUCE_SHARED: u32 = 8 * 4;

/// Device-side grouping of `(token, expert)` pairs into expert-owned tiles.
///
/// `sorted` lists pair ids by expert, each expert's run padded to whole
/// tiles with the sentinel `pairs`; `owners[tile]` is the expert a tile
/// belongs to, or negative. `slot_of[pair]` is where the pair landed. The
/// capacity is the natural tile count plus one padded run per expert that
/// can hold a pair, so no routing can overflow it.
///
/// A tile is [`Self::tile`] slots: [`INK_TILE`], or fewer where the backend
/// has a grouped GEMM block for fewer and the pass is small enough that
/// the padding, a tile an expert, would be most of the slots.
pub struct InkDispatch {
    counts: CudaSlice<i32>,
    starts: CudaSlice<i32>,
    sorted: CudaSlice<i32>,
    owners: CudaSlice<i32>,
    slot_of: CudaSlice<i32>,
    tokens: usize,
    topk: usize,
    experts: usize,
    tile: usize,
}

impl InkDispatch {
    /// Allocate for `tokens` rows routed to `topk` of `experts` experts.
    pub fn new(
        stream: &Arc<CudaStream>,
        tokens: usize,
        topk: usize,
        experts: usize,
    ) -> Result<Self, InklingError> {
        // `k2_dispatch_prefix` runs one thread an expert in a 128-thread block.
        if tokens == 0 || topk == 0 || experts == 0 || experts > 128 || topk > experts {
            return Err(InklingError::Shape("dispatch needs 1..=128 experts"));
        }
        // An expert's run is padded to a whole tile only if it has a pair,
        // and no more experts have one than there are pairs.
        let pairs = tokens * topk;
        let tile = crate::dev::dispatch_tile(pairs, experts);
        if !super::hgemm::GROUPED_TILES.contains(&tile) {
            return Err(InklingError::Shape(
                "a dispatch tile the grouped GEMM has no block for",
            ));
        }
        let capacity = pairs.div_ceil(tile) + experts.min(pairs);
        Ok(Self {
            counts: Cuda::alloc_zeros::<i32>(stream, experts * 128)?,
            starts: Cuda::alloc_zeros::<i32>(stream, experts)?,
            sorted: Cuda::alloc_zeros::<i32>(stream, capacity * tile)?,
            owners: Cuda::alloc_zeros::<i32>(stream, capacity)?,
            slot_of: Cuda::alloc_zeros::<i32>(stream, tokens * topk)?,
            tokens,
            topk,
            experts,
            tile,
        })
    }

    /// Slots a tile holds.
    pub fn tile(&self) -> usize {
        self.tile
    }

    /// Tiles the launch grids cover.
    pub fn tiles(&self) -> usize {
        self.owners.len()
    }

    /// Slots: `tiles * tile`.
    pub fn slots(&self) -> usize {
        self.sorted.len()
    }

    /// The expert each tile belongs to, negative where none.
    pub fn owners(&self) -> &CudaSlice<i32> {
        &self.owners
    }

    /// Pair ids by slot, [`Self::pairs`] where a slot holds none: an
    /// expert's run is its pairs, then that mark to the end of a tile.
    pub fn sorted(&self) -> &CudaSlice<i32> {
        &self.sorted
    }

    /// Pairs a routing has, which is also what marks an empty slot.
    pub fn pairs(&self) -> usize {
        self.tokens * self.topk
    }

    /// Slot by pair id.
    pub fn slot_of(&self) -> &CudaSlice<i32> {
        &self.slot_of
    }
}

/// The compiled kernels.
pub struct InklingKernels {
    embed: CudaFunction,
    linear: CudaFunction,
    mix: CudaFunction,
    /// `ink_mix` over several sets of queries in one launch, where the
    /// backend has it (HIP); [`Self::mix_groups`] launches `mix` once a set
    /// where it does not.
    mix_groups: Option<CudaFunction>,
    ctrl_pair: CudaFunction,
    ctrl_apply: CudaFunction,
    conv: CudaFunction,
    clip: CudaFunction,
    rms_groups: CudaFunction,
    rel_table: CudaFunction,
    attn: CudaFunction,
    attn_mma: CudaFunction,
    attn_mma_q8: CudaFunction,
    kv_q8: CudaFunction,
    linear_tiled: CudaFunction,
    reference: core::sync::atomic::AtomicBool,
    gather_half: CudaFunction,
    situ_half: CudaFunction,
    moe_combine: CudaFunction,
    softcap: CudaFunction,
    dispatch_count: CudaFunction,
    dispatch_prefix: CudaFunction,
    dispatch_gather: CudaFunction,
}

/// Query rows one tensor-core attention block covers.
pub const ATTN_MMA_ROWS: usize = 16;

const ATTN_MMA_SRC: &str = concat!(
    "\n",
    include_str!("attn_helpers.cuh"),
    include_str!("attn_prefill.cuh"),
    include_str!("attn_decode.cuh"),
    include_str!("attn_entries.cuh"),
);

/// Token columns one decode-GEMM launch contracts.
pub const DG_MAX_ROWS: usize = 8;
/// Weight rows a decode-GEMM block owns. Activation-plane boundaries must
/// be multiples of it.
pub const DG_BLOCK_ROWS: usize = 16;

const DG_SRC: &str = concat!("\n", include_str!("decode_gemm.cuh"),);

use super::hgemm::HalfWeight;

/// The decode-shaped GEMM: a weight-only contraction for at most
/// [`DG_MAX_ROWS`] token rows that builds its tensor-core operands in
/// registers, with no shared-memory staging.
///
/// `out[row][n] = sum_k half(x[row][k]) * half(w[n][k])`, fp32 accumulate —
/// the arithmetic class of [`super::hgemm::HgemmKernels`], in a different
/// summation order. NVFP4 weights are contracted in *byte order*: their
/// activations must be written pair-permuted (pair `p` of each 16-element
/// group holds elements `p` and `p + 8`), which
/// [`InklingKernels`]'s decode kernels do on request.
pub struct DecodeGemm {
    dense: [CudaFunction; 2],
    /// The dense entry for Q8_0 in records, where the backend has it.
    dense_records: Option<CudaFunction>,
    gate_up: [CudaFunction; 5],
    down: [CudaFunction; 5],
}

/// Bytes of one q8_0 cache row: every key-value head's 128 int8, then its
/// four binary16 block scales.
pub const fn kv_q8_row_bytes(kv_heads: usize) -> usize {
    kv_heads * 136
}

/// Per-row state pointers a decode kernel takes: key cache, value cache,
/// then the key, value, attention-output and feed-forward carries.
pub const DEC_ROW_POINTERS: usize = 6;

/// The most partials one (head, row) of decode attention is split over.
pub const DEC_ATTN_PARTS: usize = 128;

/// Blocks a (head, row) of the scalar decode attention is split over.
const DEC_ATTN_SCALAR_PARTS: usize = 8;

/// Spans a (key-value head, row) of a sliding layer is cut into on the
/// tensor-core path, and the fewest keys a span holds.
const DEC_ATTN_SLIDING: (usize, i32) = (16, 64);

/// The fewest keys a span of a full-attention layer holds.
const DEC_ATTN_FULL_MIN_KEYS: i32 = 128;

/// Which decode attention kernel runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeAttention {
    /// A block a query head, fp32 scalar products.
    Scalar,
    /// Tensor cores on the layers that attend over everything.
    MmaFull,
    /// Tensor cores on every layer.
    Mma,
}

/// The fused decode glue (`device-kernels/src/inkling_decode.rs`): what a
/// layer does between its GEMMs when every row is the next position of its
/// own sequence. Each launch covers all rows; a row's own state is reached
/// through `ptrs`, `[rows][DEC_ROW_POINTERS]` device addresses.
pub struct InklingDecodeKernels {
    inputs: CudaFunction,
    kv: CudaFunction,
    attn: CudaFunction,
    attn_mma: CudaFunction,
    attn_mma_q8: CudaFunction,
    /// The tensor-core decode attention over packs of a sequence's rows,
    /// binary16 and q8_0, where the backend's source has it.
    attn_packed: Option<(CudaFunction, CudaFunction)>,
    kv_q8: CudaFunction,
    attn_merge_live: CudaFunction,
    attn_mode: core::sync::atomic::AtomicU8,
    attn_merge: CudaFunction,
    commit: CudaFunction,
    ffn_in: CudaFunction,
    ffn_out: CudaFunction,
    gate: CudaFunction,
    ctrl: CudaFunction,
    norm: CudaFunction,
    router: CudaFunction,
    route: CudaFunction,
}

/// Where a layer's projections sit in a row of the projection pack's
/// output, in floats. A negative tap offset means the layer has none.
#[derive(Debug, Clone, Copy)]
pub struct ProjOffsets {
    /// Row stride of the pack output.
    pub ldo: i32,
    /// Query projection.
    pub q: i32,
    /// Relative-position projection.
    pub rel: i32,
    /// Sink projection.
    pub sink: i32,
    /// Output-gate projection.
    pub gate: i32,
    /// Key projection.
    pub k: i32,
    /// Value projection.
    pub v: i32,
    /// Key convolution taps.
    pub k_taps: i32,
    /// Value convolution taps.
    pub v_taps: i32,
}

/// A loop controller's fp32 weights: `down` `[rank][2n]`, `gain` and
/// `forget` `[n][rank]`; three of each, concatenated, for the Q, K and V
/// controllers of [`InklingDecodeKernels::inputs`].
#[derive(Clone, Copy)]
pub struct ControlWeights<'a> {
    /// Gate read.
    pub down: &'a CudaSlice<f32>,
    /// Gain write.
    pub gain: &'a CudaSlice<f32>,
    /// Forget write.
    pub forget: &'a CudaSlice<f32>,
    /// Controller rank; divides 256 and is at most 64.
    pub rank: usize,
}

/// The row mask of a cache: position `j` lives at row `j & mask`. A ring
/// holds a power of two of rows; `None` is a cache that holds every
/// position.
fn row_mask(ring: Option<usize>) -> Result<i32, InklingError> {
    match ring {
        None => Ok(i32::MAX),
        Some(rows) if rows.is_power_of_two() && rows <= 1 << 30 => Ok((rows - 1) as i32),
        Some(_) => Err(InklingError::Shape(
            "a ring cache holds a power of two of rows",
        )),
    }
}

fn opt<T: llmcuda_backend::Element>(s: Option<&CudaSlice<T>>, stream: &Arc<CudaStream>) -> u64 {
    s.map_or(0, |s| Cuda::address(s, stream).raw())
}
