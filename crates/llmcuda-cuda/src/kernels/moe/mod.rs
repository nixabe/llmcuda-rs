//! Mixture-of-Experts routing and grouped GEMM on sm_75.
//!
//! Qwen3.6 puts a 256-expert, top-8 MoE block on every one of the 40 layers
//! plus the MTP head, so this is the most launch-sensitive path in the engine:
//! the naive form is 27 GEMVs per token per layer, 1,080 launches per decoded
//! token. The grouped form replaces that with a fixed, small number of
//! launches whose *shapes do not depend on the routing decision*.
//!
//! # Stages
//!
//! 1. `moe_route` — softmax over 256 experts, top-k selection, renormalization,
//!    on the device. A host round trip here would cost a synchronization per
//!    layer per token.
//! 2. `moe_align_count` + `moe_align_block_size` — the sorted-token
//!    indirection and the per-bucket live-row table, into fixed-size buffers.
//!    Skipped entirely at the decode widths that route pairs directly.
//! 3. The routed-expert GEMM — a kernel family, selected by token width.
//! 4. The shared expert, hoisted out: always active, so it has no routing,
//!    sorting or indirection to pay for.
//!
//! # One family, three regimes
//!
//! | Width | Kernels | Shape |
//! | --- | --- | --- |
//! | `>= MMA_MIN_TOKENS` | `moe_expert_{ffn,down}_mma[_narrow]` | int8 tensor cores; a staged weight tile reused across the dispatch block's slots. Two compiled M widths, picked by `block_size` |
//! | `2..=MOE_NARROW_DECODE_MAX` | `moe_expert_{ffn,down}_flat*` | one direct GEMV block per routed `(token, expert)` pair, read straight from `topk_ids` — no dispatch table at all |
//! | `1` | `moe_expert_{ffn,down}_gemv` | a GEMV, with none of the tiled kernel's staging or barriers |
//!
//! The regimes exist because the right kernel at 2,048 tokens and at three
//! tokens are different kernels, not different constants of one: at decode
//! width a dispatch bucket usually holds a single live row, and everything a
//! tile does to amortize a weight read across sixteen of them is overhead.
//!
//! # Invariants a change here must not break
//!
//! **Nothing on this path may be sized by a host value.** Every grid comes
//! from `MoeGeometry`, fixed at construction; the per-step token count lives
//! in a device scalar (`MoeBuffers::valid_tokens`) that kernels read and
//! early-out on, and `num_tokens_post_pad` is written to device memory and
//! never read back. That is `AGENTS.md` rule 5 and it is what keeps a decode
//! step capturable as a CUDA graph.
//!
//! **The routing tie-break is transcribed, not reinvented.** Equal probability
//! resolves to the lower expert index, matching
//! `llmcuda_kernels::moe::router::route_token`. A different tie-break silently
//! runs a different expert.
//!
//! **The padding sentinel is `num_tokens * top_k` and inactive blocks are
//! `-1`**, matching `llmcuda_kernels::moe::dispatch::padding_sentinel` and
//! `INACTIVE_EXPERT`. Get it wrong and a consumer either indexes past the
//! token array or silently drops tokens.
//!
//! **Two kernels that can compute the same row must agree exactly.** The GEMV,
//! flat and tiled paths overlap at the boundaries between regimes, and
//! `moe_differential` asserts equality on the full vector there rather than a
//! tolerance — that is what makes "a sequence decodes identically whether
//! batched or alone" a checked property.
//!
//! # Why the GEMM output cannot be bit-identical to the CPU reference
//!
//! The dequantized *weights* are bit-identical — multiplication only. The dot
//! products are not: the reference sums sequentially and the kernels reduce in
//! a warp-shuffle tree. The gate is therefore a tolerance on the GEMM output
//! and exact equality on the routing decision and the dispatch tables, which
//! have no rounding freedom in their discrete content.
//!
//! Measured throughput, the bounds these kernels are actually under, and the
//! levers tried and rejected here are in `docs/BENCHMARKS.md`.

use crate::backend::Cuda;
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use std::borrow::Cow;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};

use super::mma::MmaKernels;
use super::moe_kq::{KqActivations, KqDispatch, KqFormat, KqShape, MoeKqKernels};

mod buffers;
mod build;
mod dispatch;
mod quant;
mod routed;
mod setup;
mod shared;
pub use buffers::*;
pub use quant::*;
#[cfg(test)]
mod tests;

/// Elements per Q8_0 block, and per k-quant superblock.
///
/// Duplicated from [`super::dequant`] rather than imported so that a change
/// there cannot silently alter this module's alignment validation.
const QK8_0: usize = 32;
const QK_K: usize = 256;
const BLOCK_Q8_0_BYTES: usize = 34;
const QK4_0: usize = 32;
const BLOCK_Q4_0_BYTES: usize = 18;
const BLOCK_Q4_K_BYTES: usize = 144;
const BLOCK_Q5_K_BYTES: usize = 176;
/// `block_iq4_xs`: fp16 scale, 16 bits of sub-block scale high bits, four
/// bytes of their low nibbles, 128 bytes of indices.
const BLOCK_IQ4_XS_BYTES: usize = 136;
const BLOCK_Q6_K_BYTES: usize = 210;

/// Bytes per Q6_K superblock once it is on the device.
///
/// 224 rather than the file's 210 so that every superblock base, and with it
/// every field inside one, is 16-byte aligned. See [`ExpertQuant::block_bytes`].
pub const BLOCK_Q6_K_DEVICE_BYTES: usize = 224;

/// Threads per block for the routing, dispatch and reduction kernels.
///
/// A power of two, because their reductions are plain shared-memory tree
/// reductions that halve the active range each round.
const THREADS: u32 = 256;

/// Token slots one weight read is amortized over in the grouped GEMM.
///
/// This is the whole reason the tiled form is faster: a weight element is
/// dequantized once and multiplied into `TILE_M` tokens' accumulators, so an
/// expert's stack is read once per *tile of tokens* instead of once per
/// token. At Qwen3.6's `block_size` of 16 one tile is exactly one dispatch
/// block, which is why 16 and not 8 or 32 — a tile must never straddle two
/// experts, and a tile smaller than `block_size` gives up reuse for nothing.
const TILE_M: usize = 16;

/// Contraction elements staged into shared memory per pass.
///
/// 128 is forced by the Q6_K prologue, not chosen for occupancy: 128
/// consecutive elements are exactly one *half* of a 256-element superblock,
/// so the fp16 delta, the half's scale pointer and the `ql`/`qh` byte for a
/// lane are read **once** for the four elements that lane unpacks. A tile
/// that straddled a superblock boundary would have to re-read the header.
const TILE_K: usize = 128;

/// Output rows a grouped-GEMM block computes, one warp each.
///
/// Each warp owns a whole output row and reduces its dot product with warp
/// shuffles, so nothing crosses a warp boundary and the only `__syncthreads`
/// is the activation staging. Eight warps is the largest that keeps the
/// `TILE_M` gate and up accumulators in registers at 256 threads.
const TILE_ROWS: u32 = 8;

/// Threads per grouped-GEMM block.
const GEMM_THREADS: u32 = TILE_ROWS * 32;

/// Experts one lane of `moe_route`'s selection warp holds in registers.
const ROUTE_LANE_EXPERTS: usize = 16;

/// Warps splitting the contraction in the one-token shared expert.
///
/// Mirrors `MOE_SHARED_WARPS`. Four rather than eight: eight leaves each warp
/// two 128-element tiles, which is short enough that the block spends more
/// time being scheduled than reading.
const SHARED_WARPS: u32 = 4;

/// Token tiles for the multi-token generalization of the shared-expert GEMV.
///
/// Below the widest, pick the smallest tile that covers `max_tokens` in one
/// grid.y slice. The exact 3-wide entry avoids carrying a zero-padded fourth
/// column through every shared-expert contraction at the serving width.
const SHARED_GEMV_TILES: [u32; 5] = [2, 3, 4, 8, 16];

/// `shared_expert` uses the GEMV's reduction tree (tiled over tokens) up to
/// this width, then the original `moe_shared_ffn` tile. Decode is never
/// this wide; a 64-token prefill still wants the one-warp-per-row form
/// that amortizes a weight read across `MOE_TM` columns.
const SHARED_GEMV_MAX_TOKENS: usize = 16;

fn shared_gemv_tile_for(tokens: usize) -> (usize, u32) {
    if let Some(i) = SHARED_GEMV_TILES.iter().position(|&t| tokens <= t as usize) {
        return (i, SHARED_GEMV_TILES[i]);
    }
    let widest = SHARED_GEMV_TILES.len() - 1;
    (widest, SHARED_GEMV_TILES[widest])
}

/// Warps per block on the integer tensor-core path. Mirrors `MOE_MMA_WARPS`.
const MMA_WARPS: u32 = 8;
/// Output rows one warp owns — one `m8n8k16` N fragment. Mirrors `MOE_MMA_N`.
const MMA_N: u32 = 8;
/// Output rows one block covers. Mirrors `MOE_MMA_ROWS`.
const MMA_ROWS: u32 = MMA_WARPS * MMA_N;
/// Dispatch slots one block stages, wide variant. Mirrors `MOE_MMA_M` on
/// `moe_expert_ffn_mma_fused_iq`/`moe_expert_down_mma`.
///
/// A `block_size` above this would have its tail silently dropped, so
/// [`MoeKernels::new`] rejects such a geometry rather than trusting callers.
const MMA_M: usize = 64;
/// Dispatch slots one block stages, narrow variant. Mirrors the `32` bound
/// to `moe_expert_ffn_mma_impl`/`moe_expert_down_mma_impl` in
/// `moe_expert_ffn_mma_narrow`/`moe_expert_down_mma_narrow`.
///
/// The wide tile trades three blocks/SM for two to fit a wider staged tile
/// ("Widening M on the routed-expert MMA kernels") -- a real win from 8,192
/// tokens up, and a real loss at 512, where an average expert's traffic does
/// not fill even the *narrow* tile and the occupancy cut buys nothing.
/// [`MoeKernels::new`] picks between the two
/// compiled kernels by `block_size`, at this constant as the boundary;
/// `forward::moe_block_size` carries the crossover measurement.
const MMA_M_NARROW: usize = 32;
/// Token count below which the fp32 grouped GEMM is faster.
///
/// Measured per layer at Qwen3.6's geometry, `grouped_forward` end to end
/// including the Q8_0 down projection both paths share:
///
/// | tokens | fp32      | int8 tensor cores |
/// |--------|-----------|-------------------|
/// | 1      | 0.175 ms  | 0.195 ms          |
/// | 19     | 1.962 ms  | 1.718 ms          |
/// | 128    | 5.357 ms  | 4.333 ms          |
/// | 512    | 11.869 ms | 8.544 ms          |
///
/// The crossover is somewhere in `(1, 19]`. Eight is chosen as the height of
/// one M fragment rather than as a measured point: below a full fragment the
/// tile is more than half padding, and the fixed cost — an activation
/// quantization sweep plus a shared staging pass per k-chunk — has nothing to
/// amortize against. What this exists to prevent is the measured case: a
/// decode step of one token, where the integer path loses.
const MMA_MIN_TOKENS: usize = 8;

/// Batch width at or below which `grouped_forward_partial` uses one direct
/// GEMV block per live routed slot instead of the general fp32 expert tiles.
/// This is below `MMA_MIN_TOKENS`, so it cannot overlap the integer-tensor-core
/// path.
const MOE_NARROW_DECODE_MAX: usize = 4;

/// Widest pass whose shared expert runs under the routed expert's grid.
///
/// One fused entry per width, because the shared body's token tile is a
/// template parameter (as the tiled shared GEMV's is). Equal to
/// [`MOE_NARROW_DECODE_MAX`] on purpose: the routed bodies the fused entries
/// host are the one-token GEMV and the direct flat kernels, which is exactly
/// the set the narrow regime selects, and above it the routed path is a
/// different kernel family.
const FUSED_SHARED_MAX_TOKENS: usize = 4;

/// Bytes per staged activation row. Mirrors `MOE_MMA_ASTRIDE`.
///
/// 16 more than the contraction it holds: a 128-byte stride is 32 shared
/// banks, which makes every fragment load an eight-way conflict. See the
/// kernel.
const MMA_ASTRIDE: usize = MMA_KC + 16;

/// Contraction staged per trip. Mirrors `MOE_MMA_KC`.
const MMA_KC: usize = 128;
/// Bytes per staged weight row. Mirrors `MOE_MMA_WSTRIDE` — see the kernel on
/// why it is 112 and not the 96 the payload needs.
const MMA_WSTRIDE: usize = 112;
/// Bytes per staged scale row. Mirrors `MOE_MMA_SSTRIDE`.
const MMA_SSTRIDE: usize = 16;

/// Bytes per staged weight row in the down projection. Mirrors
/// `MOE_MMA_DSTRIDE`: the quants, then one fp32 scale per 32 of them.
const MMA_DSTRIDE: usize = MMA_KC + (MMA_KC / 32) * 4;

/// Shared bytes the down projection needs at dispatch-slot ceiling `m`
/// (`MMA_M` for `moe_expert_down_mma`, `MMA_M_NARROW` for
/// `moe_expert_down_mma_narrow`): one staged weight tile, the int8
/// activation tile, its per-32 scales, and one row index plus one slot id per
/// staged slot.
const fn mma_down_shared_bytes(m: usize) -> u32 {
    (MMA_ROWS as usize * MMA_DSTRIDE
        + m * MMA_ASTRIDE
        + m * (MMA_KC / 32) * size_of::<f32>()
        + m * size_of::<i64>()
        + m * size_of::<i32>()) as u32
}

/// Shared bytes the Q8_0 gate/up tensor-core GEMM needs: two staged weight
/// tiles in the `MMA_DSTRIDE` layout (quants then fp32 block scales), the int8
/// activation tile, its per-32 scales, and one activation row index per slot.
///
/// `moe_expert_ffn_mma_q8` is not split into narrow/wide variants -- it runs
/// one layer in forty (block 39's Q8_0 exception) and was never
/// occupancy-tuned to begin with, so it stays at `MMA_M` unconditionally.
const fn mma_ffn_q8_shared_bytes() -> u32 {
    (2 * MMA_ROWS as usize * MMA_DSTRIDE
        + MMA_M * MMA_ASTRIDE
        + MMA_M * (MMA_KC / 32) * size_of::<f32>()
        + MMA_M * size_of::<i64>()) as u32
}

/// Shared bytes the tensor-core grouped GEMM needs at dispatch-slot ceiling
/// `m` (`MMA_M` for `moe_expert_ffn_mma_fused_iq`, `MMA_M_NARROW` for
/// `moe_expert_ffn_mma_narrow`): two staged weight tiles, their scale tiles,
/// the int8 activation tile, its per-32 scales, and one activation row index
/// per staged slot.
const fn mma_shared_bytes(m: usize) -> u32 {
    (2 * MMA_ROWS as usize * MMA_WSTRIDE
        + 2 * MMA_ROWS as usize * MMA_SSTRIDE
        + m * MMA_ASTRIDE
        + m * (MMA_KC / 32) * size_of::<f32>()
        + m * size_of::<i64>()) as u32
}

pub(crate) const MOE_SRC: &str = concat!(
    "\n",
    include_str!("prelude.cuh"),
    include_str!("community_tiles.cuh"),
    include_str!("tile_gemm.cuh"),
    include_str!("direct1.cuh"),
    include_str!("mma_body.cuh"),
    include_str!("routed.cuh"),
    include_str!("routed_gemv.cuh"),
    include_str!("routed_mma_ffn.cuh"),
    include_str!("routed_down.cuh"),
    include_str!("routed_mma_down.cuh"),
    include_str!("shared_gemv.cuh"),
    include_str!("shared_in_grid.cuh"),
    include_str!("shared.cuh"),
    include_str!("community.cuh"),
);

/// The MoE shapes this instance is compiled and sized for.
///
/// Fixed at construction, exactly as `ModelConfig::qwen3_6_35b_a3b().moe`
/// fixes them for the real model: nothing downstream may vary a launch shape
/// per step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeGeometry {
    /// Routed experts available (256 for Qwen3.6).
    pub num_experts: usize,
    /// Routed experts selected per token (8).
    pub experts_per_token: usize,
    /// Residual stream width (2048).
    pub hidden: usize,
    /// Per-expert FFN width (512).
    pub intermediate: usize,
    /// Grouped-GEMM tile width the dispatch tables pad to.
    pub block_size: usize,
    /// Largest token count any single step may present.
    ///
    /// This is what every buffer and every grid is sized from, so it is the
    /// one number that has to be a genuine upper bound rather than a typical
    /// value.
    pub max_tokens: usize,
}

impl MoeGeometry {
    /// The real Qwen3.6 MoE shape, for `max_tokens` per step.
    pub const fn qwen3_6(block_size: usize, max_tokens: usize) -> Self {
        Self {
            num_experts: 256,
            experts_per_token: 8,
            hidden: 2048,
            intermediate: 512,
            block_size,
            max_tokens,
        }
    }

    /// Largest number of flat `(token, k)` pairs a step can produce.
    pub const fn max_flat_pairs(&self) -> usize {
        self.max_tokens * self.experts_per_token
    }

    /// Fixed capacity of `sorted_token_ids`, in slots.
    ///
    /// `num_tokens_post_pad` is the sum over *active* experts of
    /// `ceil(count_e / block_size) * block_size`. Each term is at most
    /// `count_e + block_size - 1`, the counts sum to `max_flat_pairs`, and
    /// at most `min(num_experts, max_flat_pairs)` experts can be active, so
    /// the total is bounded by
    /// `max_flat_pairs + active * (block_size - 1)`.
    ///
    /// At Qwen3.6's 256 experts and top-8 this is worst-case tight: with a
    /// batch big enough that every expert is hit, and every expert hit a
    /// number of times that is one more than a multiple of `block_size`,
    /// every one of the 256 runs pays the full `block_size - 1` of padding.
    /// Rounding up to a whole number of blocks keeps
    /// `sorted_capacity / block_size` exact.
    pub const fn sorted_capacity(&self) -> usize {
        let numel = self.max_flat_pairs();
        let active = if self.num_experts < numel {
            self.num_experts
        } else {
            numel
        };
        let bound = numel + active * (self.block_size - 1);
        bound.div_ceil(self.block_size) * self.block_size
    }

    /// Fixed capacity of `expert_ids`, in blocks.
    pub const fn expert_block_capacity(&self) -> usize {
        self.sorted_capacity() / self.block_size
    }

    /// Elements one expert stack must hold for this geometry.
    ///
    /// Gate and up are `[intermediate x hidden]` per expert; down is
    /// `[hidden x intermediate]`. Both come to the same count.
    pub const fn stack_elements(&self) -> usize {
        self.num_experts * self.intermediate * self.hidden
    }
}

/// Something went wrong compiling, sizing, or launching a MoE kernel.
#[derive(Debug)]
pub enum MoeError {
    /// NVRTC rejected the source, or the module failed to load.
    Compile(String),
    /// The driver failed.
    Driver(DriverError),
    /// The integer tensor-core path rejected the activation quantization.
    Mma(super::mma::MmaError),
    /// A geometry the kernels cannot service, with the reason.
    UnsupportedGeometry {
        geometry: Box<MoeGeometry>,
        reason: &'static str,
    },
    /// A weight stack is not a whole number of quantization blocks.
    ///
    /// Rejected rather than truncated: a partial trailing block would make
    /// the last expert's rows read past the tensor.
    RaggedWeights {
        which: &'static str,
        bytes: usize,
        block_bytes: usize,
    },
    /// A weight stack does not hold the element count the geometry implies.
    ///
    /// This is the check that catches gate/up (`[hidden, intermediate,
    /// experts]`) being handed where down (`[intermediate, hidden, experts]`)
    /// belongs on a model where those differ, and any expert-count mismatch.
    WrongElementCount {
        which: &'static str,
        expected: usize,
        found: usize,
    },
    /// More tokens were presented than the buffers were sized for.
    TooManyTokens { tokens: usize, max_tokens: usize },
    /// A routed entry point was handed [`BufferScope::SharedOnly`] buffers.
    SharedOnlyBuffers { entry: &'static str },
}

impl std::fmt::Display for MoeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(m) => write!(f, "kernel compilation failed: {m}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Mma(e) => write!(f, "{e}"),
            Self::SharedOnlyBuffers { entry } => write!(
                f,
                "`{entry}` needs the routed dispatch tables, but these buffers \
                 were allocated for the shared-expert path only"
            ),
            Self::UnsupportedGeometry { geometry, reason } => {
                write!(f, "unsupported MoE geometry {geometry:?}: {reason}")
            }
            Self::RaggedWeights {
                which,
                bytes,
                block_bytes,
            } => write!(
                f,
                "{which}: {bytes} bytes is not a whole number of {block_bytes} B blocks",
            ),
            Self::WrongElementCount {
                which,
                expected,
                found,
            } => write!(
                f,
                "{which}: expected {expected} elements for this geometry, stack holds {found}",
            ),
            Self::TooManyTokens { tokens, max_tokens } => write!(
                f,
                "{tokens} tokens exceeds the {max_tokens} the buffers were sized for",
            ),
        }
    }
}

impl std::error::Error for MoeError {}

impl From<DriverError> for MoeError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

/// Compiled MoE kernels for one fixed geometry.
pub struct MoeKernels {
    route: CudaFunction,
    dispatch_t1: CudaFunction,
    route_dispatch_t1: CudaFunction,
    align_count: CudaFunction,
    align: CudaFunction,
    expert_ffn: [CudaFunction; 2],
    expert_ffn_gemv: [CudaFunction; 2],
    expert_down_gemv: [CudaFunction; 2],
    /// Decode-width mapping, indexed directly by routed pair rather than by
    /// the sorted dispatch tables. `_q6` drops the Q8 unpack family the
    /// shipping file never asks the gate/up projections for.
    expert_ffn_flat: [CudaFunction; 2],
    expert_ffn_flat_q6: CudaFunction,
    expert_down_flat: [CudaFunction; 2],
    expert_ffn_mma: CudaFunction,
    expert_ffn_mma_q8: CudaFunction,
    /// Drives the activation quantization the tensor-core path consumes.
    /// `None` if the integer path is unavailable on this device.
    mma: Option<MmaKernels>,
    /// The community formats' own kernels — the tensor-core pair of a wide
    /// pass, which need `mma` beside them, and the fp32 pair of a narrow one
    /// — when the geometry is one they index.
    kq: Option<MoeKqKernels>,
    expert_down: [CudaFunction; 2],
    expert_down_mma: CudaFunction,
    reduce: CudaFunction,
    shared_ffn: [CudaFunction; 2],
    shared_down: [CudaFunction; 2],
    /// The plain path for Q4_0 / Q4_K / Q5_K expert stacks, taken at every
    /// token count when any of the three tensors is one of those. Held
    /// unconditionally because they are four entry points in a module that
    /// already compiles thirty-three; see `ExpertQuant::is_community`.
    expert_ffn_community: CudaFunction,
    expert_down_community: CudaFunction,
    shared_ffn_community: CudaFunction,
    shared_down_community: CudaFunction,
    shared_ffn_gemv: [CudaFunction; 2],
    shared_down_gemv: [CudaFunction; 2],
    /// `moe_shared_ffn_gemv` / `moe_shared_down_gemv` tiled over tokens at
    /// `SHARED_GEMV_TILES` widths. Index matches `shared_gemv_tile_for`.
    shared_ffn_gemv_tiled: [[CudaFunction; 2]; 5],
    shared_down_gemv_tiled: [[CudaFunction; 2]; 5],
    /// `moe_fused_{ffn,down}_*`: the shared expert's blocks under the routed
    /// expert's grid, indexed `[max_tokens - 1][routed format][shared
    /// format]` with `tuned_index` for both formats. Width 1 hosts the
    /// one-token GEMV bodies, widths 2..4 the direct flat bodies. See
    /// [`Self::grouped_forward_partial_with_shared`].
    fused_ffn: [[[CudaFunction; 2]; 2]; FUSED_SHARED_MAX_TOKENS],
    fused_down: [[[CudaFunction; 2]; 2]; FUSED_SHARED_MAX_TOKENS],
    swiglu: CudaFunction,
    geometry: MoeGeometry,
    /// The dispatch-slot ceiling `expert_ffn_mma`/`expert_down_mma` were
    /// compiled and loaded at -- `MMA_M_NARROW` or `MMA_M`, chosen in `new`
    /// from `geometry.block_size` and needed again at launch to pick the
    /// matching `shared_mem_bytes`.
    mma_m: usize,
    /// Whether the wide Q6 FFN kernel quantizes its own output for the down
    /// projection. True for every wide geometry; the narrow M=32 kernel has
    /// no fused variant, and the down path reads this to know whether it
    /// still owes a `quantize_rows`.
    fused_iq: bool,
    /// Pin the routed-expert path to the flat decode-regime kernels
    /// regardless of `max_tokens` — see [`Self::set_exact_decode_regime`].
    exact_regime: bool,
    force_community: bool,
}

/// Dynamic shared memory one grouped-GEMM block needs.
///
/// The staged activation tile, then one source-row offset per tile row, then
/// one flat slot id per tile row (the routed down projection needs it to
/// address `partial`). 8 KiB and change at Qwen3.6's shape, so several blocks
/// fit an sm_75 SM's 64 KiB and the limit on occupancy is registers, not
/// this.
const fn tile_shared_bytes() -> u32 {
    (TILE_M * TILE_K * size_of::<f32>() + TILE_M * size_of::<i64>() + TILE_M * size_of::<i32>())
        as u32
}

fn check_stack(which: &'static str, t: QuantTensor<'_>, expected: usize) -> Result<(), MoeError> {
    if !t.is_whole_blocks() {
        return Err(MoeError::RaggedWeights {
            which,
            bytes: t.bytes.len(),
            block_bytes: t.quant.block_bytes(),
        });
    }
    let found = t.elements();
    if found != expected {
        return Err(MoeError::WrongElementCount {
            which,
            expected,
            found,
        });
    }
    Ok(())
}
