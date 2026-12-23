//! The kernels, and which takes how many rows.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::error::{LmHeadError, check_len};
use super::format::{
    BLOCK_Q4_0_BYTES, BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES,
    HeadFormat, HeadTensor, LmHeadGeometry, QK_K, QK4_0, QK8_0,
};
use crate::backend::Cuda;

/// Warps per block. One warp owns one output row, so this is also rows per
/// block.
///
/// 256 threads is four blocks per SM against sm_75's 1,024-thread limit, and
/// eight warps read eight adjacent rows — 8 x 2,176 = 17,408 contiguous
/// bytes per block. **The value is not load-bearing**: 16 warps per block
/// measured 1.267 ms against 8 warps' 1.256 ms on the real head, i.e. the
/// same within run-to-run variation. It is 8 because that is the smaller
/// shared-memory footprint, not because it was found to be faster.
pub(super) const WARPS_PER_BLOCK: u32 = 8;

/// Threads per warp. Spelled out because the reduction shuffles with a full
/// `0xffffffff` mask and the block's x-dimension must be exactly this.
const WARP: u32 = 32;

/// Largest number of tokens one pass over the weights may serve.
///
/// Each token in the tile costs one fp32 accumulator register per lane and
/// one extra `float4` activation load per four weight elements. The saving is
/// real but strongly sublinear — 8 tokens is 2.85x one token's throughput,
/// not 8x, because the activation traffic scales with the tile while the
/// weight read does not.
///
/// Eight is chosen because per-token cost is still improving there
/// (0.37–0.43 ms/token against 0.47 at five and 0.99 at one) and because the
/// accumulator array still fits comfortably in registers. It is not a knee;
/// the knee is at 2, and everything past it is buying progressively less.
pub const MAX_BATCH_TILE: usize = 8;

/// Streaming multiprocessors on a Quadro RTX 8000 (Turing TU102).
pub(super) const SM_COUNT: usize = 72;

/// Resident warps per SM on sm_75: the 1,024-thread occupancy limit / 32.
pub(super) const WARPS_PER_SM: usize = 32;

/// Q8_0 blocks one warp stages into shared memory at a time.
///
/// 16 blocks is 544 bytes, which is 34 `uint4` and — the property the whole
/// staging scheme rests on — a multiple of 32. A row starts at a multiple of
/// `(hidden/32) * 34`, which under [`LmHeadKernels::new`]'s divisibility
/// check is also a multiple of 32, so every stage begins on a sector
/// boundary and a 32-lane `uint4` load covers exactly 16 whole sectors.
///
/// Shared memory cost is `WARPS_PER_BLOCK * 544` = 4,352 B per block, which
/// leaves occupancy limited by the 1,024-thread cap rather than by shared
/// memory (sm_75 has 64 KiB of shared per SM; four 256-thread blocks want
/// 17 KiB of it).
pub(super) const STAGE_BLOCKS: usize = 16;

/// Weight elements one warp of the bf16 body covers per iteration: 32 lanes
/// times the 8 elements a 16-byte load carries. `hidden` must be a multiple
/// of this for the loop to have no ragged tail. Mirrors the `32 * 8` in
/// `lm_head_rows_bf16`.
const BF16_WARP_STEP: usize = 256;

/// Weight elements one warp of the Q6_K body covers per iteration: the whole
/// 256-element superblock, since the two 128-element halves are an inner
/// unrolled pair. Mirrors the `hidden_dim >> 8` in `lm_head_rows_q6_k`.
const Q6_K_WARP_STEP: usize = QK_K;

/// Superblocks a warp of the staged Q6_K body stages a row at a time, and
/// the bytes and elements that is. Mirrors `LM_HEAD_Q6_K_STAGE_U2` (105
/// `uint2`). A `hidden` that is a multiple of the elements makes every stage
/// of every row 8-byte aligned.
const Q6_K_STAGE_SUPERBLOCKS: usize = 4;

pub(super) const Q6_K_STAGE_BYTES: usize = Q6_K_STAGE_SUPERBLOCKS * BLOCK_Q6_K_BYTES;

pub(super) const Q6_K_STAGE_ELEMENTS: usize = Q6_K_STAGE_SUPERBLOCKS * QK_K;

/// The staged Q6_K entry points: a batch tile each, and the three-token row
/// tile matching [`LmHeadKernels::b3_row_tile`].
pub(super) struct Q6kStaged {
    tiles: [CudaFunction; MAX_BATCH_TILE],
    b3_row_tile: Option<CudaFunction>,
}

/// Threads per block in both argmax passes.
const ARGMAX_THREADS: u32 = 256;

/// Upper bound on the first argmax pass's grid, and so the length of the
/// partial-winner buffers the caller supplies.
///
/// 512 blocks of 256 threads is 131,072 lanes over a 248,320-entry vocabulary
/// — about two entries each, which is enough to saturate a card whose whole
/// job here is to stream 993 KiB once. Capping it also bounds the second
/// pass, which is a single block and would rather reduce 512 winners than
/// 970.
pub const ARGMAX_BLOCKS: usize = 512;

pub(super) const LM_HEAD_SRC: &str = concat!(
    "\n",
    include_str!("q8_0.cuh"),
    include_str!("bf16.cuh"),
    include_str!("f16.cuh"),
    include_str!("q4_q5.cuh"),
    include_str!("q6_k.cuh"),
);

/// Largest tile that serves `remaining` tokens.
///
/// Every value in `1..=MAX_BATCH_TILE` has its own compiled entry point, so
/// this is just a cap — no power-of-two rounding, and therefore no batch
/// that pays an extra pass over the weights for being an awkward size.
pub(super) const fn batch_tile(remaining: usize) -> usize {
    if remaining > MAX_BATCH_TILE {
        MAX_BATCH_TILE
    } else {
        remaining
    }
}

/// The compiled LM head GEMV, one entry point per batch tile.
pub struct LmHeadKernels {
    /// Indexed by `tile - 1`, for tiles `1..=MAX_BATCH_TILE`.
    tiles: [CudaFunction; MAX_BATCH_TILE],
    /// The same, over a bf16 weight tensor.
    bf16_tiles: [CudaFunction; MAX_BATCH_TILE],
    /// The same, over a Q6_K weight tensor: the unstaged body, for a
    /// `hidden` that is not a multiple of [`Q6_K_STAGE_ELEMENTS`].
    q6_k_tiles: [CudaFunction; MAX_BATCH_TILE],
    /// The staged Q6_K body, loaded when `hidden` is a multiple of
    /// [`Q6_K_STAGE_ELEMENTS`], with its three-token row tile when
    /// [`Self::b3_row_tile`] is set.
    q6_k_staged: Option<Q6kStaged>,
    /// The same, over an f16 weight tensor. No row tile, for the same reason.
    f16_tiles: [CudaFunction; MAX_BATCH_TILE],
    /// The three community-quant bodies, likewise untiled.
    q4_0_tiles: [CudaFunction; MAX_BATCH_TILE],
    q4_k_tiles: [CudaFunction; MAX_BATCH_TILE],
    q5_k_tiles: [CudaFunction; MAX_BATCH_TILE],
    /// The bf16 row-tiled three-token entry point, paired with
    /// [`Self::b3_row_tile`]'s row count.
    bf16_b3_row_tile: Option<CudaFunction>,
    /// The row-tiled three-token entry point and its row count, or `None`
    /// for the untiled path.
    ///
    /// [`LmHeadKernels::new`] always takes the four-row tile;
    /// [`LmHeadKernels::with_row_tile`] is what reaches the others, and only
    /// the differential test does.
    b3_row_tile: Option<(CudaFunction, usize)>,
    argmax_partial: CudaFunction,
    argmax_final: CudaFunction,
    argmax_prob: CudaFunction,
    pub(super) geometry: LmHeadGeometry,
}

impl LmHeadKernels {
    /// Compile and validate for `geometry`.
    ///
    /// The geometry is checked once here so the launch path has nothing left
    /// to reject, matching `MoeKernels::new` and `GdnKernels::new`.
    pub fn new(ctx: &Arc<CudaContext>, geometry: LmHeadGeometry) -> Result<Self, LmHeadError> {
        // The four-row tile is the fastest correct point of the isolated
        // sweep — 1.116 ms against RT=2's 1.376 and the untiled 1.662 at
        // three tokens — and a 4.5--4.8% whole-pass N=3 win in all three
        // interleaved 2K pairs (docs/BENCHMARKS.md).
        Self::with_row_tile(ctx, geometry, Some(4))
    }

    /// [`Self::new`] with the three-token row tile chosen explicitly: `None`
    /// is the untiled path, `Some(2)` and `Some(4)` the compiled row tiles.
    ///
    /// Public so the differential test can gate every compiled path in one
    /// process.
    pub fn with_row_tile(
        ctx: &Arc<CudaContext>,
        geometry: LmHeadGeometry,
        row_tile: Option<usize>,
    ) -> Result<Self, LmHeadError> {
        let bad = |reason: &'static str| LmHeadError::UnsupportedGeometry {
            geometry: Box::new(geometry),
            reason,
        };
        if let Some(rt) = row_tile
            && rt != 2
            && rt != 4
        {
            return Err(bad("the only compiled row tiles are 2 and 4"));
        }
        if geometry.hidden == 0 || geometry.vocab == 0 {
            return Err(bad("hidden and vocab must be non-zero"));
        }
        // A whole number of Q8_0 blocks, *and* a whole number of staging
        // segments. The second is what lets the staging loop read `uint4`s
        // with no ragged tail and no load past the end of a row: it makes
        // `(hidden/32) * 34` — the row stride — a multiple of 32, so every
        // row and every stage within it starts on a sector boundary.
        if !geometry.hidden.is_multiple_of(QK8_0 * STAGE_BLOCKS) {
            return Err(bad(
                "hidden must be a whole number of 16-block staging segments (a multiple of 512)",
            ));
        }
        if geometry.max_tokens == 0 {
            return Err(bad("max_tokens must be non-zero"));
        }
        // grid.x is capped at 2^31-1; 248,320 rows over 8 warps per block is
        // 31,040, so this only bites a synthetic geometry.
        if geometry.vocab.div_ceil(WARPS_PER_BLOCK as usize) > u32::MAX as usize {
            return Err(bad("vocabulary exceeds the grid.x limit"));
        }

        let ptx = Cuda::compile(ctx, LM_HEAD_SRC, "lm_head").map_err(LmHeadError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let rust = super::super::load_rust_kernels(ctx)?;
        // The row tile only serves whole groups of RT adjacent rows; a vocab
        // that is not a multiple of RT would leave the last group partially
        // live, which the kernel does not guard. The real 248,320-entry head
        // is a multiple of both tiles.
        let b3_row_tile = match row_tile {
            Some(rt) if geometry.vocab.is_multiple_of(rt) => {
                let name = if rt == 4 {
                    "lm_head_gemv_b3r4"
                } else {
                    "lm_head_gemv_b3r2"
                };
                Some((Cuda::kernel(&module, name)?, rt))
            }
            _ => None,
        };
        let bf16_b3_row_tile = match &b3_row_tile {
            Some((_, 4)) => Some(Cuda::kernel(&module, "lm_head_bf16_b3r4")?),
            Some((_, _)) => Some(Cuda::kernel(&module, "lm_head_bf16_b3r2")?),
            None => None,
        };
        let q6_k_staged = if geometry.hidden.is_multiple_of(Q6_K_STAGE_ELEMENTS) {
            Some(Q6kStaged {
                tiles: [
                    Cuda::kernel(&module, "lm_head_q6_k_staged_b1")?,
                    Cuda::kernel(&module, "lm_head_q6_k_staged_b2")?,
                    Cuda::kernel(&module, "lm_head_q6_k_staged_b3")?,
                    Cuda::kernel(&module, "lm_head_q6_k_staged_b4")?,
                    Cuda::kernel(&module, "lm_head_q6_k_staged_b5")?,
                    Cuda::kernel(&module, "lm_head_q6_k_staged_b6")?,
                    Cuda::kernel(&module, "lm_head_q6_k_staged_b7")?,
                    Cuda::kernel(&module, "lm_head_q6_k_staged_b8")?,
                ],
                b3_row_tile: match &b3_row_tile {
                    Some((_, 4)) => Some(Cuda::kernel(&module, "lm_head_q6_k_staged_b3r4")?),
                    Some((_, _)) => Some(Cuda::kernel(&module, "lm_head_q6_k_staged_b3r2")?),
                    None => None,
                },
            })
        } else {
            None
        };
        Ok(Self {
            tiles: [
                Cuda::kernel(&module, "lm_head_gemv_b1")?,
                Cuda::kernel(&module, "lm_head_gemv_b2")?,
                Cuda::kernel(&module, "lm_head_gemv_b3")?,
                Cuda::kernel(&module, "lm_head_gemv_b4")?,
                Cuda::kernel(&module, "lm_head_gemv_b5")?,
                Cuda::kernel(&module, "lm_head_gemv_b6")?,
                Cuda::kernel(&module, "lm_head_gemv_b7")?,
                Cuda::kernel(&module, "lm_head_gemv_b8")?,
            ],
            bf16_tiles: [
                Cuda::kernel(&module, "lm_head_bf16_b1")?,
                Cuda::kernel(&module, "lm_head_bf16_b2")?,
                Cuda::kernel(&module, "lm_head_bf16_b3")?,
                Cuda::kernel(&module, "lm_head_bf16_b4")?,
                Cuda::kernel(&module, "lm_head_bf16_b5")?,
                Cuda::kernel(&module, "lm_head_bf16_b6")?,
                Cuda::kernel(&module, "lm_head_bf16_b7")?,
                Cuda::kernel(&module, "lm_head_bf16_b8")?,
            ],
            q6_k_tiles: [
                Cuda::kernel(&module, "lm_head_q6_k_b1")?,
                Cuda::kernel(&module, "lm_head_q6_k_b2")?,
                Cuda::kernel(&module, "lm_head_q6_k_b3")?,
                Cuda::kernel(&module, "lm_head_q6_k_b4")?,
                Cuda::kernel(&module, "lm_head_q6_k_b5")?,
                Cuda::kernel(&module, "lm_head_q6_k_b6")?,
                Cuda::kernel(&module, "lm_head_q6_k_b7")?,
                Cuda::kernel(&module, "lm_head_q6_k_b8")?,
            ],
            f16_tiles: [
                Cuda::kernel(&module, "lm_head_f16_b1")?,
                Cuda::kernel(&module, "lm_head_f16_b2")?,
                Cuda::kernel(&module, "lm_head_f16_b3")?,
                Cuda::kernel(&module, "lm_head_f16_b4")?,
                Cuda::kernel(&module, "lm_head_f16_b5")?,
                Cuda::kernel(&module, "lm_head_f16_b6")?,
                Cuda::kernel(&module, "lm_head_f16_b7")?,
                Cuda::kernel(&module, "lm_head_f16_b8")?,
            ],
            q4_0_tiles: [
                Cuda::kernel(&module, "lm_head_q4_0_b1")?,
                Cuda::kernel(&module, "lm_head_q4_0_b2")?,
                Cuda::kernel(&module, "lm_head_q4_0_b3")?,
                Cuda::kernel(&module, "lm_head_q4_0_b4")?,
                Cuda::kernel(&module, "lm_head_q4_0_b5")?,
                Cuda::kernel(&module, "lm_head_q4_0_b6")?,
                Cuda::kernel(&module, "lm_head_q4_0_b7")?,
                Cuda::kernel(&module, "lm_head_q4_0_b8")?,
            ],
            q4_k_tiles: [
                Cuda::kernel(&module, "lm_head_q4_k_b1")?,
                Cuda::kernel(&module, "lm_head_q4_k_b2")?,
                Cuda::kernel(&module, "lm_head_q4_k_b3")?,
                Cuda::kernel(&module, "lm_head_q4_k_b4")?,
                Cuda::kernel(&module, "lm_head_q4_k_b5")?,
                Cuda::kernel(&module, "lm_head_q4_k_b6")?,
                Cuda::kernel(&module, "lm_head_q4_k_b7")?,
                Cuda::kernel(&module, "lm_head_q4_k_b8")?,
            ],
            q5_k_tiles: [
                Cuda::kernel(&module, "lm_head_q5_k_b1")?,
                Cuda::kernel(&module, "lm_head_q5_k_b2")?,
                Cuda::kernel(&module, "lm_head_q5_k_b3")?,
                Cuda::kernel(&module, "lm_head_q5_k_b4")?,
                Cuda::kernel(&module, "lm_head_q5_k_b5")?,
                Cuda::kernel(&module, "lm_head_q5_k_b6")?,
                Cuda::kernel(&module, "lm_head_q5_k_b7")?,
                Cuda::kernel(&module, "lm_head_q5_k_b8")?,
            ],
            bf16_b3_row_tile,
            b3_row_tile,
            q6_k_staged,
            argmax_partial: Cuda::kernel(&rust, "argmax_partial")?,
            argmax_final: Cuda::kernel(&rust, "argmax_final")?,
            argmax_prob: Cuda::kernel(&rust, "argmax_prob")?,
            geometry,
        })
    }

    /// The geometry this instance was compiled for.
    pub fn geometry(&self) -> LmHeadGeometry {
        self.geometry
    }

    /// `logits[t][v] = sum_h weight[v][h] * hidden_states[t][h]`.
    ///
    /// `weight` is the raw tensor from the GGUF file in whichever of the
    /// formats [`HeadFormat`] names, `hidden_states`
    /// is `[max_tokens][hidden]` and `logits` is `[max_tokens][vocab]`; rows
    /// past `tokens` in either are neither read nor written.
    ///
    /// A batch of `tokens` costs [`LmHeadGeometry::weight_passes`] passes
    /// over the 540 MB tensor, not `tokens` passes — see the module docs.
    pub fn forward(
        &self,
        stream: &Arc<CudaStream>,
        weight: HeadTensor<'_>,
        hidden_states: &CudaSlice<f32>,
        tokens: usize,
        logits: &mut CudaSlice<f32>,
    ) -> Result<(), LmHeadError> {
        let g = self.geometry;
        let found = match weight.format {
            HeadFormat::Q8_0 => {
                if !weight.bytes.len().is_multiple_of(BLOCK_Q8_0_BYTES) {
                    return Err(LmHeadError::RaggedWeights {
                        bytes: weight.bytes.len(),
                        block_bytes: BLOCK_Q8_0_BYTES,
                    });
                }
                weight.bytes.len() / BLOCK_Q8_0_BYTES * QK8_0
            }
            HeadFormat::Bf16 => {
                if !g.hidden.is_multiple_of(BF16_WARP_STEP) {
                    return Err(LmHeadError::RaggedContraction {
                        format: "bf16",
                        hidden: g.hidden,
                        step: BF16_WARP_STEP,
                    });
                }
                if !weight.bytes.len().is_multiple_of(2) {
                    return Err(LmHeadError::RaggedWeights {
                        bytes: weight.bytes.len(),
                        block_bytes: 2,
                    });
                }
                weight.bytes.len() / 2
            }
            HeadFormat::Q6K => {
                if !g.hidden.is_multiple_of(Q6_K_WARP_STEP) {
                    return Err(LmHeadError::RaggedContraction {
                        format: "Q6_K",
                        hidden: g.hidden,
                        step: Q6_K_WARP_STEP,
                    });
                }
                if !weight.bytes.len().is_multiple_of(BLOCK_Q6_K_BYTES) {
                    return Err(LmHeadError::RaggedWeights {
                        bytes: weight.bytes.len(),
                        block_bytes: BLOCK_Q6_K_BYTES,
                    });
                }
                weight.bytes.len() / BLOCK_Q6_K_BYTES * QK_K
            }
            HeadFormat::F16 => {
                // Same 256-element warp step as the bf16 body it mirrors.
                if !g.hidden.is_multiple_of(BF16_WARP_STEP) {
                    return Err(LmHeadError::RaggedContraction {
                        format: "f16",
                        hidden: g.hidden,
                        step: BF16_WARP_STEP,
                    });
                }
                if !weight.bytes.len().is_multiple_of(2) {
                    return Err(LmHeadError::RaggedWeights {
                        bytes: weight.bytes.len(),
                        block_bytes: 2,
                    });
                }
                weight.bytes.len() / 2
            }
            HeadFormat::Q4_0 => {
                // A warp covers two 32-element blocks per step.
                if !g.hidden.is_multiple_of(2 * QK4_0) {
                    return Err(LmHeadError::RaggedContraction {
                        format: "Q4_0",
                        hidden: g.hidden,
                        step: 2 * QK4_0,
                    });
                }
                if !weight.bytes.len().is_multiple_of(BLOCK_Q4_0_BYTES) {
                    return Err(LmHeadError::RaggedWeights {
                        bytes: weight.bytes.len(),
                        block_bytes: BLOCK_Q4_0_BYTES,
                    });
                }
                weight.bytes.len() / BLOCK_Q4_0_BYTES * QK4_0
            }
            HeadFormat::Q4K | HeadFormat::Q5K => {
                let block_bytes = if weight.format == HeadFormat::Q4K {
                    BLOCK_Q4_K_BYTES
                } else {
                    BLOCK_Q5_K_BYTES
                };
                if !g.hidden.is_multiple_of(QK_K) {
                    return Err(LmHeadError::RaggedContraction {
                        format: if weight.format == HeadFormat::Q4K {
                            "Q4_K"
                        } else {
                            "Q5_K"
                        },
                        hidden: g.hidden,
                        step: QK_K,
                    });
                }
                if !weight.bytes.len().is_multiple_of(block_bytes) {
                    return Err(LmHeadError::RaggedWeights {
                        bytes: weight.bytes.len(),
                        block_bytes,
                    });
                }
                weight.bytes.len() / block_bytes * QK_K
            }
        };
        if found != g.elements() {
            return Err(LmHeadError::WrongElementCount {
                expected: g.elements(),
                found,
            });
        }
        if tokens == 0 || tokens > g.max_tokens {
            return Err(LmHeadError::TooManyTokens {
                tokens,
                max_tokens: g.max_tokens,
            });
        }
        // Either buffer may hold just the `tokens` rows of a piece narrower
        // than the pass these kernels were built for; no launch below reads
        // or writes past row `tokens - 1`.
        for (what, row, len) in [
            ("hidden states", g.hidden, hidden_states.len()),
            ("logits", g.vocab, logits.len()),
        ] {
            if len != g.max_tokens * row && len != tokens * row {
                check_len(what, g.max_tokens * row, len)?;
            }
        }

        let hidden_dim = g.hidden as i32;
        let vocab = g.vocab as i32;
        let cfg = LaunchDims {
            grid_dim: (g.vocab.div_ceil(WARPS_PER_BLOCK as usize) as u32, 1, 1),
            block_dim: (WARP, WARPS_PER_BLOCK, 1),
            // One staging buffer per warp. 4,352 B, well under the 48 KiB a
            // block may request without the `MAX_DYNAMIC_SHARED_SIZE_BYTES`
            // opt-in that cudarc's LaunchConfig does not expose.
            shared_mem_bytes: (WARPS_PER_BLOCK as usize * STAGE_BLOCKS * BLOCK_Q8_0_BYTES) as u32,
        };

        let mut base = 0usize;
        while base < tokens {
            let tile = batch_tile(tokens - base);
            let token_base = base as i32;
            // The three-token tile is the N=3 batched decode shape; it goes
            // through the row-tiled entry point when one was selected at
            // construction. A warp then owns RT adjacent rows and one
            // activation `float4` feeds all of them, which is the lever the
            // module docs name against the activation-pipe cost that scales
            // with BT. Row arithmetic is identical, so the logits are
            // bit-identical to the untiled path.
            // Only the Q8_0 body stages; the others read global memory
            // directly, and asking for a staging buffer no lane touches would
            // cost them occupancy for nothing.
            let staged = weight.format == HeadFormat::Q8_0;
            let cfg = if staged {
                cfg
            } else {
                LaunchDims {
                    shared_mem_bytes: 0,
                    ..cfg
                }
            };
            // Q6_K has its row tile in the staged body, dispatched below; the
            // unstaged fallback has none.
            let row_tiled = self.b3_row_tile.as_ref().filter(|_| {
                tile == 3 && matches!(weight.format, HeadFormat::Q8_0 | HeadFormat::Bf16)
            });
            let q6_k_staged = self
                .q6_k_staged
                .as_ref()
                .filter(|_| weight.format == HeadFormat::Q6K);
            let (func, cfg) = if let Some(staged) = q6_k_staged {
                // A warp stages RT rows' four superblocks at a time.
                let (func, rt) = match (&staged.b3_row_tile, &self.b3_row_tile) {
                    (Some(f), Some((_, rt))) if tile == 3 => (f, *rt),
                    _ => (&staged.tiles[tile - 1], 1),
                };
                let rows_per_block = WARPS_PER_BLOCK as usize * rt;
                let q6_cfg = LaunchDims {
                    grid_dim: (g.vocab.div_ceil(rows_per_block) as u32, 1, 1),
                    block_dim: (WARP, WARPS_PER_BLOCK, 1),
                    shared_mem_bytes: (rows_per_block * Q6_K_STAGE_BYTES) as u32,
                };
                (func, q6_cfg)
            } else {
                match row_tiled {
                    Some((f, rt)) => {
                        let rows_per_block = WARPS_PER_BLOCK as usize * rt;
                        let rt_cfg = LaunchDims {
                            grid_dim: (g.vocab.div_ceil(rows_per_block) as u32, 1, 1),
                            block_dim: (WARP, WARPS_PER_BLOCK, 1),
                            shared_mem_bytes: if staged {
                                (WARPS_PER_BLOCK as usize * rt * STAGE_BLOCKS * BLOCK_Q8_0_BYTES)
                                    as u32
                            } else {
                                0
                            },
                        };
                        // Exhaustive on the format, with no catch-all. Only
                        // Q8_0 and bf16 have row-tiled entry points, and
                        // `row_tiled` above admits only those two, so `_ => f`
                        // would be correct today and silently wrong the moment
                        // that filter grows an arm: the new format would take the
                        // *Q8_0* kernel, which indexes a staging buffer this
                        // launch may request zero bytes of. Spelling the formats
                        // out makes adding a `HeadFormat` variant a compile error
                        // here rather than an out-of-bounds read.
                        let func = match weight.format {
                            HeadFormat::Q8_0 => f,
                            HeadFormat::Bf16 => self
                                .bf16_b3_row_tile
                                .as_ref()
                                .expect("the bf16 row tile is loaded exactly when the Q8_0 one is"),
                            HeadFormat::Q6K
                            | HeadFormat::F16
                            | HeadFormat::Q4_0
                            | HeadFormat::Q4K
                            | HeadFormat::Q5K => unreachable!(
                                "{:?} has no row-tiled entry point and `row_tiled` \
                             does not admit it",
                                weight.format,
                            ),
                        };
                        (func, rt_cfg)
                    }
                    None => match weight.format {
                        HeadFormat::Q8_0 => (&self.tiles[tile - 1], cfg),
                        HeadFormat::Bf16 => (&self.bf16_tiles[tile - 1], cfg),
                        HeadFormat::Q6K => (&self.q6_k_tiles[tile - 1], cfg),
                        HeadFormat::F16 => (&self.f16_tiles[tile - 1], cfg),
                        HeadFormat::Q4_0 => (&self.q4_0_tiles[tile - 1], cfg),
                        HeadFormat::Q4K => (&self.q4_k_tiles[tile - 1], cfg),
                        HeadFormat::Q5K => (&self.q5_k_tiles[tile - 1], cfg),
                    },
                }
            };
            let mut builder = Cuda::launch(stream, func);
            builder
                .arg(weight.bytes)
                .arg(hidden_states)
                .arg(&hidden_dim)
                .arg(&vocab)
                .arg(&token_base)
                .arg(&mut *logits);
            // SAFETY: one warp per row over a grid that covers `vocab` rows
            // and returns above it; the weight element count was checked
            // against `vocab * hidden` above, so `row * (hidden/32) * 34 +
            // 33` is the last byte and is in range. `token_base + tile <=
            // tokens <= max_tokens` bounds both the `hidden_states` reads and
            // the `logits` writes, and both buffers were length-checked.
            unsafe { builder.launch(cfg) }?;
            base += tile;
        }
        Ok(())
    }
}

impl LmHeadKernels {
    /// `out[0] = argmax(values[..n])`, ties going to the lower index.
    ///
    /// `partial_values` and `partial_indices` are scratch of exactly
    /// [`ARGMAX_BLOCKS`] elements each; `out` is one `i32`. All three are
    /// caller-owned so a decode step allocates nothing — see `AGENTS.md`
    /// rule 6.
    ///
    /// This is the device half of sampling. It exists so the host reads four
    /// bytes per step instead of the whole logit vector.
    pub fn argmax(
        &self,
        stream: &Arc<CudaStream>,
        values: &CudaSlice<f32>,
        n: usize,
        partial_values: &mut CudaSlice<f32>,
        partial_indices: &mut CudaSlice<i32>,
        out: &mut CudaSlice<i32>,
    ) -> Result<(), LmHeadError> {
        if n == 0 || n > values.len() {
            return Err(LmHeadError::ShapeMismatch {
                what: "argmax length",
                expected: values.len(),
                got: n,
            });
        }
        check_len("argmax partial values", ARGMAX_BLOCKS, partial_values.len())?;
        check_len(
            "argmax partial indices",
            ARGMAX_BLOCKS,
            partial_indices.len(),
        )?;
        check_len("argmax output", 1, out.len())?;

        // `n >= 1` was checked above, so the ceiling is at least one and there
        // is no lower bound left to apply.
        let blocks = n.div_ceil(ARGMAX_THREADS as usize).min(ARGMAX_BLOCKS);
        let n_i32 = n as i32;
        let one = LaunchDims {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (ARGMAX_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.argmax_partial);
        builder
            .arg(values)
            .arg(&n_i32)
            .arg(&mut *partial_values)
            .arg(&mut *partial_indices);
        // SAFETY: the grid-stride loop is bounded by `n`, which was checked
        // against `values.len()`; `blocks <= ARGMAX_BLOCKS` is the length of
        // both partial buffers, and each block writes exactly its own slot.
        unsafe { builder.launch(one) }?;

        let blocks_i32 = blocks as i32;
        let two = LaunchDims {
            grid_dim: (1, 1, 1),
            block_dim: (ARGMAX_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.argmax_final);
        builder
            .arg(&*partial_values)
            .arg(&*partial_indices)
            .arg(&blocks_i32)
            .arg(&mut *out);
        // SAFETY: reads exactly the `blocks` slots the first pass wrote and
        // writes the single `i32` checked above.
        unsafe { builder.launch(two) }?;
        Ok(())
    }

    /// Softmax probability of `values[..n]`'s maximum, written to `out[0]`:
    /// `1 / sum(exp(x - max))`, the confidence a greedy drafter's `p_min`
    /// gate compares against. One block, two passes over the row — noise
    /// next to the GEMM that produced it, and launched only when a gate is
    /// actually configured.
    pub fn argmax_prob(
        &self,
        stream: &Arc<CudaStream>,
        values: &CudaSlice<f32>,
        n: usize,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), LmHeadError> {
        if n == 0 || n > values.len() {
            return Err(LmHeadError::ShapeMismatch {
                what: "argmax_prob length",
                expected: values.len(),
                got: n,
            });
        }
        check_len("argmax_prob output", 1, out.len())?;
        let n_i32 = n as i32;
        let cfg = LaunchDims {
            grid_dim: (1, 1, 1),
            block_dim: (ARGMAX_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.argmax_prob);
        builder.arg(values).arg(&n_i32).arg(&mut *out);
        // SAFETY: both grid-stride loops are bounded by `n`, checked against
        // `values.len()`, and the write is the single `f32` checked above.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}
