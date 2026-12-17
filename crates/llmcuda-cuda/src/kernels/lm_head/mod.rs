//! LM head GEMV: hidden 2048 -> vocab 248,320, dequantizing Q8_0 inline.
//!
//! The last op of a forward pass, and the single most bandwidth-expensive
//! tensor in the model: 248,320 x 2048 at Q8_0 is **540 MB read per decoded
//! token**, about 19% of the step's whole weight traffic for one matrix. The
//! floor is 540,344,320 B / 672 GB/s = **804 us per weight pass**.
//!
//! Arithmetic intensity is 1.88 FLOP/byte against a 24 FLOP/byte ridge point,
//! so this is bandwidth-bound by an order of magnitude and nothing about the
//! arithmetic is worth tuning. Everything below is about not *wasting*
//! bandwidth.
//!
//! # Three design choices, each measured
//!
//! **No split-K.** Split-K manufactures parallelism when the output dimension
//! cannot fill the machine. Here one warp per vocabulary row is 248,320 warps
//! against 2,304 resident — a 107x surplus
//! ([`LmHeadGeometry::occupancy_surplus`], asserted in this module's tests so
//! the justification fails loudly if the vocabulary ever shrinks). Splitting K
//! would add a launch, a `vocab * K` partial buffer and a split-dependent
//! summation order for no occupancy gain.
//!
//! **Global memory is read only through 16-byte `uint4` loads at 32-byte
//! aligned addresses**, into a per-warp shared staging buffer; the 34-byte
//! granular unpack then runs against shared memory, where alignment is free. A
//! Q8_0 block is 34 bytes, so a warp reading its 32 contiguous quants is never
//! sector-aligned and nearly every request straddles two sectors. `STAGE_BLOCKS`
//! is 16 blocks = 544 bytes, a multiple of 32, which is what makes every
//! staged segment start on a sector boundary. Worth 1.35x.
//!
//! **Four consecutive elements per lane, eight lanes per block, four blocks
//! per warp iteration.** With one element per lane, every weight element cost
//! a separate scalar load of a separate activation — 4 bytes of activation
//! against 1.06 bytes of weight, and the kernel was memory-pipe bound rather
//! than DRAM bound. The tile makes the activation read one `float4` per lane
//! and loads the block's fp16 delta once per four elements. Worth another
//! 1.29x, and lands the kernel within a few percent of a weight-only ablation.
//!
//! # Two tile axes, and what each buys
//!
//! - **Batch tile `BT`** — one warp holds `BT` accumulators and multiplies
//!   each dequantized weight into all of them, so a prefill chunk costs one
//!   540 MB pass rather than `BT`. Sub-linear by construction: past `BT = 1`
//!   the activation loads scale with the tile and the weight read does not, so
//!   eight tokens are ~2.4-2.9x one token, not 8x. Per-token cost is still
//!   improving at 8, which is why [`MAX_BATCH_TILE`] is 8.
//! - **Row tile `RT`** — one warp takes `RT` adjacent vocabulary rows so the
//!   activation `float4` loads sit outside the row loop and feed every row's
//!   FMAs from the same registers. Per-row arithmetic and its order are
//!   untouched, so the tiled kernels are **bit-identical** to the untiled one
//!   and gated as such. `vocab % RT == 0` is required so no partially-live
//!   warp group exists.
//!
//! # Why the result is not bit-identical to the CPU reference
//!
//! The dequantized weights are — multiplication only. The 2,048-term dot
//! product is not: `llmcuda_kernels::gemv::gemv` sums sequentially, each lane
//! here sums 64 terms in four-element groups and the 32 lane totals combine in
//! a shuffle tree. The kernel also lets nvcc contract `acc += w * x` into an
//! FMA, which rounds once where the reference rounds twice; there is no
//! exactness left to protect here, so denying the contraction would cost
//! throughput for nothing. The gate is a measured tolerance plus **argmax
//! agreement**, which is the property that reaches the user.
//!
//! The Q8_0 prologue, the operand order `(float)q * d`, and the `load_half_le`
//! inline-PTX widening are shared verbatim with [`super::moe`] and
//! [`super::dequant`] — NVRTC has no include path, so `<cuda_fp16.h>` is
//! unreachable.

use crate::backend::Cuda;
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};

/// Elements per Q8_0 block, and serialized bytes per block.
///
/// Duplicated from [`super::dequant`] rather than imported for the same
/// reason [`super::moe`] duplicates them: a change there must not silently
/// alter this module's alignment validation.
const QK8_0: usize = 32;
const BLOCK_Q8_0_BYTES: usize = 34;

/// Elements per k-quant superblock, and serialized bytes per Q6_K superblock.
/// Duplicated for the same reason as the Q8_0 pair above.
const QK_K: usize = 256;
const BLOCK_Q6_K_BYTES: usize = 210;

/// The remaining block geometries, same provenance: `ggml-common.h`'s
/// `block_q4_0`, `block_q4_K` and `block_q5_K` static asserts.
const QK4_0: usize = 32;
const BLOCK_Q4_0_BYTES: usize = 18;
const BLOCK_Q4_K_BYTES: usize = 144;
const BLOCK_Q5_K_BYTES: usize = 176;

/// Warps per block. One warp owns one output row, so this is also rows per
/// block.
///
/// 256 threads is four blocks per SM against sm_75's 1,024-thread limit, and
/// eight warps read eight adjacent rows — 8 x 2,176 = 17,408 contiguous
/// bytes per block. **The value is not load-bearing**: 16 warps per block
/// measured 1.267 ms against 8 warps' 1.256 ms on the real head, i.e. the
/// same within run-to-run variation. It is 8 because that is the smaller
/// shared-memory footprint, not because it was found to be faster.
const WARPS_PER_BLOCK: u32 = 8;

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
const SM_COUNT: usize = 72;

/// Resident warps per SM on sm_75: the 1,024-thread occupancy limit / 32.
const WARPS_PER_SM: usize = 32;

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
const STAGE_BLOCKS: usize = 16;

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
const Q6_K_STAGE_BYTES: usize = Q6_K_STAGE_SUPERBLOCKS * BLOCK_Q6_K_BYTES;
const Q6_K_STAGE_ELEMENTS: usize = Q6_K_STAGE_SUPERBLOCKS * QK_K;

/// The staged Q6_K entry points: a batch tile each, and the three-token row
/// tile matching [`LmHeadKernels::b3_row_tile`].
struct Q6kStaged {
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

const LM_HEAD_SRC: &str = concat!(
    "\n",
    include_str!("q8_0.cuh"),
    include_str!("bf16.cuh"),
    include_str!("f16.cuh"),
    include_str!("q4_q5.cuh"),
    include_str!("q6_k.cuh"),
);

/// How a tensor this kernel family reads is stored in the GGUF.
///
/// Both models put their per-layer projections and their LM head through this
/// same GEMV, and the two files do not agree on the format:
/// `Qwen3.6-35B-A3B-UD-Q6_K_XL` stores all of them Q8_0, while
/// `Qwen3.8-27B-UD-Q8_K_XL` stores `output.weight`, every `attn_q`/`attn_k`/
/// `attn_v` and `nextn.eh_proj` as bf16 and everything else Q8_0. So the
/// format travels with the pointer, read out of the file's own tensor
/// directory, rather than being a property of the kernel or of the model.
///
/// Neither shipped file uses Q6_K here; the ordinary *uniform* community
/// quant of either architecture does, for every tensor including the head,
/// and that is who [`Self::Q6K`] is for. It takes the fallback body — no
/// staging, no row tile — and it does not reach the split-int8 tensor-core
/// repack at all, so a file quantized that way trades prefill throughput for
/// loading. See `docs/MODEL.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadFormat {
    /// 32 quants and one fp16 delta per 34-byte block.
    Q8_0,
    /// A dense 2-byte truncated fp32. Widening is a shift, so it is exact.
    Bf16,
    /// "K-quant" 6-bit: 256 quants, 16 int8 group scales and one fp16
    /// super-scale per 210-byte superblock.
    Q6K,
    /// A dense IEEE half. Unlike bf16 the widening is a real conversion, so
    /// it needs `cvt.f32.f16` rather than a shift.
    F16,
    /// Legacy 4-bit: 32 codes and one fp16 delta per 18-byte block, centred
    /// by -8. The two nibbles of a byte are elements `j` and `j + 16`.
    Q4_0,
    /// "K-quant" 4-bit, **affine**: 256 codes over eight 32-element groups,
    /// each with a packed 6-bit scale *and min*, over two fp16 super-scales.
    Q4K,
    /// "K-quant" 5-bit: as [`Self::Q4K`] plus a separate high-bit plane.
    Q5K,
}

impl HeadFormat {
    /// The format a GGUF type code names, or `None` if this kernel family
    /// does not read it.
    pub const fn from_ggml(name: &str) -> Option<Self> {
        // `GgmlType` lives in `llmcuda-gguf`, which `llmcuda-cuda` does not depend
        // on, so the mapping is by name at the one call site that has both.
        match name.as_bytes() {
            b"q8_0" => Some(Self::Q8_0),
            b"bf16" => Some(Self::Bf16),
            b"q6_K" => Some(Self::Q6K),
            b"f16" => Some(Self::F16),
            b"q4_0" => Some(Self::Q4_0),
            b"q4_K" => Some(Self::Q4K),
            b"q5_K" => Some(Self::Q5K),
            _ => None,
        }
    }
}

/// A weight tensor for [`LmHeadKernels::forward`], with its storage format.
#[derive(Clone, Copy)]
pub struct HeadTensor<'a> {
    /// The tensor exactly as it appears in the file.
    pub bytes: &'a CudaSlice<u8>,
    /// How to unpack it.
    pub format: HeadFormat,
}

impl<'a> HeadTensor<'a> {
    /// A Q8_0 tensor — the common case, and what every `qwen35moe` tensor is.
    pub fn q8_0(bytes: &'a CudaSlice<u8>) -> Self {
        Self {
            bytes,
            format: HeadFormat::Q8_0,
        }
    }
}

/// The LM head shape this instance is compiled and sized for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LmHeadGeometry {
    /// Residual stream width (2048).
    pub hidden: usize,
    /// Output vocabulary (248,320, and untied from the input embedding).
    pub vocab: usize,
    /// Largest token count any single step may present.
    ///
    /// Sizes the caller's `hidden_states` and `logits` buffers; the launch
    /// shape itself depends only on `vocab`.
    pub max_tokens: usize,
}

impl LmHeadGeometry {
    /// The real Qwen3.6 LM head, for `max_tokens` per step.
    pub const fn qwen3_6(max_tokens: usize) -> Self {
        Self {
            hidden: 2048,
            vocab: 248_320,
            max_tokens,
        }
    }

    /// Serialized bytes per vocabulary row **at Q8_0** (2,176 at the real
    /// geometry).
    ///
    /// Qwen3.6's head is Q8_0; Qwen3.8's is bf16, for which the figure is
    /// `hidden * 2` — a GB/s number computed with the wrong one is off by
    /// 1.88x.
    pub const fn row_bytes(&self) -> usize {
        self.hidden / QK8_0 * BLOCK_Q8_0_BYTES
    }

    /// Serialized bytes of the whole head at Q8_0 (540,344,320 at the real
    /// geometry). See [`Self::row_bytes`].
    pub const fn weight_bytes(&self) -> usize {
        self.vocab * self.row_bytes()
    }

    /// Weight elements (508,559,360 at the real geometry).
    pub const fn elements(&self) -> usize {
        self.vocab * self.hidden
    }

    /// How many times the grid oversubscribes the card's resident warps.
    ///
    /// One warp per row against 72 SMs x 32 resident warps. This is the
    /// number that makes split-K pointless here; see the module docs.
    pub const fn occupancy_surplus(&self) -> usize {
        self.vocab / (SM_COUNT * WARPS_PER_SM)
    }

    /// Passes over the weight tensor a batch of `tokens` costs.
    ///
    /// There is a compiled entry point for every tile from 1 to
    /// [`MAX_BATCH_TILE`], so [`LmHeadKernels::forward`]'s decomposition is
    /// simply `ceil(tokens / MAX_BATCH_TILE)`: 37 prefill tokens cost five
    /// passes over the 540 MB tensor rather than thirty-seven.
    pub const fn weight_passes(&self, tokens: usize) -> usize {
        tokens.div_ceil(MAX_BATCH_TILE)
    }

    /// Weight bytes a batch of `tokens` actually pulls across the bus.
    ///
    /// The denominator of any honest GB/s figure for this kernel: it is
    /// [`Self::weight_bytes`] times [`Self::weight_passes`], not times the
    /// token count.
    pub const fn weight_bytes_read(&self, tokens: usize) -> usize {
        self.weight_passes(tokens) * self.weight_bytes()
    }
}

/// Largest tile that serves `remaining` tokens.
///
/// Every value in `1..=MAX_BATCH_TILE` has its own compiled entry point, so
/// this is just a cap — no power-of-two rounding, and therefore no batch
/// that pays an extra pass over the weights for being an awkward size.
const fn batch_tile(remaining: usize) -> usize {
    if remaining > MAX_BATCH_TILE {
        MAX_BATCH_TILE
    } else {
        remaining
    }
}

/// Something went wrong compiling, sizing, or launching the LM head.
#[derive(Debug)]
pub enum LmHeadError {
    /// NVRTC rejected the source, or the module failed to load.
    Compile(String),
    /// The driver failed.
    Driver(DriverError),
    /// A geometry the kernel cannot service, with the reason.
    UnsupportedGeometry {
        geometry: Box<LmHeadGeometry>,
        reason: &'static str,
    },
    /// `hidden` is not a whole number of the named body's warp step.
    ///
    /// Structurally unreachable behind the multiple-of-512 geometry check,
    /// and kept because that check is about the Q8_0 staging pass and could
    /// reasonably be relaxed for a format that does not stage.
    RaggedContraction {
        format: &'static str,
        hidden: usize,
        step: usize,
    },
    /// The weight tensor is not a whole number of Q8_0 blocks.
    ///
    /// Rejected rather than truncated: a partial trailing block would make
    /// the last vocabulary rows read past the tensor.
    RaggedWeights { bytes: usize, block_bytes: usize },
    /// The weight tensor does not hold `vocab * hidden` elements.
    WrongElementCount { expected: usize, found: usize },
    /// A buffer length disagrees with the declared geometry.
    ShapeMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// More tokens were presented than the buffers were sized for, or none.
    TooManyTokens { tokens: usize, max_tokens: usize },
}

impl std::fmt::Display for LmHeadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(m) => write!(f, "kernel compilation failed: {m}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::UnsupportedGeometry { geometry, reason } => {
                write!(f, "unsupported LM head geometry {geometry:?}: {reason}")
            }
            Self::RaggedContraction {
                format,
                hidden,
                step,
            } => write!(
                f,
                "the {format} GEMV covers {step} elements per warp step, so `hidden` must be a \
                 multiple of {step}, not {hidden}",
            ),
            Self::RaggedWeights { bytes, block_bytes } => write!(
                f,
                "LM head: {bytes} bytes is not a whole number of {block_bytes} B Q8_0 blocks",
            ),
            Self::WrongElementCount { expected, found } => write!(
                f,
                "LM head: expected {expected} elements for this geometry, tensor holds {found}",
            ),
            Self::ShapeMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what}: expected {expected} elements, got {got}"),
            Self::TooManyTokens { tokens, max_tokens } => write!(
                f,
                "{tokens} tokens is outside 1..={max_tokens}, the range the buffers were sized for",
            ),
        }
    }
}

impl std::error::Error for LmHeadError {}

impl From<DriverError> for LmHeadError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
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
    geometry: LmHeadGeometry,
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
        let rust = super::load_rust_kernels(ctx)?;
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

/// Rejects a buffer whose length disagrees with the declared geometry.
fn check_len(what: &'static str, expected: usize, got: usize) -> Result<(), LmHeadError> {
    if got == expected {
        Ok(())
    } else {
        Err(LmHeadError::ShapeMismatch {
            what,
            expected,
            got,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen() -> LmHeadGeometry {
        LmHeadGeometry::qwen3_6(64)
    }

    #[test]
    fn every_global_weight_read_is_a_sector_aligned_vector_load() {
        // The arithmetic that makes the kernel's `uint4` weight loads
        // sector-aligned: a stage is a whole number of 32-byte sectors, and
        // so is a row.
        let g = qwen();
        let stage_bytes = STAGE_BLOCKS * BLOCK_Q8_0_BYTES;
        assert_eq!(stage_bytes, 544);
        assert!(stage_bytes.is_multiple_of(32), "a stage straddles sectors");
        assert!(
            stage_bytes.is_multiple_of(16),
            "a stage is not a whole uint4 count"
        );
        assert!(
            g.row_bytes().is_multiple_of(stage_bytes),
            "the last stage of a row would be ragged and read past it",
        );
        assert!(g.row_bytes().is_multiple_of(32), "rows straddle sectors");
        assert_eq!(g.row_bytes() / stage_bytes, 4, "four stages per row");
    }

    #[test]
    fn the_batch_tiling_reads_the_weights_once_per_tile_not_once_per_token() {
        // The only lever that changes bytes/token for this kernel, stated as
        // arithmetic: 37 prefill tokens must cost 5 passes over 540 MB, not
        // 37.
        let g = qwen();
        assert_eq!(g.weight_passes(1), 1);
        assert_eq!(g.weight_passes(8), 1);
        assert_eq!(g.weight_passes(9), 2);
        assert_eq!(g.weight_passes(37), 5);
        assert_eq!(g.weight_passes(64), 8);

        // `weight_passes` is the ceiling only because every tile from 1 to 8
        // exists. Had `batch_tile` rounded down to a power of two, 3 tokens
        // would cost two passes and 7 would cost three; this checks the two
        // agree, which is what makes the ceiling claim true rather than
        // aspirational.
        for tokens in 1..=g.max_tokens {
            let mut remaining = tokens;
            let mut passes = 0;
            while remaining > 0 {
                let tile = batch_tile(remaining);
                assert!((1..=MAX_BATCH_TILE).contains(&tile));
                remaining -= tile;
                passes += 1;
            }
            assert_eq!(passes, g.weight_passes(tokens), "at {tokens} tokens");
            assert!(passes <= tokens);
        }

        assert_eq!(g.weight_bytes_read(8), g.weight_bytes());
        assert_eq!(g.weight_bytes_read(9), 2 * g.weight_bytes());
    }

    #[test]
    fn the_real_geometry_costs_the_540_mb_per_token_the_model_docs_claim() {
        // docs/MODEL.md's bandwidth table says 540 MB for the LM head. If
        // this ever stops matching, one of the two is wrong and this says
        // which.
        let g = qwen();
        assert_eq!(g.hidden, 2048);
        assert_eq!(g.vocab, 248_320);
        assert_eq!(g.row_bytes(), 2176);
        assert_eq!(g.elements(), 508_559_360);
        assert_eq!(g.weight_bytes(), 540_344_320);
        // The header of the real file reports exactly this many bytes for
        // `output.weight`, and `output_norm.weight` starts at that offset.
        assert_eq!(g.weight_bytes() / BLOCK_Q8_0_BYTES, 15_892_480);
        // 540.3 MB at the card's 672 GB/s spec bandwidth.
        let floor_us = g.weight_bytes() as f64 / 672.0e9 * 1.0e6;
        assert!(
            (800.0..810.0).contains(&floor_us),
            "the roofline floor moved to {floor_us:.0} us",
        );
    }

    #[test]
    fn the_grid_oversubscribes_the_card_enough_that_split_k_would_buy_nothing() {
        // The module docs reject docs/KERNELS.md's "split-K" plan on this
        // number. Asserting it means the rejection stops being true out loud
        // if the vocabulary ever shrinks to where split-K would help.
        let g = qwen();
        assert_eq!(SM_COUNT * WARPS_PER_SM, 2304);
        assert_eq!(g.occupancy_surplus(), 107);
        assert!(
            g.occupancy_surplus() >= 8,
            "one warp per row no longer fills the card by a wide margin; \
             split-K may now be worth what it costs",
        );
        // Wave quantization is not the concern either: 31,040 blocks over 72
        // SMs is 431 whole waves.
        let blocks = g.vocab.div_ceil(WARPS_PER_BLOCK as usize);
        assert_eq!(blocks, 31_040);
        assert!(blocks / SM_COUNT > 100);
    }

    #[test]
    fn the_staged_q6_k_body_stages_what_the_host_reserves() {
        // `LM_HEAD_Q6_K_STAGE_U2` uint2 a row a stage is four superblocks,
        // exactly, and a stage that is a whole number of uint2 at a row
        // stride that is a whole number of stages is what keeps every global
        // weight load of the body 8-byte aligned.
        assert!(LM_HEAD_SRC.contains("#define LM_HEAD_Q6_K_STAGE_U2 105\n"));
        assert_eq!(Q6_K_STAGE_BYTES, 105 * 8);
        assert_eq!(Q6_K_STAGE_ELEMENTS, 1024);
        let g = qwen();
        assert!(g.hidden.is_multiple_of(Q6_K_STAGE_ELEMENTS));
        // The four-row tile's block stages 32 rows: it must fit the 48 KiB a
        // Turing block gets without opting in.
        let largest = WARPS_PER_BLOCK as usize * 4 * Q6_K_STAGE_BYTES;
        assert_eq!(largest, 26_880);
        assert!(largest <= 48 * 1024);
    }

    #[test]
    fn arithmetic_intensity_puts_this_kernel_far_below_the_ridge_point() {
        // 2 FLOP per element over 34/32 bytes per element, against the
        // card's 16.3 TFLOP/s fp32 and 672 GB/s. If this were near the ridge
        // point the batch tiling would be the wrong optimization.
        let g = qwen();
        let intensity = 2.0 * g.elements() as f64 / g.weight_bytes() as f64;
        let ridge = 16.3e12 / 672.0e9;
        assert!((1.87..1.89).contains(&intensity), "{intensity}");
        assert!(
            intensity * 10.0 < ridge,
            "{intensity:.2} FLOP/byte is no longer an order of magnitude below \
             the {ridge:.1} FLOP/byte ridge point",
        );
    }
}
