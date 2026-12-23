//! Which projection kernel takes how many rows, and in what tile.

use cudarc::driver::CudaSlice;
use llmcuda_gguf::GgmlType;

/// Elements per Q8_0 block, and its serialized size.
///
/// Duplicated from [`llmcuda_cuda::kernels::dequant`] rather than imported so the
/// kernel source below and the host-side row-stride arithmetic are checked
/// against the same two literals.
pub(super) const QK8_0: usize = 32;

pub(super) const BLOCK_Q8_0_BYTES: usize = 34;

/// Warps per projection block. One warp owns one output row.
pub(super) const PROJ_WARPS: u32 = 4;

/// Tokens one warp of the fused alpha/beta gate kernel carries. Mirrors
/// `GATE_TT`.
///
/// `ssm_alpha.weight` and `ssm_beta.weight` are 256 KiB each, and a warp that
/// owned one (head, token) read all 16 KiB of its two rows to do 4,096
/// multiply-adds. Carrying a band of tokens reads them once for `GATE_TT`
/// times the arithmetic, and is bit-identical: the per-thread order over the
/// contraction and the closing `warp_reduce_sum` are both unchanged.
pub(super) const GATE_TT: u32 = 8;

/// Token tile widths the projection is specialized for, ascending.
///
/// Spelled here and in the kernel source, which NVRTC compiles from a string
/// with no access to Rust constants;
/// `the_projection_tiles_match_the_kernel` asserts the two agree.
///
/// `2` and `4` exist for batched decode, where `tokens` is the number of
/// sequences advancing together rather than a prefill chunk, so the weight
/// traffic is paid once rather than once per sequence.
///
/// A tile narrower than `tokens` is not a saving: "widest tile no wider than
/// `tokens`" picks tile 2 for 3 tokens, and `ceil(3 / 2)` is two
/// *independent* grid.y slices, each re-walking the whole weight matrix on
/// its own — the reuse is within a slice, not across them. That rule
/// measured *slower* than one untiled launch per sequence on
/// `bench_decode_batch` at a 32,768-token context, N=3 (41.1 ms/step against
/// 38.6 ms). `proj_tile_for` therefore picks the smallest tile that covers
/// `tokens` in a *single* slice below the widest declared tile, which sends
/// 3 tokens to tile 4 — one guarded slice at 75% live, one weight read, not
/// two. See `docs/BENCHMARKS.md`.
pub(super) const PROJ_TILES: [u32; 4] = [2, 4, 8, 16];

/// Output rows each warp accumulates, per tile width above.
///
/// A warp loads one activation column into registers once and reuses it across
/// all of its rows, so this divides the activation traffic directly. It cannot
/// simply be raised — the accumulator array is `rows * tile` floats per thread,
/// and the register pressure eventually costs more occupancy than the traffic
/// saving buys. Measured at 512 tokens, sweeping (tile, rows):
///
/// ```text
///   (32, 2)  409.42 tok/s     64 accumulators
///   (16, 4)  423.30 tok/s     64 accumulators   <- chosen
///   (16, 8)  413.19 tok/s    128 accumulators
/// ```
///
/// (32, 2) and (16, 4) cost the same registers and differ only in how the
/// traffic splits between weight and activation: the narrower tile re-reads
/// the weight twice as often and the activation four times less, and the
/// activation is the larger term. (16, 8) halves the activation traffic again
/// and gives it back to occupancy.
///
/// Tiles 2 and 4 use `RR = 1`, not 4, and for a different reason than the
/// sweep above: at 512+ tokens grid.x is never the problem, `RR` only trades
/// activation traffic against it. At decode `n_rows` is 512-2048 and `tokens`
/// is 2-4, so grid.y is 1 and grid.x is the *only* axis with any blocks in
/// it — `n_rows.div_ceil(PROJ_WARPS * RR)` is 32-128 blocks at `RR = 4`
/// against 72 SMs, which leaves SMs with nothing to run rather than latency
/// to hide. `RR = 1` quadruples grid.x back to the untiled kernel's own
/// geometry (`n_rows.div_ceil(PROJ_WARPS)`), the one already known to stream
/// well, at the cost of activation traffic that is ~32 KB total at these
/// widths and was never the bottleneck to begin with. See
/// `docs/BENCHMARKS.md` for the nsys measurement
/// that found the collapsed grid axis rather than assuming it.
pub(super) const PROJ_ROWS: [u32; 4] = [1, 1, 4, 4];

/// Which specialization to launch for `tokens`, and its width.
///
/// Two different rules, one on each side of the widest declared tile.
///
/// **Below it**, the smallest tile that covers `tokens` in a single grid.y
/// slice — not the widest tile no wider than `tokens`. A launch is
/// `ceil(tokens / tile)` *independent* slices, and each one re-walks the
/// whole weight matrix on its own regardless of how few of its rows are
/// live: the guarded path still pays close to a full slice's weight-read
/// cost (measured, using a 32-wide tile for a 19-token batch costs 21%,
/// 208.8 to 164.5 tok/s — expensive, but a single expensive slice, not two
/// or three of them). Picking the widest tile no wider than `tokens` instead
/// minimizes the *emptiest* slice's waste and, below the widest declared
/// tile, routinely costs more slices doing it — 3 tokens against tiles [2,
/// 4, 8, 16] picks 2 that way, and `ceil(3 / 2)` is two full weight reads for
/// three tokens, not one; picking the smallest covering tile sends it to 4
/// instead, one guarded slice at 75% live. See `PROJ_TILES`'s doc comment
/// for the measurement behind this rule.
///
/// **At or above it**, the "widest tile, however many slices"
/// rule: `tokens` is large enough that repeating the widest tile amortizes
/// the weight read across the most tokens per slice, proven at 128 and 512
/// tokens in `PROJ_ROWS`'s own sweep, and a single covering tile does not
/// exist up here regardless.
pub(super) fn proj_tile_for(tokens: usize) -> (usize, u32) {
    if let Some(i) = PROJ_TILES.iter().position(|&t| tokens <= t as usize) {
        return (i, PROJ_TILES[i]);
    }
    let widest = PROJ_TILES.len() - 1;
    (widest, PROJ_TILES[widest])
}

/// Token tile widths of the split-layout projection family, ascending, and
/// the row tile each carries. Spelled here and in the
/// `GDN_PROJ_SPLIT_ENTRY` instantiations, which NVRTC compiles from a string
/// with no access to Rust constants.
///
/// The row tile shrinks as the token tile grows because the accumulator
/// array is `rows * tile` floats per thread and past 16 the register
/// pressure costs more than the activation-traffic saving buys — the same
/// trade `PROJ_ROWS` records for the standard layout.
pub(super) const SPLIT_TILES: [(u32, u32); 6] = [(1, 4), (2, 4), (3, 4), (4, 4), (8, 2), (16, 1)];

/// The widest token count whose split-layout projection tile still carries
/// the one-token GEMV's row grouping (row tile 4). The wider tiles trade
/// the row tile down for token width, which changes the per-output
/// accumulation order — bit-divergent from one-token decode, which is fine
/// for prefill but not for a speculative verify window, whose argmax must
/// match what plain decode would have emitted (`tests/batch_verify.rs`
/// caught exactly this: a batched verify at 8 tokens took the `(8, 2)`
/// tile and flipped a near-tie argmax nine steps in). Verify paths chunk
/// their projections to this width; see
/// `crate::models::qwen35moe::block::gdn_verify::run_layer_with_snapshots_batch`.
pub const SPLIT_PROJ_EXACT_TOKENS: usize = 4;

/// Which split-layout specialization to launch for `tokens`: its slot, token
/// tile and row tile. `proj_tile_for`'s selection rule, over `SPLIT_TILES`.
pub(super) fn split_tile_for(tokens: usize) -> (usize, u32, u32) {
    let i = SPLIT_TILES
        .iter()
        .position(|&(t, _)| tokens <= t as usize)
        .unwrap_or(SPLIT_TILES.len() - 1);
    let (tt, rt) = SPLIT_TILES[i];
    (i, tt, rt)
}

/// Token tile widths of the coalesced K-quant and bf16 projection families,
/// ascending. Same selection rule as `split_tile_for` (smallest tile that
/// covers `tokens` in one slice, else widest).
pub(super) const QUANT_TILES: [u32; 5] = [1, 2, 3, 4, 8];

/// Rows a warp of `gdn_proj_q6_k_staged_t*` owns, by [`QUANT_TILES`] slot.
/// Mirrors the `GDN_PROJ_Q6K_STAGED` instantiations.
pub(super) const Q6K_STAGED_ROWS: [u32; 5] = [2, 2, 4, 4, 2];

/// Bytes the staged Q6_K projection stages a row at a time: four 210-byte
/// superblocks, 105 `uint2`. Mirrors `GDN_Q6K_STAGE_U2`.
pub(super) const Q6K_STAGE_BYTES: usize = 4 * 210;

/// Contraction elements one stage covers. A `k_dim` that is a multiple of it
/// makes every stage of every row `uint2`-aligned.
pub(super) const Q6K_STAGE_ELEMENTS: usize = 4 * 256;

pub(super) fn quant_tile_for(tokens: usize) -> (usize, u32) {
    let i = QUANT_TILES
        .iter()
        .position(|&t| tokens <= t as usize)
        .unwrap_or(QUANT_TILES.len() - 1);
    (i, QUANT_TILES[i])
}

/// A format the GDN block's generic projection kernels read.
///
/// Separate from [`HeadFormat`](llmcuda_cuda::kernels::lm_head::HeadFormat),
/// which names the same formats for a different kernel family: the head GEMV
/// has a staged, row-tiled body per format and these have one plain body
/// each. Keeping the two enums apart is what stops a `HeadFormat` gaining a
/// variant from silently implying the GDN block can read it -- the gap that
/// let a Q6_K `attn_qkv` be unpacked as Q8_0 before `ea1c83d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjQuant {
    /// 32 elements per 34-byte block. Has a *faster* dedicated path; this
    /// variant exists so a differential can drive the generic kernel with a
    /// format whose answer is already known.
    Q8_0,
    /// 32 elements per 18-byte block, codes centred by -8.
    Q4_0,
    /// 256 elements per **210** bytes -- the file's stride. These weights are
    /// aliased out of the arena unchanged, unlike the MoE expert stacks,
    /// which are re-strided to 224 on upload.
    Q6K,
    /// 256 elements per 144-byte superblock, affine.
    Q4K,
    /// 256 elements per 176-byte superblock, affine, with a fifth bit plane.
    Q5K,
    /// Plain fp16.
    F16,
    /// Plain bf16.
    Bf16,
}

impl ProjQuant {
    /// The GGUF type this reads, for mapping a tensor's stored format.
    pub fn from_ggml(ty: GgmlType) -> Option<Self> {
        Some(match ty {
            GgmlType::Q8_0 => Self::Q8_0,
            GgmlType::Q4_0 => Self::Q4_0,
            GgmlType::Q6K => Self::Q6K,
            GgmlType::Q4K => Self::Q4K,
            GgmlType::Q5K => Self::Q5K,
            GgmlType::F16 => Self::F16,
            GgmlType::Bf16 => Self::Bf16,
            _ => return None,
        })
    }

    /// The GGUF type this tag names: the inverse of [`Self::from_ggml`].
    pub fn ggml_type(self) -> GgmlType {
        match self {
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q4_0 => GgmlType::Q4_0,
            Self::Q6K => GgmlType::Q6K,
            Self::Q4K => GgmlType::Q4K,
            Self::Q5K => GgmlType::Q5K,
            Self::F16 => GgmlType::F16,
            Self::Bf16 => GgmlType::Bf16,
        }
    }

    /// Index into the per-format kernel array, in declaration order.
    pub(super) fn index(self) -> usize {
        match self {
            Self::Q8_0 => 0,
            Self::Q4_0 => 1,
            Self::Q6K => 2,
            Self::Q4K => 3,
            Self::Q5K => 4,
            Self::F16 => 5,
            Self::Bf16 => 6,
        }
    }

    /// Elements the contraction width must be a multiple of.
    ///
    /// 256 for the k-quants, because a superblock is the unit the scales are
    /// indexed by; 32 for the block formats; 1 for the float ones.
    pub fn k_multiple(self) -> usize {
        match self {
            Self::Q6K | Self::Q4K | Self::Q5K => 256,
            Self::Q8_0 | Self::Q4_0 => 32,
            Self::F16 | Self::Bf16 => 1,
        }
    }

    /// Bytes one row of `k_dim` elements occupies, which is what the kernel
    /// strides by. A wrong stride here reads a plausible neighbouring row
    /// rather than faulting, so it is spelled once and checked against the
    /// tensor's real length before every launch.
    pub fn row_bytes(self, k_dim: usize) -> usize {
        match self {
            Self::Q8_0 => k_dim / 32 * 34,
            Self::Q4_0 => k_dim / 32 * 18,
            Self::Q6K => k_dim / 256 * 210,
            Self::Q4K => k_dim / 256 * 144,
            Self::Q5K => k_dim / 256 * 176,
            Self::F16 | Self::Bf16 => k_dim * 2,
        }
    }
}

/// A projection weight and how it is stored.
#[derive(Clone, Copy)]
pub enum Projection<'a> {
    /// Q8_0 blocks exactly as the GGUF file holds them.
    Q8_0(&'a CudaSlice<u8>),
    /// Plain fp32.
    F32(&'a CudaSlice<f32>),
    /// Any other format the generic kernels read, tagged with which.
    ///
    /// Takes `gdn_proj_qgeneric_*`: one warp per (row, token), no token tile,
    /// so the weight is re-read once per token. Slower than [`Self::Q8_0`] by
    /// much more than the unpacking costs, which is the documented trade --
    /// these formats have no route to the int8 repack either.
    Quant(&'a CudaSlice<u8>, ProjQuant),
}
