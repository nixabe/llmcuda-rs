//! The Gated DeltaNet block: 30 of Qwen3.6's 40 layers.
//!
//! This assembles the mixer plus everything around it that turns a
//! residual-stream hidden state into the next one: the input norm, the fused
//! q/k/v projection, the short causal convolution, the gating projections, the
//! output norm-and-gate, the output projection, and the residual add.
//!
//! The mixer itself is one of two kernels, chosen by token count:
//! [`llmcuda_cuda::kernels::gdn`]'s recurrent step at `tokens == 1`, and
//! [`llmcuda_cuda::kernels::gdn_chunked`]'s sequential `scan` above it. They
//! compute the same recurrence and are gated against each other.
//!
//! The authority for every step is `src/models/qwen35moe.cpp`
//! (`llama_model_qwen35moe::graph::build_layer_attn_linear`) and
//! `src/models/delta-net-base.cpp`, not a paper. `docs/ORACLE.md` describes the
//! capture of that implementation's intermediates, and
//! `crates/llmcuda-engine/tests/gdn_block.rs` gates this file against them
//! step by step.
//!
//! # The order, and what each step is checked against
//!
//! | Step | Golden node |
//! | --- | --- |
//! | RMSNorm over `hidden` with `attn_norm` | `attn_norm-N` |
//! | `attn_qkv` projection | `linear_attn_qkv_mixed-N` |
//! | causal depthwise conv1d, width 4 | `conv_output_raw-N` |
//! | SiLU | `conv_output_silu-N` |
//! | slice q/k/v, L2-normalize q/k | `q_conv_predelta-N`, … |
//! | `ssm_alpha` -> softplus -> `* ssm_a` | `alpha-N`, `a_softplus-N`, `gate-N` |
//! | `ssm_beta` -> sigmoid | `beta-N`, `beta_sigmoid-N` |
//! | the gated delta rule | (folded into `final_output-N`) |
//! | RMSNorm over `head_dim`, times `silu(z)` | `z-N`, `final_output-N` |
//! | `ssm_out` projection | `linear_attn_out-N` |
//! | residual add | `attn_residual-N` |
//!
//! # Three things that are easy to get wrong and are pinned here
//!
//! **The query/key heads are shared by *modulo*, not by division.** There are
//! 32 value heads and 16 query/key heads. llama.cpp's fused op indexes the
//! query/key head as `fastmodulo(h_idx, n_k_heads)`
//! (`ggml/src/ggml-cuda/gated_delta_net.cu`), and its non-fused fallback
//! reaches the same mapping through `ggml_repeat_4d`, which tiles rather than
//! stretches. So value head `h` reads query/key head `h % 16`, and value heads
//! 0 and 16 share a query/key head — *not* 0 and 1.
//!
//! Both mixer kernels compute that mapping themselves, so this block hands
//! them the real 16 heads and [`GdnBlock::split_qkv`] emits a plain
//! `[tokens][qk_heads][head_dim]` slice rather than materialising the
//! broadcast. Halving the q/k buffers is the durable win — 67 MiB to 33.5 MiB
//! of scratch at 2048 tokens. `gdn_block.rs`'s
//! `the_query_key_head_broadcast_is_modulo_not_division` discriminates the two
//! mappings against the captured `final_output-N` on captured tensors only, so
//! the convention stays pinned by a measurement rather than by this paragraph.
//!
//! **`ssm_a` is stored already negated.** `gate-N = softplus(alpha + dt_bias) *
//! ssm_a` *is* the per-head log-decay; there is no second negation. Every entry
//! of `blk.N.ssm_a` is negative in the file.
//!
//! **The SiLU sits between the convolution and the q/k/v slice.** It applies to
//! the whole fused stream, so q, k and v are all convolved *and* activated
//! before anything is sliced apart.
//!
//! # Precision of the projections
//!
//! At `tokens >= MMA_SPLIT_TOKENS` the three Q8_0 projections take the integer
//! tensor-core path: the activation is quantized to int8 and the weights are
//! read from [`GdnLayerInt8`]'s repacked copy. Below that the block
//! dequantizes and accumulates in fp32.
//!
//! Neither is bit-identical to llama.cpp, which quantizes the activation to
//! Q8_1 and uses `mul_mat_q` / `mul_mat_vec_q`. That difference is the
//! dominant term in this block's disagreement with the capture, and
//! `gdn_block.rs`'s `the_projection_gap_is_llama_cpps_activation_quantization`
//! measures it against an f64 host reference rather than asserting it —
//! showing the gap to be llama.cpp's loss, not this block's.
//!
//! # Allocation
//!
//! [`LayerOpsKernels`] validates `rows * width == buffer.len()` exactly, so the
//! scratch cannot be sized once for a maximum and reused at a shorter length.
//! It is therefore sized to the live token count and cached: a decode loop at a
//! constant batch size allocates on its first call and never again. The
//! recurrent state and the convolution cache live in [`GdnState`] and are never
//! reallocated.

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};

use llmcuda_cuda::kernels::gdn::{GdnError, GdnKernels, GdnScratch};
use llmcuda_cuda::kernels::gdn_chunked::{GdnChunkedError, GdnChunkedKernels, GdnChunkedScratch};
use llmcuda_cuda::kernels::layer_ops::{LayerOpsError, LayerOpsKernels};
use llmcuda_cuda::kernels::mma::{MMA_SPLIT_TOKENS, MmaError, MmaKernels};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::config::ModelConfig;
use llmcuda_model::weights::{Directory, Role};

/// Elements per Q8_0 block, and its serialized size.
///
/// Duplicated from [`llmcuda_cuda::kernels::dequant`] rather than imported so the
/// kernel source below and the host-side row-stride arithmetic are checked
/// against the same two literals.
const QK8_0: usize = 32;
const BLOCK_Q8_0_BYTES: usize = 34;

/// Warps per projection block. One warp owns one output row.
const PROJ_WARPS: u32 = 4;

/// Tokens one warp of the fused alpha/beta gate kernel carries. Mirrors
/// `GATE_TT`.
///
/// `ssm_alpha.weight` and `ssm_beta.weight` are 256 KiB each, and a warp that
/// owned one (head, token) read all 16 KiB of its two rows to do 4,096
/// multiply-adds. Carrying a band of tokens reads them once for `GATE_TT`
/// times the arithmetic, and is bit-identical: the per-thread order over the
/// contraction and the closing `warp_reduce_sum` are both unchanged.
const GATE_TT: u32 = 8;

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
const PROJ_TILES: [u32; 4] = [2, 4, 8, 16];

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
const PROJ_ROWS: [u32; 4] = [1, 1, 4, 4];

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
fn proj_tile_for(tokens: usize) -> (usize, u32) {
    if let Some(i) = PROJ_TILES.iter().position(|&t| tokens <= t as usize) {
        return (i, PROJ_TILES[i]);
    }
    let widest = PROJ_TILES.len() - 1;
    (widest, PROJ_TILES[widest])
}

/// One projection of [`GdnBlock::project_repacked`]: a repacked matrix's
/// quants and scales, where its output goes, and how many rows it has.
pub type RepackedProjection<'a> = (
    &'a CudaSlice<i8>,
    &'a CudaSlice<u16>,
    &'a mut CudaSlice<f32>,
    usize,
);

/// Token tile widths of the split-layout projection family, ascending, and
/// the row tile each carries. Spelled here and in the
/// `GDN_PROJ_SPLIT_ENTRY` instantiations, which NVRTC compiles from a string
/// with no access to Rust constants.
///
/// The row tile shrinks as the token tile grows because the accumulator
/// array is `rows * tile` floats per thread and past 16 the register
/// pressure costs more than the activation-traffic saving buys — the same
/// trade `PROJ_ROWS` records for the standard layout.
const SPLIT_TILES: [(u32, u32); 6] = [(1, 4), (2, 4), (3, 4), (4, 4), (8, 2), (16, 1)];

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
fn split_tile_for(tokens: usize) -> (usize, u32, u32) {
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
const QUANT_TILES: [u32; 5] = [1, 2, 3, 4, 8];

/// Rows a warp of `gdn_proj_q6_k_staged_t*` owns, by [`QUANT_TILES`] slot.
/// Mirrors the `GDN_PROJ_Q6K_STAGED` instantiations.
const Q6K_STAGED_ROWS: [u32; 5] = [2, 2, 4, 4, 2];

/// Bytes the staged Q6_K projection stages a row at a time: four 210-byte
/// superblocks, 105 `uint2`. Mirrors `GDN_Q6K_STAGE_U2`.
const Q6K_STAGE_BYTES: usize = 4 * 210;

/// Contraction elements one stage covers. A `k_dim` that is a multiple of it
/// makes every stage of every row `uint2`-aligned.
const Q6K_STAGE_ELEMENTS: usize = 4 * 256;

fn quant_tile_for(tokens: usize) -> (usize, u32) {
    let i = QUANT_TILES
        .iter()
        .position(|&t| tokens <= t as usize)
        .unwrap_or(QUANT_TILES.len() - 1);
    (i, QUANT_TILES[i])
}

/// Map a GDN projection to the fp16 tensor-core weight view when either its
/// Q8_0 split repack is present or the raw bytes are a K-quant served by
/// `HgemmKernels`.
fn gdn_half_weight<'a>(
    split: Option<(&'a CudaSlice<i8>, &'a CudaSlice<u16>)>,
    raw: Option<&'a CudaSlice<u8>>,
    fmt: ProjQuant,
) -> Option<llmcuda_cuda::kernels::hgemm::HalfWeight<'a>> {
    use llmcuda_cuda::kernels::hgemm::{HalfWeight, K_QUANTS};
    if let Some((q, scales)) = split {
        return Some(HalfWeight::Q8_0 { q, scales });
    }
    let bytes = raw?;
    if !K_QUANTS {
        return None;
    }
    match fmt {
        ProjQuant::Q6K => Some(HalfWeight::Q6K { bytes }),
        ProjQuant::Q5K => Some(HalfWeight::Q5K { bytes }),
        ProjQuant::Q4K => Some(HalfWeight::Q4K { bytes }),
        _ => None,
    }
}

/// Threads per block for the elementwise kernels.
const ELEMENTWISE_BLOCK: u32 = 256;

/// The block's CUDA source.
///
/// `pub(crate)` for one reason: [`crate::models::qwen35moe::block::dense_ffn`] carries a copy of
/// the split-layout projection GEMV's template body, deliberately rather than
/// sharing the translation unit, and
/// `the_split_gemv_weight_traversal_matches_the_gdn_blocks` is what keeps the
/// two copies' weight traversal from drifting. That test has to be able to
/// read this string.
pub(crate) const GDN_BLOCK_SRC: &str = r#"
extern "C" {

// Sum across one warp, leaving the total in every lane.
//
// `__shfl_xor_sync` rather than `__shfl_down_sync` because every lane needs the
// result in the projection kernels' epilogue guard-free form; the butterfly
// costs the same five instructions.
__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

// Reinterpret two little-endian bytes as an IEEE half and widen to float.
//
// Copied verbatim from `llmcuda_cuda::kernels::dequant`. NVRTC compiles from a
// string with no include path, so <cuda_fp16.h> is unreachable and
// `__half2float` is not available; `cvt.f32.f16` is the same hardware
// conversion it lowers to.
__device__ __forceinline__ float load_half_le(const unsigned char* p) {
    unsigned short bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

// out[t][n] = sum_k weight[n][k] * x[t][k], with `weight` a Q8_0 GGUF tensor.
//
// A GGUF tensor with dims [K, N] is N rows of K contiguous elements — ne[0] is
// the input width — so row n starts at byte `n * (K/32) * 34`. That is the
// whole of the layout convention `docs/ORACLE.md` section 6.1 proves, applied.
//
// grid: (ceil(N / warps), tokens). block: (32, warps) — one warp per output
// row, one lane per element within a Q8_0 block.
//
// fp32 accumulation against dequantized weights, deliberately: see the module
// docs on what llama.cpp does instead.
__global__ void gdn_proj_q8_0(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    int k_dim,
    int n_rows
) {
    int lane = threadIdx.x;
    int n    = blockIdx.x * blockDim.y + threadIdx.y;
    if (n >= n_rows) return;
    int t = blockIdx.y;

    int blocks = k_dim / 32;
    const unsigned char* row = weight + (long long)n * blocks * 34;
    const float* xr = x + (long long)t * k_dim;

    float acc = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const unsigned char* blk = row + (long long)b * 34;
        float d = load_half_le(blk);
        signed char q = (signed char)blk[2 + lane];
        acc += (float)q * d * xr[b * 32 + lane];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[(long long)t * n_rows + n] = acc;
    }
}

// -------------------------------------------------------------------------
// The same projection over the formats a community quant produces.
// -------------------------------------------------------------------------
//
// `attn_qkv`, `attn_gate` and `ssm_out` are Q8_0 in both shipped files; these
// readers are what lets a uniformly quantized community file load its
// projections too.
//
// **These are separate entry points, not arms of `gdn_proj_q8_0`.** Same rule
// the MoE prologue arrived at the expensive way (`40f7fc6`, -5.05%): a
// runtime format inside a hot `__forceinline__` body is a shared resource and
// the formats already there pay for the new ones. `gdn_proj_q8_0` and the
// `gdn_proj_q8_0_t*` tiles are untouched, which is checkable rather than
// assertable.
//
// **They are deliberately plain**, and slower than the Q8_0 path by more than
// the unpacking costs: one warp per (row, token) with no token tile, so the
// weight is re-read once per token. At prefill that is the 59.1% the tiled
// kernels exist to avoid. A community file pays it. That is the documented
// trade -- these formats have no route to the int8 repack either, so a file
// storing projections this way was always going to be slow, and the choice
// here is between slow and not loading at all.
//
// Each lane walks `i = lane, lane + 32, ...` and unpacks one element at a
// time, re-reading the block header per element. That is wasteful and it is
// the point: a scalar unpacker straight off `ggml-quants.c` is the form whose
// correctness can be read, and no shipped file reaches it.

// Q4_0: 32 elements per 18-byte block. Element `e` and `e + 16` share byte
// `e`, low nibble first, and the codes are centred by -8.
__device__ __forceinline__ float gdn_dq_q4_0(const unsigned char* row, int i) {
    const unsigned char* blk = row + (long long)(i >> 5) * 18;
    int e = i & 31;
    unsigned int q = blk[2 + (e & 15)];
    int code = (e < 16) ? (int)(q & 0xFu) : (int)(q >> 4);
    return (float)(code - 8) * load_half_le(blk);
}

// Q8_0: 32 elements per 34-byte block, read signed.
__device__ __forceinline__ float gdn_dq_q8_0(const unsigned char* row, int i) {
    const unsigned char* blk = row + (long long)(i >> 5) * 34;
    return (float)(signed char)blk[2 + (i & 31)] * load_half_le(blk);
}

// Q6_K: 256 elements per **210** bytes. Not 224 -- the MoE stacks are
// re-strided on upload for an `int4` staging load, and these are aliased out
// of the arena exactly as the file holds them, so the stride is the file's.
__device__ __forceinline__ float gdn_dq_q6_k(const unsigned char* row, int i) {
    const unsigned char* sb = row + (long long)(i >> 8) * 210;
    int r    = i & 255;
    int half = r >> 7;
    int rr   = r & 127;
    int grp  = rr >> 5;
    int l    = rr & 31;
    const unsigned char* ql = sb + half * 64;
    const unsigned char* qh = sb + 128 + half * 32;
    const signed char*   sc = (const signed char*)(sb + 192 + half * 8);
    unsigned int q = ql[(grp & 1) ? l + 32 : l];
    int lo = (grp < 2) ? (int)(q & 0xFu) : (int)(q >> 4);
    int code = lo | ((int)((qh[l] >> (2 * grp)) & 3u) << 4);
    // Operand order `(d * sc) * q`, as `dequantize_row_q6_K` evaluates it.
    return load_half_le(sb + 208) * (float)sc[(l >> 4) + 2 * grp]
         * (float)(code - 32);
}

// `get_scale_min_k4` from `ggml-quants.c`: eight 6-bit scale/min pairs in
// twelve bytes. The `j >= 4` branch takes its high bits from a *different*
// byte than its low nibble, and reading it as the `j < 4` branch yields
// scales up to 4x too small -- finite and plausible, so it gets a
// differential rather than an eyeball.
__device__ __forceinline__ void gdn_scale_min_k4(
    int j, const unsigned char* q, int* sc, int* m
) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// Q4_K (144 B) and Q5_K (176 B), affine: `d*sc*code - dmin*m`. `HIGH` selects
// Q5_K, whose fifth bit lives in a 32-byte plane indexed by `l` with the bit
// position moving instead of the byte.
//
// The subtraction is pinned with `mul.rn`/`sub.rn`: nvcc contracts `a*b - c`
// into an FMA, which rounds once where the reference rounds twice, and that
// is a divergence in the weight itself. Inline PTX because NVRTC compiles
// from a string with no include path.
__device__ __forceinline__ float gdn_affine(float d1, int code, float m1) {
    float c = (float)code;
    float t, r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(d1), "f"(c));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(t), "f"(m1));
    return r;
}

__device__ __forceinline__ float gdn_dq_k_affine(
    const unsigned char* row, int i, int high
) {
    int sbb = high ? 176 : 144;
    int qsb = high ? 48 : 16;
    const unsigned char* sb = row + (long long)(i >> 8) * sbb;
    int r   = i & 255;
    int g   = r >> 6;
    int sub = (r >> 5) & 1;
    int l   = r & 31;
    int js  = 2 * g + sub;

    int sc, m;
    gdn_scale_min_k4(js, sb + 4, &sc, &m);
    unsigned int byte = sb[qsb + g * 32 + l];
    int code = (int)(sub ? (byte >> 4) : (byte & 0xFu));
    if (high) code |= (int)((sb[16 + l] >> js) & 1u) << 4;
    return gdn_affine(load_half_le(sb) * (float)sc, code,
                      load_half_le(sb + 2) * (float)m);
}

__device__ __forceinline__ float gdn_dq_q4_k(const unsigned char* row, int i) {
    return gdn_dq_k_affine(row, i, 0);
}

__device__ __forceinline__ float gdn_dq_q5_k(const unsigned char* row, int i) {
    return gdn_dq_k_affine(row, i, 1);
}

__device__ __forceinline__ float gdn_dq_f16(const unsigned char* row, int i) {
    return load_half_le(row + (long long)i * 2);
}

// bf16 is the top 16 bits of an fp32, so widening is a shift -- no table, no
// rounding, and it is exact.
__device__ __forceinline__ float gdn_dq_bf16(const unsigned char* row, int i) {
    const unsigned char* p = row + (long long)i * 2;
    unsigned int bits = ((unsigned int)p[1] << 24) | ((unsigned int)p[0] << 16);
    return __int_as_float((int)bits);
}

// One warp per output row, one token per `blockIdx.y`, lane-strided over the
// contraction. `ROW_BYTES` is the row stride in bytes as a function of
// `k_dim`, because it differs per format and a wrong stride reads a plausible
// neighbouring row rather than faulting.
#define GDN_PROJ_QUANT(NAME, DQ, ROW_BYTES)                                  \
extern "C" __global__ void NAME(                                             \
    const unsigned char* __restrict__ weight,                                \
    const float* __restrict__ x,                                             \
    float* __restrict__ out,                                                 \
    int k_dim,                                                               \
    int n_rows                                                               \
) {                                                                          \
    int lane = threadIdx.x;                                                  \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                        \
    if (n >= n_rows) return;                                                 \
    int t = blockIdx.y;                                                      \
                                                                             \
    const unsigned char* row = weight + (long long)n * (ROW_BYTES);          \
    const float* xr = x + (long long)t * k_dim;                              \
                                                                             \
    float acc = 0.0f;                                                        \
    for (int i = lane; i < k_dim; i += 32) {                                 \
        acc += DQ(row, i) * xr[i];                                           \
    }                                                                        \
    acc = warp_reduce_sum(acc);                                              \
    if (lane == 0) {                                                         \
        out[(long long)t * n_rows + n] = acc;                                \
    }                                                                        \
}

GDN_PROJ_QUANT(gdn_proj_qgeneric_q8_0, gdn_dq_q8_0, (long long)(k_dim / 32) * 34)
GDN_PROJ_QUANT(gdn_proj_qgeneric_q4_0, gdn_dq_q4_0, (long long)(k_dim / 32) * 18)
GDN_PROJ_QUANT(gdn_proj_qgeneric_q6_k, gdn_dq_q6_k, (long long)(k_dim / 256) * 210)
GDN_PROJ_QUANT(gdn_proj_qgeneric_q4_k, gdn_dq_q4_k, (long long)(k_dim / 256) * 144)
GDN_PROJ_QUANT(gdn_proj_qgeneric_q5_k, gdn_dq_q5_k, (long long)(k_dim / 256) * 176)
GDN_PROJ_QUANT(gdn_proj_qgeneric_f16,  gdn_dq_f16,  (long long)k_dim * 2)
GDN_PROJ_QUANT(gdn_proj_qgeneric_bf16, gdn_dq_bf16, (long long)k_dim * 2)

// Coalesced, token-tiled projections for Q6_K, Q5_K, Q4_K and bf16.
//
// Each lane walks `i = lane, lane + 32, ...` in strictly ascending order and
// evaluates the identical per-element dequantization formula as
// `gdn_proj_qgeneric_*`, so every output is bit-identical to `gdn_proj_f32`
// while hoisting superblock headers (`d`, `dmin`, `ql`, `qh`, `qs`) once per
// superblock and reusing each weight across `TT` tokens.
#define GDN_PROJ_Q6K_TILED(NAME, TT)                                          \
__global__ void NAME(                                                         \
    const unsigned char* __restrict__ weight,                                 \
    const float* __restrict__ x,                                              \
    float* __restrict__ out,                                                  \
    int k_dim,                                                                \
    int n_rows,                                                               \
    int n_tokens                                                              \
) {                                                                           \
    int lane = threadIdx.x;                                                   \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                         \
    if (n >= n_rows) return;                                                  \
    int t0 = blockIdx.y * (TT);                                               \
    if (t0 >= n_tokens) return;                                               \
                                                                              \
    int sbs = k_dim >> 8;                                                     \
    const unsigned char* row = weight + (long long)n * sbs * 210;             \
    int sc_base = lane >> 4;                                                  \
    float acc[TT];                                                            \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) acc[u] = 0.0f;                             \
                                                                              \
    if (t0 + (TT) <= n_tokens) {                                              \
        for (int b = 0; b < sbs; ++b) {                                       \
            const unsigned char* sb = row + (long long)b * 210;               \
            float d = load_half_le(sb + 208);                                 \
            _Pragma("unroll")                                                 \
            for (int half = 0; half < 2; ++half) {                            \
                const unsigned char* ql = sb + half * 64;                     \
                const unsigned char* qh = sb + 128 + half * 32;               \
                const signed char* sc =                                       \
                    (const signed char*)(sb + 192 + half * 8);                \
                unsigned int ql0 = ql[lane];                                  \
                unsigned int ql1 = ql[lane + 32];                             \
                unsigned int qhb = qh[lane];                                  \
                _Pragma("unroll")                                             \
                for (int grp = 0; grp < 4; ++grp) {                           \
                    unsigned int q = (grp & 1) ? ql1 : ql0;                   \
                    int lo = (grp < 2) ? (int)(q & 0xFu) : (int)(q >> 4);     \
                    int code = lo | ((int)((qhb >> (2 * grp)) & 3u) << 4);    \
                    float w = d * (float)sc[sc_base + 2 * grp]                \
                            * (float)(code - 32);                             \
                    int kidx = b * 256 + half * 128 + grp * 32 + lane;        \
                    _Pragma("unroll")                                         \
                    for (int u = 0; u < (TT); ++u) {                          \
                        acc[u] += w * x[(long long)(t0 + u) * k_dim + kidx];  \
                    }                                                         \
                }                                                             \
            }                                                                 \
        }                                                                     \
    } else {                                                                  \
        for (int b = 0; b < sbs; ++b) {                                       \
            const unsigned char* sb = row + (long long)b * 210;               \
            float d = load_half_le(sb + 208);                                 \
            _Pragma("unroll")                                                 \
            for (int half = 0; half < 2; ++half) {                            \
                const unsigned char* ql = sb + half * 64;                     \
                const unsigned char* qh = sb + 128 + half * 32;               \
                const signed char* sc =                                       \
                    (const signed char*)(sb + 192 + half * 8);                \
                unsigned int ql0 = ql[lane];                                  \
                unsigned int ql1 = ql[lane + 32];                             \
                unsigned int qhb = qh[lane];                                  \
                _Pragma("unroll")                                             \
                for (int grp = 0; grp < 4; ++grp) {                           \
                    unsigned int q = (grp & 1) ? ql1 : ql0;                   \
                    int lo = (grp < 2) ? (int)(q & 0xFu) : (int)(q >> 4);     \
                    int code = lo | ((int)((qhb >> (2 * grp)) & 3u) << 4);    \
                    float w = d * (float)sc[sc_base + 2 * grp]                \
                            * (float)(code - 32);                             \
                    int kidx = b * 256 + half * 128 + grp * 32 + lane;        \
                    _Pragma("unroll")                                         \
                    for (int u = 0; u < (TT); ++u) {                          \
                        float xv = (t0 + u < n_tokens)                        \
                            ? x[(long long)(t0 + u) * k_dim + kidx]           \
                            : 0.0f;                                           \
                        acc[u] += w * xv;                                     \
                    }                                                         \
                }                                                             \
            }                                                                 \
        }                                                                     \
    }                                                                         \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) {                                          \
        float sum = warp_reduce_sum(acc[u]);                                  \
        if (lane == 0 && t0 + u < n_tokens) {                                 \
            out[(long long)(t0 + u) * n_rows + n] = sum;                      \
        }                                                                     \
    }                                                                         \
}

#define GDN_PROJ_K_AFFINE_TILED(NAME, HIGH, TT)                               \
__global__ void NAME(                                                         \
    const unsigned char* __restrict__ weight,                                 \
    const float* __restrict__ x,                                              \
    float* __restrict__ out,                                                  \
    int k_dim,                                                                \
    int n_rows,                                                               \
    int n_tokens                                                              \
) {                                                                           \
    int lane = threadIdx.x;                                                   \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                         \
    if (n >= n_rows) return;                                                  \
    int t0 = blockIdx.y * (TT);                                               \
    if (t0 >= n_tokens) return;                                               \
                                                                              \
    int sbs = k_dim >> 8;                                                     \
    int sbb = (HIGH) ? 176 : 144;                                             \
    int qsb = (HIGH) ? 48 : 16;                                               \
    const unsigned char* row = weight + (long long)n * sbs * sbb;             \
    float acc[TT];                                                            \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) acc[u] = 0.0f;                             \
                                                                              \
    if (t0 + (TT) <= n_tokens) {                                              \
        for (int b = 0; b < sbs; ++b) {                                       \
            const unsigned char* sb = row + (long long)b * sbb;               \
            float d = load_half_le(sb);                                       \
            float dmin = load_half_le(sb + 2);                                \
            unsigned int qhb = (HIGH) ? sb[16 + lane] : 0u;                   \
            _Pragma("unroll")                                                 \
            for (int g = 0; g < 4; ++g) {                                     \
                unsigned int qbyte = sb[qsb + g * 32 + lane];                 \
                _Pragma("unroll")                                             \
                for (int sub = 0; sub < 2; ++sub) {                           \
                    int js = 2 * g + sub;                                     \
                    int sc, m;                                                \
                    gdn_scale_min_k4(js, sb + 4, &sc, &m);                    \
                    int code = (int)(sub ? (qbyte >> 4) : (qbyte & 0xFu));    \
                    if (HIGH) code |= (int)((qhb >> js) & 1u) << 4;           \
                    float w = gdn_affine(d * (float)sc, code,                 \
                                         dmin * (float)m);                    \
                    int kidx = b * 256 + g * 64 + sub * 32 + lane;            \
                    _Pragma("unroll")                                         \
                    for (int u = 0; u < (TT); ++u) {                          \
                        acc[u] += w * x[(long long)(t0 + u) * k_dim + kidx];  \
                    }                                                         \
                }                                                             \
            }                                                                 \
        }                                                                     \
    } else {                                                                  \
        for (int b = 0; b < sbs; ++b) {                                       \
            const unsigned char* sb = row + (long long)b * sbb;               \
            float d = load_half_le(sb);                                       \
            float dmin = load_half_le(sb + 2);                                \
            unsigned int qhb = (HIGH) ? sb[16 + lane] : 0u;                   \
            _Pragma("unroll")                                                 \
            for (int g = 0; g < 4; ++g) {                                     \
                unsigned int qbyte = sb[qsb + g * 32 + lane];                 \
                _Pragma("unroll")                                             \
                for (int sub = 0; sub < 2; ++sub) {                           \
                    int js = 2 * g + sub;                                     \
                    int sc, m;                                                \
                    gdn_scale_min_k4(js, sb + 4, &sc, &m);                    \
                    int code = (int)(sub ? (qbyte >> 4) : (qbyte & 0xFu));    \
                    if (HIGH) code |= (int)((qhb >> js) & 1u) << 4;           \
                    float w = gdn_affine(d * (float)sc, code,                 \
                                         dmin * (float)m);                    \
                    int kidx = b * 256 + g * 64 + sub * 32 + lane;            \
                    _Pragma("unroll")                                         \
                    for (int u = 0; u < (TT); ++u) {                          \
                        float xv = (t0 + u < n_tokens)                        \
                            ? x[(long long)(t0 + u) * k_dim + kidx]           \
                            : 0.0f;                                           \
                        acc[u] += w * xv;                                     \
                    }                                                         \
                }                                                             \
            }                                                                 \
        }                                                                     \
    }                                                                         \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) {                                          \
        float sum = warp_reduce_sum(acc[u]);                                  \
        if (lane == 0 && t0 + u < n_tokens) {                                 \
            out[(long long)(t0 + u) * n_rows + n] = sum;                      \
        }                                                                     \
    }                                                                         \
}

#define GDN_PROJ_BF16_TILED(NAME, TT)                                         \
__global__ void NAME(                                                         \
    const unsigned char* __restrict__ weight,                                 \
    const float* __restrict__ x,                                              \
    float* __restrict__ out,                                                  \
    int k_dim,                                                                \
    int n_rows,                                                               \
    int n_tokens                                                              \
) {                                                                           \
    int lane = threadIdx.x;                                                   \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                         \
    if (n >= n_rows) return;                                                  \
    int t0 = blockIdx.y * (TT);                                               \
    if (t0 >= n_tokens) return;                                               \
                                                                              \
    const unsigned short* row =                                               \
        (const unsigned short*)(weight + (long long)n * k_dim * 2);           \
    float acc[TT];                                                            \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) acc[u] = 0.0f;                             \
                                                                              \
    if (t0 + (TT) <= n_tokens) {                                              \
        for (int i = lane; i < k_dim; i += 32) {                              \
            float w = __uint_as_float((unsigned int)row[i] << 16);            \
            _Pragma("unroll")                                                 \
            for (int u = 0; u < (TT); ++u) {                                  \
                acc[u] += w * x[(long long)(t0 + u) * k_dim + i];             \
            }                                                                 \
        }                                                                     \
    } else {                                                                  \
        for (int i = lane; i < k_dim; i += 32) {                              \
            float w = __uint_as_float((unsigned int)row[i] << 16);            \
            _Pragma("unroll")                                                 \
            for (int u = 0; u < (TT); ++u) {                                  \
                float xv = (t0 + u < n_tokens)                                \
                    ? x[(long long)(t0 + u) * k_dim + i]                      \
                    : 0.0f;                                                   \
                acc[u] += w * xv;                                             \
            }                                                                 \
        }                                                                     \
    }                                                                         \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) {                                          \
        float sum = warp_reduce_sum(acc[u]);                                  \
        if (lane == 0 && t0 + u < n_tokens) {                                 \
            out[(long long)(t0 + u) * n_rows + n] = sum;                      \
        }                                                                     \
    }                                                                         \
}

GDN_PROJ_Q6K_TILED(gdn_proj_q6_k_t1, 1)
GDN_PROJ_Q6K_TILED(gdn_proj_q6_k_t2, 2)
GDN_PROJ_Q6K_TILED(gdn_proj_q6_k_t3, 3)
GDN_PROJ_Q6K_TILED(gdn_proj_q6_k_t4, 4)
GDN_PROJ_Q6K_TILED(gdn_proj_q6_k_t8, 8)

// The same projection, staged, for `k_dim % 1024 == 0` and `n_rows % RT == 0`.
//
// The tiled body reads a superblock as single-byte loads -- three of codes a
// half, eight of scales and two of the delta -- and converts every code and
// scale with `I2F`, which issues at a quarter rate on Turing. This body
// streams a warp's RT rows four superblocks at a time (840 bytes, 105
// `uint2`; a multiple of 8, so every stage of every row is `uint2`-aligned
// when the row stride is a whole number of stages and the tensor is, which
// GGUF's alignment guarantees) into shared memory, with the next four in
// flight in registers, and turns codes and scales into floats through the
// mantissa of 2^23, exactly.
//
// Everything that decides the result is the tiled body's: a lane owns
// elements `lane + 32 j` and adds them in ascending order, the weight is
// `(d * sc) * (code - 32)`, each step is `acc += w * x`, and the sum is one
// `warp_reduce_sum`. So every output stays bit-identical to `gdn_proj_f32`.
//
// grid: (n_rows / (warps * RT), ceil(tokens / TT)). block: (32, warps).
// Shared: warps * RT * 840 bytes.
#define GDN_Q6K_STAGE_U2 105

}  // extern "C": the body below is a template.

__device__ __forceinline__ uint2 gdn_ldg8(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L2::128B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

// A 6-bit code `raw` as the float `raw - 32`, exactly.
__device__ __forceinline__ float gdn_q6_code(unsigned int raw) {
    return __uint_as_float(0x4B000000u | raw) - 8388640.0f;
}

// A byte read as `signed char`, as a float, exactly.
__device__ __forceinline__ float gdn_q6_scale(unsigned int b) {
    return __uint_as_float(0x4B000000u | ((b & 0xFFu) ^ 0x80u)) - 8388736.0f;
}

template <int TT, int RT>
__device__ __forceinline__ void gdn_proj_q6_k_staged_rows(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    int k_dim,
    int n_rows,
    int n_tokens
) {
    extern __shared__ uint2 gdn_q6_stage[];
    uint2* stage = gdn_q6_stage + threadIdx.y * (GDN_Q6K_STAGE_U2 * RT);
    const unsigned char* mine = reinterpret_cast<const unsigned char*>(stage);
    int lane = threadIdx.x;
    int n0 = (blockIdx.x * blockDim.y + threadIdx.y) * RT;
    if (n0 >= n_rows) return;
    int t0 = blockIdx.y * TT;
    if (t0 >= n_tokens) return;

    int sbs = k_dim >> 8;
    const uint2* src[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r)
        src[r] = reinterpret_cast<const uint2*>(weight + (long long)(n0 + r) * sbs * 210);
    // A ragged last tile reads the last live token in place of the missing
    // ones, so no load is behind a branch; those sums are never stored.
    const float* xt[TT];
    #pragma unroll
    for (int u = 0; u < TT; ++u) {
        int t = t0 + u < n_tokens ? t0 + u : n_tokens - 1;
        xt[u] = x + (long long)t * k_dim;
    }
    int sc_base = lane >> 4;

    float acc[RT][TT];
    #pragma unroll
    for (int r = 0; r < RT; ++r)
        #pragma unroll
        for (int u = 0; u < TT; ++u) acc[r][u] = 0.0f;

    uint2 pre[RT][4];
    #pragma unroll
    for (int r = 0; r < RT; ++r)
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = lane + k * 32;
            if (idx < GDN_Q6K_STAGE_U2) pre[r][k] = gdn_ldg8(src[r] + idx);
        }

    for (int seg = 0; seg < sbs; seg += 4) {
        #pragma unroll
        for (int r = 0; r < RT; ++r)
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int idx = lane + k * 32;
                if (idx < GDN_Q6K_STAGE_U2) stage[r * GDN_Q6K_STAGE_U2 + idx] = pre[r][k];
            }
        __syncwarp();
        if (seg + 4 < sbs) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                const uint2* next = src[r] + ((seg + 4) >> 2) * GDN_Q6K_STAGE_U2;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int idx = lane + k * 32;
                    if (idx < GDN_Q6K_STAGE_U2) pre[r][k] = gdn_ldg8(next + idx);
                }
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int b = seg + s;
            float d[RT];
            #pragma unroll
            for (int r = 0; r < RT; ++r)
                d[r] = load_half_le(mine + r * (GDN_Q6K_STAGE_U2 * 8) + s * 210 + 208);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float xv[4][TT];
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    int kidx = b * 256 + half * 128 + grp * 32 + lane;
                    #pragma unroll
                    for (int u = 0; u < TT; ++u) xv[grp][u] = xt[u][kidx];
                }
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const unsigned char* sb = mine + r * (GDN_Q6K_STAGE_U2 * 8) + s * 210;
                    const unsigned char* ql = sb + half * 64;
                    const unsigned char* qh = sb + 128 + half * 32;
                    const unsigned char* sc = sb + 192 + half * 8;
                    unsigned int ql0 = ql[lane];
                    unsigned int ql1 = ql[lane + 32];
                    unsigned int qhb = qh[lane];
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        unsigned int q = (grp & 1) ? ql1 : ql0;
                        unsigned int lo = (grp < 2) ? (q & 0xFu) : (q >> 4);
                        unsigned int code = lo | (((qhb >> (2 * grp)) & 3u) << 4);
                        float w = d[r] * gdn_q6_scale(sc[sc_base + 2 * grp])
                                * gdn_q6_code(code);
                        #pragma unroll
                        for (int u = 0; u < TT; ++u) acc[r][u] += w * xv[grp][u];
                    }
                }
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int u = 0; u < TT; ++u) {
            float sum = warp_reduce_sum(acc[r][u]);
            if (lane == 0 && t0 + u < n_tokens) {
                out[(long long)(t0 + u) * n_rows + n0 + r] = sum;
            }
        }
    }
}

extern "C" {

#define GDN_PROJ_Q6K_STAGED(NAME, TT, RT)                                     \
__global__ void NAME(                                                         \
    const unsigned char* __restrict__ weight,                                 \
    const float* __restrict__ x,                                              \
    float* __restrict__ out,                                                  \
    int k_dim,                                                                \
    int n_rows,                                                               \
    int n_tokens                                                              \
) {                                                                           \
    gdn_proj_q6_k_staged_rows<TT, RT>(weight, x, out, k_dim, n_rows, n_tokens); \
}

// Row tiles mirrored by `Q6K_STAGED_ROWS`.
GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t1, 1, 2)
GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t2, 2, 2)
GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t3, 3, 4)
GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t4, 4, 4)
GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t8, 8, 2)

GDN_PROJ_K_AFFINE_TILED(gdn_proj_q4_k_t1, 0, 1)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q4_k_t2, 0, 2)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q4_k_t3, 0, 3)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q4_k_t4, 0, 4)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q4_k_t8, 0, 8)

GDN_PROJ_K_AFFINE_TILED(gdn_proj_q5_k_t1, 1, 1)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q5_k_t2, 1, 2)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q5_k_t3, 1, 3)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q5_k_t4, 1, 4)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q5_k_t8, 1, 8)

GDN_PROJ_BF16_TILED(gdn_proj_bf16_t1, 1)
GDN_PROJ_BF16_TILED(gdn_proj_bf16_t2, 2)
GDN_PROJ_BF16_TILED(gdn_proj_bf16_t3, 3)
GDN_PROJ_BF16_TILED(gdn_proj_bf16_t4, 4)
GDN_PROJ_BF16_TILED(gdn_proj_bf16_t8, 8)

// The same projection, tiled over tokens.
//
// `gdn_proj_q8_0` above gives each (output row, token) pair its own warp, so
// the weight matrix is re-read once per token. That is invisible at decode,
// where there is one token and the weight is read exactly once — and it is
// catastrophic at prefill, where 512 tokens re-read 1.07 GiB of Gated
// DeltaNet projections 512 times. Measured before this kernel existed:
// `gdn_proj_q8_0` was 1,491.6 ms of a 2,523 ms prefill pass, 59.1%, moving
// 548 GB at 367 GB/s — an efficient kernel doing 512x the necessary work.
//
// Here a warp owns one output row and PROJ_TILE *tokens*. The dequantized
// weight element is loaded once and multiplied into all PROJ_TILE
// accumulators before being dropped, so the stack is read once per tile of
// tokens rather than once per token. This is exactly the transformation that
// took the MoE grouped GEMM from 110.9 ms to 11.9 ms per layer at 512 tokens.
//
// The activations are *not* staged in shared memory. One tile is
// PROJ_TILE * k_dim * 4 = 64 KiB at k_dim 2048, which does not fit in the
// 48 KiB a block may request. They do not need to be: every block in a row
// band reads the same tile, so the 6 MiB L2 serves them, and lanes read
// consecutive `kidx` so each access is coalesced.
//
// grid: (ceil(N / warps), ceil(tokens / PROJ_TILE)). block: (32, warps).
// A warp owns RR output rows and TT tokens.
//
// Two reuses, and both are load-bearing:
//
//   - the dequantized weight element is multiplied into all TT accumulators
//     before being dropped, so the weight stack is read once per *token tile*
//     rather than once per token. Without it, 512 tokens re-read 1.07 GiB of
//     projections 512 times — 59.1% of a prefill pass.
//   - the activation column is loaded into registers once and reused across
//     all RR rows. Without it, every weight row re-reads x, which is ~2.1 GB
//     of L2 traffic per call at 512 tokens.
//
// The tile width is specialized rather than fixed, because a fixed width is
// wrong at one end or the other. Measured tok/s with a fixed width and RR = 1:
//
//   tokens    tile 8   tile 16   tile 32   tile 64
//       19    208.80    208.57    164.52    115.85
//      128    319.15    324.89    332.28    328.05
//      512    339.94    347.20    359.18    360.12
//
// A wide tile wins at 512 and collapses at 19. The cause is the guarded path:
// when fewer tokens are live than the tile is wide, every thread still carries
// the full accumulator array — the register pressure is paid and the work is
// not done. `proj_tile_for` picks the tile.
#define GDN_PROJ_TILED(NAME, TT, RR)                                          \
__global__ void NAME(                                                         \
    const unsigned char* __restrict__ weight,                                 \
    const float* __restrict__ x,                                              \
    float* __restrict__ out,                                                  \
    int k_dim,                                                                \
    int n_rows,                                                               \
    int n_tokens                                                              \
) {                                                                           \
    int lane = threadIdx.x;                                                   \
    int n0   = (blockIdx.x * blockDim.y + threadIdx.y) * (RR);                \
    if (n0 >= n_rows) return;                                                 \
    int t0 = blockIdx.y * (TT);                                               \
    if (t0 >= n_tokens) return;                                               \
                                                                              \
    int blocks = k_dim / 32;                                                  \
    int live_t = n_tokens - t0; if (live_t > (TT)) live_t = (TT);             \
    int live_r = n_rows  - n0; if (live_r > (RR)) live_r = (RR);              \
                                                                              \
    float acc[RR][TT];                                                        \
    _Pragma("unroll")                                                         \
    for (int r = 0; r < (RR); ++r)                                            \
        _Pragma("unroll")                                                     \
        for (int i = 0; i < (TT); ++i) acc[r][i] = 0.0f;                      \
                                                                              \
    if (live_t == (TT) && live_r == (RR)) {                                   \
        for (int b = 0; b < blocks; ++b) {                                    \
            int kidx = b * 32 + lane;                                         \
            /* One load of the activation column, reused across all RR    */  \
            /* weight rows. This is the whole point: without it each row   */  \
            /* re-reads x, and x is re-read ~500 times per pass at 512     */  \
            /* tokens -- 2.1 GB of L2 traffic per projection call.         */  \
            float xv[TT];                                                     \
            _Pragma("unroll")                                                 \
            for (int i = 0; i < (TT); ++i)                                    \
                xv[i] = x[(long long)(t0 + i) * k_dim + kidx];                \
            _Pragma("unroll")                                                 \
            for (int r = 0; r < (RR); ++r) {                                  \
                const unsigned char* blk =                                    \
                    weight + (long long)(n0 + r) * blocks * 34 + b * 34;      \
                float w = (float)(signed char)blk[2 + lane]                   \
                        * load_half_le(blk);                                  \
                _Pragma("unroll")                                             \
                for (int i = 0; i < (TT); ++i) acc[r][i] += w * xv[i];        \
            }                                                                 \
        }                                                                     \
    } else {                                                                  \
        /* Same TT/RR-wide unrolled shape as the fully-live branch above --  \
         * the live count gates each element with a predicate, never bounds \
         * the loop, so `acc`/`xv` stay register-resident instead of        \
         * spilling to local memory the way a runtime trip count forces.    \
         * Out-of-range activation slots read as zero, which makes their    \
         * contribution to `acc` exactly zero; out-of-range row slots       \
         * re-address a real, already-in-bounds row (`n0`) rather than walk \
         * off the end of `weight`, and are simply never read back below.   \
         * See docs/BENCHMARKS.md for the measured \
         * cost of the runtime-bound form this replaced. */                 \
        for (int b = 0; b < blocks; ++b) {                                    \
            int kidx = b * 32 + lane;                                         \
            float xv[TT];                                                     \
            _Pragma("unroll")                                                 \
            for (int i = 0; i < (TT); ++i)                                    \
                xv[i] = (t0 + i < n_tokens)                                    \
                    ? x[(long long)(t0 + i) * k_dim + kidx]                   \
                    : 0.0f;                                                    \
            _Pragma("unroll")                                                 \
            for (int r = 0; r < (RR); ++r) {                                  \
                int rr = (n0 + r < n_rows) ? (n0 + r) : n0;                    \
                const unsigned char* blk =                                    \
                    weight + (long long)rr * blocks * 34 + b * 34;            \
                float w = (float)(signed char)blk[2 + lane]                   \
                        * load_half_le(blk);                                  \
                _Pragma("unroll")                                             \
                for (int i = 0; i < (TT); ++i) acc[r][i] += w * xv[i];        \
            }                                                                 \
        }                                                                     \
    }                                                                         \
                                                                              \
    for (int r = 0; r < live_r; ++r) {                                        \
        for (int i = 0; i < live_t; ++i) {                                    \
            float sum = warp_reduce_sum(acc[r][i]);                           \
            if (lane == 0)                                                    \
                out[(long long)(t0 + i) * n_rows + (n0 + r)] = sum;           \
        }                                                                     \
    }                                                                         \
}

GDN_PROJ_TILED(gdn_proj_q8_0_t2,  2,  1)
GDN_PROJ_TILED(gdn_proj_q8_0_t4,  4,  1)
GDN_PROJ_TILED(gdn_proj_q8_0_t8,  8,  4)
GDN_PROJ_TILED(gdn_proj_q8_0_t16, 16, 4)

// alpha-N / beta-N and the three gate quantities they feed, in one launch.
//
// `ssm_alpha.weight` and `ssm_beta.weight` are both f32 `[hidden, heads]`,
// both contract the same `normed` activations, and `gdn_gates` reads nothing
// but their two outputs. That was three launches per layer to produce 32
// numbers each -- 0.32 ms of a 10 ms decode step spent on three kernel
// floors, for 131,072 multiply-adds that take microseconds.
//
// Both dot products keep `warp_reduce_sum` and the same lane-strided order
// `gdn_proj_f32` used, so the projections are bit-identical to the kernel
// they replace; the gate arithmetic is elementwise and unchanged. `alpha`
// and `beta_raw` are still written because the golden capture has a waypoint
// on each.
//
// Tokens one warp carries.
//
// The two weight matrices are `[hidden, heads]` f32 -- 256 KiB each -- and a
// warp that owns one (head, token) reads all 16 KiB of its two rows to do
// 4,096 multiply-adds. That is one and a half memory instructions per
// multiply-add, and it made a kernel with 2 GFLOP of work in it cost 4.2 ms of
// a 512-token pass. Carrying GATE_TT tokens reads the same two weight rows
// once for GATE_TT times the arithmetic.
//
// Bit-identical: each (head, token) accumulator still sums `i` lane-strided
// ascending and still finishes in the same `warp_reduce_sum`.
#define GATE_TT 8

#define GDN_GATES(NAME, TT)                                                    \
__global__ void NAME(                                                           \
    const float* __restrict__ w_alpha,                                          \
    const float* __restrict__ w_beta,                                           \
    const float* __restrict__ x,                                                \
    const float* __restrict__ dt_bias,                                          \
    const float* __restrict__ ssm_a,                                            \
    float* __restrict__ alpha,                                                  \
    float* __restrict__ beta_raw,                                               \
    float* __restrict__ a_softplus,                                             \
    float* __restrict__ log_decay,                                              \
    float* __restrict__ beta,                                                   \
    int k_dim,                                                                  \
    int heads,                                                                  \
    int tokens                                                                  \
) {                                                                             \
    int lane = threadIdx.x;                                                     \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                           \
    if (n >= heads) return;                                                     \
    int t0 = blockIdx.y * TT;                                                   \
                                                                                \
    const float* ra = w_alpha + (long long)n * k_dim;                           \
    const float* rb = w_beta  + (long long)n * k_dim;                           \
                                                                                \
    float aa[TT];                                                               \
    float bb[TT];                                                               \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) { aa[u] = 0.0f; bb[u] = 0.0f; }                \
                                                                                \
    for (int i = lane; i < k_dim; i += 32) {                                    \
        float av = ra[i];                                                       \
        float bv = rb[i];                                                       \
        _Pragma("unroll")                                                       \
        for (int u = 0; u < TT; ++u) {                                          \
            int t = t0 + u;                                                     \
            float xv = t < tokens ? x[(long long)t * k_dim + i] : 0.0f;         \
            aa[u] += av * xv;                                                   \
            bb[u] += bv * xv;                                                   \
        }                                                                       \
    }                                                                           \
                                                                                \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) {                                              \
        float a_sum = warp_reduce_sum(aa[u]);                                   \
        float b_sum = warp_reduce_sum(bb[u]);                                   \
        int t = t0 + u;                                                         \
        if (lane == 0 && t < tokens) {                                          \
            long long i = (long long)t * heads + n;                             \
            alpha[i] = a_sum;                                                   \
            beta_raw[i] = b_sum;                                                \
            float a = a_sum + dt_bias[n];                                       \
            float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));                  \
            a_softplus[i] = sp;                                                 \
            log_decay[i] = sp * ssm_a[n];                                       \
            beta[i] = 1.0f / (1.0f + expf(-b_sum));                             \
        }                                                                       \
    }                                                                           \
}

// grid: (ceil(heads / warps), ceil(tokens / TT)). block: (32, warps).
//
// Eight tokens per warp for prefill. One for decode, where seven of the eight
// bands would be masked off and the warp would run eight times the
// multiply-adds and eight `warp_reduce_sum`s to throw seven of them away.
// Measured 105.1 -> 99.6 tok/s before this instantiation existed, which is the
// same trap the flash kernel's query tile set.
GDN_GATES(gdn_alpha_beta_gates,    8)
GDN_GATES(gdn_alpha_beta_gates_t1, 1)


// The same kernel over Q8_0 `ssm_alpha` / `ssm_beta`.
//
// `Qwen3.6-35B-A3B-UD-Q6_K_XL` stores these two f32; `Qwen3.8-27B-UD-Q8_K_XL`
// stores them Q8_0. They cannot simply be widened on the host: the forward
// path *aliases* the weight arena rather than copying it, so a widened copy
// would be an owned allocation inside a `ManuallyDrop<GdnLayerWeights>` and
// would leak once per pass shape.
//
// Written as a second macro rather than by making the f32 one generic. The
// f32 kernel is the measured path on the model this engine's whole benchmark
// record is about, and templating its body would move its codegen for no
// reason — see the SASS-oracle note in `docs/KERNELS.md`. The duplication is
// 40 lines and the arithmetic is the same arithmetic, which is what the
// differential test checks.
//
// The summation order is deliberately identical to the f32 body's. There,
// lane `l` accumulates elements `l, l+32, l+64, ...`; here block `m` supplies
// element `m*32 + lane` to lane `lane`, which is the same sequence in the
// same order, so the two agree in the last bits on weights that agree.
#define GDN_GATES_Q8(NAME, TT)                                                  \
__global__ void NAME(                                                           \
    const unsigned char* __restrict__ w_alpha,                                  \
    const unsigned char* __restrict__ w_beta,                                   \
    const float* __restrict__ x,                                                \
    const float* __restrict__ dt_bias,                                          \
    const float* __restrict__ ssm_a,                                            \
    float* __restrict__ alpha,                                                  \
    float* __restrict__ beta_raw,                                               \
    float* __restrict__ a_softplus,                                             \
    float* __restrict__ log_decay,                                              \
    float* __restrict__ beta,                                                   \
    int k_dim,                                                                  \
    int heads,                                                                  \
    int tokens                                                                  \
) {                                                                             \
    int lane = threadIdx.x;                                                     \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                           \
    if (n >= heads) return;                                                     \
    int t0 = blockIdx.y * TT;                                                   \
    int nblocks = k_dim >> 5;                                                   \
                                                                                \
    const unsigned char* ra = w_alpha + (long long)n * nblocks * 34;             \
    const unsigned char* rb = w_beta  + (long long)n * nblocks * 34;             \
                                                                                \
    float aa[TT];                                                               \
    float bb[TT];                                                               \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) { aa[u] = 0.0f; bb[u] = 0.0f; }                \
                                                                                \
    for (int m = 0; m < nblocks; ++m) {                                         \
        const unsigned char* ba = ra + m * 34;                                  \
        const unsigned char* bb_ = rb + m * 34;                                 \
        /* `(float)q * d`, the operand order every other Q8_0 unpack in this */ \
        /* project uses; `d * q` rounds differently. */                         \
        float av = (float)(signed char)ba[2 + lane] * load_half_le(ba);          \
        float bv = (float)(signed char)bb_[2 + lane] * load_half_le(bb_);        \
        int i = (m << 5) + lane;                                                \
        _Pragma("unroll")                                                       \
        for (int u = 0; u < TT; ++u) {                                          \
            int t = t0 + u;                                                     \
            float xv = t < tokens ? x[(long long)t * k_dim + i] : 0.0f;         \
            aa[u] += av * xv;                                                   \
            bb[u] += bv * xv;                                                   \
        }                                                                       \
    }                                                                           \
                                                                                \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) {                                              \
        float a_sum = warp_reduce_sum(aa[u]);                                   \
        float b_sum = warp_reduce_sum(bb[u]);                                   \
        int t = t0 + u;                                                         \
        if (lane == 0 && t < tokens) {                                          \
            long long i = (long long)t * heads + n;                             \
            alpha[i] = a_sum;                                                   \
            beta_raw[i] = b_sum;                                                \
            float a = a_sum + dt_bias[n];                                       \
            float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));                  \
            a_softplus[i] = sp;                                                 \
            log_decay[i] = sp * ssm_a[n];                                       \
            beta[i] = 1.0f / (1.0f + expf(-b_sum));                             \
        }                                                                       \
    }                                                                           \
}

GDN_GATES_Q8(gdn_alpha_beta_gates_q8,    8)
GDN_GATES_Q8(gdn_alpha_beta_gates_q8_t1, 1)

// The same fused gate, over Q6_K `ssm_alpha` / `ssm_beta`.
//
// Neither shipped file stores these as Q6_K — Qwen3.6 has them f32 and
// Qwen3.8 Q8_0 — but a uniform community quant does, and these two tensors
// are the last thing standing between such a file and loading. They are the
// two smallest matrices in the layer, so this kernel's speed is irrelevant;
// its correctness is not, because alpha and beta feed the recurrent decay and
// an error here degrades every token that follows rather than one.
//
// **This is a whole new entry point, not another arm of an existing one**,
// and that is deliberate. The MoE regression recorded in docs/BENCHMARKS.md
// came from adding formats to a runtime ladder inside a `__forceinline__`
// function, where every arm is emitted at every call site and the formats
// already there pay for the new ones. A macro that emits its own `__global__`
// per format has no such shared resource: `gdn_alpha_beta_gates{,_t1}` and
// `gdn_alpha_beta_gates_q8{,_t1}` cannot change, because nothing they contain
// changed. Checked with `ptxas -v` rather than argued.
//
// The summation order is deliberately identical to the f32 and Q8_0 bodies'.
// There, lane `l` accumulates elements `l, l+32, l+64, ...` ascending. Here a
// superblock is walked as (half, group) pairs in order and lane `l` takes flat
// offset `half*128 + grp*32 + l` — the same sequence in the same order, so all
// three agree in the last bits on weights that agree.
//
// The unpacking is `dequantize_row_q6_K`'s with `l` fixed to the lane: the four
// interleaved codes of a half live at `l, l+32, l+64, l+96`, groups 0 and 2
// take the low and high nibble of `ql[l]`, groups 1 and 3 the same nibbles of
// `ql[l+32]`, the two high bits are bit-pair `2*grp` of `qh[l]`, and the
// sub-scale is `sc[(l>>4) + 2*grp]`. Operand order `(d * scale) * q`, with no
// addition to contract into an FMA.
#define GDN_GATES_Q6K(NAME, TT)                                                 \
__global__ void NAME(                                                           \
    const unsigned char* __restrict__ w_alpha,                                  \
    const unsigned char* __restrict__ w_beta,                                   \
    const float* __restrict__ x,                                                \
    const float* __restrict__ dt_bias,                                          \
    const float* __restrict__ ssm_a,                                            \
    float* __restrict__ alpha,                                                  \
    float* __restrict__ beta_raw,                                               \
    float* __restrict__ a_softplus,                                             \
    float* __restrict__ log_decay,                                              \
    float* __restrict__ beta,                                                   \
    int k_dim,                                                                  \
    int heads,                                                                  \
    int tokens                                                                  \
) {                                                                             \
    int lane = threadIdx.x;                                                     \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                           \
    if (n >= heads) return;                                                     \
    int t0 = blockIdx.y * TT;                                                   \
    int nsb = k_dim >> 8;                                                       \
                                                                                \
    const unsigned char* ra = w_alpha + (long long)n * nsb * 210;                \
    const unsigned char* rb = w_beta  + (long long)n * nsb * 210;                \
                                                                                \
    float aa[TT];                                                               \
    float bb[TT];                                                               \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) { aa[u] = 0.0f; bb[u] = 0.0f; }                \
                                                                                \
    int is = lane >> 4;                                                         \
    for (int sb = 0; sb < nsb; ++sb) {                                          \
        const unsigned char* sa  = ra + (long long)sb * 210;                    \
        const unsigned char* sbp = rb + (long long)sb * 210;                    \
        float da = load_half_le(sa + 208);                                      \
        float db = load_half_le(sbp + 208);                                     \
        _Pragma("unroll")                                                       \
        for (int half = 0; half < 2; ++half) {                                  \
            const signed char* sca =                                            \
                (const signed char*)(sa + 192 + half * 8);                      \
            const signed char* scb =                                            \
                (const signed char*)(sbp + 192 + half * 8);                     \
            unsigned int qha = sa[128 + half * 32 + lane];                      \
            unsigned int qhb = sbp[128 + half * 32 + lane];                     \
            _Pragma("unroll")                                                   \
            for (int grp = 0; grp < 4; ++grp) {                                 \
                int off = half * 64 + ((grp & 1) ? lane + 32 : lane);           \
                unsigned int qla = sa[off];                                     \
                unsigned int qlb = sbp[off];                                    \
                int loa = (grp < 2) ? (int)(qla & 0xFu) : (int)(qla >> 4);      \
                int lob = (grp < 2) ? (int)(qlb & 0xFu) : (int)(qlb >> 4);      \
                int rawa = loa | ((int)((qha >> (2 * grp)) & 3u) << 4);         \
                int rawb = lob | ((int)((qhb >> (2 * grp)) & 3u) << 4);         \
                int si = is + 2 * grp;                                          \
                float av = da * (float)sca[si] * (float)(rawa - 32);            \
                float bv = db * (float)scb[si] * (float)(rawb - 32);            \
                int i = (sb << 8) + half * 128 + grp * 32 + lane;               \
                _Pragma("unroll")                                               \
                for (int u = 0; u < TT; ++u) {                                  \
                    int t = t0 + u;                                             \
                    float xv = t < tokens ? x[(long long)t * k_dim + i] : 0.0f; \
                    aa[u] += av * xv;                                           \
                    bb[u] += bv * xv;                                           \
                }                                                               \
            }                                                                   \
        }                                                                       \
    }                                                                           \
                                                                                \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) {                                              \
        float a_sum = warp_reduce_sum(aa[u]);                                   \
        float b_sum = warp_reduce_sum(bb[u]);                                   \
        int t = t0 + u;                                                         \
        if (lane == 0 && t < tokens) {                                          \
            long long i = (long long)t * heads + n;                             \
            alpha[i] = a_sum;                                                   \
            beta_raw[i] = b_sum;                                                \
            float a = a_sum + dt_bias[n];                                       \
            float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));                  \
            a_softplus[i] = sp;                                                 \
            log_decay[i] = sp * ssm_a[n];                                       \
            beta[i] = 1.0f / (1.0f + expf(-b_sum));                             \
        }                                                                       \
    }                                                                           \
}

GDN_GATES_Q6K(gdn_alpha_beta_gates_q6k,    8)
GDN_GATES_Q6K(gdn_alpha_beta_gates_q6k_t1, 1)

// The same fused gate, over bf16 `ssm_alpha` / `ssm_beta` (`ssm_beta_alpha`).
//
// `Swift-Qwen4-35B-A3B-QUASAR` stores `ssm_beta_alpha.weight` as bf16. Each
// bf16 element widens to fp32 by shifting its 16 bits left by 16 -- exact, no
// rounding -- and the loop walks the same lane-strided offsets in the same
// order as `GDN_GATES`, so the outputs are bit-identical to widening the
// tensor on the host while keeping half the weight footprint and traffic.
// Separate entry points so the f32, Q8_0 and Q6_K kernels' codegen does not
// move.
#define GDN_GATES_BF16(NAME, TT)                                                \
__global__ void NAME(                                                           \
    const unsigned char* __restrict__ w_alpha,                                  \
    const unsigned char* __restrict__ w_beta,                                   \
    const float* __restrict__ x,                                                \
    const float* __restrict__ dt_bias,                                          \
    const float* __restrict__ ssm_a,                                            \
    float* __restrict__ alpha,                                                  \
    float* __restrict__ beta_raw,                                               \
    float* __restrict__ a_softplus,                                             \
    float* __restrict__ log_decay,                                              \
    float* __restrict__ beta,                                                   \
    int k_dim,                                                                  \
    int heads,                                                                  \
    int tokens                                                                  \
) {                                                                             \
    int lane = threadIdx.x;                                                     \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                           \
    if (n >= heads) return;                                                     \
    int t0 = blockIdx.y * TT;                                                   \
                                                                                \
    const unsigned short* ra = (const unsigned short*)w_alpha + (long long)n * k_dim; \
    const unsigned short* rb = (const unsigned short*)w_beta  + (long long)n * k_dim; \
                                                                                \
    float aa[TT];                                                               \
    float bb[TT];                                                               \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) { aa[u] = 0.0f; bb[u] = 0.0f; }                \
                                                                                \
    for (int i = lane; i < k_dim; i += 32) {                                    \
        float av = __uint_as_float((unsigned int)ra[i] << 16);                  \
        float bv = __uint_as_float((unsigned int)rb[i] << 16);                  \
        _Pragma("unroll")                                                       \
        for (int u = 0; u < TT; ++u) {                                          \
            int t = t0 + u;                                                     \
            float xv = t < tokens ? x[(long long)t * k_dim + i] : 0.0f;         \
            aa[u] += av * xv;                                                   \
            bb[u] += bv * xv;                                                   \
        }                                                                       \
    }                                                                           \
                                                                                \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) {                                              \
        float a_sum = warp_reduce_sum(aa[u]);                                   \
        float b_sum = warp_reduce_sum(bb[u]);                                   \
        int t = t0 + u;                                                         \
        if (lane == 0 && t < tokens) {                                          \
            long long i = (long long)t * heads + n;                             \
            alpha[i] = a_sum;                                                   \
            beta_raw[i] = b_sum;                                                \
            float a = a_sum + dt_bias[n];                                       \
            float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));                  \
            a_softplus[i] = sp;                                                 \
            log_decay[i] = sp * ssm_a[n];                                       \
            beta[i] = 1.0f / (1.0f + expf(-b_sum));                             \
        }                                                                       \
    }                                                                           \
}

GDN_GATES_BF16(gdn_alpha_beta_gates_bf16,    8)
GDN_GATES_BF16(gdn_alpha_beta_gates_bf16_t1, 1)

}

// The split-layout projection family: out[t][n] = sum_k w[n][k] * x[t][k]
// over `GdnLayerInt8`'s repacked layout (contiguous int8 quants, separate f32
// scales), for every decode and sub-tensor-core batch width.
//
// One template, every width. `run_batch_decode` at N sequences and
// single-stream decode at one are the same arithmetic per (row, token) by
// construction: the accumulation chain for a given (row, token) below never
// depends on TT or RT, which is what makes batch-vs-single bit-equality a
// property of the source rather than of a differential that happens to pass.
// `gdn_proj_differential.rs` still asserts it.
//
// What changed against the char4-per-lane predecessor, and why:
//
//   - **A lane owns 16 consecutive quants, loaded as one `uint4`.** The warp
//     still covers 512 contiguous, 16-byte-aligned weight bytes per step —
//     coalescing is unchanged — but in 1 load instruction per lane instead
//     of 4. A lane's 16 elements start at a multiple of 16 and a Q8_0 block
//     is 32 wide, so they never straddle a scale boundary: one scale load
//     covers the whole `uint4`.
//   - **RT adjacent rows per warp.** The activation `float4`s are loaded
//     once per step and feed all RT rows' FMAs from the same registers —
//     the LM head's row tile (`lm_head.rs`), which reaches 89% of the
//     streaming roofline on this card, applied to the shape where this
//     kernel was measured at 64%.
//   - **The next step's weights are prefetched into registers.** The card
//     has no `cp.async`; a register double buffer is what hand-rolled
//     prefetch looks like here, and it is what keeps enough bytes in flight
//     when the grid is only a wave or two deep: at 2,048 rows and RT = 4
//     there are 512 warps, and without the prefetch each has a single
//     16-byte load outstanding — an order of magnitude below what 672 GB/s
//     at DRAM latency requires in flight.
//
// The per-(row, token) chain is: for each 512-element step, for each of its
// four `uint4` words in order, `acc += w0*x0; acc += w1*x1; acc += w2*x2;
// acc += w3*x3` with `wN = (float)qN * d` — the same four sequential `+=`
// per four elements as before, over a different assignment of elements to
// lanes, closed by the same `warp_reduce_sum` butterfly. Reassociation of a
// plain dot product feeding a projection, the ordinary kind, re-gated by the
// golden capture.
//
// ADD fuses the residual: `summed[t][n] = sum + residual[t][n]`, and `out`
// is still written because it is a captured waypoint. The template fuses it
// at every width, which saves a `tensor_add` launch per GDN layer in the
// batched decode step.
//
// grid: (ceil(n_rows / (warps * RT)), ceil(tokens / TT)). block: (32, warps).
// Host guarantees `k_dim % 512 == 0` and `n_rows % RT == 0` (checked at
// launch), so no partially-live warp group exists and the early returns
// below are warp-uniform.
// One weight scale, widened from the fp16 the split layout stores.
//
// NVRTC compiles from a string with no include path, so <cuda_fp16.h> is
// unreachable and the conversion is the same inline `cvt` every other kernel
// in this workspace uses.
__device__ __forceinline__ float gdn_scale(const unsigned short* p, long long i) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(p[i]));
    return f;
}

// `n0` is the warp's first row, computed by the entry point rather than
// here so that `gdn_proj_split_pair` can put two matrices under one grid:
// the entry decides which matrix a warp group belongs to and hands the body
// that matrix's own row index, and the arithmetic per output is this body's
// either way. Callers guarantee `n0 < n_rows`.
template <int TT, int RT, bool ADD>
__device__ __forceinline__ void gdn_proj_split_rows(
    const signed char* __restrict__ wq,
    const unsigned short* __restrict__ ws,
    const float* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    float* __restrict__ summed,
    int k_dim,
    int n_rows,
    int n_tokens,
    int n0
) {
    int lane = threadIdx.x;
    int t0 = blockIdx.y * TT;
    if (t0 >= n_tokens) return;
    int live_t = n_tokens - t0; if (live_t > TT) live_t = TT;

    const signed char* row[RT];
    const unsigned short* sc[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        row[r] = wq + (long long)(n0 + r) * k_dim;
        sc[r]  = ws + (long long)(n0 + r) * (k_dim >> 5);
    }

    float acc[RT][TT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int i = 0; i < TT; ++i) acc[r][i] = 0.0f;
    }

    int off = 16 * lane;
    uint4 cur[RT];
    float dcur[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        cur[r]  = *(const uint4*)(row[r] + off);
        dcur[r] = gdn_scale(sc[r], off >> 5);
    }

    for (int c = 0; c < k_dim; c += 512) {
        int cn = c + 512;
        uint4 nxt[RT];
        float dnxt[RT];
        if (cn < k_dim) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                nxt[r]  = *(const uint4*)(row[r] + cn + off);
                dnxt[r] = gdn_scale(sc[r], (cn + off) >> 5);
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int e0 = c + off + 4 * u;
            float4 xv[TT];
            #pragma unroll
            for (int i = 0; i < TT; ++i) {
                int t = t0 + i;
                xv[i] = (t < n_tokens)
                    ? *(const float4*)(x + (long long)t * k_dim + e0)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                unsigned int wrd = ((const unsigned int*)&cur[r])[u];
                float d = dcur[r];
                // Low byte first: the split repack keeps quants in element
                // order, and narrowing through `unsigned char` first makes
                // the int8 sign-extend rather than taking an
                // implementation-defined conversion from a value above 127
                // — the same idiom as `lm_head.rs`.
                float w0 = (float)(signed char)(unsigned char)(wrd)       * d;
                float w1 = (float)(signed char)(unsigned char)(wrd >> 8)  * d;
                float w2 = (float)(signed char)(unsigned char)(wrd >> 16) * d;
                float w3 = (float)(signed char)(unsigned char)(wrd >> 24) * d;
                #pragma unroll
                for (int i = 0; i < TT; ++i) {
                    acc[r][i] += w0 * xv[i].x;
                    acc[r][i] += w1 * xv[i].y;
                    acc[r][i] += w2 * xv[i].z;
                    acc[r][i] += w3 * xv[i].w;
                }
            }
        }
        if (cn < k_dim) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) { cur[r] = nxt[r]; dcur[r] = dnxt[r]; }
        }
    }

    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        for (int i = 0; i < live_t; ++i) {
            float sum = warp_reduce_sum(acc[r][i]);
            if (lane == 0) {
                long long o = (long long)(t0 + i) * n_rows + (n0 + r);
                out[o] = sum;
                if (ADD) summed[o] = sum + residual[o];
            }
        }
    }
}

// The warp group's first row. Uniform across the warp, so the early return
// on a group past the matrix is warp-uniform too.
#define GDN_PROJ_SPLIT_ROW0(RT) ((blockIdx.x * blockDim.y + threadIdx.y) * (RT))

#define GDN_PROJ_SPLIT_ENTRY(NAME, TT, RT)                                   \
extern "C" __global__ void NAME(                                             \
    const signed char* __restrict__ wq,                                      \
    const unsigned short* __restrict__ ws,                                   \
    const float* __restrict__ x,                                             \
    float* __restrict__ out,                                                 \
    int k_dim,                                                               \
    int n_rows,                                                              \
    int n_tokens                                                             \
) {                                                                          \
    int n0 = GDN_PROJ_SPLIT_ROW0(RT);                                        \
    if (n0 >= n_rows) return;                                                \
    gdn_proj_split_rows<TT, RT, false>(                                      \
        wq, ws, x, nullptr, out, nullptr, k_dim, n_rows, n_tokens, n0);      \
}

// Two matrices that read the same activation under one grid: the `qkv` and
// `gate` input projections of the Gated DeltaNet block. Row groups below
// `n_rows0` belong to the first matrix and the rest, re-based, to the
// second. Each warp group runs the single-matrix body on its own matrix,
// so every output is the same chain of additions the separate launches
// produce — the tests assert it rather than trusting this sentence.
//
// Why one grid: at decode width the two launches are 1.78 and 0.89 waves
// of a 1,152-warp residency, each paying its own ramp and drain against a
// half-empty machine (BENCHMARKS.md, "Decode is a GEMV"). Forking the second
// onto a side stream was measured and reverted — the events cost more than
// the overlap at one token. One launch has no events to pay for.
//
// Host guarantees `n_rows0 % RT == 0`, so no warp group straddles the seam.
//
// `BOUNDS` pins the entry to the single-matrix kernel's residency where
// that is needed and possible. Left to itself ptxas spends the second
// pointer set on registers — 80 -> 96 at `t1` — which crosses a
// blocks-per-SM line for no arithmetic gain; `__launch_bounds__(128, 6)`
// puts it back at 80 with no spill, and `t2`..`t4` hold their counts under
// the same bound. The two widest tiles are left unbounded: at `t8` the
// bound that restores four blocks costs 24 bytes of spill, and at `t16`
// `(128, 2)` relaxes ptxas's own heuristic to 255 registers *and* spills,
// against 208 unbounded — the `(T, 1)` trap from BENCHMARKS.md, one notch
// up.
#define GDN_PROJ_SPLIT_PAIR_ENTRY(NAME, TT, RT, BOUNDS)                      \
extern "C" __global__ void BOUNDS NAME(                                      \
    const signed char* __restrict__ wq0,                                     \
    const unsigned short* __restrict__ ws0,                                  \
    float* __restrict__ out0,                                                \
    int n_rows0,                                                             \
    const signed char* __restrict__ wq1,                                     \
    const unsigned short* __restrict__ ws1,                                  \
    float* __restrict__ out1,                                                \
    int n_rows1,                                                             \
    const float* __restrict__ x,                                             \
    int k_dim,                                                               \
    int n_tokens                                                             \
) {                                                                          \
    int n0 = GDN_PROJ_SPLIT_ROW0(RT);                                        \
    const signed char* wq = wq0;                                             \
    const unsigned short* ws = ws0;                                          \
    float* out = out0;                                                       \
    int n_rows = n_rows0;                                                    \
    if (n0 >= n_rows0) {                                                     \
        n0 -= n_rows0;                                                       \
        wq = wq1; ws = ws1; out = out1; n_rows = n_rows1;                    \
    }                                                                        \
    if (n0 >= n_rows) return;                                                \
    gdn_proj_split_rows<TT, RT, false>(                                      \
        wq, ws, x, nullptr, out, nullptr, k_dim, n_rows, n_tokens, n0);      \
}

#define GDN_PROJ_SPLIT_ADD_ENTRY(NAME, TT, RT)                               \
extern "C" __global__ void NAME(                                             \
    const signed char* __restrict__ wq,                                      \
    const unsigned short* __restrict__ ws,                                   \
    const float* __restrict__ x,                                             \
    const float* __restrict__ residual,                                      \
    float* __restrict__ out,                                                 \
    float* __restrict__ summed,                                              \
    int k_dim,                                                               \
    int n_rows,                                                              \
    int n_tokens                                                             \
) {                                                                          \
    int n0 = GDN_PROJ_SPLIT_ROW0(RT);                                        \
    if (n0 >= n_rows) return;                                                \
    gdn_proj_split_rows<TT, RT, true>(                                       \
        wq, ws, x, residual, out, summed, k_dim, n_rows, n_tokens, n0);      \
}

// RT falls as TT rises to hold the accumulator array at or below 16 floats
// per thread; the tile selection lives in `split_tile_for`, which mirrors
// these pairs.
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t1,  1, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t2,  2, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t3,  3, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t4,  4, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t8,  8, 2)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t16, 16, 1)
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t1,  1, 4, __launch_bounds__(128, 6))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t2,  2, 4, __launch_bounds__(128, 5))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t3,  3, 4, __launch_bounds__(128, 4))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t4,  4, 4, __launch_bounds__(128, 4))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t8,  8, 2, )
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t16, 16, 1, )

GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t1_add,  1, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t2_add,  2, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t3_add,  3, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t4_add,  4, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t8_add,  8, 2)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t16_add, 16, 1)
"#;

/// Something went wrong building or running a Gated DeltaNet block.
#[derive(Debug)]
pub enum GdnBlockError {
    /// The integer tensor-core kernels failed to build or launch.
    Mma(MmaError),
    /// The fp16 tensor-core GEMM failed to build or launch.
    Half(llmcuda_cuda::kernels::hgemm::HgemmError),
    /// NVRTC rejected this module's source, or the module failed to load.
    Compile(String),
    /// The driver failed.
    Driver(DriverError),
    /// One of the kernel families this block composes rejected a launch.
    LayerOps(LayerOpsError),
    /// The recurrent Gated DeltaNet kernel rejected a launch.
    Recurrent(GdnError),
    /// The chunked Gated DeltaNet kernel rejected a launch.
    Chunked(GdnChunkedError),
    /// The `qwen4exp` output-gate kernel rejected a launch.
    Qwen4(llmcuda_cuda::kernels::qwen4::Qwen4Error),
    /// The weight directory does not carry a tensor this layer needs.
    ///
    /// Reached when a layer index that is not a Gated DeltaNet layer is asked
    /// for, which is the mistake worth naming: the roles simply do not exist on
    /// an attention block.
    MissingWeight { role: Role, layer: u32 },
    /// A weight is stored in a format this block does not unpack.
    UnsupportedQuant {
        role: Role,
        found: GgmlType,
        expected: GgmlType,
    },
    /// A projection has no resident copy in its stored format.
    ///
    /// A Q8_0 `attn_qkv`, `attn_gate` or `ssm_out` is held only as its split
    /// int8 repack ([`GdnLayerInt8`]) once the arena stops carrying it; the
    /// path that asked for the file's own layout has nothing to read. Every
    /// shipped width reads the repack, so this names a construction with the
    /// int8 handles missing — the fp32 twin `Forward::disable_tensor_cores`
    /// builds — against a load that dropped the fallback bytes.
    ProjectionNotResident { role: Role },
    /// A buffer length disagrees with the declared geometry.
    ShapeMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
}

impl std::fmt::Display for GdnBlockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Compile(m) => write!(f, "kernel compilation failed: {m}"),
            Self::Mma(e) => write!(f, "integer tensor cores: {e}"),
            Self::Half(e) => write!(f, "fp16 tensor cores: {e}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::LayerOps(e) => write!(f, "{e}"),
            Self::Recurrent(e) => write!(f, "{e}"),
            Self::Chunked(e) => write!(f, "{e}"),
            Self::Qwen4(e) => write!(f, "qwen4 output gate: {e}"),
            Self::MissingWeight { role, layer } => write!(
                f,
                "block {layer} has no `{role}`; is it a Gated DeltaNet layer?",
            ),
            Self::ProjectionNotResident { role } => write!(
                f,
                "`{role}` is resident only as its split int8 repack; the stored-format path has nothing to read",
            ),
            Self::UnsupportedQuant {
                role,
                found,
                expected,
            } => write!(
                f,
                "`{role}` is {}, this block unpacks {}",
                found.name(),
                expected.name(),
            ),
            Self::ShapeMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what} must hold {expected} floats, holds {got}"),
        }
    }
}

impl std::error::Error for GdnBlockError {}

impl From<DriverError> for GdnBlockError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}

impl From<LayerOpsError> for GdnBlockError {
    fn from(e: LayerOpsError) -> Self {
        Self::LayerOps(e)
    }
}

impl From<GdnError> for GdnBlockError {
    fn from(e: GdnError) -> Self {
        Self::Recurrent(e)
    }
}

impl From<GdnChunkedError> for GdnBlockError {
    fn from(e: GdnChunkedError) -> Self {
        Self::Chunked(e)
    }
}

/// The shape one Gated DeltaNet block is built for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdnGeometry {
    /// Residual stream width (2048).
    pub hidden: usize,
    /// Per-head width, shared by q, k and v (128).
    pub head_dim: usize,
    /// Value heads (32).
    pub value_heads: usize,
    /// Query/key heads (16). Value head `h` reads query/key head
    /// `h % qk_heads` — see the module docs.
    pub qk_heads: usize,
    /// Short convolution width (4).
    pub conv_kernel: usize,
    /// Tokens per triangular solve in the prefill form (64).
    pub chunk_len: usize,
    /// Longest sequence the chunked scratch is sized for.
    pub max_tokens: usize,
    /// RMSNorm epsilon, `qwen35moe.attention.layer_norm_rms_epsilon`.
    pub rms_eps: f32,
    /// Whether the output gate is `sigmoid(z)` (`qwen4exp`) rather than
    /// `silu(z)`: the one numerical difference between Qwen4's delta rule and
    /// Qwen3.5's, `build_norm_gated` in llama.cpp's `src/models/qwen4exp.cpp`.
    pub sigmoid_gate: bool,
}

impl GdnGeometry {
    /// The real Qwen3.6 geometry, for sequences of up to `max_tokens`.
    ///
    /// `rms_eps` is not in [`ModelConfig`] — it is a GGUF metadata key — so it
    /// is a parameter rather than a derived constant, and
    /// [`Self::from_gguf`] reads it from the file.
    pub fn from_config(config: &ModelConfig, max_tokens: usize, rms_eps: f32) -> Self {
        Self {
            hidden: config.hidden_size as usize,
            head_dim: config.gdn.head_dim as usize,
            value_heads: config.gdn.value_heads as usize,
            qk_heads: config.gdn.qk_heads as usize,
            conv_kernel: config.gdn.conv_kernel as usize,
            chunk_len: config.gdn.chunk_len as usize,
            max_tokens,
            rms_eps,
            sigmoid_gate: config.has::<llmcuda_model::Qwen4Config>(),
        }
    }

    /// As [`Self::from_config`], with `rms_eps` read from the model file.
    ///
    /// Falling back to a literal would let a file with a different epsilon
    /// produce a silently different normalization, so the key is required.
    pub fn from_gguf(config: &ModelConfig, file: &GgufFile, max_tokens: usize) -> Option<Self> {
        let eps = file.get_f32("qwen35moe.attention.layer_norm_rms_epsilon")?;
        Some(Self::from_config(config, max_tokens, eps))
    }

    /// Width of the fused q/k/v stream the convolution runs over (8192).
    pub const fn conv_dim(&self) -> usize {
        2 * self.qk_heads * self.head_dim + self.value_heads * self.head_dim
    }

    /// Width of the value stream, and of the output gate `z` (4096).
    pub const fn value_dim(&self) -> usize {
        self.value_heads * self.head_dim
    }

    /// Width of one token's query or key stream (2048).
    ///
    /// Half `value_dim`, because there are half as many query/key heads. This
    /// is the width [`GdnBlock::split_qkv`] emits and both mixer kernels
    /// expect.
    pub const fn key_dim(&self) -> usize {
        self.qk_heads * self.head_dim
    }

    /// Floats in one sequence's convolution cache.
    pub const fn conv_state_len(&self) -> usize {
        self.conv_dim() * (self.conv_kernel - 1)
    }

    /// Floats in one sequence's recurrent state.
    pub const fn recurrent_state_len(&self) -> usize {
        self.value_heads * self.head_dim * self.head_dim
    }
}

/// One Gated DeltaNet layer's weights, resident on the device.
///
/// Held as owned allocations rather than as views into a
/// [`crate::DeviceWeights`] arena because [`LayerOpsKernels`] takes
/// `&CudaSlice<f32>` for its norm and convolution weights, which a byte-arena
/// view cannot satisfy. The three large matrices stay quantized exactly as the
/// file stores them; only the norm vectors, the convolution filters and the two
/// small gate projections are unpacked, and those are 660 KiB per layer.
///
/// The three projections are `Option` because a Q8_0 one need not be here
/// at all: every width the engine builds reads its split int8 repack
/// ([`GdnLayerInt8`]), so [`crate::models::qwen35moe::forward::Forward`] loads with the arena
/// not carrying the file's layout of it and repacks from a transient upload.
/// `None` with a Q8_0 tag means exactly that. Any other format has no
/// repack, so its stored bytes are the only copy and are always `Some`.
/// [`Self::upload`] fills all three, for the tests that drive the block
/// alone.
pub struct GdnLayerWeights {
    /// `attn_norm.weight`, `[hidden]`.
    /// `None` on `qwen4exp`, whose stream mixer hands the block an input
    /// that is already normalized.
    pub input_norm: Option<CudaSlice<f32>>,
    /// `attn_qkv.weight`, `[hidden, conv_dim]`, in [`Self::qkv_fmt`].
    pub qkv: Option<CudaSlice<u8>>,
    /// `attn_gate.weight`, `[hidden, value_dim]` — the output gate `z`.
    pub gate: Option<CudaSlice<u8>>,
    /// `ssm_conv1d.weight`, `[conv_kernel, conv_dim]`, i.e. `conv_dim` rows of
    /// `conv_kernel` taps, which is what [`LayerOpsKernels::conv1d`] wants.
    pub conv1d: CudaSlice<f32>,
    /// `ssm_alpha.weight`, `[hidden, value_heads]`.
    pub alpha: GateProjection,
    /// `ssm_beta.weight`, `[hidden, value_heads]`.
    pub beta: GateProjection,
    /// `ssm_dt.bias`, `[value_heads]`.
    pub dt_bias: CudaSlice<f32>,
    /// `ssm_a`, `[value_heads]`, **already negated in the file**.
    pub a: CudaSlice<f32>,
    /// `ssm_norm.weight`, `[head_dim]`.
    pub ssm_norm: CudaSlice<f32>,
    /// `ssm_out.weight`, `[value_dim, hidden]`.
    pub out: Option<CudaSlice<u8>>,
    /// How `qkv`, `gate` and `out` are stored.
    ///
    /// Q8_0 in both shipped files, and a community quant may store any format
    /// [`ProjQuant`] names. The tag travels with the bytes for the same
    /// reason it does everywhere else here: `alias_q8_0` once read a format
    /// and discarded it, and a Q6_K `attn_qkv` was unpacked as Q8_0 without
    /// an error anywhere (`ea1c83d`).
    pub qkv_fmt: ProjQuant,
    /// See [`Self::qkv_fmt`].
    pub gate_fmt: ProjQuant,
    /// See [`Self::qkv_fmt`].
    pub out_fmt: ProjQuant,
}

impl GdnLayerWeights {
    /// `attn_qkv` as a [`Projection`], in whichever form it is stored.
    ///
    /// Errs with [`GdnBlockError::ProjectionNotResident`] when the tensor
    /// lives only in its int8 repack; see the type docs.
    pub fn qkv_projection(&self) -> Result<Projection<'_>, GdnBlockError> {
        Self::projection(Role::GdnQkv, self.qkv.as_ref(), self.qkv_fmt)
    }

    /// `attn_gate` as a [`Projection`]. See [`Self::qkv_projection`].
    pub fn gate_projection(&self) -> Result<Projection<'_>, GdnBlockError> {
        Self::projection(Role::GdnGate, self.gate.as_ref(), self.gate_fmt)
    }

    /// `ssm_out` as a [`Projection`]. See [`Self::qkv_projection`].
    pub fn out_projection(&self) -> Result<Projection<'_>, GdnBlockError> {
        Self::projection(Role::GdnOut, self.out.as_ref(), self.out_fmt)
    }

    /// Whether all three projections are resident in their stored format,
    /// i.e. whether the paths that do not read the int8 repack can run.
    pub fn stored_projections_resident(&self) -> bool {
        self.qkv.is_some() && self.gate.is_some() && self.out.is_some()
    }

    /// Q8_0 keeps [`Projection::Q8_0`] and with it the tiled kernels and the
    /// int8 repack; everything else takes the plain generic path. Routing
    /// Q8_0 through `Projection::Quant` would be *correct* and would cost
    /// 59.1% of a 512-token prefill, which is what the token tile bought.
    fn projection(
        role: Role,
        bytes: Option<&CudaSlice<u8>>,
        fmt: ProjQuant,
    ) -> Result<Projection<'_>, GdnBlockError> {
        let bytes = bytes.ok_or(GdnBlockError::ProjectionNotResident { role })?;
        Ok(match fmt {
            ProjQuant::Q8_0 => Projection::Q8_0(bytes),
            other => Projection::Quant(bytes, other),
        })
    }
}

/// `ssm_alpha` / `ssm_beta` in whichever format the file stores them.
///
/// `Qwen3.6-35B-A3B-UD-Q6_K_XL` has them f32 and `Qwen3.8-27B-UD-Q8_K_XL` has
/// them Q8_0; a uniform community quant of either has them Q6_K. All three are
/// `[hidden, value_heads]` — the two smallest matrices in the layer — and all
/// three reach the same fused gate kernel, which has an instantiation per
/// format and per token tile; see `GDN_GATES_Q8` and `GDN_GATES_Q6K`.
pub enum GateProjection {
    /// Stored f32, read as-is.
    F32(CudaSlice<f32>),
    /// Stored Q8_0, unpacked in the kernel's inner loop.
    Q8_0(CudaSlice<u8>),
    /// Stored Q6_K — what a uniform community quant holds these as.
    Q6K(CudaSlice<u8>),
    /// Stored bf16, widened in the kernel's inner loop.
    Bf16(CudaSlice<u8>),
}

/// Which of [`GateProjection`]'s forms a pair is in.
///
/// The gate kernel has an instantiation per format and per token tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateFormat {
    /// `gdn_alpha_beta_gates{,_t1}`.
    F32,
    /// `gdn_alpha_beta_gates_q8{,_t1}`.
    Q8_0,
    /// `gdn_alpha_beta_gates_q6k{,_t1}`.
    Q6K,
    /// `gdn_alpha_beta_gates_bf16{,_t1}`.
    Bf16,
}

impl GateProjection {
    /// Elements the tensor holds.
    pub fn elements(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::Q8_0(v) => v.len() / 34 * 32,
            Self::Q6K(v) => v.len() / 210 * 256,
            Self::Bf16(v) => v.len() / 2,
        }
    }

    /// Which form this is.
    pub fn format(&self) -> GateFormat {
        match self {
            Self::F32(_) => GateFormat::F32,
            Self::Q8_0(_) => GateFormat::Q8_0,
            Self::Q6K(_) => GateFormat::Q6K,
            Self::Bf16(_) => GateFormat::Bf16,
        }
    }

    /// Borrow it as a [`Projection`], for the generic projection path.
    ///
    /// `alpha_beta_gates` does not go through this — it dispatches on the
    /// *pair* so both gates share one launch — but anything projecting a
    /// single gate does.
    pub fn as_projection(&self) -> Projection<'_> {
        match self {
            Self::F32(v) => Projection::F32(v),
            Self::Q8_0(v) => Projection::Q8_0(v),
            Self::Q6K(v) => Projection::Quant(v, ProjQuant::Q6K),
            Self::Bf16(v) => Projection::Quant(v, ProjQuant::Bf16),
        }
    }
}

/// One layer's Q8_0 projections, repacked for the integer tensor cores.
///
/// The same numbers [`GdnLayerWeights`] holds, with the scales lifted out of
/// the 34-byte blocks so every operand load in `mma_q8_0_proj_split` is
/// aligned. Reading the on-disk layout directly measured 1% of the tensor
/// cores' peak — slower than the fp32 kernel — so this repack is what makes
/// the instruction usable at all. See `docs/BENCHMARKS.md`.
///
/// Costs about 37.7 MiB per layer, 1.13 GiB over the 30 Gated DeltaNet
/// layers. Every width reads it, so the engine loads with those three
/// tensors kept out of the arena and this is their only resident form (see
/// [`GdnLayerWeights`]). Built once at construction rather than per pass.
pub struct GdnLayerInt8 {
    qkv: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
    gate: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
    out: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
}

impl GdnLayerInt8 {
    /// Assemble a layer from three repacked projections, each a
    /// [`GdnBlock::repack_projection`] result for the role named.
    pub fn from_parts(
        qkv: (CudaSlice<i8>, CudaSlice<u16>),
        gate: (CudaSlice<i8>, CudaSlice<u16>),
        out: (CudaSlice<i8>, CudaSlice<u16>),
    ) -> Self {
        Self {
            qkv: Some(qkv),
            gate: Some(gate),
            out: Some(out),
        }
    }

    /// Assemble a layer where only the Q8_0 projections were repacked.
    /// Returns `None` when none of the three is Q8_0.
    pub fn from_options(
        qkv: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
        gate: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
        out: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
    ) -> Option<Self> {
        if qkv.is_none() && gate.is_none() && out.is_none() {
            return None;
        }
        Some(Self { qkv, gate, out })
    }

    /// Device bytes held.
    pub fn bytes(&self) -> u64 {
        let one = |p: &Option<(CudaSlice<i8>, CudaSlice<u16>)>| -> usize {
            p.as_ref()
                .map_or(0, |(q, s)| q.len() + s.len() * size_of::<u16>())
        };
        (one(&self.qkv) + one(&self.gate) + one(&self.out)) as u64
    }

    /// The repacked qkv projection, if `attn_qkv` is Q8_0.
    pub fn qkv_opt(&self) -> Option<(&CudaSlice<i8>, &CudaSlice<u16>)> {
        self.qkv.as_ref().map(|(q, s)| (q, s))
    }

    /// The repacked output gate projection, if `attn_gate` is Q8_0.
    pub fn gate_opt(&self) -> Option<(&CudaSlice<i8>, &CudaSlice<u16>)> {
        self.gate.as_ref().map(|(q, s)| (q, s))
    }

    /// The repacked output projection, if `ssm_out` is Q8_0.
    pub fn out_opt(&self) -> Option<(&CudaSlice<i8>, &CudaSlice<u16>)> {
        self.out.as_ref().map(|(q, s)| (q, s))
    }

    /// The repacked qkv projection: split-layout quants and one fp16 scale
    /// per 32-element block — the file's own scale bits, moved rather than
    /// widened, so the layout costs Q8_0's 1.0625 bytes an element and not
    /// 1.125. Exposed for differential tests that need to drive
    /// [`GdnBlock::project_split_gemv`] directly, outside the
    /// `run`/`run_batch_decode` dispatch that otherwise owns these buffers.
    pub fn qkv(&self) -> (&CudaSlice<i8>, &CudaSlice<u16>) {
        self.qkv_opt().expect("qkv projection is repacked as Q8_0")
    }

    /// As [`Self::qkv`], for the output gate projection.
    pub fn gate(&self) -> (&CudaSlice<i8>, &CudaSlice<u16>) {
        self.gate_opt()
            .expect("gate projection is repacked as Q8_0")
    }

    /// As [`Self::qkv`], for the output projection.
    pub fn out(&self) -> (&CudaSlice<i8>, &CudaSlice<u16>) {
        self.out_opt().expect("out projection is repacked as Q8_0")
    }
}

impl GdnLayerWeights {
    /// Upload block `layer`'s Gated DeltaNet tensors from `file`.
    ///
    /// `directory` must have been resolved against `file`. Every tensor is
    /// looked up by [`Role`] rather than by name, so this file never types a
    /// GGUF tensor name.
    pub fn upload(
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        directory: &Directory<'_>,
        layer: u32,
    ) -> Result<Self, GdnBlockError> {
        let raw = |role: Role| -> Result<(&[u8], GgmlType), GdnBlockError> {
            let entry = directory
                .find(role, Some(layer))
                .ok_or(GdnBlockError::MissingWeight { role, layer })?;
            let bytes = file
                .tensor_bytes(&entry.spec.name)
                .ok_or(GdnBlockError::MissingWeight { role, layer })?;
            Ok((bytes, entry.info.ggml_type))
        };

        // Upload the bytes as the file holds them. The *caller* decides which
        // formats it can read and has already matched on the type; a second
        // check here that disagreed with that match is how the `Q6K` gate arm
        // below came to call a helper that rejected Q6_K, an arm that could
        // never succeed and that no shipped file reaches.
        let bytes_of = |role: Role| -> Result<CudaSlice<u8>, GdnBlockError> {
            let (bytes, _) = raw(role)?;
            Ok(Cuda::upload(stream, bytes)?)
        };

        // A projection weight in any format `gdn_proj_*` reads, with the tag.
        let projection = |role: Role| -> Result<(CudaSlice<u8>, ProjQuant), GdnBlockError> {
            let (bytes, ty) = raw(role)?;
            let fmt = ProjQuant::from_ggml(ty).ok_or(GdnBlockError::UnsupportedQuant {
                role,
                found: ty,
                expected: GgmlType::Q8_0,
            })?;
            Ok((Cuda::upload(stream, bytes)?, fmt))
        };

        let floats = |role: Role| -> Result<CudaSlice<f32>, GdnBlockError> {
            let (bytes, ty) = raw(role)?;
            if ty != GgmlType::F32 {
                return Err(GdnBlockError::UnsupportedQuant {
                    role,
                    found: ty,
                    expected: GgmlType::F32,
                });
            }
            let values: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            Ok(Cuda::upload(stream, &values)?)
        };

        // The per-head gate projections, in whichever format the file has.
        // `qwen35moe` stores them f32 and `qwen35` stores them Q8_0.
        let gate_proj = |role: Role| -> Result<GateProjection, GdnBlockError> {
            let (_, ty) = raw(role)?;
            match ty {
                GgmlType::F32 => Ok(GateProjection::F32(floats(role)?)),
                GgmlType::Q8_0 => Ok(GateProjection::Q8_0(bytes_of(role)?)),
                GgmlType::Q6K => Ok(GateProjection::Q6K(bytes_of(role)?)),
                GgmlType::Bf16 => Ok(GateProjection::Bf16(bytes_of(role)?)),
                found => Err(GdnBlockError::UnsupportedQuant {
                    role,
                    found,
                    expected: GgmlType::F32,
                }),
            }
        };

        let (out, out_fmt) = projection(Role::GdnOut)?;

        // `qwen4exp` stores the two projections that read the block input as
        // one matrix, `attn_qkv_gate`: the q, k and v rows, then the output
        // gate's. Likewise `ssm_beta_alpha`: the beta rows, then the alpha
        // rows. A row is whole quantization blocks in every format these
        // kernels read, so each half is a byte range of the file's tensor.
        let dims = |role: Role| -> Result<&[u64], GdnBlockError> {
            Ok(&directory
                .find(role, Some(layer))
                .ok_or(GdnBlockError::MissingWeight { role, layer })?
                .spec
                .dims)
        };
        let merged = directory.find(Role::GdnQkvGate, Some(layer)).is_some();
        let (qkv, qkv_fmt, gate, gate_fmt, alpha, beta) = if merged {
            let (bytes, ty) = raw(Role::GdnQkvGate)?;
            let fmt = ProjQuant::from_ggml(ty).ok_or(GdnBlockError::UnsupportedQuant {
                role: Role::GdnQkvGate,
                found: ty,
                expected: GgmlType::Q8_0,
            })?;
            let d = dims(Role::GdnQkvGate)?;
            let (hidden, rows) = (d[0] as usize, d[1] as usize);
            // The gate is as wide as the output projection's input.
            let gate_rows = dims(Role::GdnOut)?[0] as usize;
            let row = fmt.row_bytes(hidden);
            let split = (rows - gate_rows) * row;
            if !hidden.is_multiple_of(fmt.k_multiple()) || bytes.len() != rows * row {
                return Err(GdnBlockError::ShapeMismatch {
                    what: "attn_qkv_gate bytes",
                    expected: rows * row,
                    got: bytes.len(),
                });
            }
            let (ba, ba_ty) = raw(Role::GdnBetaAlpha)?;
            let half = ba.len() / 2;
            let gate_half = |bytes: &[u8]| -> Result<GateProjection, GdnBlockError> {
                match ba_ty {
                    GgmlType::Q8_0 => Ok(GateProjection::Q8_0(Cuda::upload(stream, bytes)?)),
                    GgmlType::Q6K => Ok(GateProjection::Q6K(Cuda::upload(stream, bytes)?)),
                    GgmlType::Bf16 => Ok(GateProjection::Bf16(Cuda::upload(stream, bytes)?)),
                    GgmlType::F32 => {
                        let values: Vec<f32> = bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(f32::from_le_bytes)
                            .collect();
                        Ok(GateProjection::F32(Cuda::upload(stream, &values)?))
                    }
                    found => Err(GdnBlockError::UnsupportedQuant {
                        role: Role::GdnBetaAlpha,
                        found,
                        expected: GgmlType::Q8_0,
                    }),
                }
            };
            (
                Cuda::upload(stream, &bytes[..split])?,
                fmt,
                Cuda::upload(stream, &bytes[split..])?,
                fmt,
                gate_half(&ba[half..])?,
                gate_half(&ba[..half])?,
            )
        } else {
            let (qkv, qkv_fmt) = projection(Role::GdnQkv)?;
            let (gate, gate_fmt) = projection(Role::GdnGate)?;
            (
                qkv,
                qkv_fmt,
                gate,
                gate_fmt,
                gate_proj(Role::GdnAlpha)?,
                gate_proj(Role::GdnBeta)?,
            )
        };

        Ok(Self {
            // Absent from the schema the directory was resolved against, on
            // an architecture with no layer norm.
            input_norm: match directory.find(Role::InputNorm, Some(layer)) {
                Some(_) => Some(floats(Role::InputNorm)?),
                None => None,
            },
            qkv: Some(qkv),
            gate: Some(gate),
            conv1d: floats(Role::GdnConv1d)?,
            alpha,
            beta,
            dt_bias: floats(Role::GdnDtBias)?,
            a: floats(Role::GdnA)?,
            ssm_norm: floats(Role::GdnNorm)?,
            out: Some(out),
            qkv_fmt,
            gate_fmt,
            out_fmt,
        })
    }
}

/// One sequence's carried Gated DeltaNet state.
///
/// Both halves start zeroed, which is what
/// `build_layer_attn_linear`'s `state_predelta` shows for a fresh sequence.
/// Neither is ever reallocated: they are the block's only genuinely persistent
/// memory, and their size does not depend on the sequence length.
pub struct GdnState {
    /// `[conv_dim][conv_kernel - 1]`, oldest input first.
    pub conv: CudaSlice<f32>,
    /// `[value_heads][head_dim][head_dim]`, `S[v][k]` with the key contiguous.
    pub recurrent: CudaSlice<f32>,
}

/// Which form of the delta rule a call used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mixer {
    /// One token, one state update — the decode path.
    Recurrent,
    /// A whole sequence, `chunk_len` tokens per triangular solve.
    Chunked,
}

/// Borrowed views of everything the last [`GdnBlock::forward`] computed.
///
/// This is what makes a wrong block bisectable rather than merely wrong: each
/// field is one of the tensors `docs/ORACLE.md` captured, so a test can say
/// which *step* diverged instead of only that the block did.
pub struct GdnTrace<'a> {
    /// `attn_norm-N`, `[tokens][hidden]`.
    pub attn_norm: &'a CudaSlice<f32>,
    /// `linear_attn_qkv_mixed-N`, `[tokens][conv_dim]`.
    pub qkv_mixed: &'a CudaSlice<f32>,
    /// `conv_output_raw-N`, `[tokens][conv_dim]`.
    pub conv_raw: &'a CudaSlice<f32>,
    /// `conv_output_silu-N`, `[tokens][conv_dim]`.
    pub conv_silu: &'a CudaSlice<f32>,
    /// `q_conv-N`, `[tokens][qk_heads][head_dim]` — the capture's own shape.
    /// **Not** L2-normalized: the mixer kernels do that internally.
    pub q: &'a CudaSlice<f32>,
    /// `k_conv-N`, `[tokens][qk_heads][head_dim]`.
    pub k: &'a CudaSlice<f32>,
    /// `v_conv_predelta-N`, `[tokens][value_heads][head_dim]`.
    pub v: &'a CudaSlice<f32>,
    /// `z-N`, `[tokens][value_dim]`.
    pub z: &'a CudaSlice<f32>,
    /// `alpha-N`, `[tokens][value_heads]`.
    pub alpha: &'a CudaSlice<f32>,
    /// `a_softplus-N`, `[tokens][value_heads]`.
    pub a_softplus: &'a CudaSlice<f32>,
    /// `gate-N`, `[tokens][value_heads]` — the log-decay.
    pub log_decay: &'a CudaSlice<f32>,
    /// `beta-N`, `[tokens][value_heads]`.
    pub beta_raw: &'a CudaSlice<f32>,
    /// `beta_sigmoid-N`, `[tokens][value_heads]`.
    pub beta: &'a CudaSlice<f32>,
    /// The delta rule's output, before the norm and gate.
    pub core: &'a CudaSlice<f32>,
    /// `final_output-N`, `[tokens][value_dim]`.
    pub final_output: &'a CudaSlice<f32>,
    /// `linear_attn_out-N`, `[tokens][hidden]`.
    pub linear_attn_out: &'a CudaSlice<f32>,
    /// Which form of the delta rule ran.
    pub mixer: Mixer,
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
    fn index(self) -> usize {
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

/// Scratch for one token count.
///
/// Sized to the live tokens rather than to a maximum, because
/// [`LayerOpsKernels`] checks `rows * width == len` exactly. Rebuilt only when
/// the token count changes.
struct Scratch {
    tokens: usize,
    normed: CudaSlice<f32>,
    qkv: CudaSlice<f32>,
    conv_raw: CudaSlice<f32>,
    conv_silu: CudaSlice<f32>,
    q: CudaSlice<f32>,
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    z: CudaSlice<f32>,
    alpha: CudaSlice<f32>,
    beta_raw: CudaSlice<f32>,
    a_softplus: CudaSlice<f32>,
    log_decay: CudaSlice<f32>,
    beta: CudaSlice<f32>,
    core: CudaSlice<f32>,
    core_norm: CudaSlice<f32>,
    final_output: CudaSlice<f32>,
    projected: CudaSlice<f32>,
}

impl Scratch {
    fn new(
        stream: &Arc<CudaStream>,
        g: &GdnGeometry,
        tokens: usize,
    ) -> Result<Self, GdnBlockError> {
        let hidden = tokens * g.hidden;
        let conv = tokens * g.conv_dim();
        let heads = tokens * g.value_heads;
        let value = tokens * g.value_dim();
        // q and k are half the width of v: 16 query/key heads against 32 value
        // heads.
        let key = tokens * g.key_dim();
        Ok(Self {
            tokens,
            normed: Cuda::alloc_zeros::<f32>(stream, hidden)?,
            qkv: Cuda::alloc_zeros::<f32>(stream, conv)?,
            conv_raw: Cuda::alloc_zeros::<f32>(stream, conv)?,
            conv_silu: Cuda::alloc_zeros::<f32>(stream, conv)?,
            q: Cuda::alloc_zeros::<f32>(stream, key)?,
            k: Cuda::alloc_zeros::<f32>(stream, key)?,
            v: Cuda::alloc_zeros::<f32>(stream, value)?,
            z: Cuda::alloc_zeros::<f32>(stream, value)?,
            alpha: Cuda::alloc_zeros::<f32>(stream, heads)?,
            beta_raw: Cuda::alloc_zeros::<f32>(stream, heads)?,
            a_softplus: Cuda::alloc_zeros::<f32>(stream, heads)?,
            log_decay: Cuda::alloc_zeros::<f32>(stream, heads)?,
            beta: Cuda::alloc_zeros::<f32>(stream, heads)?,
            core: Cuda::alloc_zeros::<f32>(stream, value)?,
            core_norm: Cuda::alloc_zeros::<f32>(stream, value)?,
            final_output: Cuda::alloc_zeros::<f32>(stream, value)?,
            projected: Cuda::alloc_zeros::<f32>(stream, hidden)?,
        })
    }

    /// The first `tokens` rows of every buffer, as exact-length views: a
    /// shorter pass run through scratch built for a longer one, with every
    /// length check in the block still exact. Nothing is allocated or copied.
    ///
    /// # Safety
    ///
    /// `tokens <= self.tokens`, and the result must not outlive `self`. It
    /// comes back in a `ManuallyDrop` and must stay there: its slices do not
    /// own their memory, and dropping them would free `self`'s.
    unsafe fn view(&self, stream: &Arc<CudaStream>, tokens: usize) -> std::mem::ManuallyDrop<Self> {
        let rows = |b: &CudaSlice<f32>| {
            let len = b.len() / self.tokens * tokens;
            // SAFETY: `len <= b.len()` by the caller's `tokens <= self.tokens`,
            // and the whole result is sealed in a `ManuallyDrop` below.
            std::mem::ManuallyDrop::into_inner(unsafe {
                crate::device::cuda::viewslice::subslice(stream, b, 0, len)
            })
        };
        std::mem::ManuallyDrop::new(Self {
            tokens,
            normed: rows(&self.normed),
            qkv: rows(&self.qkv),
            conv_raw: rows(&self.conv_raw),
            conv_silu: rows(&self.conv_silu),
            q: rows(&self.q),
            k: rows(&self.k),
            v: rows(&self.v),
            z: rows(&self.z),
            alpha: rows(&self.alpha),
            beta_raw: rows(&self.beta_raw),
            a_softplus: rows(&self.a_softplus),
            log_decay: rows(&self.log_decay),
            beta: rows(&self.beta),
            core: rows(&self.core),
            core_norm: rows(&self.core_norm),
            final_output: rows(&self.final_output),
            projected: rows(&self.projected),
        })
    }
}

/// The Gated DeltaNet block.
///
/// One instance serves every Gated DeltaNet layer: the kernels are compiled
/// once and the per-layer weights travel as an argument, because the geometry
/// is identical across all 30 of them and 30 NVRTC compiles at startup would
/// be 30 driver round-trips for the same PTX.
pub struct GdnBlock {
    /// Integer tensor cores for the Q8_0 projections at prefill shapes.
    mma: MmaKernels,
    /// Quantized activations and their scales, reused every projection.
    xq: Option<(CudaSlice<i8>, CudaSlice<f32>)>,
    /// The fp16 tensor-core path for the same projections, when enabled; it
    /// replaces `xq` and `mma` at prefill widths. See [`crate::models::qwen35moe::block::half`].
    half: Option<crate::models::qwen35moe::block::half::HalfStage>,
    layer_ops: LayerOpsKernels,
    recurrent: GdnKernels,
    chunked: GdnChunkedKernels,
    /// Whether a batched prefill folds the convolution, SiLU, split and q/k
    /// normalization into `gdn_scan_prelude`. See [`Self::set_fused_prelude`].
    fused_prelude: bool,
    /// Keep every width off the integer tensor cores; see
    /// [`Self::disable_tensor_cores`].
    no_tensor_cores: bool,
    /// Whether the output norm quantizes for the output projection itself at
    /// tensor-core width. See [`Self::set_fused_tail`].
    fused_tail: bool,
    recurrent_scratch: GdnScratch,
    chunked_scratch: GdnChunkedScratch,
    proj_q8_0: CudaFunction,
    proj_tiled: [CudaFunction; 4],
    /// The split-layout projection family, one entry per `SPLIT_TILES` width,
    /// paired with its fused-residual form.
    proj_split: [CudaFunction; 6],
    proj_split_add: [CudaFunction; 6],
    /// `gdn_proj_split_pair_*`: the `qkv` and `gate` projections under one
    /// grid, same widths.
    proj_split_pair: [CudaFunction; 6],
    proj_f32: CudaFunction,
    /// `gdn_proj_qgeneric_*`, indexed by [`ProjQuant::index`].
    proj_quant: [CudaFunction; 7],
    /// Coalesced, token-tiled K-quant and bf16 projections (`QUANT_TILES`).
    proj_q6_k_tiled: [CudaFunction; 5],
    /// The staged Q6_K family, for a `k_dim` that is a multiple of
    /// [`Q6K_STAGE_ELEMENTS`]; same token tiles, rows per warp in
    /// [`Q6K_STAGED_ROWS`].
    proj_q6_k_staged: [CudaFunction; 5],
    proj_q4_k_tiled: [CudaFunction; 5],
    proj_q5_k_tiled: [CudaFunction; 5],
    proj_bf16_tiled: [CudaFunction; 5],
    alpha_beta_gates: CudaFunction,
    alpha_beta_gates_t1: CudaFunction,
    norm_alpha_beta_gates: CudaFunction,
    alpha_beta_gates_q8: CudaFunction,
    alpha_beta_gates_q8_t1: CudaFunction,
    alpha_beta_gates_q6k: CudaFunction,
    alpha_beta_gates_q6k_t1: CudaFunction,
    alpha_beta_gates_bf16: CudaFunction,
    alpha_beta_gates_bf16_t1: CudaFunction,
    silu: CudaFunction,
    split: CudaFunction,
    silu_split: CudaFunction,
    conv_silu_split_step_batch: CudaFunction,
    gates: CudaFunction,
    scratch: Option<Scratch>,
    mixer: Mixer,
    geometry: GdnGeometry,
    /// The sigmoid output gate's kernel, when the geometry asks for it.
    sigmoid_tail: Option<llmcuda_cuda::kernels::qwen4::Qwen4Kernels>,
}

impl GdnBlock {
    /// Normalize the input, returning whether its gate consumer also ran.
    fn normalize_input(
        &self,
        stream: &Arc<CudaStream>,
        hidden: &CudaSlice<f32>,
        w: &GdnLayerWeights,
        s: &mut Scratch,
        tokens: usize,
    ) -> Result<bool, GdnBlockError> {
        let g = self.geometry;
        let Some(input_norm) = &w.input_norm else {
            // `qwen4exp`: the stream mixer already normalized this input.
            Cuda::copy(stream, hidden, 0, &mut s.normed, 0, tokens * g.hidden)?;
            return Ok(false);
        };
        let fused = g.hidden == 2048
            && g.value_heads == 32
            && (1..=3).contains(&tokens)
            && w.alpha.format() == GateFormat::F32
            && w.beta.format() == GateFormat::F32;
        if !fused {
            self.layer_ops.rms_norm(
                stream,
                hidden,
                input_norm,
                &mut s.normed,
                tokens,
                g.hidden,
                g.rms_eps,
            )?;
            return Ok(false);
        }
        let (GateProjection::F32(wa), GateProjection::F32(wb)) = (&w.alpha, &w.beta) else {
            unreachable!("the fused consumer requires F32 weights");
        };
        let n = tokens * g.value_heads;
        check_len("norm gates input", tokens * g.hidden, hidden.len())?;
        check_len("norm gates norm weight", g.hidden, input_norm.len())?;
        check_len(
            "norm gates alpha weight",
            g.hidden * g.value_heads,
            wa.len(),
        )?;
        check_len("norm gates beta weight", g.hidden * g.value_heads, wb.len())?;
        check_len("norm gates dt bias", g.value_heads, w.dt_bias.len())?;
        check_len("norm gates decay weight", g.value_heads, w.a.len())?;
        check_len("norm gates normed", tokens * g.hidden, s.normed.len())?;
        check_len("norm gates alpha", n, s.alpha.len())?;
        check_len("norm gates beta raw", n, s.beta_raw.len())?;
        check_len("norm gates softplus", n, s.a_softplus.len())?;
        check_len("norm gates log decay", n, s.log_decay.len())?;
        check_len("norm gates beta", n, s.beta.len())?;
        let cfg = LaunchDims {
            grid_dim: (g.value_heads as u32, tokens as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: ((g.hidden + 32) * size_of::<f32>()) as u32,
        };
        let (k, h, t) = (g.hidden as i32, g.value_heads as i32, tokens as i32);
        let mut builder = Cuda::launch(stream, &self.norm_alpha_beta_gates);
        builder
            .arg(wa)
            .arg(wb)
            .arg(hidden)
            .arg(&w.dt_bias)
            .arg(&w.a)
            .arg(&mut s.alpha)
            .arg(&mut s.beta_raw)
            .arg(&mut s.a_softplus)
            .arg(&mut s.log_decay)
            .arg(&mut s.beta)
            .arg(&k)
            .arg(&h)
            .arg(&t)
            .arg(input_norm)
            .arg(&mut s.normed)
            .arg(&g.rms_eps);
        // SAFETY: all inputs and outputs were checked against the target
        // geometry. Each block owns one (head, token), only head zero writes
        // normed, and the shared arena holds one input row plus 32 partials.
        unsafe { builder.launch(cfg) }?;
        Ok(true)
    }

    /// Compile every kernel this block needs, for `geometry`.
    ///
    /// Both mixer kernels get the model's real `qk_heads` (16), so they apply
    /// `qk_head = h % qk_heads` themselves over a narrow q and k. See the
    /// module docs.
    pub fn new(ctx: &Arc<CudaContext>, geometry: GdnGeometry) -> Result<Self, GdnBlockError> {
        let stream = Cuda::default_stream(ctx);

        let layer_ops = LayerOpsKernels::new(ctx)?;
        let recurrent = GdnKernels::new(
            ctx,
            geometry.head_dim,
            geometry.value_heads,
            geometry.qk_heads,
        )?;
        let mut chunked = GdnChunkedKernels::new(
            ctx,
            geometry.head_dim,
            geometry.value_heads,
            geometry.qk_heads,
            geometry.chunk_len,
        )?;
        chunked.set_scan_fold(env_enabled("LLMCUDA_GDN_SCAN_FOLD"));
        let recurrent_scratch = recurrent.scratch(&stream)?;
        let chunked_scratch = chunked.scratch(&stream, geometry.max_tokens)?;

        let ptx = Cuda::compile(ctx, GDN_BLOCK_SRC, "gdn_block").map_err(GdnBlockError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let rust = llmcuda_cuda::kernels::load_rust_kernels(ctx)?;

        Ok(Self {
            layer_ops,
            recurrent,
            chunked,
            fused_prelude: env_enabled("LLMCUDA_GDN_PRELUDE"),
            no_tensor_cores: false,
            fused_tail: env_enabled("LLMCUDA_GDN_TAIL"),
            recurrent_scratch,
            chunked_scratch,
            proj_q8_0: Cuda::kernel(&module, "gdn_proj_q8_0")?,
            proj_tiled: [
                Cuda::kernel(&module, "gdn_proj_q8_0_t2")?,
                Cuda::kernel(&module, "gdn_proj_q8_0_t4")?,
                Cuda::kernel(&module, "gdn_proj_q8_0_t8")?,
                Cuda::kernel(&module, "gdn_proj_q8_0_t16")?,
            ],
            proj_split: [
                Cuda::kernel(&module, "gdn_proj_split_t1")?,
                Cuda::kernel(&module, "gdn_proj_split_t2")?,
                Cuda::kernel(&module, "gdn_proj_split_t3")?,
                Cuda::kernel(&module, "gdn_proj_split_t4")?,
                Cuda::kernel(&module, "gdn_proj_split_t8")?,
                Cuda::kernel(&module, "gdn_proj_split_t16")?,
            ],
            proj_split_add: [
                Cuda::kernel(&module, "gdn_proj_split_t1_add")?,
                Cuda::kernel(&module, "gdn_proj_split_t2_add")?,
                Cuda::kernel(&module, "gdn_proj_split_t3_add")?,
                Cuda::kernel(&module, "gdn_proj_split_t4_add")?,
                Cuda::kernel(&module, "gdn_proj_split_t8_add")?,
                Cuda::kernel(&module, "gdn_proj_split_t16_add")?,
            ],
            proj_split_pair: [
                Cuda::kernel(&module, "gdn_proj_split_pair_t1")?,
                Cuda::kernel(&module, "gdn_proj_split_pair_t2")?,
                Cuda::kernel(&module, "gdn_proj_split_pair_t3")?,
                Cuda::kernel(&module, "gdn_proj_split_pair_t4")?,
                Cuda::kernel(&module, "gdn_proj_split_pair_t8")?,
                Cuda::kernel(&module, "gdn_proj_split_pair_t16")?,
            ],
            proj_f32: Cuda::kernel(&rust, "gdn_proj_f32")?,
            proj_quant: [
                Cuda::kernel(&module, "gdn_proj_qgeneric_q8_0")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_q4_0")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_q6_k")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_q4_k")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_q5_k")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_f16")?,
                Cuda::kernel(&module, "gdn_proj_qgeneric_bf16")?,
            ],
            proj_q6_k_tiled: [
                Cuda::kernel(&module, "gdn_proj_q6_k_t1")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_t2")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_t3")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_t4")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_t8")?,
            ],
            proj_q6_k_staged: [
                Cuda::kernel(&module, "gdn_proj_q6_k_staged_t1")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_staged_t2")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_staged_t3")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_staged_t4")?,
                Cuda::kernel(&module, "gdn_proj_q6_k_staged_t8")?,
            ],
            proj_q4_k_tiled: [
                Cuda::kernel(&module, "gdn_proj_q4_k_t1")?,
                Cuda::kernel(&module, "gdn_proj_q4_k_t2")?,
                Cuda::kernel(&module, "gdn_proj_q4_k_t3")?,
                Cuda::kernel(&module, "gdn_proj_q4_k_t4")?,
                Cuda::kernel(&module, "gdn_proj_q4_k_t8")?,
            ],
            proj_q5_k_tiled: [
                Cuda::kernel(&module, "gdn_proj_q5_k_t1")?,
                Cuda::kernel(&module, "gdn_proj_q5_k_t2")?,
                Cuda::kernel(&module, "gdn_proj_q5_k_t3")?,
                Cuda::kernel(&module, "gdn_proj_q5_k_t4")?,
                Cuda::kernel(&module, "gdn_proj_q5_k_t8")?,
            ],
            proj_bf16_tiled: [
                Cuda::kernel(&module, "gdn_proj_bf16_t1")?,
                Cuda::kernel(&module, "gdn_proj_bf16_t2")?,
                Cuda::kernel(&module, "gdn_proj_bf16_t3")?,
                Cuda::kernel(&module, "gdn_proj_bf16_t4")?,
                Cuda::kernel(&module, "gdn_proj_bf16_t8")?,
            ],
            alpha_beta_gates: Cuda::kernel(&module, "gdn_alpha_beta_gates")?,
            alpha_beta_gates_t1: Cuda::kernel(&module, "gdn_alpha_beta_gates_t1")?,
            norm_alpha_beta_gates: Cuda::kernel(&rust, "gdn_norm_alpha_beta_gates")?,
            alpha_beta_gates_q8: Cuda::kernel(&module, "gdn_alpha_beta_gates_q8")?,
            alpha_beta_gates_q8_t1: Cuda::kernel(&module, "gdn_alpha_beta_gates_q8_t1")?,
            alpha_beta_gates_q6k: Cuda::kernel(&module, "gdn_alpha_beta_gates_q6k")?,
            alpha_beta_gates_q6k_t1: Cuda::kernel(&module, "gdn_alpha_beta_gates_q6k_t1")?,
            alpha_beta_gates_bf16: Cuda::kernel(&module, "gdn_alpha_beta_gates_bf16")?,
            alpha_beta_gates_bf16_t1: Cuda::kernel(&module, "gdn_alpha_beta_gates_bf16_t1")?,
            silu: Cuda::kernel(&rust, "gdn_silu")?,
            split: Cuda::kernel(&rust, "gdn_split_qkv")?,
            silu_split: Cuda::kernel(&rust, "gdn_silu_split_qkv")?,
            conv_silu_split_step_batch: Cuda::kernel(&rust, "gdn_conv_silu_split_step_batch")?,
            gates: Cuda::kernel(&rust, "gdn_gates")?,
            scratch: None,
            mixer: Mixer::Chunked,
            geometry,
            sigmoid_tail: if geometry.sigmoid_gate {
                Some(
                    llmcuda_cuda::kernels::qwen4::Qwen4Kernels::new(ctx)
                        .map_err(GdnBlockError::Qwen4)?,
                )
            } else {
                None
            },
            mma: MmaKernels::new(ctx).map_err(GdnBlockError::Mma)?,
            xq: None,
            half: None,
        })
    }

    /// Choose whether a batched prefill runs `gdn_scan_prelude` (the
    /// default) or the three launches it replaces. Same bits either way; the
    /// three-launch form is what the fused one is tested against.
    pub fn set_fused_prelude(&mut self, fused: bool) {
        self.fused_prelude = fused;
    }

    /// Choose whether, at tensor-core width, the output norm writes the
    /// output projection's int8 operand directly (the default) or
    /// `final_output` is written as floats and quantized by a second launch.
    /// Same quants either way. With it on, `final_output` is not written at
    /// that width.
    pub fn set_fused_tail(&mut self, fused: bool) {
        self.fused_tail = fused;
    }

    /// Choose between the folded scan kernel (the default) and the unfolded
    /// one. Same bits either way. The fused prelude needs the folded scan and
    /// stands down without it.
    pub fn set_scan_fold(&mut self, fold: bool) {
        self.chunked.set_scan_fold(fold);
    }

    /// Run the prefill-width projections on the fp16 tensor cores instead of
    /// the integer ones. Same weights, an fp16 activation operand instead of
    /// an int8 one; see [`crate::models::qwen35moe::block::half`].
    pub fn enable_half_gemm(&mut self, ctx: &Arc<CudaContext>) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let stream = Cuda::default_stream(ctx);
        let mut half = crate::models::qwen35moe::block::half::HalfStage::new(ctx)
            .map_err(GdnBlockError::Half)?;
        for (n, k) in [
            (g.conv_dim(), g.hidden),
            (g.value_dim(), g.hidden),
            (g.hidden, g.value_dim()),
        ] {
            half.reserve(&stream, g.max_tokens, n, k)
                .map_err(GdnBlockError::Half)?;
        }
        self.half = Some(half);
        Ok(())
    }

    /// Whether the prefill-width projections run on the fp16 tensor cores
    /// ([`Self::enable_half_gemm`]).
    pub fn half_gemm_enabled(&self) -> bool {
        self.half.is_some()
    }

    /// Grow the fp16 path's buffers for a projection that is not one of the
    /// block's own ([`Self::project_repacked`]): `n_rows x k` over up to
    /// `max_tokens` tokens. Nothing to do on the integer path.
    pub fn reserve_half(
        &mut self,
        stream: &Arc<CudaStream>,
        max_tokens: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), GdnBlockError> {
        match self.half.as_mut() {
            Some(h) => h
                .reserve(stream, max_tokens, n_rows, k)
                .map_err(GdnBlockError::Half),
            None => Ok(()),
        }
    }

    /// Stage `x` (`tokens x k_dim`) as the activation operand of the
    /// tensor-core projections that follow: rounded to fp16 on the half path,
    /// quantized to int8 on the integer one.
    fn stage_activations(
        &mut self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        tokens: usize,
        k_dim: usize,
    ) -> Result<(), GdnBlockError> {
        match self.half.as_mut() {
            Some(h) => h
                .stage(stream, x, tokens * k_dim)
                .map_err(GdnBlockError::Half),
            None => self.quantize_activations(stream, x, tokens, k_dim),
        }
    }

    /// One tensor-core projection of the activations [`Self::stage_activations`]
    /// staged: `out[t][n] = sum_k x[t][k] * dequant(wq, ws)[n][k]`.
    #[allow(clippy::too_many_arguments)]
    fn project_staged(
        &mut self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        match self.half.as_mut() {
            Some(h) => h
                .project(
                    stream,
                    llmcuda_cuda::kernels::hgemm::HalfWeight::Q8_0 { q: wq, scales: ws },
                    out,
                    k_dim,
                    n_rows,
                    tokens,
                )
                .map_err(GdnBlockError::Half),
            None => {
                let (xq, xs) = self.xq.as_ref().expect("quantized above");
                self.mma
                    .q8_0_proj_split_half(stream, wq, ws, xq, xs, out, k_dim, n_rows, tokens)
                    .map_err(GdnBlockError::Mma)
            }
        }
    }

    /// Repack one layer's Q8_0 projections for the integer tensor cores, from
    /// the copies `w` holds.
    ///
    /// See [`GdnLayerInt8`] for what it costs and why it is worth it. The
    /// engine repacks from transient uploads instead
    /// ([`Self::repack_projection`]) so the file's layout never has to be
    /// resident; this form serves the tests that upload a layer whole.
    /// Errs with [`GdnBlockError::UnsupportedQuant`] on a projection that is
    /// not Q8_0 — the repacker reads 34-byte blocks and would turn any other
    /// format into finite, wrong int8 — and
    /// [`GdnBlockError::ProjectionNotResident`] on one `w` does not hold.
    pub fn repack(
        &self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
    ) -> Result<GdnLayerInt8, GdnBlockError> {
        fn resident(
            role: Role,
            bytes: &Option<CudaSlice<u8>>,
        ) -> Result<&CudaSlice<u8>, GdnBlockError> {
            bytes
                .as_ref()
                .ok_or(GdnBlockError::ProjectionNotResident { role })
        }
        Ok(GdnLayerInt8::from_parts(
            self.repack_projection(
                stream,
                Role::GdnQkv,
                resident(Role::GdnQkv, &w.qkv)?,
                w.qkv_fmt,
            )?,
            self.repack_projection(
                stream,
                Role::GdnGate,
                resident(Role::GdnGate, &w.gate)?,
                w.gate_fmt,
            )?,
            self.repack_projection(
                stream,
                Role::GdnOut,
                resident(Role::GdnOut, &w.out)?,
                w.out_fmt,
            )?,
        ))
    }

    /// Repack one Q8_0 projection — `role` names which of the three, and
    /// with it the element count — into the split int8 layout.
    ///
    /// `src` is the tensor exactly as the file stores it and may be a
    /// transient upload: nothing here keeps a reference to it. Any `fmt` but
    /// Q8_0 is refused rather than misread.
    pub fn repack_projection(
        &self,
        stream: &Arc<CudaStream>,
        role: Role,
        src: &CudaSlice<u8>,
        fmt: ProjQuant,
    ) -> Result<(CudaSlice<i8>, CudaSlice<u16>), GdnBlockError> {
        if fmt != ProjQuant::Q8_0 {
            return Err(GdnBlockError::UnsupportedQuant {
                role,
                found: fmt.ggml_type(),
                expected: GgmlType::Q8_0,
            });
        }
        let g = self.geometry;
        let elements = match role {
            Role::GdnQkv => g.hidden * g.conv_dim(),
            Role::GdnGate => g.hidden * g.value_dim(),
            Role::GdnOut => g.value_dim() * g.hidden,
            other => {
                return Err(GdnBlockError::MissingWeight {
                    role: other,
                    layer: 0,
                });
            }
        };
        let expected_bytes = elements / 32 * 34;
        if src.len() != expected_bytes {
            return Err(GdnBlockError::ShapeMismatch {
                what: "Q8_0 projection bytes",
                expected: expected_bytes,
                got: src.len(),
            });
        }
        let mut q = Cuda::alloc_zeros::<i8>(stream, elements)?;
        let mut sc = Cuda::alloc_zeros::<u16>(stream, elements / 32)?;
        self.mma
            .repack_q8_0_half(stream, src, &mut q, &mut sc, elements)
            .map_err(GdnBlockError::Mma)?;
        Ok((q, sc))
    }

    /// Keep this block's projections in fp32 at every width: a wide pass
    /// then takes the split tile a narrow one does instead of quantizing its
    /// activations, so any cut of a prompt into passes computes the same
    /// products. The repacked weights are still what is read.
    pub fn disable_tensor_cores(&mut self) {
        self.no_tensor_cores = true;
    }

    /// Whether a pass of `tokens` quantizes its activations for the integer
    /// tensor cores: [`Self::uses_tensor_cores`], unless turned off.
    pub fn takes_tensor_cores(&self, tokens: usize) -> bool {
        !self.no_tensor_cores && Self::uses_tensor_cores(tokens)
    }

    /// Repack a Q8_0 matrix of `elements` weights into the split int8 layout
    /// [`Self::project_repacked`] reads. `src` is the tensor as the file
    /// stores it and may be a transient upload.
    pub fn repack_q8_0(
        &self,
        stream: &Arc<CudaStream>,
        src: &CudaSlice<u8>,
        elements: usize,
    ) -> Result<(CudaSlice<i8>, CudaSlice<u16>), GdnBlockError> {
        let expected = elements / 32 * 34;
        if !elements.is_multiple_of(32) || src.len() != expected {
            return Err(GdnBlockError::ShapeMismatch {
                what: "Q8_0 matrix bytes",
                expected,
                got: src.len(),
            });
        }
        let mut q = Cuda::alloc_zeros::<i8>(stream, elements)?;
        let mut sc = Cuda::alloc_zeros::<u16>(stream, elements / 32)?;
        self.mma
            .repack_q8_0_half(stream, src, &mut q, &mut sc, elements)
            .map_err(GdnBlockError::Mma)?;
        Ok((q, sc))
    }

    /// Several projections of one activation `x` (`[tokens][k_dim]`) over
    /// repacked Q8_0 matrices, each `(quants, scales, out, n_rows)`.
    ///
    /// The dispatch is this block's own for its three projections: the
    /// integer tensor cores at [`Self::takes_tensor_cores`] widths, with the
    /// activation quantized once for all of them; the split GEMV at one
    /// token and its token tile between. Below the tensor-core width
    /// `k_dim` must be a multiple of 512 and every `n_rows` of 4.
    pub fn project_repacked(
        &mut self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        k_dim: usize,
        tokens: usize,
        outs: &mut [RepackedProjection<'_>],
    ) -> Result<(), GdnBlockError> {
        // `x` may be a wider pass's buffer holding `tokens` rows of it.
        if x.len() < tokens * k_dim {
            check_len("project repacked x", tokens * k_dim, x.len())?;
        }
        if self.takes_tensor_cores(tokens) {
            self.stage_activations(stream, x, tokens, k_dim)?;
            for (wq, ws, out, n_rows) in outs.iter_mut() {
                self.project_staged(stream, wq, ws, out, k_dim, *n_rows, tokens)?;
            }
        } else {
            for (wq, ws, out, n_rows) in outs.iter_mut() {
                self.launch_split_proj(stream, wq, ws, x, None, out, k_dim, *n_rows, tokens)?;
            }
        }
        Ok(())
    }

    /// Several projections of one activation `x` (`[tokens][k_dim]`) on the
    /// fp16 tensor cores, staging `x` once for all of them.
    ///
    /// Requires [`Self::enable_half_gemm`] to have been called and every shape
    /// reserved through [`Self::reserve_half`].
    pub fn project_half(
        &mut self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        k_dim: usize,
        tokens: usize,
        outs: &mut [(
            llmcuda_cuda::kernels::hgemm::HalfWeight<'_>,
            &mut CudaSlice<f32>,
            usize,
        )],
    ) -> Result<(), GdnBlockError> {
        if x.len() < tokens * k_dim {
            check_len("project half x", tokens * k_dim, x.len())?;
        }
        let half = self.half.as_mut().ok_or(GdnBlockError::ShapeMismatch {
            what: "project_half called without half GEMM enabled",
            expected: 1,
            got: 0,
        })?;
        half.stage(stream, x, tokens * k_dim)
            .map_err(GdnBlockError::Half)?;
        for (weight, out, n_rows) in outs.iter_mut() {
            half.project(stream, *weight, out, k_dim, *n_rows, tokens)
                .map_err(GdnBlockError::Half)?;
        }
        Ok(())
    }

    /// Length of the fp16 activation staging buffer, or 0 if half GEMM is off.
    pub fn half_stage_buf_len(&self) -> usize {
        self.half.as_ref().map_or(
            0,
            crate::models::qwen35moe::block::half::HalfStage::staged_len,
        )
    }

    /// Mutable access to the fp16 activation staging buffer for fused producers.
    pub fn half_stage_buf_mut(&mut self) -> Option<&mut CudaSlice<u16>> {
        self.half
            .as_mut()
            .and_then(crate::models::qwen35moe::block::half::HalfStage::staged_mut)
    }

    /// Disjoint borrow of `projected()` and the fp16 activation staging buffer.
    pub fn projected_and_half_stage_buf_mut(
        &mut self,
    ) -> Option<(&CudaSlice<f32>, &mut CudaSlice<u16>)> {
        let proj = self.scratch.as_ref().map(|s| &s.projected)?;
        let half = self
            .half
            .as_mut()
            .and_then(crate::models::qwen35moe::block::half::HalfStage::staged_mut)?;
        Some((proj, half))
    }

    /// Like [`Self::project_repacked`], assuming `half` is enabled and its
    /// fp16 activation buffer was already populated for `tokens * k_dim`.
    pub fn project_repacked_prestaged(
        &mut self,
        stream: &Arc<CudaStream>,
        k_dim: usize,
        tokens: usize,
        outs: &mut [RepackedProjection<'_>],
    ) -> Result<(), GdnBlockError> {
        for (wq, ws, out, n_rows) in outs.iter_mut() {
            self.project_staged(stream, wq, ws, out, k_dim, *n_rows, tokens)?;
        }
        Ok(())
    }

    /// Like [`Self::project_half`], assuming `half`'s fp16 activation buffer
    /// was already populated for `tokens * k_dim`.
    pub fn project_half_prestaged(
        &mut self,
        stream: &Arc<CudaStream>,
        k_dim: usize,
        tokens: usize,
        outs: &mut [(
            llmcuda_cuda::kernels::hgemm::HalfWeight<'_>,
            &mut CudaSlice<f32>,
            usize,
        )],
    ) -> Result<(), GdnBlockError> {
        let half = self.half.as_mut().ok_or(GdnBlockError::ShapeMismatch {
            what: "project_half_prestaged called without half GEMM enabled",
            expected: 1,
            got: 0,
        })?;
        for (weight, out, n_rows) in outs.iter_mut() {
            half.project(stream, *weight, out, k_dim, *n_rows, tokens)
                .map_err(GdnBlockError::Half)?;
        }
        Ok(())
    }

    /// One projection of `x` (`[tokens][k_dim]`) over a repacked Q8_0
    /// matrix in fp32, whatever the row count: the split GEMV and its token
    /// tile, which [`Self::project_repacked`] takes below the tensor-core
    /// width. For rows that are not a pass's positions — the MTP block's
    /// input is a row a stream — and so are not what that width is about.
    /// `k_dim` must be a multiple of 512 and `n_rows` of 4.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        self.launch_split_proj(stream, wq, ws, x, None, out, k_dim, n_rows, tokens)
    }

    /// Whether a batch of `tokens` should take the integer tensor-core path.
    ///
    /// Below a full token tile the MMA kernel runs its guarded path and the
    /// tensor cores are starved of arithmetic intensity, so the fp32 kernel —
    /// which has its own tile specialization for small batches — wins. Decode
    /// is one token and never comes near this.
    pub fn uses_tensor_cores(tokens: usize) -> bool {
        tokens >= MMA_SPLIT_TOKENS
    }

    /// The geometry this block was compiled for.
    pub fn geometry(&self) -> GdnGeometry {
        self.geometry
    }

    /// The norm, convolution and activation kernels, for callers that want to
    /// drive one step of the block in isolation.
    pub fn layer_ops(&self) -> &LayerOpsKernels {
        &self.layer_ops
    }

    /// A zeroed convolution cache and recurrent state for one sequence.
    pub fn state(&self, stream: &Arc<CudaStream>) -> Result<GdnState, GdnBlockError> {
        Ok(GdnState {
            conv: Cuda::alloc_zeros::<f32>(stream, self.geometry.conv_state_len())?,
            recurrent: Cuda::alloc_zeros::<f32>(stream, self.geometry.recurrent_state_len())?,
        })
    }

    /// Every intermediate the last [`Self::forward`] produced.
    ///
    /// `None` before the first call, because the scratch is sized on demand.
    ///
    /// With the fused prelude on (the default) a forward of more than one
    /// token does not write `conv_raw`, `conv_silu`, `q` or `k`: those four
    /// then hold whatever an earlier call left. Turn it off with
    /// [`Self::set_fused_prelude`] before a forward whose trace is read.
    /// Likewise `final_output` at tensor-core width under
    /// [`Self::set_fused_tail`].
    /// `linear_attn_out-N` of the last forward: the block's output before
    /// its residual add. What `qwen4exp` reads, since its residual is the
    /// stream combine's to add.
    pub fn projected(&self) -> Option<&CudaSlice<f32>> {
        self.scratch.as_ref().map(|s| &s.projected)
    }

    pub fn trace(&self) -> Option<GdnTrace<'_>> {
        let s = self.scratch.as_ref()?;
        Some(GdnTrace {
            attn_norm: &s.normed,
            qkv_mixed: &s.qkv,
            conv_raw: &s.conv_raw,
            conv_silu: &s.conv_silu,
            q: &s.q,
            k: &s.k,
            v: &s.v,
            z: &s.z,
            alpha: &s.alpha,
            a_softplus: &s.a_softplus,
            log_decay: &s.log_decay,
            beta_raw: &s.beta_raw,
            beta: &s.beta,
            core: &s.core,
            final_output: &s.final_output,
            linear_attn_out: &s.projected,
            mixer: self.mixer,
        })
    }

    /// Run the whole block: `out = mixer(rmsnorm(hidden)) + hidden`.
    ///
    /// `hidden` and `out` are `[tokens][hidden]` and their length fixes the
    /// token count. `state` is advanced in place — both the convolution cache
    /// and the recurrent state — so calling this once with 19 tokens and
    /// calling it nineteen times with one token each must produce the same
    /// outputs, which is what `gdn_block.rs` checks.
    ///
    /// A single token takes the recurrent form and anything longer takes the
    /// chunked form, which is the same dispatch `build_delta_net` makes.
    pub fn forward(
        &mut self,
        stream: &Arc<CudaStream>,
        weights: &GdnLayerWeights,
        int8: Option<&GdnLayerInt8>,
        state: &mut GdnState,
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<Mixer, GdnBlockError> {
        let g = self.geometry;
        if !hidden.len().is_multiple_of(g.hidden) || hidden.is_empty() {
            return Err(GdnBlockError::ShapeMismatch {
                what: "forward hidden",
                expected: g.hidden,
                got: hidden.len(),
            });
        }
        let tokens = hidden.len() / g.hidden;
        check_len("forward out", tokens * g.hidden, out.len())?;
        if tokens > g.max_tokens {
            return Err(GdnBlockError::Chunked(GdnChunkedError::SequenceTooLong {
                seq_len: tokens,
                capacity: g.max_tokens,
            }));
        }

        // A pass may run fewer rows than its scratch was built for
        // (`Forward::run_prefix`): it then runs on exact-length views of that
        // scratch rather than reallocating it on every piece.
        if self.scratch.as_ref().is_none_or(|s| s.tokens < tokens) {
            self.scratch = Some(Scratch::new(stream, &g, tokens)?);
        }
        // Split the borrow: the scratch is `&mut` for the whole body while the
        // kernels are `&`, and the launch helpers below take `&self`.
        let mut scratch = self.scratch.take().expect("scratch was just installed");
        if scratch.tokens > tokens {
            // SAFETY: `tokens < scratch.tokens`, and the view is dropped (as a
            // `ManuallyDrop`, freeing nothing) before `scratch` is put back.
            let mut view = unsafe { scratch.view(stream, tokens) };
            let result = self.run(stream, weights, int8, state, hidden, out, &mut view, tokens);
            self.scratch = Some(scratch);
            result?;
            return Ok(self.mixer);
        }

        let result = self.run(
            stream,
            weights,
            int8,
            state,
            hidden,
            out,
            &mut scratch,
            tokens,
        );
        self.scratch = Some(scratch);
        result?;
        Ok(self.mixer)
    }

    /// Batched decode: `states.len()` independent one-token sequences,
    /// advanced by amortizing every weight-bound projection across all of
    /// them and looping only the two steps that are intrinsically
    /// per-sequence.
    ///
    /// # Why this is a different method rather than `forward` at `tokens > 1`
    ///
    /// [`Self::forward`] treats every token beyond the first as a
    /// *continuation of the same sequence*: the causal convolution slides one
    /// window across all of them and the delta rule folds them in temporal
    /// order into one recurrent matrix (the chunked form, dispatched by
    /// [`Self::mix`]). That is correct for a prefill and wrong here — a
    /// four-token batch of four different sequences' next token is not four
    /// consecutive positions of one sequence, and folding them through one
    /// state would answer sequence 1's query with sequence 0's history.
    ///
    /// What *is* shared across sequences is every weight: the norm, the qkv
    /// and gate projections, the alpha/beta gate projections and the output
    /// projection contract the same matrices against every token regardless
    /// of which sequence it belongs to, and have no notion of state at all.
    /// Those run once over the whole `[states.len()][hidden]` batch, taking
    /// the same tiled kernel a `states.len()`-token prefill chunk would (see
    /// `GDN_PROJ_TILED` in the module source) — the weight is read once
    /// instead of once per sequence, which is the entire win batched decode
    /// was built for.
    ///
    /// The causal convolution and the delta-rule update are the two steps
    /// that read and write a *sequence's own* state, so they cannot be
    /// batched into one kernel call without a device-side index into
    /// `states` that no kernel in this workspace has (see
    /// `crate::device::cuda::viewslice`). They loop instead, one call per sequence, each
    /// over a **one-token** slice of the batch buffer — [`GdnKernels::step`]
    /// is a fixed-size `O(value_heads * head_dim^2)` update with no weight
    /// traffic at all, so the loop costs `states.len()` small launches, not
    /// `states.len()` weight re-reads. Every call in the loop is captured
    /// into the same CUDA graph as the batched calls around it when this
    /// runs inside [`crate::models::qwen35moe::forward::Forward::capture_batch_step`], so the
    /// loop's *host* overhead — issuing `states.len()` launches instead of
    /// one — is paid once, at capture time, not on every replay.
    ///
    /// `hidden` and `out` are `[states.len()][hidden]`; token `i` belongs to
    /// `states[i]` and both must be the same length. Every state must already
    /// carry that sequence's Gated DeltaNet history, exactly as
    /// [`Self::forward`] expects — a fresh or [`GdnState`]-reset state starts
    /// that sequence cold.
    pub fn forward_batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        weights: &GdnLayerWeights,
        int8: Option<&GdnLayerInt8>,
        states: &mut [&mut GdnState],
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let tokens = states.len();
        check_len("batch decode hidden", tokens * g.hidden, hidden.len())?;
        check_len("batch decode out", tokens * g.hidden, out.len())?;
        if tokens == 0 {
            return Ok(());
        }
        if tokens > g.max_tokens {
            return Err(GdnBlockError::Chunked(GdnChunkedError::SequenceTooLong {
                seq_len: tokens,
                capacity: g.max_tokens,
            }));
        }

        if self.scratch.as_ref().map(|s| s.tokens) != Some(tokens) {
            self.scratch = Some(Scratch::new(stream, &g, tokens)?);
        }
        let mut scratch = self.scratch.take().expect("scratch was just installed");
        let result =
            self.run_batch_decode(stream, weights, int8, states, hidden, out, &mut scratch);
        self.scratch = Some(scratch);
        result
    }

    /// Batched prefill over equal-length, sequence-major chunks.
    ///
    /// `hidden` and `out` are
    /// `[states.len()][chunk_tokens][hidden]`. Every projection, norm and
    /// elementwise operation runs once over the flattened row axis, while the
    /// causal convolution and delta-rule scan run once per contiguous
    /// sequence chunk against that sequence's independent state. Thus no
    /// weight-bound projection is repeated merely because the rows belong to
    /// different sequences.
    ///
    /// `chunk_tokens` is explicit because a flat device allocation carries no
    /// sequence-boundary metadata. It may be one (equivalent in meaning to
    /// batched decode), although prefill callers normally provide a longer
    /// chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_prefill(
        &mut self,
        stream: &Arc<CudaStream>,
        weights: &GdnLayerWeights,
        int8: Option<&GdnLayerInt8>,
        states: &mut [&mut GdnState],
        chunk_tokens: usize,
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let tokens =
            states
                .len()
                .checked_mul(chunk_tokens)
                .ok_or(GdnBlockError::ShapeMismatch {
                    what: "batch prefill hidden",
                    expected: usize::MAX,
                    got: hidden.len(),
                })?;
        check_len("batch prefill hidden", tokens * g.hidden, hidden.len())?;
        check_len("batch prefill out", tokens * g.hidden, out.len())?;
        if states.is_empty() {
            return Ok(());
        }
        if chunk_tokens == 0 {
            return Err(GdnBlockError::ShapeMismatch {
                what: "batch prefill chunk tokens",
                expected: 1,
                got: 0,
            });
        }
        if chunk_tokens > g.max_tokens {
            return Err(GdnBlockError::Chunked(GdnChunkedError::SequenceTooLong {
                seq_len: chunk_tokens,
                capacity: g.max_tokens,
            }));
        }

        if self.scratch.as_ref().map(|s| s.tokens) != Some(tokens) {
            self.scratch = Some(Scratch::new(stream, &g, tokens)?);
        }
        let mut scratch = self.scratch.take().expect("scratch was just installed");
        let result = self.run_batch_prefill(
            stream,
            weights,
            int8,
            states,
            chunk_tokens,
            hidden,
            out,
            &mut scratch,
        );
        self.scratch = Some(scratch);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn project_qkv_gate(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        tc: Option<&GdnLayerInt8>,
        s: &mut Scratch,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let wide = self.takes_tensor_cores(tokens);
        let qkv_i8 = tc.and_then(|t| t.qkv_opt());
        let gate_i8 = tc.and_then(|t| t.gate_opt());

        if wide && self.half.is_some() {
            let qkv_hw = gdn_half_weight(qkv_i8, w.qkv.as_ref(), w.qkv_fmt);
            let gate_hw = gdn_half_weight(gate_i8, w.gate.as_ref(), w.gate_fmt);
            if (qkv_hw.is_some() || gate_hw.is_some())
                && let Some(h) = self.half.as_mut()
            {
                h.stage(stream, &s.normed, tokens * g.hidden)
                    .map_err(GdnBlockError::Half)?;
            }
            match (qkv_hw, self.half.as_mut()) {
                (Some(hw), Some(h)) => h
                    .project(stream, hw, &mut s.qkv, g.hidden, g.conv_dim(), tokens)
                    .map_err(GdnBlockError::Half)?,
                _ => self.project(
                    stream,
                    w.qkv_projection()?,
                    &s.normed,
                    &mut s.qkv,
                    g.hidden,
                    g.conv_dim(),
                    tokens,
                )?,
            }
            match (gate_hw, self.half.as_mut()) {
                (Some(hw), Some(h)) => h
                    .project(stream, hw, &mut s.z, g.hidden, g.value_dim(), tokens)
                    .map_err(GdnBlockError::Half)?,
                _ => self.project(
                    stream,
                    w.gate_projection()?,
                    &s.normed,
                    &mut s.z,
                    g.hidden,
                    g.value_dim(),
                    tokens,
                )?,
            }
            return Ok(());
        }

        if wide {
            if qkv_i8.is_some() || gate_i8.is_some() {
                self.quantize_activations(stream, &s.normed, tokens, g.hidden)?;
            }
            if let Some((wq, ws)) = qkv_i8 {
                self.project_staged(stream, wq, ws, &mut s.qkv, g.hidden, g.conv_dim(), tokens)?;
            } else {
                self.project(
                    stream,
                    w.qkv_projection()?,
                    &s.normed,
                    &mut s.qkv,
                    g.hidden,
                    g.conv_dim(),
                    tokens,
                )?;
            }
            if let Some((wq, ws)) = gate_i8 {
                self.project_staged(stream, wq, ws, &mut s.z, g.hidden, g.value_dim(), tokens)?;
            } else {
                self.project(
                    stream,
                    w.gate_projection()?,
                    &s.normed,
                    &mut s.z,
                    g.hidden,
                    g.value_dim(),
                    tokens,
                )?;
            }
            return Ok(());
        }

        if let (Some((qkv_q, qkv_s)), Some((gate_q, gate_s))) = (qkv_i8, gate_i8) {
            self.project_split_pair(
                stream,
                (qkv_q, qkv_s, &mut s.qkv, g.conv_dim()),
                (gate_q, gate_s, &mut s.z, g.value_dim()),
                &s.normed,
                g.hidden,
                tokens,
            )?;
            return Ok(());
        }
        if let Some((wq, ws)) = qkv_i8 {
            self.launch_split_proj(
                stream,
                wq,
                ws,
                &s.normed,
                None,
                &mut s.qkv,
                g.hidden,
                g.conv_dim(),
                tokens,
            )?;
        } else {
            self.project(
                stream,
                w.qkv_projection()?,
                &s.normed,
                &mut s.qkv,
                g.hidden,
                g.conv_dim(),
                tokens,
            )?;
        }
        if let Some((wq, ws)) = gate_i8 {
            self.launch_split_proj(
                stream,
                wq,
                ws,
                &s.normed,
                None,
                &mut s.z,
                g.hidden,
                g.value_dim(),
                tokens,
            )?;
        } else {
            self.project(
                stream,
                w.gate_projection()?,
                &s.normed,
                &mut s.z,
                g.hidden,
                g.value_dim(),
                tokens,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn project_out_residual(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        tc: Option<&GdnLayerInt8>,
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        s: &mut Scratch,
        tokens: usize,
        staged: bool,
        fuse_residual_narrow: bool,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let wide = self.takes_tensor_cores(tokens);
        let out_i8 = tc.and_then(|t| t.out_opt());

        if wide && self.half.is_some() {
            match (
                gdn_half_weight(out_i8, w.out.as_ref(), w.out_fmt),
                self.half.as_mut(),
            ) {
                (Some(hw), Some(h)) => {
                    h.stage(stream, &s.final_output, tokens * g.value_dim())
                        .map_err(GdnBlockError::Half)?;
                    h.project(
                        stream,
                        hw,
                        &mut s.projected,
                        g.value_dim(),
                        g.hidden,
                        tokens,
                    )
                    .map_err(GdnBlockError::Half)?;
                }
                _ => self.project(
                    stream,
                    w.out_projection()?,
                    &s.final_output,
                    &mut s.projected,
                    g.value_dim(),
                    g.hidden,
                    tokens,
                )?,
            }
            self.layer_ops
                .add(stream, &s.projected, hidden, out, tokens * g.hidden)?;
            return Ok(());
        }

        if wide {
            if let Some((wq, ws)) = out_i8 {
                if !staged {
                    self.quantize_activations(stream, &s.final_output, tokens, g.value_dim())?;
                }
                self.project_staged(
                    stream,
                    wq,
                    ws,
                    &mut s.projected,
                    g.value_dim(),
                    g.hidden,
                    tokens,
                )?;
            } else {
                self.project(
                    stream,
                    w.out_projection()?,
                    &s.final_output,
                    &mut s.projected,
                    g.value_dim(),
                    g.hidden,
                    tokens,
                )?;
            }
            self.layer_ops
                .add(stream, &s.projected, hidden, out, tokens * g.hidden)?;
            return Ok(());
        }

        if let Some((wq, ws)) = out_i8 {
            if fuse_residual_narrow {
                self.project_split_add(
                    stream,
                    wq,
                    ws,
                    &s.final_output,
                    hidden,
                    &mut s.projected,
                    out,
                    g.value_dim(),
                    g.hidden,
                    tokens,
                )?;
                return Ok(());
            }
            self.launch_split_proj(
                stream,
                wq,
                ws,
                &s.final_output,
                None,
                &mut s.projected,
                g.value_dim(),
                g.hidden,
                tokens,
            )?;
        } else {
            self.project(
                stream,
                w.out_projection()?,
                &s.final_output,
                &mut s.projected,
                g.value_dim(),
                g.hidden,
                tokens,
            )?;
        }
        self.layer_ops
            .add(stream, &s.projected, hidden, out, tokens * g.hidden)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch_prefill(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        tc: Option<&GdnLayerInt8>,
        states: &mut [&mut GdnState],
        chunk_tokens: usize,
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        s: &mut Scratch,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let tokens = states.len() * chunk_tokens;
        let wide = self.takes_tensor_cores(tokens);

        let gates_ready = self.normalize_input(stream, hidden, w, s, tokens)?;
        self.project_qkv_gate(stream, w, tc, s, tokens)?;

        // At prefill width the convolution, the SiLU with its split, the q/k
        // normalization and the scan's decay are one launch
        // (`gdn_scan_prelude`): three walks over the 8,192-wide stream become
        // one. It leaves `conv_raw`, `conv_silu`, `q` and `k` unwritten, which
        // only a trace of [`Self::forward`] reads, and feeds the folded scan.
        let fused_prelude = self.fused_prelude
            && self.chunked.scan_fold()
            && chunk_tokens > 1
            && states.len() <= llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH;
        if fused_prelude {
            if !gates_ready {
                self.alpha_beta_gates(
                    stream,
                    &w.alpha,
                    &w.beta,
                    &s.normed,
                    &w.dt_bias,
                    &w.a,
                    &mut s.alpha,
                    &mut s.beta_raw,
                    &mut s.a_softplus,
                    &mut s.log_decay,
                    &mut s.beta,
                    tokens,
                )?;
            }
            let conv_dim = g.conv_dim();
            let conv_chunk = chunk_tokens * conv_dim;
            check_len(
                "prelude conv weight",
                conv_dim * g.conv_kernel,
                w.conv1d.len(),
            )?;
            let state_ptrs: Vec<u64> = states
                .iter()
                .map(|state| Cuda::address(&state.recurrent, stream).raw())
                .collect();
            let cache_ptrs: Vec<u64> = states
                .iter()
                .map(|state| {
                    check_len("prelude conv cache", g.conv_state_len(), state.conv.len())
                        .map(|()| Cuda::address(&state.conv, stream).raw())
                })
                .collect::<Result<_, _>>()?;
            // SAFETY: each recurrent pointer is a live
            // `[value_heads][head_dim][head_dim]` state and each cache
            // pointer a live `[conv_dim][conv_kernel - 1]` window, length-
            // checked just above, all held mutably through `states` for this
            // call and distinct. The flattened buffers are
            // `[states.len()][chunk_tokens][width]` per `Scratch::new`.
            unsafe {
                self.chunked.prelude_scan_batch_raw(
                    stream,
                    &mut self.chunked_scratch,
                    &state_ptrs,
                    &cache_ptrs,
                    &s.qkv,
                    &w.conv1d,
                    g.conv_kernel,
                    &mut s.v,
                    &s.log_decay,
                    &s.beta,
                    &mut s.core,
                    chunk_tokens,
                )?;
            }
            // The caches advance after the launch that read them old.
            for (seq, state) in states.iter_mut().enumerate() {
                // SAFETY: sequence-major layout partitions the flattened
                // projection into `states.len()` disjoint chunks.
                let x = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.qkv,
                        seq * conv_chunk,
                        conv_chunk,
                    )
                };
                self.layer_ops.conv1d_advance_state(
                    stream,
                    &x,
                    &mut state.conv,
                    chunk_tokens,
                    conv_dim,
                    g.conv_kernel,
                )?;
            }
        } else {
            let conv_dim = g.conv_dim();
            let conv_chunk = chunk_tokens * conv_dim;
            for (seq, state) in states.iter_mut().enumerate() {
                let offset = seq * conv_chunk;
                // SAFETY: sequence-major layout partitions both flattened buffers
                // into `states.len()` disjoint chunks of `conv_chunk` elements.
                let x = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &s.qkv, offset, conv_chunk)
                };
                let mut y = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.conv_raw,
                        offset,
                        conv_chunk,
                    )
                };
                self.layer_ops.conv1d(
                    stream,
                    &x,
                    &w.conv1d,
                    &mut state.conv,
                    &mut y,
                    chunk_tokens,
                    conv_dim,
                    g.conv_kernel,
                )?;
            }
            self.silu_split_qkv(
                stream,
                &s.conv_raw,
                &mut s.conv_silu,
                &mut s.q,
                &mut s.k,
                &mut s.v,
                tokens,
            )?;
            if !gates_ready {
                self.alpha_beta_gates(
                    stream,
                    &w.alpha,
                    &w.beta,
                    &s.normed,
                    &w.dt_bias,
                    &w.a,
                    &mut s.alpha,
                    &mut s.beta_raw,
                    &mut s.a_softplus,
                    &mut s.log_decay,
                    &mut s.beta,
                    tokens,
                )?;
            }

            // The scans share no data across sequences, and each is a 44%-
            // occupancy whole-chunk sequential walk — serializing them on one
            // stream was pure wall time. One launch runs every sequence's scan
            // concurrently; above the kernel's pointer-slot count, or at a
            // one-token chunk (where `mix` routes to the recurrent kernel and
            // must keep doing so), the per-sequence path below is the same
            // arithmetic.
            let key_chunk = chunk_tokens * g.key_dim();
            let value_chunk = chunk_tokens * g.value_dim();
            let heads_chunk = chunk_tokens * g.value_heads;
            if chunk_tokens > 1 && states.len() <= llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH {
                let state_ptrs: Vec<u64> = states
                    .iter()
                    .map(|state| Cuda::address(&state.recurrent, stream).raw())
                    .collect();
                // SAFETY: each pointer is a live
                // `[value_heads][head_dim][head_dim]` recurrent state held
                // mutably through `states` for this call, all distinct; the
                // flattened buffers are `[states.len()][chunk_tokens][width]`
                // per `Scratch::new` and the length checks above.
                unsafe {
                    self.chunked.scan_batch_raw(
                        stream,
                        &mut self.chunked_scratch,
                        &state_ptrs,
                        &s.q,
                        &s.k,
                        &s.v,
                        &s.log_decay,
                        &s.beta,
                        &mut s.core,
                        chunk_tokens,
                    )?;
                }
            } else {
                for (seq, state) in states.iter_mut().enumerate() {
                    // SAFETY: each offset and length describes the corresponding
                    // sequence's disjoint contiguous chunk in the flattened
                    // scratch.
                    let q = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.q,
                            seq * key_chunk,
                            key_chunk,
                        )
                    };
                    let k = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.k,
                            seq * key_chunk,
                            key_chunk,
                        )
                    };
                    let v = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.v,
                            seq * value_chunk,
                            value_chunk,
                        )
                    };
                    let decay = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.log_decay,
                            seq * heads_chunk,
                            heads_chunk,
                        )
                    };
                    let beta = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.beta,
                            seq * heads_chunk,
                            heads_chunk,
                        )
                    };
                    let mut core = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.core,
                            seq * value_chunk,
                            value_chunk,
                        )
                    };
                    self.mix(
                        stream,
                        state,
                        &q,
                        &k,
                        &v,
                        &decay,
                        &beta,
                        &mut core,
                        chunk_tokens,
                    )?;
                }
            }
        }

        // At tensor-core width the norm writes the output projection's int8
        // operand itself and `core_norm` and `final_output` are not written:
        // see `rms_norm_swiglu_q8_rows`.
        let staged = wide
            && tc.and_then(|t| t.out_opt()).is_some()
            && self.norm_swiglu_staged(stream, w, s, tokens)?;
        if !staged {
            self.output_gate(stream, w, s, tokens)?;
        }
        self.project_out_residual(stream, w, tc, hidden, out, s, tokens, staged, false)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        tc: Option<&GdnLayerInt8>,
        states: &mut [&mut GdnState],
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        s: &mut Scratch,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let tokens = states.len();

        // 1. attn_norm-N, over every sequence's row.
        let gates_ready = self.normalize_input(stream, hidden, w, s, tokens)?;

        // 2. linear_attn_qkv_mixed-N and z-N. No state, so this is exactly
        //    the batched form `run` already has for a multi-token prefill —
        //    the weight is read once for the whole batch regardless of how
        //    many distinct sequences the tokens belong to.
        self.project_qkv_gate(stream, w, tc, s, tokens)?;

        // 3. conv_output_raw-N. The short causal convolution reads and
        //    advances *each sequence's own* window, so it cannot batch over
        //    the token axis the projections batch over — but it can batch
        //    over the *launch*: one grid.y slice per sequence, per-sequence
        //    conv caches as pointer slots. Above the kernel's slot count it
        //    falls back to one launch per sequence, same arithmetic.
        //
        //    Under the slot count, step 4's SiLU and split ride in the same
        //    launch: the thread that convolves a channel gates its own
        //    accumulator, so `conv_raw` is written for the trace and never
        //    read back. See `gdn_conv_silu_split_step_batch`.
        let conv_dim = g.conv_dim();
        if tokens <= llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH {
            let conv_ptrs: Vec<u64> = states
                .iter()
                .map(|state| Cuda::address(&state.conv, stream).raw())
                .collect();
            // SAFETY: each pointer is a live `[conv_dim][conv_kernel - 1]`
            // conv cache held mutably through `states` for this call, all
            // distinct sequences; `s.qkv` and `s.conv_raw` are
            // `[tokens][conv_dim]`, checked by `Scratch::new`.
            unsafe {
                self.conv_silu_split_step_batch_raw(
                    stream,
                    &s.qkv,
                    &w.conv1d,
                    &conv_ptrs,
                    &mut s.conv_raw,
                    &mut s.conv_silu,
                    &mut s.q,
                    &mut s.k,
                    &mut s.v,
                )?;
            }
        } else {
            for (i, state) in states.iter_mut().enumerate() {
                // SAFETY: `i < tokens` and `conv_dim` is `s.qkv`'s and
                // `s.conv_raw`'s per-token width, checked by `Scratch::new`
                // against the same `tokens * conv_dim` this loop covers.
                let x = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &s.qkv, i * conv_dim, conv_dim)
                };
                let mut y = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.conv_raw,
                        i * conv_dim,
                        conv_dim,
                    )
                };
                self.layer_ops.conv1d(
                    stream,
                    &x,
                    &w.conv1d,
                    &mut state.conv,
                    &mut y,
                    1,
                    conv_dim,
                    g.conv_kernel,
                )?;
            }

            // 4. conv_output_silu-N and the q/k/v split, for the widths the
            //    fused launch above does not cover. No state: every element
            //    of `s.conv_raw` — now correctly one sequence's own window
            //    per token, from step 3 — is read exactly once, so this
            //    batches over every sequence in one launch.
            self.silu_split_qkv(
                stream,
                &s.conv_raw,
                &mut s.conv_silu,
                &mut s.q,
                &mut s.k,
                &mut s.v,
                tokens,
            )?;
        }

        // 5. alpha-N / a_softplus-N / gate-N and beta-N / beta_sigmoid-N. No
        //    state, batches the same way step 2 does.
        if !gates_ready {
            self.alpha_beta_gates(
                stream,
                &w.alpha,
                &w.beta,
                &s.normed,
                &w.dt_bias,
                &w.a,
                &mut s.alpha,
                &mut s.beta_raw,
                &mut s.a_softplus,
                &mut s.log_decay,
                &mut s.beta,
                tokens,
            )?;
        }

        // 6. The delta rule — the other half of what step 3 could not batch
        //    over the token axis, batched over the launch the same way: the
        //    q/k/v/gate/core buffers are already `[tokens][width]`
        //    sequence-major, so one launch pair normalizes and advances every
        //    sequence, each against its own state pointer slot. Above the
        //    slot count, one launch pair per sequence, same arithmetic.
        let key_dim = g.key_dim();
        let value_dim = g.value_dim();
        let value_heads = g.value_heads;
        if tokens <= llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH {
            let state_ptrs: Vec<u64> = states
                .iter()
                .map(|state| Cuda::address(&state.recurrent, stream).raw())
                .collect();
            // SAFETY: each pointer is a live
            // `[value_heads][head_dim][head_dim]` recurrent state held
            // mutably through `states` for this call, all distinct; every
            // batch buffer is `[tokens][width]` per `Scratch::new`.
            unsafe {
                self.recurrent.step_batch_raw(
                    stream,
                    &mut self.recurrent_scratch,
                    &state_ptrs,
                    &s.q,
                    &s.k,
                    &s.v,
                    &s.log_decay,
                    &s.beta,
                    &mut s.core,
                )?;
            }
        } else {
            for (i, state) in states.iter_mut().enumerate() {
                // SAFETY: as the convolution fallback above, with each
                // buffer's own per-token width, all checked by
                // `Scratch::new` against `tokens * width`.
                let q = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &s.q, i * key_dim, key_dim)
                };
                let k = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &s.k, i * key_dim, key_dim)
                };
                let v = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &s.v, i * value_dim, value_dim)
                };
                let log_decay = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.log_decay,
                        i * value_heads,
                        value_heads,
                    )
                };
                let beta = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.beta,
                        i * value_heads,
                        value_heads,
                    )
                };
                let mut core_out = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.core,
                        i * value_dim,
                        value_dim,
                    )
                };
                self.recurrent.step(
                    stream,
                    &mut self.recurrent_scratch,
                    &mut state.recurrent,
                    &q,
                    &k,
                    &v,
                    &log_decay,
                    &beta,
                    &mut core_out,
                )?;
            }
        }

        // 7. final_output-N = ssm_norm(core) * silu(z). No state: batches
        //    over every sequence's now-correct `core` row from step 6.
        self.output_gate(stream, w, s, tokens)?;

        // 8/9. linear_attn_out-N, then attn_residual-N. No state, batches the
        //      same way step 2 does.
        self.project_out_residual(stream, w, tc, hidden, out, s, tokens, false, true)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        tc: Option<&GdnLayerInt8>,
        state: &mut GdnState,
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        s: &mut Scratch,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let wide = self.takes_tensor_cores(tokens);

        // 1. attn_norm-N
        let gates_ready = self.normalize_input(stream, hidden, w, s, tokens)?;

        // 2. linear_attn_qkv_mixed-N, and the output gate z-N alongside it.
        self.project_qkv_gate(stream, w, tc, s, tokens)?;

        // 3-7 in two launches at more than one token: `gdn_scan_prelude`
        // convolves, activates, splits and normalizes, and the scan follows.
        // See `run_batch_prefill`, which is this with more than one state.
        // `conv_raw`, `conv_silu`, `q` and `k` are not written on this path;
        // a caller that wants them traced turns it off
        // ([`Self::set_fused_prelude`]).
        if self.fused_prelude && self.chunked.scan_fold() && tokens > 1 {
            if !gates_ready {
                self.alpha_beta_gates(
                    stream,
                    &w.alpha,
                    &w.beta,
                    &s.normed,
                    &w.dt_bias,
                    &w.a,
                    &mut s.alpha,
                    &mut s.beta_raw,
                    &mut s.a_softplus,
                    &mut s.log_decay,
                    &mut s.beta,
                    tokens,
                )?;
            }
            check_len(
                "prelude conv weight",
                g.conv_dim() * g.conv_kernel,
                w.conv1d.len(),
            )?;
            check_len("prelude conv cache", g.conv_state_len(), state.conv.len())?;
            check_len(
                "prelude recurrent state",
                g.recurrent_state_len(),
                state.recurrent.len(),
            )?;
            let state_ptr = [Cuda::address(&state.recurrent, stream).raw()];
            let cache_ptr = [Cuda::address(&state.conv, stream).raw()];
            // SAFETY: both pointers are live allocations of the geometry's
            // lengths, checked just above and held mutably through `state`
            // for this call; the scratch buffers are `[tokens][width]` per
            // `Scratch::new`.
            unsafe {
                self.chunked.prelude_scan_batch_raw(
                    stream,
                    &mut self.chunked_scratch,
                    &state_ptr,
                    &cache_ptr,
                    &s.qkv,
                    &w.conv1d,
                    g.conv_kernel,
                    &mut s.v,
                    &s.log_decay,
                    &s.beta,
                    &mut s.core,
                    tokens,
                )?;
            }
            self.layer_ops.conv1d_advance_state(
                stream,
                &s.qkv,
                &mut state.conv,
                tokens,
                g.conv_dim(),
                g.conv_kernel,
            )?;
            self.mixer = Mixer::Chunked;
        } else {
            // 3/4. conv_output_raw-N, then conv_output_silu-N. The convolution
            // advances the cache, which is why it must run once per batch and not
            // once per comparison.
            self.layer_ops.conv1d(
                stream,
                &s.qkv,
                &w.conv1d,
                &mut state.conv,
                &mut s.conv_raw,
                tokens,
                g.conv_dim(),
                g.conv_kernel,
            )?;
            // 5. conv_output_silu-N and q/k/v in one launch: the split reads every
            //    element of the SiLU's output exactly once, so it can apply the
            //    nonlinearity on the way through.
            self.silu_split_qkv(
                stream,
                &s.conv_raw,
                &mut s.conv_silu,
                &mut s.q,
                &mut s.k,
                &mut s.v,
                tokens,
            )?;

            // 6. alpha-N / a_softplus-N / gate-N and beta-N / beta_sigmoid-N.
            //    One launch: both projections read the same `normed` and the
            //    gates read nothing but their outputs.
            if !gates_ready {
                self.alpha_beta_gates(
                    stream,
                    &w.alpha,
                    &w.beta,
                    &s.normed,
                    &w.dt_bias,
                    &w.a,
                    &mut s.alpha,
                    &mut s.beta_raw,
                    &mut s.a_softplus,
                    &mut s.log_decay,
                    &mut s.beta,
                    tokens,
                )?;
            }

            // 7. The delta rule.
            self.mixer = self.mix(
                stream,
                state,
                &s.q,
                &s.k,
                &s.v,
                &s.log_decay,
                &s.beta,
                &mut s.core,
                tokens,
            )?;
        }

        // 8. final_output-N = ssm_norm(core) * silu(z). One launch: the norm's
        //    grid is one block per head-row and the multiply is elementwise
        //    over the same rows, so it rides along in the norm's second pass.
        // At tensor-core width the norm writes the output projection's int8
        // operand itself and `core_norm` and `final_output` are not written:
        // see `rms_norm_swiglu_q8_rows`.
        let staged = wide
            && tc.and_then(|t| t.out_opt()).is_some()
            && self.norm_swiglu_staged(stream, w, s, tokens)?;
        if !staged {
            self.output_gate(stream, w, s, tokens)?;
        }

        // 9/10. linear_attn_out-N, then attn_residual-N.
        //
        // This contracts over `value_dim`, not `hidden`, and reads the gated
        // core output rather than the normed input — so it re-quantizes rather
        // than reusing what step 2 produced.
        self.project_out_residual(stream, w, tc, hidden, out, s, tokens, staged, true)?;
        Ok(())
    }

    /// Quantize `x` to int8 for the projections that take the tensor-core path.
    ///
    /// Called **twice** per layer, not once. `qkv` and `gate` both read the
    /// normed activations and contract over `hidden`, so they share a single
    /// quantization; `out` reads the gated core output and contracts over
    /// `value_dim`, so it needs its own. Only the first sharing is a saving —
    /// the second call genuinely re-quantizes different data.
    ///
    /// The buffer is allocated once, at the *widest* contraction the block
    /// runs, and the narrower call reuses the front of it. Sizing it to
    /// whichever call happens to come first would make the second call
    /// reallocate mid-pass, which `AGENTS.md` rule 6 forbids.
    /// Make the int8 activation buffers hold at least `tokens * k_dim`.
    fn ensure_xq(
        &mut self,
        stream: &Arc<CudaStream>,
        tokens: usize,
        k_dim: usize,
    ) -> Result<(), GdnBlockError> {
        let need = tokens * k_dim;
        // The block's own projections contract over at most `widest`; a
        // caller's ([`Self::project_repacked`]) may be wider.
        let widest = (tokens * self.geometry.hidden.max(self.geometry.value_dim())).max(need);
        let have = self.xq.as_ref().is_some_and(|(q, _)| q.len() >= need);
        if !have {
            self.xq = Some((
                Cuda::alloc_zeros::<i8>(stream, widest)?,
                Cuda::alloc_zeros::<f32>(stream, widest / QK8_0)?,
            ));
        }
        Ok(())
    }

    /// The output norm, its SwiGLU and the output projection's activation
    /// quantization in one launch, when this block is set up for it.
    ///
    /// `Ok(true)` means the int8 operand [`Self::project_staged`] reads is
    /// staged and `core_norm` and `final_output` were **not** written;
    /// `Ok(false)` means nothing was launched and the caller runs the norm
    /// and the staging itself. It stands down for the fp16 projection path,
    /// whose operand is not int8, and when turned off
    /// ([`Self::set_fused_tail`]).
    fn norm_swiglu_staged(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        s: &Scratch,
        tokens: usize,
    ) -> Result<bool, GdnBlockError> {
        // The fused form quantizes `silu(z) * norm`; the sigmoid gate takes
        // the two-launch path.
        if !self.fused_tail || self.half.is_some() || self.geometry.sigmoid_gate {
            return Ok(false);
        }
        let g = self.geometry;
        self.ensure_xq(stream, tokens, g.value_dim())?;
        let (q, sc) = self.xq.as_mut().expect("just allocated");
        Ok(self.layer_ops.rms_norm_swiglu_quantize(
            stream,
            &s.core,
            &w.ssm_norm,
            &s.z,
            q,
            sc,
            tokens * g.value_heads,
            g.head_dim,
            g.rms_eps,
        )?)
    }

    /// `final_output-N = ssm_norm(core) * gate(z)`, with the gate the
    /// geometry names: `silu` for Qwen3.5, `sigmoid` for Qwen4.
    fn output_gate(
        &self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        s: &mut Scratch,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        match &self.sigmoid_tail {
            Some(q4) => q4
                .rms_norm_sigmoid(
                    stream,
                    &s.core,
                    &w.ssm_norm,
                    &s.z,
                    &mut s.core_norm,
                    &mut s.final_output,
                    tokens * g.value_heads,
                    g.head_dim,
                    g.rms_eps,
                )
                .map_err(GdnBlockError::Qwen4)?,
            None => self.layer_ops.rms_norm_swiglu(
                stream,
                &s.core,
                &w.ssm_norm,
                &s.z,
                &mut s.core_norm,
                &mut s.final_output,
                tokens * g.value_heads,
                g.head_dim,
                g.rms_eps,
            )?,
        }
        Ok(())
    }

    fn quantize_activations(
        &mut self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        tokens: usize,
        k_dim: usize,
    ) -> Result<(), GdnBlockError> {
        self.ensure_xq(stream, tokens, k_dim)?;
        let (q, sc) = self.xq.as_mut().expect("just allocated");
        // The buffers are sized for the widest projection this block runs and
        // reused by the narrower ones, so they are routinely longer than this
        // call needs; `quantize_rows` checks a lower bound for exactly that.
        self.mma
            .quantize_rows(stream, x, q, sc, tokens, k_dim)
            .map_err(GdnBlockError::Mma)?;
        Ok(())
    }

    /// The output projection with the block's residual folded in, at any
    /// width below the tensor-core floor.
    ///
    /// `out` is `linear_attn_out-N` and `summed` is `attn_residual-N`; both
    /// are written because `out` is a captured waypoint. Fusing the add at
    /// every width saves a `tensor_add` launch per GDN layer in the batched
    /// decode step.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split_add(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        residual: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        summed: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        check_len("split add residual", tokens * n_rows, residual.len())?;
        check_len("split add summed", tokens * n_rows, summed.len())?;
        self.launch_split_proj(
            stream,
            wq,
            ws,
            x,
            Some((residual, summed)),
            out,
            k_dim,
            n_rows,
            tokens,
        )
    }

    /// The one-token output projection with the block's residual folded in.
    ///
    /// [`Self::project_split_add`] at one token, kept as a named entry point
    /// because `run`'s single-stream decode is the path the batch-vs-single
    /// contract is stated against.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split_gemv_add(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        residual: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        summed: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
    ) -> Result<(), GdnBlockError> {
        self.project_split_add(stream, wq, ws, x, residual, out, summed, k_dim, n_rows, 1)
    }

    /// The one-token projection over the repacked split layout.
    ///
    /// The split layout exists because Q8_0's 34-byte block stride makes a
    /// straight per-block read straddle a sector boundary fifteen times in
    /// sixteen; the repacked quants are contiguous and 16-byte aligned, which
    /// is also what legalizes `gdn_proj_split_rows`'s `uint4` weight loads.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split_gemv(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
    ) -> Result<(), GdnBlockError> {
        self.launch_split_proj(stream, wq, ws, x, None, out, k_dim, n_rows, 1)
    }

    /// The split-layout projection tiled over tokens, for
    /// `1 < tokens < MMA_SPLIT_TOKENS`.
    ///
    /// The same `gdn_proj_split_rows` template as the one-token path, so the
    /// batch and single-stream chains agree bit for bit by construction —
    /// `gdn_proj_differential.rs` asserts it rather than trusting this
    /// sentence.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split_tiled(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        self.launch_split_proj(stream, wq, ws, x, None, out, k_dim, n_rows, tokens)
    }

    /// The `qkv` and `gate` projections of one activation under one grid.
    ///
    /// `(wq0, ws0) -> out0` over `n_rows0` rows and `(wq1, ws1) -> out1`
    /// over `n_rows1`, both contracting `x[tokens][k_dim]`. Every output is
    /// the chain of additions [`Self::project_split_gemv`] and
    /// [`Self::project_split_tiled`] would have produced for it — one grid,
    /// two matrices, the same body per warp group; `gdn_proj_differential`
    /// asserts the bit-equality. At decode width the two launches were 1.78
    /// and 0.89 waves each paying its own ramp; together they are one grid
    /// of 2.67.
    #[allow(clippy::too_many_arguments)]
    pub fn project_split_pair(
        &self,
        stream: &Arc<CudaStream>,
        first: (&CudaSlice<i8>, &CudaSlice<u16>, &mut CudaSlice<f32>, usize),
        second: (&CudaSlice<i8>, &CudaSlice<u16>, &mut CudaSlice<f32>, usize),
        x: &CudaSlice<f32>,
        k_dim: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let (wq0, ws0, out0, n_rows0) = first;
        let (wq1, ws1, out1, n_rows1) = second;
        check_len("split pair x", tokens * k_dim, x.len())?;
        check_len("split pair out0", tokens * n_rows0, out0.len())?;
        check_len("split pair out1", tokens * n_rows1, out1.len())?;
        check_len("split pair wq0", n_rows0 * k_dim, wq0.len())?;
        check_len("split pair ws0", n_rows0 * k_dim / QK8_0, ws0.len())?;
        check_len("split pair wq1", n_rows1 * k_dim, wq1.len())?;
        check_len("split pair ws1", n_rows1 * k_dim / QK8_0, ws1.len())?;
        if tokens == 0 {
            return Err(GdnBlockError::ShapeMismatch {
                what: "split pair tokens",
                expected: 1,
                got: 0,
            });
        }
        if !k_dim.is_multiple_of(512) {
            return Err(GdnBlockError::ShapeMismatch {
                what: "split pair k_dim (must be a multiple of 512)",
                expected: k_dim.next_multiple_of(512),
                got: k_dim,
            });
        }
        let (slot, tt, rt) = split_tile_for(tokens);
        // The seam between the matrices must fall on a warp-group boundary,
        // or one group would read the end of one matrix and the start of
        // the other as a single row tile.
        for (what, n) in [
            (
                "split pair n_rows0 (must be a multiple of the row tile)",
                n_rows0,
            ),
            (
                "split pair n_rows1 (must be a multiple of the row tile)",
                n_rows1,
            ),
        ] {
            if !n.is_multiple_of(rt as usize) {
                return Err(GdnBlockError::ShapeMismatch {
                    what,
                    expected: n.next_multiple_of(rt as usize),
                    got: n,
                });
            }
        }
        let cfg = LaunchDims {
            grid_dim: (
                ((n_rows0 + n_rows1) as u32 / rt).div_ceil(PROJ_WARPS),
                (tokens as u32).div_ceil(tt),
                1,
            ),
            block_dim: (32, PROJ_WARPS, 1),
            shared_mem_bytes: 0,
        };
        let (k_i32, n0_i32, n1_i32, t_i32) =
            (k_dim as i32, n_rows0 as i32, n_rows1 as i32, tokens as i32);
        let mut builder = Cuda::launch(stream, &self.proj_split_pair[slot]);
        builder
            .arg(wq0)
            .arg(ws0)
            .arg(&mut *out0)
            .arg(&n0_i32)
            .arg(wq1)
            .arg(ws1)
            .arg(&mut *out1)
            .arg(&n1_i32)
            .arg(x)
            .arg(&k_i32)
            .arg(&t_i32);
        // SAFETY: a warp group covers RT whole rows of exactly one matrix
        // (both row counts are multiples of RT, checked above) under a grid
        // returning past `n_rows0 + n_rows1`; the token axis is covered by
        // `ceil(tokens / TT)` slices whose ragged tail takes the guarded
        // zero-padded path; every buffer was length-checked above against
        // exactly the extent the kernel indexes.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Select and launch one `gdn_proj_split_*` entry point.
    ///
    /// Tile selection follows `proj_tile_for`'s rule — the smallest tile that
    /// covers `tokens` in a single grid.y slice, the widest tile in repeated
    /// slices past it — over `SPLIT_TILES`, whose row tile shrinks as the
    /// token tile grows to hold the accumulator array at or below 16 floats
    /// per thread.
    #[allow(clippy::too_many_arguments)]
    fn launch_split_proj(
        &self,
        stream: &Arc<CudaStream>,
        wq: &CudaSlice<i8>,
        ws: &CudaSlice<u16>,
        x: &CudaSlice<f32>,
        add: Option<(&CudaSlice<f32>, &mut CudaSlice<f32>)>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        // Either may be a wider pass's buffer holding `tokens` rows of it.
        if x.len() < tokens * k_dim {
            check_len("split proj x", tokens * k_dim, x.len())?;
        }
        if out.len() < tokens * n_rows {
            check_len("split proj out", tokens * n_rows, out.len())?;
        }
        check_len("split proj wq", n_rows * k_dim, wq.len())?;
        check_len("split proj ws", n_rows * k_dim / QK8_0, ws.len())?;
        if tokens == 0 {
            return Err(GdnBlockError::ShapeMismatch {
                what: "split proj tokens",
                expected: 1,
                got: 0,
            });
        }
        // A lane owns 16 consecutive quants of a 512-element warp step, and a
        // warp group is RT whole rows; both are geometry facts (every
        // projection is 2,048 or 4,096 wide and 2,048-8,192 tall), checked so
        // a future geometry fails here rather than reading past a row.
        if !k_dim.is_multiple_of(512) {
            return Err(GdnBlockError::ShapeMismatch {
                what: "split proj k_dim (must be a multiple of 512)",
                expected: k_dim.next_multiple_of(512),
                got: k_dim,
            });
        }
        let (slot, tt, rt) = split_tile_for(tokens);
        if !n_rows.is_multiple_of(rt as usize) {
            return Err(GdnBlockError::ShapeMismatch {
                what: "split proj n_rows (must be a multiple of the row tile)",
                expected: n_rows.next_multiple_of(rt as usize),
                got: n_rows,
            });
        }
        let kernel = match add {
            Some(_) => &self.proj_split_add[slot],
            None => &self.proj_split[slot],
        };
        let cfg = LaunchDims {
            grid_dim: (
                (n_rows as u32 / rt).div_ceil(PROJ_WARPS),
                (tokens as u32).div_ceil(tt),
                1,
            ),
            block_dim: (32, PROJ_WARPS, 1),
            shared_mem_bytes: 0,
        };
        let (k_i32, n_i32, t_i32) = (k_dim as i32, n_rows as i32, tokens as i32);
        let mut builder = Cuda::launch(stream, kernel);
        builder.arg(wq).arg(ws).arg(x);
        if let Some((residual, summed)) = add {
            builder.arg(residual);
            builder.arg(&mut *out);
            builder.arg(summed);
        } else {
            builder.arg(&mut *out);
        }
        builder.arg(&k_i32).arg(&n_i32).arg(&t_i32);
        // SAFETY: a warp group covers RT whole rows (`n_rows % RT` checked
        // above) under a grid returning past `n_rows`; the token axis is
        // covered by `ceil(tokens / TT)` slices whose ragged tail takes the
        // guarded zero-padded path; every buffer was length-checked above
        // against exactly the extent the kernel indexes.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// `out[t][n] = sum_k weight[n][k] * x[t][k]`.
    ///
    /// `k_dim` is the GGUF tensor's `ne[0]` — the *input* width — and `n_rows`
    /// its `ne[1]`. Getting those the wrong way round is the transposed
    /// comparison `docs/ORACLE.md` section 6.1 exists to prevent, so they are
    /// named for the file's convention rather than for a matrix one.
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &self,
        stream: &Arc<CudaStream>,
        weight: Projection<'_>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        k_dim: usize,
        n_rows: usize,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        // Either may be a wider pass's buffer holding `tokens` rows of it.
        if x.len() < tokens * k_dim {
            check_len("project x", tokens * k_dim, x.len())?;
        }
        if out.len() < tokens * n_rows {
            check_len("project out", tokens * n_rows, out.len())?;
        }
        if !k_dim.is_multiple_of(QK8_0) {
            return Err(GdnBlockError::ShapeMismatch {
                what: "project k_dim (must be a whole number of Q8_0 blocks)",
                expected: k_dim.next_multiple_of(QK8_0),
                got: k_dim,
            });
        }
        if tokens == 0 || n_rows == 0 {
            return Ok(());
        }

        let cfg = LaunchDims {
            grid_dim: ((n_rows as u32).div_ceil(PROJ_WARPS), tokens as u32, 1),
            block_dim: (32, PROJ_WARPS, 1),
            shared_mem_bytes: 0,
        };
        let k_i32 = k_dim as i32;
        let n_i32 = n_rows as i32;
        let t_i32 = tokens as i32;

        match weight {
            Projection::Q8_0(bytes) => {
                let expected = n_rows * k_dim / QK8_0 * BLOCK_Q8_0_BYTES;
                if bytes.len() != expected {
                    return Err(GdnBlockError::ShapeMismatch {
                        what: "project Q8_0 weight (bytes)",
                        expected,
                        got: bytes.len(),
                    });
                }
                // One token has nothing to tile: the weight is already read
                // exactly once, and the tiled kernel would carry seven unused
                // accumulators per thread for no benefit. Above one token the
                // untiled kernel re-reads the whole weight matrix per token,
                // which was 59.1% of a 512-token prefill pass.
                if tokens == 1 {
                    let mut builder = Cuda::launch(stream, &self.proj_q8_0);
                    builder
                        .arg(bytes)
                        .arg(x)
                        .arg(&mut *out)
                        .arg(&k_i32)
                        .arg(&n_i32);
                    // SAFETY: one warp per output row over a grid covering
                    // `n_rows` rows and returning above it, so the last byte
                    // any lane reads is `(n_rows - 1) * (k_dim/32) * 34 + 33`,
                    // which is the length checked immediately above. `x` and
                    // `out` were length-checked against `tokens * k_dim` and
                    // `tokens * n_rows`.
                    unsafe { builder.launch(cfg) }?;
                } else {
                    let (slot, tile) = proj_tile_for(tokens);
                    let rows = PROJ_ROWS[slot];
                    let tiled = LaunchDims {
                        grid_dim: (
                            (n_rows as u32).div_ceil(PROJ_WARPS * rows),
                            (tokens as u32).div_ceil(tile),
                            1,
                        ),
                        block_dim: (32, PROJ_WARPS, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut builder = Cuda::launch(stream, &self.proj_tiled[slot]);
                    builder
                        .arg(bytes)
                        .arg(x)
                        .arg(&mut *out)
                        .arg(&k_i32)
                        .arg(&n_i32)
                        .arg(&t_i32);
                    // SAFETY: as above for the weight, which is indexed
                    // identically. The token axis is covered by
                    // `ceil(tokens / PROJ_TILE)` blocks that return above
                    // `n_tokens`, and the ragged final tile takes the guarded
                    // path, so no lane reads `x` or writes `out` past
                    // `tokens - 1`.
                    unsafe { builder.launch(tiled) }?;
                }
            }
            Projection::F32(values) => {
                check_len("project f32 weight", n_rows * k_dim, values.len())?;
                let mut builder = Cuda::launch(stream, &self.proj_f32);
                builder
                    .arg(values)
                    .arg(x)
                    .arg(&mut *out)
                    .arg(&k_i32)
                    .arg(&n_i32);
                // SAFETY: as above, with the weight indexed by
                // `n * k_dim + i` for `i < k_dim`, which is the length checked.
                unsafe { builder.launch(cfg) }?;
            }
            Projection::Quant(bytes, fmt) => {
                // A k-quant's scales are indexed per superblock, so a `k_dim`
                // that is not a whole number of them would read a scale from the
                // wrong group -- finite and wrong, not a fault. Checked here
                // rather than assumed, because the outer check above only knows
                // about Q8_0's 32.
                if !k_dim.is_multiple_of(fmt.k_multiple()) {
                    return Err(GdnBlockError::ShapeMismatch {
                        what: "project k_dim (must be a whole number of blocks \
                           for this format)",
                        expected: k_dim.next_multiple_of(fmt.k_multiple()),
                        got: k_dim,
                    });
                }
                let expected = n_rows * fmt.row_bytes(k_dim);
                if bytes.len() != expected {
                    return Err(GdnBlockError::ShapeMismatch {
                        what: "project quantized weight (bytes)",
                        expected,
                        got: bytes.len(),
                    });
                }
                if fmt == ProjQuant::Q6K && k_dim.is_multiple_of(Q6K_STAGE_ELEMENTS) {
                    let (slot, tile) = quant_tile_for(tokens);
                    let rows = Q6K_STAGED_ROWS[slot];
                    if n_rows.is_multiple_of(rows as usize) {
                        let staged_cfg = LaunchDims {
                            grid_dim: (
                                (n_rows as u32).div_ceil(PROJ_WARPS * rows),
                                (tokens as u32).div_ceil(tile),
                                1,
                            ),
                            block_dim: (32, PROJ_WARPS, 1),
                            shared_mem_bytes: PROJ_WARPS * rows * Q6K_STAGE_BYTES as u32,
                        };
                        let mut builder = Cuda::launch(stream, &self.proj_q6_k_staged[slot]);
                        builder
                            .arg(bytes)
                            .arg(x)
                            .arg(&mut *out)
                            .arg(&k_i32)
                            .arg(&n_i32)
                            .arg(&t_i32);
                        // SAFETY: `bytes.len() == n_rows * row_bytes(k_dim)`
                        // was checked above, `n_rows` is a whole number of
                        // row tiles, and a row of `k_dim / 1024` stages is
                        // read in whole stages, so no load passes the last
                        // row. Token slots past `tokens` read token
                        // `tokens - 1` and store nothing.
                        unsafe { builder.launch(staged_cfg) }?;
                        return Ok(());
                    }
                }
                let tiled_family = match fmt {
                    ProjQuant::Q6K => Some(&self.proj_q6_k_tiled),
                    ProjQuant::Q4K => Some(&self.proj_q4_k_tiled),
                    ProjQuant::Q5K => Some(&self.proj_q5_k_tiled),
                    ProjQuant::Bf16 => Some(&self.proj_bf16_tiled),
                    _ => None,
                };
                if let Some(family) = tiled_family {
                    let (slot, tile) = quant_tile_for(tokens);
                    let tiled_cfg = LaunchDims {
                        grid_dim: (
                            (n_rows as u32).div_ceil(PROJ_WARPS),
                            (tokens as u32).div_ceil(tile),
                            1,
                        ),
                        block_dim: (32, PROJ_WARPS, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut builder = Cuda::launch(stream, &family[slot]);
                    builder
                        .arg(bytes)
                        .arg(x)
                        .arg(&mut *out)
                        .arg(&k_i32)
                        .arg(&n_i32)
                        .arg(&t_i32);
                    // SAFETY: `k_dim` is a whole number of `fmt` blocks and
                    // `bytes.len() == n_rows * fmt.row_bytes(k_dim)` were
                    // checked above; `grid_dim.y` covers `tokens` with out-of-
                    // bounds token slots guarded against `n_tokens`.
                    unsafe { builder.launch(tiled_cfg) }?;
                } else {
                    let mut builder = Cuda::launch(stream, &self.proj_quant[fmt.index()]);
                    builder
                        .arg(bytes)
                        .arg(x)
                        .arg(&mut *out)
                        .arg(&k_i32)
                        .arg(&n_i32);
                    // SAFETY: one warp per output row over a grid covering `n_rows`
                    // and returning above it, so the last byte any lane reads is
                    // inside `n_rows * row_bytes(k_dim)` -- the length checked
                    // immediately above, against the same `row_bytes` the kernel
                    // strides by. There is no token tile, so `x` and `out` are
                    // indexed exactly as the untiled Q8_0 kernel indexes them.
                    unsafe { builder.launch(cfg) }?;
                }
            }
        }
        Ok(())
    }

    /// `out = silu(x)` over `n` elements. `out` may alias `x`.
    pub fn silu(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        n: usize,
    ) -> Result<(), GdnBlockError> {
        check_len("silu x", n, x.len())?;
        check_len("silu out", n, out.len())?;
        if n == 0 {
            return Ok(());
        }
        let n_i64 = n as i64;
        let mut builder = Cuda::launch(stream, &self.silu);
        builder.arg(x).arg(&mut *out).arg(&n_i64);
        // SAFETY: the grid-stride loop is bounded by `n`, the checked length of
        // both buffers.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// One decode token per sequence: the convolution step over each
    /// sequence's own cache, the SiLU and the q/k/v split, in one launch.
    ///
    /// Bit-identical to `LayerOpsKernels::conv1d_step_batch_raw` followed by
    /// [`Self::silu_split_qkv`]; see `gdn_conv_silu_split_step_batch`.
    /// `conv_states` holds one live `[conv_dim][conv_kernel - 1]` cache
    /// pointer per sequence, at most `STEP_MAX_BATCH` of them.
    ///
    /// # Safety
    ///
    /// Every pointer in `conv_states` must be a live, distinct device
    /// allocation of `conv_dim * (conv_kernel - 1)` floats that nothing else
    /// touches for the duration of the launch.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv_silu_split_step_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        conv_weight: &CudaSlice<f32>,
        conv_states: &[u64],
        conv_raw: &mut CudaSlice<f32>,
        silu: &mut CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let n = conv_states.len();
        if n == 0 || n > llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH {
            return Err(GdnBlockError::ShapeMismatch {
                what: "conv step batch sequences",
                expected: llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH,
                got: n,
            });
        }
        if g.conv_kernel == 0 || g.conv_kernel > 8 {
            return Err(GdnBlockError::ShapeMismatch {
                what: "conv kernel taps",
                expected: 8,
                got: g.conv_kernel,
            });
        }
        let conv_dim = g.conv_dim();
        check_len("conv step x", n * conv_dim, x.len())?;
        check_len(
            "conv step weight",
            conv_dim * g.conv_kernel,
            conv_weight.len(),
        )?;
        check_len("conv step conv_raw", n * conv_dim, conv_raw.len())?;
        check_len("conv step silu", n * conv_dim, silu.len())?;
        check_len("conv step q", n * g.key_dim(), q.len())?;
        check_len("conv step k", n * g.key_dim(), k.len())?;
        check_len("conv step v", n * g.value_dim(), v.len())?;

        let mut slots = [conv_states[0]; llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH];
        slots[..n].copy_from_slice(conv_states);
        let cfg = LaunchDims {
            grid_dim: (g.value_heads as u32, n as u32, 1),
            block_dim: (g.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (head_dim, qk_heads, value_heads, conv_kernel) = (
            g.head_dim as i32,
            g.qk_heads as i32,
            g.value_heads as i32,
            g.conv_kernel as i32,
        );
        let mut builder = Cuda::launch(stream, &self.conv_silu_split_step_batch);
        builder.arg(x).arg(conv_weight);
        for slot in &slots {
            builder.arg(slot);
        }
        builder
            .arg(&mut *conv_raw)
            .arg(&mut *silu)
            .arg(&mut *q)
            .arg(&mut *k)
            .arg(&mut *v)
            .arg(&head_dim)
            .arg(&qk_heads)
            .arg(&value_heads)
            .arg(&conv_kernel);
        // SAFETY: `grid.y = n` bounds the pointer slots to the live ones the
        // caller vouches for; every other buffer was length-checked above
        // against exactly the extent the kernel indexes, which is
        // `gdn_silu_split_qkv`'s over `n` tokens.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// SiLU and the q/k/v split, in one launch.
    ///
    /// `silu` is `conv_output_silu-N` and is still produced; see the kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn silu_split_qkv(
        &self,
        stream: &Arc<CudaStream>,
        conv: &CudaSlice<f32>,
        silu: &mut CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let narrow = tokens * g.key_dim();
        let wide = tokens * g.value_dim();
        check_len("split conv", tokens * g.conv_dim(), conv.len())?;
        check_len("split silu", tokens * g.conv_dim(), silu.len())?;
        check_len("split q", narrow, q.len())?;
        check_len("split k", narrow, k.len())?;
        check_len("split v", wide, v.len())?;
        if tokens == 0 {
            return Ok(());
        }

        let cfg = LaunchDims {
            grid_dim: (g.value_heads as u32, tokens as u32, 1),
            block_dim: (g.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (head_dim, qk_heads, value_heads) =
            (g.head_dim as i32, g.qk_heads as i32, g.value_heads as i32);
        let mut builder = Cuda::launch(stream, &self.silu_split);
        builder
            .arg(conv)
            .arg(&mut *silu)
            .arg(&mut *q)
            .arg(&mut *k)
            .arg(&mut *v)
            .arg(&head_dim)
            .arg(&qk_heads)
            .arg(&value_heads);
        // SAFETY: as `split_qkv` below, with the addition that `silu` is
        // written at the same `conv`-shaped indices it is read from, and both
        // were checked to hold `tokens * conv_dim`.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// Slice the convolved stream into q, k and v.
    ///
    /// `q` and `k` come out `[tokens][qk_heads][head_dim]` and `v`
    /// `[tokens][value_heads][head_dim]` — the shapes llama.cpp captures, and
    /// the shapes both mixer kernels want: they index the query/key head as
    /// `h % qk_heads` themselves.
    ///
    /// Superseded on the forward path by [`Self::silu_split_qkv`]. Kept
    /// because `tests/gdn_block.rs` runs it on the golden capture's own
    /// `conv_output_silu-N`, which checks the split without the nonlinearity
    /// in front of it.
    pub fn split_qkv(
        &self,
        stream: &Arc<CudaStream>,
        conv: &CudaSlice<f32>,
        q: &mut CudaSlice<f32>,
        k: &mut CudaSlice<f32>,
        v: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let narrow = tokens * g.key_dim();
        let wide = tokens * g.value_dim();
        check_len("split conv", tokens * g.conv_dim(), conv.len())?;
        check_len("split q", narrow, q.len())?;
        check_len("split k", narrow, k.len())?;
        check_len("split v", wide, v.len())?;
        if tokens == 0 {
            return Ok(());
        }

        let cfg = LaunchDims {
            grid_dim: (g.value_heads as u32, tokens as u32, 1),
            block_dim: (g.head_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (head_dim, qk_heads, value_heads) =
            (g.head_dim as i32, g.qk_heads as i32, g.value_heads as i32);
        let mut builder = Cuda::launch(stream, &self.split);
        builder
            .arg(conv)
            .arg(&mut *q)
            .arg(&mut *k)
            .arg(&mut *v)
            .arg(&head_dim)
            .arg(&qk_heads)
            .arg(&value_heads);
        // SAFETY: the grid is (value_heads, tokens) and the block head_dim
        // threads, so every write to `v` is at
        // `(t * value_heads + h) * head_dim + d` inside `wide`, and the writes
        // to `q` and `k` are guarded by `h < qk_heads`, which puts them inside
        // `narrow`. Every read is inside `t * conv_dim + conv_dim`.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// alpha, beta, and the three gate quantities, in one launch.
    ///
    /// Replaces two `gdn_proj_f32` launches and a `gdn_gates` launch. See the
    /// kernel for why three launches for 32 output rows each was the cost
    /// rather than the arithmetic.
    #[allow(clippy::too_many_arguments)]
    pub fn alpha_beta_gates(
        &self,
        stream: &Arc<CudaStream>,
        w_alpha: &GateProjection,
        w_beta: &GateProjection,
        x: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        a: &CudaSlice<f32>,
        alpha: &mut CudaSlice<f32>,
        beta_raw: &mut CudaSlice<f32>,
        a_softplus: &mut CudaSlice<f32>,
        log_decay: &mut CudaSlice<f32>,
        beta: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let heads = g.value_heads;
        let n = tokens * heads;
        check_len("alpha weight", heads * g.hidden, w_alpha.elements())?;
        check_len("beta weight", heads * g.hidden, w_beta.elements())?;
        // One launch serves both gates, so they must agree on a format.
        let format = w_alpha.format();
        if format != w_beta.format() {
            return Err(GdnBlockError::ShapeMismatch {
                what: "alpha and beta must be stored in the same format",
                expected: format as usize,
                got: w_beta.format() as usize,
            });
        }
        check_len("alpha-beta x", tokens * g.hidden, x.len())?;
        check_len("gates dt_bias", heads, dt_bias.len())?;
        check_len("gates ssm_a", heads, a.len())?;
        check_len("gates alpha", n, alpha.len())?;
        check_len("gates beta_raw", n, beta_raw.len())?;
        check_len("gates a_softplus", n, a_softplus.len())?;
        check_len("gates log_decay", n, log_decay.len())?;
        check_len("gates beta", n, beta.len())?;
        if n == 0 {
            return Ok(());
        }

        // A partial token band costs its empty lanes in full, so below a whole
        // band the one-token instantiation is launched instead. See the kernel.
        let small = tokens < GATE_TT as usize;
        let (f, tt) = match (format, small) {
            (GateFormat::F32, true) => (&self.alpha_beta_gates_t1, 1),
            (GateFormat::F32, false) => (&self.alpha_beta_gates, GATE_TT),
            (GateFormat::Q8_0, true) => (&self.alpha_beta_gates_q8_t1, 1),
            (GateFormat::Q8_0, false) => (&self.alpha_beta_gates_q8, GATE_TT),
            (GateFormat::Q6K, true) => (&self.alpha_beta_gates_q6k_t1, 1),
            (GateFormat::Q6K, false) => (&self.alpha_beta_gates_q6k, GATE_TT),
            (GateFormat::Bf16, true) => (&self.alpha_beta_gates_bf16_t1, 1),
            (GateFormat::Bf16, false) => (&self.alpha_beta_gates_bf16, GATE_TT),
        };
        let cfg = LaunchDims {
            grid_dim: (
                (heads as u32).div_ceil(PROJ_WARPS),
                (tokens as u32).div_ceil(tt),
                1,
            ),
            block_dim: (32, PROJ_WARPS, 1),
            shared_mem_bytes: 0,
        };
        let (k_i32, h_i32, t_i32) = (g.hidden as i32, heads as i32, tokens as i32);
        let mut builder = Cuda::launch(stream, f);
        match (w_alpha, w_beta) {
            (GateProjection::F32(a), GateProjection::F32(b)) => {
                builder.arg(a).arg(b);
            }
            (GateProjection::Q8_0(a), GateProjection::Q8_0(b)) => {
                builder.arg(a).arg(b);
            }
            (GateProjection::Q6K(a), GateProjection::Q6K(b)) => {
                builder.arg(a).arg(b);
            }
            (GateProjection::Bf16(a), GateProjection::Bf16(b)) => {
                builder.arg(a).arg(b);
            }
            // Rejected above.
            _ => unreachable!("alpha and beta formats were checked to agree"),
        }
        builder
            .arg(x)
            .arg(dt_bias)
            .arg(a)
            .arg(&mut *alpha)
            .arg(&mut *beta_raw)
            .arg(&mut *a_softplus)
            .arg(&mut *log_decay)
            .arg(&mut *beta)
            .arg(&k_i32)
            .arg(&h_i32)
            .arg(&t_i32);
        // SAFETY: one warp per (head, GATE_TT-wide token band) over a grid
        // that covers both and returns above `heads`; every buffer was
        // length-checked immediately above against exactly the extent the
        // kernel indexes, the band is masked against `tokens`, and the two
        // per-head tables are indexed by `n < heads`.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// The decay and write gates: `a_softplus`, the log-decay, and `beta`.
    ///
    /// Superseded on the forward path by [`Self::alpha_beta_gates`], which
    /// folds it into the two projections that feed it. Kept because
    /// `tests/gdn_block.rs` runs it on the golden capture's own `alpha-N` and
    /// `beta-N` to check the gate arithmetic on its own, which the fused
    /// kernel cannot be asked to do.
    #[allow(clippy::too_many_arguments)]
    pub fn gates(
        &self,
        stream: &Arc<CudaStream>,
        alpha: &CudaSlice<f32>,
        beta_raw: &CudaSlice<f32>,
        dt_bias: &CudaSlice<f32>,
        a: &CudaSlice<f32>,
        a_softplus: &mut CudaSlice<f32>,
        log_decay: &mut CudaSlice<f32>,
        beta: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let heads = self.geometry.value_heads;
        let n = tokens * heads;
        check_len("gates alpha", n, alpha.len())?;
        check_len("gates beta_raw", n, beta_raw.len())?;
        check_len("gates dt_bias", heads, dt_bias.len())?;
        check_len("gates ssm_a", heads, a.len())?;
        check_len("gates a_softplus", n, a_softplus.len())?;
        check_len("gates log_decay", n, log_decay.len())?;
        check_len("gates beta", n, beta.len())?;
        if n == 0 {
            return Ok(());
        }

        let heads_i32 = heads as i32;
        let n_i64 = n as i64;
        let mut builder = Cuda::launch(stream, &self.gates);
        builder
            .arg(alpha)
            .arg(beta_raw)
            .arg(dt_bias)
            .arg(a)
            .arg(&mut *a_softplus)
            .arg(&mut *log_decay)
            .arg(&mut *beta)
            .arg(&heads_i32)
            .arg(&n_i64);
        // SAFETY: the grid-stride loop is bounded by `n = tokens * heads`, the
        // checked length of five buffers, and `i % heads < heads` bounds the
        // two per-head ones.
        unsafe { builder.launch(elementwise_cfg(n)) }?;
        Ok(())
    }

    /// Advance the recurrent state over `tokens` tokens and write their output.
    ///
    /// `q` and `k` are `[tokens][qk_heads][head_dim]`, `v` is
    /// `[tokens][value_heads][head_dim]`, and `log_decay` and `beta` are
    /// `[tokens][value_heads]`. The kernels pair value head `h` with query/key
    /// head `h % qk_heads`.
    ///
    /// One token takes the recurrent kernel and more than one takes the chunked
    /// kernel. The two must agree: prefill fills the state a later decode
    /// resumes from.
    #[allow(clippy::too_many_arguments)]
    pub fn mix(
        &mut self,
        stream: &Arc<CudaStream>,
        state: &mut GdnState,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        log_decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        tokens: usize,
    ) -> Result<Mixer, GdnBlockError> {
        let g = self.geometry;
        let narrow = tokens * g.key_dim();
        let wide = tokens * g.value_dim();
        check_len("mix q", narrow, q.len())?;
        check_len("mix k", narrow, k.len())?;
        check_len("mix v", wide, v.len())?;
        check_len("mix log_decay", tokens * g.value_heads, log_decay.len())?;
        check_len("mix beta", tokens * g.value_heads, beta.len())?;
        check_len("mix out", wide, out.len())?;
        check_len("mix state", g.recurrent_state_len(), state.recurrent.len())?;

        if tokens == 1 {
            self.recurrent.step(
                stream,
                &mut self.recurrent_scratch,
                &mut state.recurrent,
                q,
                k,
                v,
                log_decay,
                beta,
                out,
            )?;
            Ok(Mixer::Recurrent)
        } else {
            self.chunked.scan(
                stream,
                &mut self.chunked_scratch,
                &mut state.recurrent,
                q,
                k,
                v,
                log_decay,
                beta,
                out,
                tokens,
            )?;
            Ok(Mixer::Chunked)
        }
    }
}

/// A default-on switch: off only when the variable is exactly `0`. Read once,
/// at construction, so `bench_forward`'s `LLMCUDA_BENCH_AB` can build one
/// pass each way.
fn env_enabled(name: &str) -> bool {
    std::env::var(name).as_deref() != Ok("0")
}

/// A fixed grid over a grid-stride loop, so the launch shape does not depend on
/// a host-side length and stays capturable in a CUDA graph (AGENTS.md rule 5).
fn elementwise_cfg(n: usize) -> LaunchDims {
    LaunchDims {
        grid_dim: (
            n.div_ceil(ELEMENTWISE_BLOCK as usize).min(1024) as u32,
            1,
            1,
        ),
        block_dim: (ELEMENTWISE_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Rejects a buffer whose length disagrees with the declared geometry.
fn check_len(what: &'static str, expected: usize, got: usize) -> Result<(), GdnBlockError> {
    if got == expected {
        Ok(())
    } else {
        Err(GdnBlockError::ShapeMismatch {
            what,
            expected,
            got,
        })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_exact_token_ceiling_marks_the_end_of_the_row_tile_4_family() {
        // `SPLIT_PROJ_EXACT_TOKENS` promises that every split tile at or
        // below it keeps the GEMV's row grouping (row tile 4) — the property
        // verify windows rely on for bit-identity with one-token decode —
        // and that the next tile up genuinely abandons it (otherwise the
        // ceiling is stale and verify is chunking more finely than needed).
        for &(tokens, row_tile) in SPLIT_TILES.iter() {
            if tokens as usize <= SPLIT_PROJ_EXACT_TOKENS {
                assert_eq!(
                    row_tile, 4,
                    "split tile ({tokens}, {row_tile}) inside the exact family must keep row \
                     tile 4",
                );
            }
        }
        let first_past = SPLIT_TILES
            .iter()
            .find(|&&(t, _)| t as usize > SPLIT_PROJ_EXACT_TOKENS)
            .expect("a wider tile exists");
        assert_ne!(
            first_past.1, 4,
            "the first tile past SPLIT_PROJ_EXACT_TOKENS changes the row tile; if it no \
             longer does, raise the ceiling",
        );
    }

    #[test]
    fn the_staged_q6_k_tiles_match_the_kernel() {
        // The launch sizes the grid's rows and the block's shared memory from
        // these; the kernel indexes rows and its stage from the instantiation
        // and the define.
        let src = GDN_BLOCK_SRC
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        for (slot, &tt) in QUANT_TILES.iter().enumerate() {
            let rows = Q6K_STAGED_ROWS[slot];
            assert!(
                src.contains(&format!(
                    "GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t{tt}, {tt}, {rows})"
                )),
                "gdn_proj_q6_k_staged_t{tt} is not instantiated with {rows} rows a warp",
            );
        }
        assert!(src.contains("#define GDN_Q6K_STAGE_U2 105 "));
        assert_eq!(Q6K_STAGE_BYTES, 105 * 8);
        assert_eq!(Q6K_STAGE_ELEMENTS, 1024);
        // The widest block's stage must fit the 48 KiB a Turing block gets
        // without opting in.
        let widest = PROJ_WARPS as usize * *Q6K_STAGED_ROWS.iter().max().unwrap() as usize;
        assert!(widest * Q6K_STAGE_BYTES <= 48 * 1024);
    }

    #[test]
    fn the_projection_tiles_match_the_kernel() {
        // NVRTC compiles from a string with no access to Rust constants, so
        // the tile width is spelled twice. If they drift, the launch grid
        // stops covering the token axis and the tail tokens are silently never
        // written — finite, plausible, wrong.
        for t in PROJ_TILES {
            assert!(
                GDN_BLOCK_SRC
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .contains(&format!(
                        "GDN_PROJ_TILED(gdn_proj_q8_0_t{t}, {t}, {})",
                        PROJ_ROWS[PROJ_TILES.iter().position(|&w| w == t).unwrap()],
                    )),
                "the kernel must instantiate a {t}-wide tile, because \
                 `proj_tile_for` will try to launch one",
            );
        }
        // Below the widest declared tile, the chooser picks the *smallest*
        // tile that covers `tokens` in one slice — which can be wider than
        // `tokens`, deliberately, to avoid a second slice. `proj_tile_for` is
        // never called below 2 tokens: `project` special-cases `tokens == 1`
        // to the untiled kernel before this chooser is reached.
        for (tokens, want) in [
            (2usize, 2u32),
            (3, 4),
            (4, 4),
            (5, 8),
            (7, 8),
            (8, 8),
            (9, 16),
            (15, 16),
            (16, 16),
        ] {
            let (slot, tile) = proj_tile_for(tokens);
            assert_eq!(tile, PROJ_TILES[slot]);
            assert_eq!(
                tile, want,
                "{tokens} tokens should take the smallest tile that covers it in one slice",
            );
            assert!(
                tile as usize >= tokens,
                "{tokens} tokens chose a {tile}-wide tile that needs a second slice",
            );
        }
        // At and above the widest declared tile, no single tile covers
        // `tokens` any more, and the chooser falls back to the original
        // rule: the widest tile, however many slices that takes. Proven at
        // 128 and 512 tokens in `PROJ_ROWS`'s own sweep.
        for tokens in [17usize, 19, 31, 32, 128, 512] {
            let (slot, tile) = proj_tile_for(tokens);
            assert_eq!(tile, PROJ_TILES[slot]);
            assert_eq!(
                tile, 16,
                "{tokens} tokens is past every single-slice tile and must fall back to the widest",
            );
        }
    }

    use super::*;

    fn geometry() -> GdnGeometry {
        GdnGeometry::from_config(&ModelConfig::qwen3_6_35b_a3b(), 19, 1e-6)
    }

    #[test]
    fn the_geometry_derives_the_real_widths_from_model_config() {
        let g = geometry();
        assert_eq!(g.hidden, 2048);
        assert_eq!(g.head_dim, 128);
        assert_eq!(g.value_heads, 32);
        assert_eq!(g.qk_heads, 16);
        assert_eq!(g.conv_kernel, 4);
        assert_eq!(g.chunk_len, 64);
        // 2 * 16 * 128 + 32 * 128 — the width of `attn_qkv.weight`'s output and
        // of `ssm_conv1d.weight`'s channel count.
        assert_eq!(g.conv_dim(), 8192);
        assert_eq!(g.value_dim(), 4096);
        assert_eq!(g.key_dim(), 2048);
        // The fused stream is two key widths and one value width, which is
        // what makes the slice offsets in `gdn_split_qkv` a partition.
        assert_eq!(g.conv_dim(), 2 * g.key_dim() + g.value_dim());
        // Three carried inputs per channel, and 2 MiB of recurrent state.
        assert_eq!(g.conv_state_len(), 8192 * 3);
        assert_eq!(g.recurrent_state_len(), 32 * 128 * 128);
        assert_eq!(g.recurrent_state_len() * 4, 2 << 20);
    }

    #[test]
    fn the_elementwise_grid_is_capped_so_it_stays_graph_capturable() {
        // A grid derived from `n` would change shape with the batch size and
        // break replay of a captured graph. The loop is grid-stride, so a
        // capped grid is still correct at any length.
        assert_eq!(elementwise_cfg(1).grid_dim.0, 1);
        assert_eq!(elementwise_cfg(256).grid_dim.0, 1);
        assert_eq!(elementwise_cfg(257).grid_dim.0, 2);
        assert_eq!(elementwise_cfg(1 << 30).grid_dim.0, 1024);
    }
}

#[cfg(test)]
mod normalization_tests;
