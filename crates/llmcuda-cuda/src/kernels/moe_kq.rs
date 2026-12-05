//! The routed experts on the integer tensor cores, for the formats a
//! community quantization stores them in: Q4_K, Q5_K, IQ4_XS, and Q6_K where
//! it sits beside one of those.
//!
//! [`super::moe`]'s tensor-core kernels read Q6_K gate and up stacks and a
//! Q8_0 down stack, which is what the two files the engine was tuned on
//! ship. A `Q4_K_M` file stores none of its routed stacks that way, so every
//! width of it ran the fp32 `*_community` kernels. These are the same
//! contraction — a dispatch block's slots against one expert's rows, int8
//! activations, `mma.m8n8k16` — over weights decoded to int8 **as they are
//! staged** rather than in the inner loop, which is what lets one loop body
//! serve four formats.
//!
//! # One representation for four formats
//!
//! Every format here is `weight = d * mult * q - dmin * m` over a 32-element
//! sub-block (16 for Q6_K), with `q` a small integer:
//!
//! | Format | `q` | `mult` | `m` |
//! | --- | --- | --- | --- |
//! | Q4_K | 4 bits, 0..15 | 6-bit scale | 6-bit minimum |
//! | Q5_K | 5 bits, 0..31 | 6-bit scale | 6-bit minimum |
//! | IQ4_XS | `kvalues_iq4nl[4 bits]`, -127..113 | `ls - 32` | none |
//! | Q6_K | 6 bits less 32 | int8 scale per 16 | none |
//!
//! A warp stages the eight weight rows it contracts: lane `l` decodes the
//! 32 elements of row `l & 7`, sub-block `l >> 3`, to int8, and writes the
//! row's record — `d`, `dmin`, eight `mult` and four `m` — beside them. The
//! products of a sub-block accumulate in int32, are multiplied by `mult`
//! there, and convert to float once per 32 elements.
//!
//! # The minimum
//!
//! `- dmin * m` is a constant over a sub-block, so its contribution to a dot
//! product is `- dmin * m * sum(x)` over that sub-block. The activations are
//! int8 with one scale per 32, so `sum(x)` is that scale times an integer
//! sum: one float per token and sub-block, computed once a layer
//! ([`MoeKqKernels::block_sums`], or by the gate/up kernel as it quantizes
//! its own output) and staged beside the activation scales. The inner loop
//! pays one multiply-add per accumulator and sub-block for it.
//!
//! # The narrow pass
//!
//! A pass narrower than [`MIN_TOKENS`] stays in fp32, and has kernels of its
//! own here too (`kq_ffn_gemv_*`, `kq_down_gemv_*`) for Q4_K, Q5_K and
//! IQ4_XS — Q6_K has [`super::moe`]'s. The `*_community` kernels they stand
//! in for decode a format by a runtime ladder, a byte at a time, with its
//! scales unpacked once per four elements; measured at one token on the
//! shipped `qwen4exp` file they took 134 us a layer for gate and up and
//! 108 us for down, against 21 us for the tuned Q6_K down kernel beside
//! them. These take 57-64 us and 23 us. The kernel source has how.
//!
//! # What it costs in accuracy
//!
//! The narrow kernels cost a reduction's order: fp32, the format's own
//! arithmetic reassociated. The wide ones cost exactly what
//! [`super::moe`]'s tensor-core path costs: the activations are
//! rounded to int8 per 32-element block. The weights are exact — the int8
//! staged is the format's own integer — so the differential test holds these
//! kernels to the fp32 reference at the bound the activation rounding sets,
//! which is the bound the Q6_K path is held to.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::moe::{ExpertQuant, MoeError};
use crate::backend::Cuda;

/// Fewest tokens a pass has before the routed experts take these kernels.
///
/// The tuned Q6_K path starts at eight. This one starts where the Gated
/// DeltaNet and attention projections start quantizing their activations
/// (`mma::MMA_SPLIT_TOKENS`), for the architecture it was written for:
/// `qwen4exp` feeds the experts a stream mixer's output rather than an
/// RMS-normalized residual, and through a 19-token pass of the shipped file
/// the int8 rounding of that input moved the logits to cosine 0.9978 of the
/// fp32 pass (0.9983 is llama.cpp's own distance from it). A pass narrower
/// than this — a decode step, a batch of them, a prompt's last rows — keeps
/// the fp32 kernels and the arithmetic every other narrow pass has.
pub(crate) const MIN_TOKENS: usize = 64;

/// Warps per block. Mirrors `KQ_WARPS`.
const WARPS: u32 = 8;
/// Weight rows one block contracts. Mirrors `KQ_ROWS`.
pub(crate) const ROWS: u32 = 64;
/// Contraction staged per trip. Mirrors `KQ_KC`.
const KC: usize = 128;
/// Bytes per staged weight or activation row. Mirrors `KQ_STRIDE`.
const STRIDE: usize = 144;
/// Bytes per staged row record. Mirrors `KQ_REC`.
const REC: usize = 20;

/// Shared memory of the gate/up kernel staging `m` slots: two weight tiles
/// and their records, the activation tile, its scales and sums, its rows.
const fn ffn_shared_bytes(m: usize) -> u32 {
    let weights = 2 * (ROWS as usize) * (STRIDE + REC);
    let staged = weights + m * STRIDE + 2 * m * (KC / 32) * 4 + m * 4;
    // The epilogue reuses the allocation as an `[m][ROWS]` fp32 tile.
    let tile = m * (ROWS as usize) * 4;
    (if staged > tile { staged } else { tile }) as u32
}

/// Shared memory of the down kernel staging `m` slots: one weight tile and
/// its records, the activation tile, its scales and sums, rows and slots.
const fn down_shared_bytes(m: usize) -> u32 {
    ((ROWS as usize) * (STRIDE + REC) + m * STRIDE + 2 * m * (KC / 32) * 4 + 2 * m * 4) as u32
}

pub(crate) const MOE_KQ_SRC: &str = r#"
extern __shared__ __align__(16) unsigned char kq_shared[];

#define KQ_WARPS  8
#define KQ_N      8
#define KQ_ROWS   (KQ_WARPS * KQ_N)
#define KQ_KC     128
// 144 bytes is 36 words, and 36 mod 32 is 4: the eight rows a fragment load
// or a staging store touches start four banks apart and tile the 32 banks
// once. See `MOE_MMA_ASTRIDE` in `kernels::moe` for the measurement.
#define KQ_STRIDE 144
// A staged row's record: fp32 `d`, fp32 `dmin`, eight int8 multipliers (one
// per 16 elements of the chunk), four int8 minimum multipliers (one per 32).
#define KQ_REC    20

// Format codes: the template argument of everything below.
#define KQ_Q4K   0
#define KQ_Q5K   1
#define KQ_Q6K   2
#define KQ_IQ4XS 3

__device__ __forceinline__ float kq_half(unsigned short bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

// Four `kvalues_iq4nl` entries for the four indices in the low nibbles of
// `n`'s bytes. The table rides in two 64-bit constants, a byte an entry:
//   -127 -104 -83 -65 -49 -35 -22 -10 | 1 13 25 38 53 69 89 113
__device__ __forceinline__ unsigned int kq_iq4_lookup4(unsigned int n) {
    const unsigned long long LO = 0xF6EADDCFBFAD9881ull;
    const unsigned long long HI = 0x7159453526190D01ull;
    unsigned int r = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        unsigned int idx = (n >> (8 * t)) & 15u;
        unsigned int k = (unsigned int)(((idx & 8u) ? HI : LO) >> (8 * (idx & 7u))) & 0xFFu;
        r |= k << (8 * t);
    }
    return r;
}

// `get_scale_min_k4` (`ggml-quants.c`): sub-block `j`'s 6-bit scale and
// minimum out of the twelve packed bytes at `s`.
__device__ __forceinline__ void kq_scale_min(
    const unsigned char* __restrict__ s, int j, int* sc, int* mn
) {
    if (j < 4) {
        *sc = s[j] & 63;
        *mn = s[j + 4] & 63;
    } else {
        *sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        *mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// Decode the 32 elements starting `c` sub-blocks into the chunk at element
// `idx` of `w` — a multiple of 128 — to int8 at `dst`, and write this
// sub-block's share of the row record at `rec`.
//
// A row past the matrix stages a zero `d` and `dmin` and nothing else: every
// product it feeds is multiplied by one of them.
template<int F>
__device__ __forceinline__ void kq_stage(
    const unsigned char* __restrict__ w, long long idx, int c, int live,
    unsigned char* dst, unsigned char* rec
) {
    if (!live) {
        if (c == 0) {
            *(float*)rec = 0.0f;
            *(float*)(rec + 4) = 0.0f;
        }
        return;
    }
    long long sb = idx >> 8;
    int half = (int)((idx & 255) >> 7);
    int j = half * 4 + c;
    uint4 lo, hi;

    if constexpr (F == KQ_Q4K || F == KQ_Q5K) {
        // d, dmin, twelve bytes of scales, [Q5_K: 32 bytes of high bits,]
        // 128 bytes of nibbles: byte `l` of pair `j / 2` holds element `l`
        // of sub-block `j` in the nibble `j & 1` selects.
        const unsigned char* p = w + sb * (F == KQ_Q4K ? 144 : 176);
        const uint4* qs = (const uint4*)(p + (F == KQ_Q4K ? 16 : 48) + (j >> 1) * 32);
        lo = qs[0];
        hi = qs[1];
        int sh = (j & 1) * 4;
        lo.x = (lo.x >> sh) & 0x0F0F0F0Fu; lo.y = (lo.y >> sh) & 0x0F0F0F0Fu;
        lo.z = (lo.z >> sh) & 0x0F0F0F0Fu; lo.w = (lo.w >> sh) & 0x0F0F0F0Fu;
        hi.x = (hi.x >> sh) & 0x0F0F0F0Fu; hi.y = (hi.y >> sh) & 0x0F0F0F0Fu;
        hi.z = (hi.z >> sh) & 0x0F0F0F0Fu; hi.w = (hi.w >> sh) & 0x0F0F0F0Fu;
        if constexpr (F == KQ_Q5K) {
            // Bit `j` of high byte `l` is element `l`'s fifth bit.
            const uint4* qh = (const uint4*)(p + 16);
            uint4 h0 = qh[0];
            uint4 h1 = qh[1];
            lo.x |= ((h0.x >> j) & 0x01010101u) << 4; lo.y |= ((h0.y >> j) & 0x01010101u) << 4;
            lo.z |= ((h0.z >> j) & 0x01010101u) << 4; lo.w |= ((h0.w >> j) & 0x01010101u) << 4;
            hi.x |= ((h1.x >> j) & 0x01010101u) << 4; hi.y |= ((h1.y >> j) & 0x01010101u) << 4;
            hi.z |= ((h1.z >> j) & 0x01010101u) << 4; hi.w |= ((h1.w >> j) & 0x01010101u) << 4;
        }
        int sc, mn;
        kq_scale_min(p + 4, j, &sc, &mn);
        rec[8 + 2 * c] = (unsigned char)sc;
        rec[9 + 2 * c] = (unsigned char)sc;
        rec[16 + c] = (unsigned char)mn;
        if (c == 0) {
            *(float*)rec = kq_half(*(const unsigned short*)p);
            *(float*)(rec + 4) = kq_half(*(const unsigned short*)(p + 2));
        }
    } else if constexpr (F == KQ_Q6K) {
        // The device layout (`moe::to_device_layout`): 224 bytes a
        // superblock, the 210 the file has and padding. 128 bytes of low
        // nibbles, 64 of high bit-pairs, sixteen int8 scales, `d`.
        const unsigned char* p = w + sb * 224;
        const uint4* ql = (const uint4*)(p + half * 64 + (c & 1) * 32);
        const uint4* qh = (const uint4*)(p + 128 + half * 32);
        lo = ql[0];
        hi = ql[1];
        uint4 h0 = qh[0];
        uint4 h1 = qh[1];
        int sh = (c >> 1) * 4;
        int hs = 2 * c;
        #define KQ_Q6(v, h) { \
            unsigned int t = (((v >> sh) & 0x0F0F0F0Fu) | (((h >> hs) & 0x03030303u) << 4)) \
                ^ 0x20202020u; \
            unsigned int s = t & 0x20202020u; \
            v = t | (s << 1) | (s << 2); }
        KQ_Q6(lo.x, h0.x) KQ_Q6(lo.y, h0.y) KQ_Q6(lo.z, h0.z) KQ_Q6(lo.w, h0.w)
        KQ_Q6(hi.x, h1.x) KQ_Q6(hi.y, h1.y) KQ_Q6(hi.z, h1.z) KQ_Q6(hi.w, h1.w)
        #undef KQ_Q6
        rec[8 + 2 * c] = p[192 + half * 8 + 2 * c];
        rec[9 + 2 * c] = p[192 + half * 8 + 2 * c + 1];
        rec[16 + c] = 0;
        if (c == 0) {
            *(float*)rec = kq_half(*(const unsigned short*)(p + 208));
            *(float*)(rec + 4) = 0.0f;
        }
    } else {
        // IQ4_XS: `d`, sixteen bits of scale high pairs, four bytes of scale
        // low nibbles, then sixteen index bytes a sub-block: byte `k` holds
        // elements `k` and `k + 16`. 136 bytes a superblock, so the indices
        // are 8-byte aligned and no wider.
        const unsigned char* p = w + sb * 136;
        const unsigned long long* qs = (const unsigned long long*)(p + 8 + j * 16);
        unsigned long long q0 = qs[0];
        unsigned long long q1 = qs[1];
        unsigned int a = (unsigned int)q0, b = (unsigned int)(q0 >> 32);
        unsigned int e = (unsigned int)q1, f = (unsigned int)(q1 >> 32);
        lo.x = kq_iq4_lookup4(a & 0x0F0F0F0Fu);
        lo.y = kq_iq4_lookup4(b & 0x0F0F0F0Fu);
        lo.z = kq_iq4_lookup4(e & 0x0F0F0F0Fu);
        lo.w = kq_iq4_lookup4(f & 0x0F0F0F0Fu);
        hi.x = kq_iq4_lookup4((a >> 4) & 0x0F0F0F0Fu);
        hi.y = kq_iq4_lookup4((b >> 4) & 0x0F0F0F0Fu);
        hi.z = kq_iq4_lookup4((e >> 4) & 0x0F0F0F0Fu);
        hi.w = kq_iq4_lookup4((f >> 4) & 0x0F0F0F0Fu);
        unsigned int scales_h = *(const unsigned short*)(p + 2);
        int ls = (int)((p[4 + (j >> 1)] >> (4 * (j & 1))) & 0xFu)
               | (int)(((scales_h >> (2 * j)) & 3u) << 4);
        rec[8 + 2 * c] = (unsigned char)(ls - 32);
        rec[9 + 2 * c] = (unsigned char)(ls - 32);
        rec[16 + c] = 0;
        if (c == 0) {
            *(float*)rec = kq_half(*(const unsigned short*)p);
            *(float*)(rec + 4) = 0.0f;
        }
    }
    *(uint4*)dst = lo;
    *(uint4*)(dst + 16) = hi;
}

// Stage `M` activation rows of this chunk: int8 words, one scale and one
// scaled sum per 32 elements. `rows[m] < 0` is a padding slot and stages
// zeros, which makes its every product zero.
template<int M>
__device__ __forceinline__ void kq_stage_activations(
    const signed char* __restrict__ q, const float* __restrict__ scale,
    const float* __restrict__ sum, const int* rows, int width, int kc,
    signed char* sa, float* sas, float* sxs, int tid, int threads
) {
    int kblocks = width >> 5;
    for (int idx = tid; idx < M * (KQ_KC / 4); idx += threads) {
        int m  = idx / (KQ_KC / 4);
        int k4 = (idx % (KQ_KC / 4)) * 4;
        long long row = rows[m];
        unsigned int v = row >= 0
            ? *(const unsigned int*)(q + row * width + kc + k4)
            : 0u;
        *(unsigned int*)(sa + m * KQ_STRIDE + k4) = v;
    }
    for (int idx = tid; idx < M * (KQ_KC / 32); idx += threads) {
        int m  = idx / (KQ_KC / 32);
        int kb = idx % (KQ_KC / 32);
        long long row = rows[m];
        long long at = row * kblocks + (kc >> 5) + kb;
        sas[idx] = row >= 0 ? scale[at] : 0.0f;
        sxs[idx] = row >= 0 ? sum[at] : 0.0f;
    }
}

// One staged chunk of one matrix into this lane's accumulators.
//
// The two sub-blocks of 16 that share an activation scale accumulate in
// int32 — exact: at most `2 * 16 * 127 * 127 * 32` — and convert once. Q6_K
// has a multiplier per 16, so it multiplies each half's products before
// they meet; the others have one per 32 and multiply the scale instead.
template<int F, int MF>
__device__ __forceinline__ void kq_contract(
    const unsigned char* sw, const unsigned char* rec, const signed char* sa,
    const float* sas, const float* sxs, int nload, int arow, int quad, int ccol,
    float acc[][2]
) {
    const unsigned char* r0 = rec + ccol * KQ_REC;
    const unsigned char* r1 = r0 + KQ_REC;
    float d0 = *(const float*)r0;
    float d1 = *(const float*)r1;
    #pragma unroll
    for (int kk = 0; kk < KQ_KC; kk += 32) {
        int b = kk >> 5;
        unsigned int w0 = *(const unsigned int*)(sw + nload * KQ_STRIDE + kk + quad);
        unsigned int w1 = *(const unsigned int*)(sw + nload * KQ_STRIDE + kk + 16 + quad);
        int ca0 = (signed char)r0[8 + 2 * b];
        int ca1 = (signed char)r1[8 + 2 * b];
        int cb0 = (signed char)r0[9 + 2 * b];
        int cb1 = (signed char)r1[9 + 2 * b];
        float f0, f1;
        if constexpr (F == KQ_Q6K) {
            f0 = d0;
            f1 = d1;
        } else {
            f0 = d0 * (float)ca0;
            f1 = d1 * (float)ca1;
        }
        float o0 = 0.0f, o1 = 0.0f;
        if constexpr (F == KQ_Q4K || F == KQ_Q5K) {
            o0 = -(*(const float*)(r0 + 4)) * (float)(signed char)r0[16 + b];
            o1 = -(*(const float*)(r1 + 4)) * (float)(signed char)r1[16 + b];
        }
        #pragma unroll
        for (int mf = 0; mf < MF; ++mf) {
            int m = mf * 8 + arow;
            float dx = sas[m * (KQ_KC / 32) + b];
            unsigned int a0 = *(const unsigned int*)(sa + m * KQ_STRIDE + kk + quad);
            unsigned int a1 = *(const unsigned int*)(sa + m * KQ_STRIDE + kk + 16 + quad);
            int s0 = 0, s1 = 0;
            if constexpr (F == KQ_Q6K) {
                int t0 = 0, t1 = 0;
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(s0), "+r"(s1) : "r"(a0), "r"(w0));
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(t0), "+r"(t1) : "r"(a1), "r"(w1));
                s0 = s0 * ca0 + t0 * cb0;
                s1 = s1 * ca1 + t1 * cb1;
            } else {
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(s0), "+r"(s1) : "r"(a0), "r"(w0));
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(s0), "+r"(s1) : "r"(a1), "r"(w1));
            }
            acc[mf][0] += (float)s0 * (dx * f0);
            acc[mf][1] += (float)s1 * (dx * f1);
            if constexpr (F == KQ_Q4K || F == KQ_Q5K) {
                float sx = sxs[m * (KQ_KC / 32) + b];
                acc[mf][0] += o0 * sx;
                acc[mf][1] += o1 * sx;
            }
        }
    }
}

// Gate and up over one dispatch block's slots, then `silu(gate) * up`
// quantized to int8 for the down projection, with its scales and sums.
//
// grid: (ceil(intermediate / KQ_ROWS), expert_block_capacity), 256 threads.
template<int F, int M, int MF>
__device__ __forceinline__ void kq_ffn_impl(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const signed char* __restrict__ xq,
    const float* __restrict__ xscale,
    const float* __restrict__ xsum,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    signed char* __restrict__ iq,
    float* __restrict__ iq_scales,
    float* __restrict__ iq_sums
) {
    unsigned char* swg = kq_shared;
    unsigned char* swu = swg + KQ_ROWS * KQ_STRIDE;
    unsigned char* rg  = swu + KQ_ROWS * KQ_STRIDE;
    unsigned char* ru  = rg + KQ_ROWS * KQ_REC;
    signed char*   sa  = (signed char*)(ru + KQ_ROWS * KQ_REC);
    float*         sas = (float*)(sa + M * KQ_STRIDE);
    float*         sxs = sas + M * (KQ_KC / 32);
    int*           rows = (int*)(sxs + M * (KQ_KC / 32));

    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    int numel = (*valid_tokens) * top_k;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int r0   = blockIdx.x * KQ_ROWS;

    if (tid < M) {
        int flat = tid < block_size
            ? sorted_token_ids[(long long)blk * block_size + tid]
            : numel;
        rows[tid] = flat < numel ? flat / top_k : -1;
    }

    // The operand a lane loads and the accumulator columns it owns are
    // different rows: see `moe_expert_ffn_mma_impl`.
    int nload = warp * KQ_N + (lane >> 2);
    int arow  = lane >> 2;
    int quad  = (lane & 3) * 4;
    int ccol  = warp * KQ_N + (lane & 3) * 2;

    long long ebase = (long long)e * intermediate * hidden;

    float accg[MF][2];
    float accu[MF][2];
    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) {
        accg[mf][0] = 0.0f; accg[mf][1] = 0.0f;
        accu[mf][0] = 0.0f; accu[mf][1] = 0.0f;
    }

    for (int kc = 0; kc < hidden; kc += KQ_KC) {
        __syncthreads();
        {
            int jq = lane & 7;
            int c  = lane >> 3;
            int rq = warp * KQ_N + jq;
            int n  = r0 + rq;
            int live = n < intermediate;
            long long idx = ebase + (long long)n * hidden + kc;
            kq_stage<F>(gate_q, idx, c, live, swg + rq * KQ_STRIDE + c * 32, rg + rq * KQ_REC);
            kq_stage<F>(up_q,   idx, c, live, swu + rq * KQ_STRIDE + c * 32, ru + rq * KQ_REC);
        }
        kq_stage_activations<M>(xq, xscale, xsum, rows, hidden, kc, sa, sas, sxs,
                                tid, KQ_WARPS * 32);
        __syncthreads();

        kq_contract<F, MF>(swg, rg, sa, sas, sxs, nload, arow, quad, ccol, accg);
        kq_contract<F, MF>(swu, ru, sa, sas, sxs, nload, arow, quad, ccol, accu);
    }

    // The staging is dead from here; its allocation becomes one `[M][64]`
    // output tile, so each 32-column block reduces its absmax in a warp.
    __syncthreads();
    float* tile = (float*)kq_shared;
    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) {
        int m = mf * 8 + arow;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float g = accg[mf][j];
            float u = accu[mf][j];
            // `x / (1 + exp(-x))`, as `llmcuda_kernels::norm::silu` has it.
            float v = (g / (1.0f + expf(-g))) * u;
            tile[m * KQ_ROWS + ccol + j] = (r0 + ccol + j) < intermediate ? v : 0.0f;
        }
    }
    __syncthreads();

    for (int qb = warp; qb < M * 2; qb += KQ_WARPS) {
        int m = qb >> 1;
        if (m >= block_size || rows[m] < 0) continue;
        int qg = qb & 1;
        int n = r0 + qg * 32 + lane;
        if (r0 + qg * 32 >= intermediate) continue;
        float v = tile[m * KQ_ROWS + qg * 32 + lane];
        float a = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
        float d = a > 0.0f ? a / 127.0f : 1.0f;
        float inv = a > 0.0f ? 127.0f / a : 0.0f;
        int qv = (int)rintf(v * inv);
        qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
        long long slot = (long long)blk * block_size + m;
        if (n < intermediate) iq[slot * intermediate + n] = (signed char)qv;
        int total = n < intermediate ? qv : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            total += __shfl_xor_sync(0xffffffff, total, off);
        if (lane == 0) {
            long long at = slot * (intermediate / 32) + (n >> 5);
            iq_scales[at] = d;
            iq_sums[at] = d * (float)total;
        }
    }
}

// The down projection of one dispatch block's slots, each weighted into its
// row of `partial`.
//
// grid: (ceil(hidden / KQ_ROWS), expert_block_capacity), 256 threads.
template<int F, int M, int MF>
__device__ __forceinline__ void kq_down_impl(
    const unsigned char* __restrict__ down_q,
    const signed char* __restrict__ iq,
    const float* __restrict__ iscale,
    const float* __restrict__ isum,
    const float* __restrict__ topk_weights,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    float* __restrict__ partial
) {
    unsigned char* sw  = kq_shared;
    unsigned char* rw  = sw + KQ_ROWS * KQ_STRIDE;
    signed char*   sa  = (signed char*)(rw + KQ_ROWS * KQ_REC);
    float*         sas = (float*)(sa + M * KQ_STRIDE);
    float*         sxs = sas + M * (KQ_KC / 32);
    int*           rows = (int*)(sxs + M * (KQ_KC / 32));
    int*           slot_flat = rows + M;

    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    int numel = (*valid_tokens) * top_k;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int r0   = blockIdx.x * KQ_ROWS;

    if (tid < M) {
        int flat = tid < block_size
            ? sorted_token_ids[(long long)blk * block_size + tid]
            : numel;
        slot_flat[tid] = flat;
        // The slot, not the token: gate/up wrote one row a dispatch slot.
        rows[tid] = flat < numel ? blk * block_size + tid : -1;
    }

    int nload = warp * KQ_N + (lane >> 2);
    int arow  = lane >> 2;
    int quad  = (lane & 3) * 4;
    int ccol  = warp * KQ_N + (lane & 3) * 2;

    // `[hidden][intermediate]` an expert.
    long long ebase = (long long)e * hidden * intermediate;

    float acc[MF][2];
    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) { acc[mf][0] = 0.0f; acc[mf][1] = 0.0f; }

    for (int kc = 0; kc < intermediate; kc += KQ_KC) {
        __syncthreads();
        {
            int jq = lane & 7;
            int c  = lane >> 3;
            int rq = warp * KQ_N + jq;
            int n  = r0 + rq;
            long long idx = ebase + (long long)n * intermediate + kc;
            kq_stage<F>(down_q, idx, c, n < hidden, sw + rq * KQ_STRIDE + c * 32,
                        rw + rq * KQ_REC);
        }
        kq_stage_activations<M>(iq, iscale, isum, rows, intermediate, kc, sa, sas, sxs,
                                tid, KQ_WARPS * 32);
        __syncthreads();

        kq_contract<F, MF>(sw, rw, sa, sas, sxs, nload, arow, quad, ccol, acc);
    }

    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) {
        int m = mf * 8 + arow;
        if (m < block_size) {
            int flat = slot_flat[m];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int n = r0 + ccol + j;
                // Padding is `flat >= numel`: nothing is written for it.
                if (n < hidden && flat < numel) {
                    partial[(long long)flat * hidden + n] = topk_weights[flat] * acc[mf][j];
                }
            }
        }
    }
}

// -------------------------------------------------------------------------
// The narrow pass: a decode step, a batch of them, a prompt's last rows.
// -------------------------------------------------------------------------
//
// fp32 throughout, as every narrow pass is. One warp an output row, and a
// lane owns a run of the row's index bytes — `K / 64` of them, 32 at the
// model's hidden width — rather than four elements of each 128: a run lies
// inside one scale group, so a lane reads its scales once a row where the
// `*_community` kernels decode them once per four elements, and loads its
// indices as words where they load bytes.
//
// The integers never pass through an int-to-float conversion, which on
// Turing issues at a quarter of the multiply-add rate: an index selects its
// value from a table in shared memory, 16 or 32 floats — one bank each, so
// no two lanes conflict whatever they select. The format's scale and
// minimum are applied to a group's sums, not to each weight:
//
//   sum_i (d sc q_i - dmin m) x_i  =  d sc sum_i q_i x_i  -  dmin m sum_i x_i
//
// which is the reference's arithmetic reassociated — the weight is never
// rounded on its own — and is held to it at the fp32 gate.

// Floats of the value table ahead of the staged activations: the indices'
// values, and for IQ4_XS its sub-block multipliers behind them.
#define KQ_LUT 96

// One row's two dot products against the staged activations `x`
// (`kq_stage_x`), for the lane that calls it; the caller sums the lanes.
// `row` is the element index of the row's first weight.
//
// A lane owns LB consecutive index bytes a trip, lane `l` the bytes at
// `l * LB`, so a trip is `32 * LB` bytes — 128 of them are a superblock's —
// and every lane's run lies in one scale group, whose scales it unpacks
// once a trip. At LB 4 a warp's load of a superblock's indices is one
// contiguous run. That, and the activations staged in shared memory, is
// what the kernel's time turned on: with a lane owning 32 bytes of its own
// and reading its activations from the cache, every load instruction
// touched 8 to 32 lines, and gate and up of a decode step took 74 us a
// layer with the arithmetic or 64 without it (`bench_moe_mma`, under nsys).
// Measured for gate and up at LB 4, 8 and 16: 42.7, 42.3 and 55.3 us.
//
// PAIR is whether a second matrix is contracted beside the first (gate and
// up); the down projection has one.
template<int F, bool PAIR, int LB, bool STAGED>
__device__ __forceinline__ void kq_row_dot(
    const unsigned char* __restrict__ wa, const unsigned char* __restrict__ wb,
    long long row, int k, const float* x, const float* lut, int lane,
    float* out_a, float* out_b
) {
    float ra = 0.0f, rb = 0.0f;
    long long sb0 = row >> 8;
    for (int base = 0; base < (k >> 1); base += 32 * LB) {
        int byte = base + lane * LB;
        int o = byte & 127;
        // Where the run's low-nibble elements start, and how far on the
        // high-nibble ones are: staged, the two halves of a superblock;
        // in the elements' own order, interleaved by sub-block.
        const int SUB = F == KQ_IQ4XS ? 16 : 32;
        const float* xs = x + (byte >> 7) * 256
            + (STAGED ? o : (o / SUB) * 2 * SUB + (o % SUB));
        const int XH = STAGED ? 128 : SUB;
        if constexpr (F == KQ_Q4K || F == KQ_Q5K) {
            // Byte `i` of pair `jp` holds element `64 jp + i` in its low
            // nibble and `64 jp + 32 + i` in its high one.
            const int SB = F == KQ_Q4K ? 144 : 176;
            const int QS = F == KQ_Q4K ? 16 : 48;
            const unsigned char* pa = wa + (sb0 + (byte >> 7)) * SB;
            const unsigned char* pb = wb + (sb0 + (byte >> 7)) * SB;
            int jp = o >> 5;
            float a0 = 0.0f, a1 = 0.0f, c0 = 0.0f, c1 = 0.0f;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < LB; w += 4) {
                unsigned int qa = *(const unsigned int*)(pa + QS + o + w);
                unsigned int qb = PAIR ? *(const unsigned int*)(pb + QS + o + w) : 0u;
                unsigned int ha = 0u, hb = 0u;
                if constexpr (F == KQ_Q5K) {
                    // Bit `2 jp` of high byte `i` is the fifth bit of element
                    // `i` of the low sub-block, bit `2 jp + 1` of the high one.
                    ha = *(const unsigned int*)(pa + 16 + (o & 31) + w) >> (2 * jp);
                    if (PAIR) hb = *(const unsigned int*)(pb + 16 + (o & 31) + w) >> (2 * jp);
                }
                float4 vl = *(const float4*)(xs + w);
                float4 vh = *(const float4*)(xs + XH + w);
                const float xls[4] = {vl.x, vl.y, vl.z, vl.w};
                const float xhs[4] = {vh.x, vh.y, vh.z, vh.w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    unsigned int ba = (qa >> (8 * t)) & 0xFFu;
                    unsigned int la = ba & 15u, ua = ba >> 4;
                    if constexpr (F == KQ_Q5K) {
                        unsigned int h = (ha >> (8 * t)) & 3u;
                        la |= (h & 1u) << 4;
                        ua |= (h & 2u) << 3;
                    }
                    a0 += lut[la] * xls[t];
                    a1 += lut[ua] * xhs[t];
                    if (PAIR) {
                        unsigned int bb = (qb >> (8 * t)) & 0xFFu;
                        unsigned int lb = bb & 15u, ub = bb >> 4;
                        if constexpr (F == KQ_Q5K) {
                            unsigned int h = (hb >> (8 * t)) & 3u;
                            lb |= (h & 1u) << 4;
                            ub |= (h & 2u) << 3;
                        }
                        c0 += lut[lb] * xls[t];
                        c1 += lut[ub] * xhs[t];
                    }
                    s0 += xls[t];
                    s1 += xhs[t];
                }
            }
            // `get_scale_min_k4` for sub-blocks `2 jp` and `2 jp + 1`, out
            // of the header's words: a sub-block under four has its scale
            // and minimum whole in bytes `j` and `j + 4`; one over has them
            // as the nibbles of byte `j + 4` with two more bits each from
            // the tops of bytes `j - 4` and `j`.
            #pragma unroll
            for (int m = 0; m < (PAIR ? 2 : 1); ++m) {
                // The sixteen header bytes in one load: `d`, `dmin`, and the
                // twelve of packed scales.
                uint4 hv = *(const uint4*)(m ? pb : pa);
                const unsigned int hw[4] = {hv.x, hv.y, hv.z, hv.w};
                unsigned int dd = hw[0];
                float part = 0.0f, mins = 0.0f;
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    int sh = 8 * ((2 * jp + g) & 3);
                    unsigned int b0 = (hw[1] >> sh) & 255u;
                    unsigned int b1 = (hw[2] >> sh) & 255u;
                    unsigned int b2 = (hw[3] >> sh) & 255u;
                    unsigned int sc = jp < 2 ? (b0 & 63u) : ((b2 & 15u) | ((b0 >> 6) << 4));
                    unsigned int mn = jp < 2 ? (b1 & 63u) : ((b2 >> 4) | ((b1 >> 6) << 4));
                    part += lut[sc] * (m ? (g ? c1 : c0) : (g ? a1 : a0));
                    mins += lut[mn] * (g ? s1 : s0);
                }
                float v = kq_half((unsigned short)(dd & 0xFFFFu)) * part
                        - kq_half((unsigned short)(dd >> 16)) * mins;
                if (m) rb += v; else ra += v;
            }
        } else if constexpr (F == KQ_Q6K) {
            // The device layout (`moe::to_device_layout`): 128 bytes of
            // nibbles, 64 of bit pairs, sixteen int8 scales, `d`. A half is
            // 64 nibble bytes; byte `i` of its first 32 holds elements `i`
            // and `64 + i`, of its second 32 elements `32 + i` and `96 + i`,
            // and bit-pair byte `i` the top two bits of all four. A scale
            // spans sixteen elements, so a lane's run has two: one for its
            // low nibbles, one for its high. Not staged: only the down
            // projection reads this format here.
            const unsigned char* pa = wa + (sb0 + (byte >> 7)) * 224;
            const unsigned char* pb = wb + (sb0 + (byte >> 7)) * 224;
            int half = o >> 6;
            int second = (o >> 5) & 1;
            int lq = o & 31;
            const float* xq = x + (byte >> 7) * 256 + half * 128 + second * 32 + lq;
            float a0 = 0.0f, a1 = 0.0f, c0 = 0.0f, c1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < LB; w += 4) {
                unsigned int qa = *(const unsigned int*)(pa + o + w);
                unsigned int ha =
                    *(const unsigned int*)(pa + 128 + half * 32 + lq + w) >> (2 * second);
                unsigned int qb = 0u, hb = 0u;
                if (PAIR) {
                    qb = *(const unsigned int*)(pb + o + w);
                    hb = *(const unsigned int*)(pb + 128 + half * 32 + lq + w) >> (2 * second);
                }
                float4 vl = *(const float4*)(xq + w);
                float4 vh = *(const float4*)(xq + 64 + w);
                const float xls[4] = {vl.x, vl.y, vl.z, vl.w};
                const float xhs[4] = {vh.x, vh.y, vh.z, vh.w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    unsigned int ba = (qa >> (8 * t)) & 0xFFu;
                    unsigned int ta = ha >> (8 * t);
                    a0 += lut[(ba & 15u) | ((ta & 3u) << 4)] * xls[t];
                    a1 += lut[(ba >> 4) | (((ta >> 4) & 3u) << 4)] * xhs[t];
                    if (PAIR) {
                        unsigned int bb = (qb >> (8 * t)) & 0xFFu;
                        unsigned int tb = hb >> (8 * t);
                        c0 += lut[(bb & 15u) | ((tb & 3u) << 4)] * xls[t];
                        c1 += lut[(bb >> 4) | (((tb >> 4) & 3u) << 4)] * xhs[t];
                    }
                }
            }
            int is = half * 8 + (lq >> 4) + 2 * second;
            {
                const signed char* sc = (const signed char*)(pa + 192);
                ra += kq_half(*(const unsigned short*)(pa + 208))
                    * ((float)sc[is] * a0 + (float)sc[is + 4] * a1);
            }
            if (PAIR) {
                const signed char* sc = (const signed char*)(pb + 192);
                rb += kq_half(*(const unsigned short*)(pb + 208))
                    * ((float)sc[is] * c0 + (float)sc[is + 4] * c1);
            }
        } else {
            // IQ4_XS: sixteen index bytes a 32-element sub-block, byte `j`
            // holding elements `j` and `j + 16`; a lane's run is in
            // sub-block `o / 16`, which has one multiplier. (LB <= 16.)
            const unsigned char* pa = wa + (sb0 + (byte >> 7)) * 136;
            const unsigned char* pb = wb + (sb0 + (byte >> 7)) * 136;
            int ib = o >> 4;
            float ta = 0.0f, tb = 0.0f;
            #pragma unroll
            for (int w = 0; w < LB; w += 4) {
                unsigned int qa = *(const unsigned int*)(pa + 8 + o + w);
                unsigned int qb = PAIR ? *(const unsigned int*)(pb + 8 + o + w) : 0u;
                float4 vl = *(const float4*)(xs + w);
                float4 vh = *(const float4*)(xs + XH + w);
                const float xls[4] = {vl.x, vl.y, vl.z, vl.w};
                const float xhs[4] = {vh.x, vh.y, vh.z, vh.w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    unsigned int ba = (qa >> (8 * t)) & 0xFFu;
                    ta += lut[ba & 15u] * xls[t];
                    ta += lut[ba >> 4] * xhs[t];
                    if (PAIR) {
                        unsigned int bb = (qb >> (8 * t)) & 0xFFu;
                        tb += lut[bb & 15u] * xls[t];
                        tb += lut[bb >> 4] * xhs[t];
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < (PAIR ? 2 : 1); ++m) {
                unsigned long long hv = *(const unsigned long long*)(m ? pb : pa);
                const unsigned int hw[2] = {(unsigned int)hv, (unsigned int)(hv >> 32)};
                unsigned int dd = hw[0];
                unsigned int ls = ((hw[1] >> (4 * ib)) & 15u) | ((((dd >> 16) >> (2 * ib)) & 3u) << 4);
                float v = kq_half((unsigned short)(dd & 0xFFFFu)) * lut[16 + ls] * (m ? tb : ta);
                if (m) rb += v; else ra += v;
            }
        }
    }
    *out_a = ra;
    *out_b = rb;
}

// The value table, one bank an entry: an index's float, which for the
// K-quants also serves their 6-bit scales and minimums, and for IQ4_XS is
// followed by its multipliers `ls - 32`.
template<int F>
__device__ __forceinline__ void kq_fill_lut(float* lut) {
    if (threadIdx.x < KQ_LUT) {
        unsigned int i = threadIdx.x;
        if constexpr (F == KQ_IQ4XS) {
            const unsigned long long LO = 0xF6EADDCFBFAD9881ull;
            const unsigned long long HI = 0x7159453526190D01ull;
            lut[i] = i < 16 ? (float)(signed char)(((i & 8u) ? HI : LO) >> (8 * (i & 7u)))
                            : (float)((int)i - 48);
        } else if constexpr (F == KQ_Q6K) {
            // A 6-bit index is its value plus 32.
            lut[i] = (float)((int)i - 32);
        } else {
            lut[i] = (float)i;
        }
    }
}

// Stage `k` activations for `kq_row_dot`, a superblock's 256 as two halves:
// first the elements its index bytes' low nibbles hold, in byte order, then
// the high nibbles'. A warp's load of either half is then 128 contiguous
// floats, lane `l` taking words `4l .. 4l + 3` — one pass over the banks
// with no two lanes on one — where the elements in their own order put four
// lanes on every bank.
template<int F>
__device__ __forceinline__ void kq_stage_x(float* dst, const float* __restrict__ src, int k) {
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        int w = i & 255;
        int at;
        if constexpr (F == KQ_IQ4XS) {
            // Byte `j` of sub-block `ib`: elements `32 ib + j` and `+ 16`.
            at = ((w >> 4) & 1) * 128 + (w >> 5) * 16 + (w & 15);
        } else {
            // Byte `i` of pair `jp`: elements `64 jp + i` and `+ 32`.
            at = ((w >> 5) & 1) * 128 + (w >> 6) * 32 + (w & 31);
        }
        dst[(i & ~255) + at] = src[i];
    }
}

__device__ __forceinline__ float kq_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

// Gate and up of one dispatch block, a slot at a time, into `inter`. A
// slot's activations are staged in shared memory behind the table, where
// every warp of the block reads them without a request to the cache.
//
// grid: (ceil(intermediate / KQ_GEMV_ROWS), expert_block_capacity),
// KQ_GEMV_ROWS warps. shared: KQ_LUT + hidden floats.
#define KQ_GEMV_ROWS 8
// Output rows a warp walks, one after another. Measured to matter little
// either way (gate and up 43.0, 43.4 and 45.5 us at 1, 2 and 4).
// Index bytes a lane owns a trip (`kq_row_dot`'s LB). A trip is `32 * LB`
// bytes, so 4 is the one that fits every width the kernels take (a multiple
// of 256 elements): at 8 a 256-wide row would be half a trip.
#define KQ_FFN_LB 4
#define KQ_DOWN_LB 4
#define KQ_FFN_RPW 1
#define KQ_DOWN_RPW 4
template<int F>
__device__ __forceinline__ void kq_ffn_gemv_impl(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    float* lut = (float*)kq_shared;
    float* xs = lut + KQ_LUT;
    kq_fill_lut<F>(lut);

    int numel = (*valid_tokens) * top_k;
    int lane = threadIdx.x & 31;
    int r0 = (blockIdx.x * KQ_GEMV_ROWS + (threadIdx.x >> 5)) * KQ_FFN_RPW;

    // Dispatch pads only the tail of a run, so the first padding slot ends it.
    for (int m = 0; m < block_size; ++m) {
        int flat = sorted_token_ids[(long long)blk * block_size + m];
        if (flat >= numel) break;
        const float* x = hidden_states + (long long)(flat / top_k) * hidden;
        kq_stage_x<F>(xs, x, hidden);
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < KQ_FFN_RPW; ++q) {
            int r = r0 + q;
            if (r >= intermediate) break;
            long long row = ((long long)e * intermediate + r) * hidden;
            float g, u;
            kq_row_dot<F, true, KQ_FFN_LB, true>(gate_q, up_q, row, hidden, xs, lut, lane, &g, &u);
            g = kq_warp_sum(g);
            u = kq_warp_sum(u);
            if (lane == 0) {
                inter[((long long)blk * block_size + m) * intermediate + r] =
                    (g / (1.0f + expf(-g))) * u;
            }
        }
        __syncthreads();
    }
}

// The down projection of one dispatch block, a slot at a time, each
// weighted into its row of `partial`.
//
// Its activations are a slot's 512 intermediates, read in place: staging
// them a block measured no faster (31.4 us against 30.0).
//
// grid: (ceil(hidden / (KQ_GEMV_ROWS * KQ_DOWN_RPW)), expert_block_capacity).
// shared: KQ_LUT floats.
template<int F>
__device__ __forceinline__ void kq_down_gemv_impl(
    const unsigned char* __restrict__ down_q,
    const float* __restrict__ inter,
    const float* __restrict__ topk_weights,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    float* __restrict__ partial
) {
    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    float* lut = (float*)kq_shared;
    kq_fill_lut<F>(lut);
    __syncthreads();

    int numel = (*valid_tokens) * top_k;
    int lane = threadIdx.x & 31;
    int r0 = (blockIdx.x * KQ_GEMV_ROWS + (threadIdx.x >> 5)) * KQ_DOWN_RPW;

    for (int m = 0; m < block_size; ++m) {
        int flat = sorted_token_ids[(long long)blk * block_size + m];
        if (flat >= numel) break;
        const float* x = inter + ((long long)blk * block_size + m) * intermediate;
        #pragma unroll
        for (int q = 0; q < KQ_DOWN_RPW; ++q) {
            int r = r0 + q;
            if (r >= hidden) break;
            long long row = ((long long)e * hidden + r) * intermediate;
            float d, unused;
            kq_row_dot<F, false, KQ_DOWN_LB, false>(down_q, down_q, row, intermediate, x, lut,
                                                     lane, &d, &unused);
            d = kq_warp_sum(d);
            if (lane == 0) {
                partial[(long long)flat * hidden + r] = topk_weights[flat] * d;
            }
        }
    }
}

extern "C" {

#define KQ_FFN_GEMV(NAME, F) \
    __global__ void NAME( \
        const unsigned char* __restrict__ gate_q, const unsigned char* __restrict__ up_q, \
        const float* __restrict__ hidden_states, const int* __restrict__ sorted_token_ids, \
        const int* __restrict__ expert_ids, const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, float* __restrict__ inter \
    ) { \
        kq_ffn_gemv_impl<F>(gate_q, up_q, hidden_states, sorted_token_ids, expert_ids, \
            valid_tokens, top_k, block_size, hidden, intermediate, inter); \
    }

#define KQ_DOWN_GEMV(NAME, F) \
    __global__ void NAME( \
        const unsigned char* __restrict__ down_q, const float* __restrict__ inter, \
        const float* __restrict__ topk_weights, const int* __restrict__ sorted_token_ids, \
        const int* __restrict__ expert_ids, const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, float* __restrict__ partial \
    ) { \
        kq_down_gemv_impl<F>(down_q, inter, topk_weights, sorted_token_ids, expert_ids, \
            valid_tokens, top_k, block_size, hidden, intermediate, partial); \
    }

KQ_FFN_GEMV(kq_ffn_gemv_q4k,   KQ_Q4K)
KQ_FFN_GEMV(kq_ffn_gemv_q5k,   KQ_Q5K)
KQ_FFN_GEMV(kq_ffn_gemv_iq4xs, KQ_IQ4XS)
KQ_DOWN_GEMV(kq_down_gemv_q4k,   KQ_Q4K)
KQ_DOWN_GEMV(kq_down_gemv_q5k,   KQ_Q5K)
KQ_DOWN_GEMV(kq_down_gemv_iq4xs, KQ_IQ4XS)
KQ_DOWN_GEMV(kq_down_gemv_q6k,   KQ_Q6K)

// `sums[b] = scales[b] * sum of the 32 int8 of block b`: the term a
// K-quant's minimum contracts against.
__global__ void kq_block_sums(
    const signed char* __restrict__ q, const float* __restrict__ scales,
    float* __restrict__ sums, long long blocks
) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x; b < blocks; b += stride) {
        const unsigned int* p = (const unsigned int*)(q + b * 32);
        int total = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int v = p[i];
            total += (signed char)(v) + (signed char)(v >> 8)
                   + (signed char)(v >> 16) + (signed char)(v >> 24);
        }
        sums[b] = scales[b] * (float)total;
    }
}

#define KQ_FFN(NAME, F, M) \
    __global__ void __launch_bounds__(KQ_WARPS * 32, 2) NAME( \
        const unsigned char* __restrict__ gate_q, const unsigned char* __restrict__ up_q, \
        const signed char* __restrict__ xq, const float* __restrict__ xscale, \
        const float* __restrict__ xsum, const int* __restrict__ sorted_token_ids, \
        const int* __restrict__ expert_ids, const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, \
        signed char* __restrict__ iq, float* __restrict__ iq_scales, \
        float* __restrict__ iq_sums \
    ) { \
        kq_ffn_impl<F, M, M / 8>(gate_q, up_q, xq, xscale, xsum, sorted_token_ids, \
            expert_ids, valid_tokens, top_k, block_size, hidden, intermediate, \
            iq, iq_scales, iq_sums); \
    }

#define KQ_DOWN(NAME, F, M) \
    __global__ void __launch_bounds__(KQ_WARPS * 32, 2) NAME( \
        const unsigned char* __restrict__ down_q, const signed char* __restrict__ iq, \
        const float* __restrict__ iscale, const float* __restrict__ isum, \
        const float* __restrict__ topk_weights, const int* __restrict__ sorted_token_ids, \
        const int* __restrict__ expert_ids, const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, \
        float* __restrict__ partial \
    ) { \
        kq_down_impl<F, M, M / 8>(down_q, iq, iscale, isum, topk_weights, \
            sorted_token_ids, expert_ids, valid_tokens, top_k, block_size, hidden, \
            intermediate, partial); \
    }

KQ_FFN(kq_ffn_q4k_m32,   KQ_Q4K,   32)
KQ_FFN(kq_ffn_q4k_m64,   KQ_Q4K,   64)
KQ_FFN(kq_ffn_q5k_m32,   KQ_Q5K,   32)
KQ_FFN(kq_ffn_q5k_m64,   KQ_Q5K,   64)
KQ_FFN(kq_ffn_q6k_m32,   KQ_Q6K,   32)
KQ_FFN(kq_ffn_q6k_m64,   KQ_Q6K,   64)
KQ_FFN(kq_ffn_iq4xs_m32, KQ_IQ4XS, 32)
KQ_FFN(kq_ffn_iq4xs_m64, KQ_IQ4XS, 64)

KQ_DOWN(kq_down_q4k_m32,   KQ_Q4K,   32)
KQ_DOWN(kq_down_q4k_m64,   KQ_Q4K,   64)
KQ_DOWN(kq_down_q5k_m32,   KQ_Q5K,   32)
KQ_DOWN(kq_down_q5k_m64,   KQ_Q5K,   64)
KQ_DOWN(kq_down_q6k_m32,   KQ_Q6K,   32)
KQ_DOWN(kq_down_q6k_m64,   KQ_Q6K,   64)
KQ_DOWN(kq_down_iq4xs_m32, KQ_IQ4XS, 32)
KQ_DOWN(kq_down_iq4xs_m64, KQ_IQ4XS, 64)

}  // extern "C"
"#;

/// A format these kernels read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KqFormat {
    /// Q4_K.
    Q4K,
    /// Q5_K.
    Q5K,
    /// Q6_K, in the device's padded layout.
    Q6K,
    /// IQ4_XS.
    Iq4Xs,
}

impl KqFormat {
    /// The format of a routed stack, when these kernels read it.
    pub fn of(quant: ExpertQuant) -> Option<Self> {
        match quant {
            ExpertQuant::Q4K => Some(Self::Q4K),
            ExpertQuant::Q5K => Some(Self::Q5K),
            ExpertQuant::Q6K => Some(Self::Q6K),
            ExpertQuant::Iq4Xs => Some(Self::Iq4Xs),
            ExpertQuant::Q8_0 | ExpertQuant::Q4_0 => None,
        }
    }

    /// Whether the format has a per-sub-block minimum, and so whether its
    /// contraction reads the activations' block sums.
    pub fn has_minimum(self) -> bool {
        matches!(self, Self::Q4K | Self::Q5K)
    }

    fn index(self) -> usize {
        self as usize
    }

    /// Whether the narrow fp32 gate and up kernel reads this format.
    pub fn has_gemv(self) -> bool {
        GEMV_FORMATS.contains(&self)
    }

    /// Whether the narrow fp32 down kernel reads this format: the gate and
    /// up kernel's, and Q6_K.
    pub fn has_down_gemv(self) -> bool {
        DOWN_GEMV_FORMATS.contains(&self)
    }

    fn gemv_index(self) -> usize {
        DOWN_GEMV_FORMATS
            .iter()
            .position(|&f| f == self)
            .expect("a format the narrow kernels read")
    }

    fn name(self) -> &'static str {
        match self {
            Self::Q4K => "q4k",
            Self::Q5K => "q5k",
            Self::Q6K => "q6k",
            Self::Iq4Xs => "iq4xs",
        }
    }
}

/// The formats the narrow gate and up kernel reads. Q6_K is not among them:
/// no shipped file pairs it with a narrow pass that [`super::moe`]'s tuned
/// kernels do not take.
const GEMV_FORMATS: [KqFormat; 3] = [KqFormat::Q4K, KqFormat::Q5K, KqFormat::Iq4Xs];

/// The formats the narrow down kernel reads, the gate and up kernel's
/// first. Q6_K is here for a step of two sequences or more whose gate and
/// up are a community format: the tuned Q6_K down kernel of one token does
/// not take that, and the general one measured 119 us a layer at three
/// sequences.
const DOWN_GEMV_FORMATS: [KqFormat; 4] =
    [KqFormat::Q4K, KqFormat::Q5K, KqFormat::Iq4Xs, KqFormat::Q6K];

/// Output rows a block of the narrow kernels owns, one a warp. Mirrors
/// `KQ_GEMV_ROWS`.
const GEMV_ROWS: u32 = 8;
/// Rows a warp of each kernel walks. Mirror `KQ_FFN_RPW`, `KQ_DOWN_RPW`.
const FFN_RPW: u32 = 1;
const DOWN_RPW: u32 = 4;

/// Floats of the narrow kernels' value table, ahead of the activations
/// they stage. Mirrors `KQ_LUT`.
const GEMV_LUT: usize = 96;

/// Shared bytes of a narrow kernel contracting `k` activations.
const fn gemv_shared_bytes(k: usize) -> u32 {
    ((GEMV_LUT + k) * 4) as u32
}

/// The dispatch-slot ceilings the kernels are compiled at, narrow then wide.
pub(crate) const SLOT_TILES: [usize; 2] = [32, 64];

/// One launch's shape: the routed geometry the kernels index by.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KqShape {
    pub top_k: i32,
    pub block_size: i32,
    pub hidden: i32,
    pub intermediate: i32,
    /// Dispatch blocks the tables hold: the grid's second axis.
    pub expert_blocks: u32,
}

/// The dispatch tables a launch reads.
pub(crate) struct KqDispatch<'a> {
    pub sorted_token_ids: &'a CudaSlice<i32>,
    pub expert_ids: &'a CudaSlice<i32>,
    pub valid_tokens: &'a CudaSlice<i32>,
}

/// The compiled kernels.
pub(crate) struct MoeKqKernels {
    /// `[format][slot tile]`.
    ffn: Vec<[CudaFunction; 2]>,
    down: Vec<[CudaFunction; 2]>,
    block_sums: CudaFunction,
    /// Which slot tile the geometry's `block_size` takes.
    tile: usize,
    /// The fp32 kernels of a narrow pass, `[Q4_K, Q5_K, IQ4_XS]`.
    ffn_gemv: Vec<CudaFunction>,
    down_gemv: Vec<CudaFunction>,
}

impl MoeKqKernels {
    /// Compile for dispatch blocks of `block_size` slots, which must not
    /// exceed the wide tile.
    pub(crate) fn new(ctx: &Arc<CudaContext>, block_size: usize) -> Result<Self, MoeError> {
        let ptx = Cuda::compile(ctx, MOE_KQ_SRC, "moe_kq").map_err(MoeError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let formats = [KqFormat::Q4K, KqFormat::Q5K, KqFormat::Q6K, KqFormat::Iq4Xs];
        let pair = |stage: &str, f: KqFormat| -> Result<[CudaFunction; 2], DriverError> {
            Ok([
                Cuda::kernel(&module, &format!("kq_{stage}_{}_m32", f.name()))?,
                Cuda::kernel(&module, &format!("kq_{stage}_{}_m64", f.name()))?,
            ])
        };
        Ok(Self {
            ffn: formats
                .iter()
                .map(|&f| pair("ffn", f))
                .collect::<Result<_, _>>()?,
            down: formats
                .iter()
                .map(|&f| pair("down", f))
                .collect::<Result<_, _>>()?,
            block_sums: Cuda::kernel(&module, "kq_block_sums")?,
            tile: usize::from(block_size > SLOT_TILES[0]),
            ffn_gemv: GEMV_FORMATS
                .iter()
                .map(|f| Cuda::kernel(&module, &format!("kq_ffn_gemv_{}", f.name())))
                .collect::<Result<_, _>>()?,
            down_gemv: DOWN_GEMV_FORMATS
                .iter()
                .map(|f| Cuda::kernel(&module, &format!("kq_down_gemv_{}", f.name())))
                .collect::<Result<_, _>>()?,
        })
    }

    /// `sums[b] = scales[b] * sum(q[32 b .. 32 b + 32])` over `blocks`
    /// blocks.
    pub(crate) fn block_sums(
        &self,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<i8>,
        scales: &CudaSlice<f32>,
        sums: &mut CudaSlice<f32>,
        blocks: usize,
    ) -> Result<(), DriverError> {
        assert!(q.len() >= blocks * 32 && scales.len() >= blocks && sums.len() >= blocks);
        if blocks == 0 {
            return Ok(());
        }
        let n = blocks as i64;
        let cfg = LaunchDims {
            grid_dim: (blocks.div_ceil(256).clamp(1, 2048) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.block_sums);
        builder.arg(q).arg(scales).arg(sums).arg(&n);
        // SAFETY: a grid-stride walk bounded by `blocks`, which all three
        // buffers were checked to hold.
        unsafe { builder.launch(cfg) }
    }

    /// Gate and up, SwiGLU, and the result quantized for [`Self::down`]:
    /// `iq`, `iq_scales` and `iq_sums`, a row a dispatch slot.
    ///
    /// `gate` and `up` are both `format`. `xq`, `xscale` and `xsum` are the
    /// block's input quantized a row a token, with [`Self::block_sums`] of
    /// it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ffn(
        &self,
        stream: &Arc<CudaStream>,
        format: KqFormat,
        shape: KqShape,
        gate: &CudaSlice<u8>,
        up: &CudaSlice<u8>,
        xq: &CudaSlice<i8>,
        xscale: &CudaSlice<f32>,
        xsum: &CudaSlice<f32>,
        dispatch: &KqDispatch<'_>,
        iq: &mut CudaSlice<i8>,
        iq_scales: &mut CudaSlice<f32>,
        iq_sums: &mut CudaSlice<f32>,
    ) -> Result<(), DriverError> {
        let cfg = LaunchDims {
            grid_dim: (
                (shape.intermediate as u32).div_ceil(ROWS),
                shape.expert_blocks,
                1,
            ),
            block_dim: (WARPS * 32, 1, 1),
            shared_mem_bytes: ffn_shared_bytes(SLOT_TILES[self.tile]),
        };
        let mut builder = Cuda::launch(stream, &self.ffn[format.index()][self.tile]);
        builder
            .arg(gate)
            .arg(up)
            .arg(xq)
            .arg(xscale)
            .arg(xsum)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(iq)
            .arg(iq_scales)
            .arg(iq_sums);
        // SAFETY: the caller (`MoeKernels::grouped_forward_partial`) checked
        // both stacks against the geometry's element count in `format`, and
        // sized the activation and slot buffers from the same geometry the
        // shape was read from; the grid's second axis is the dispatch
        // tables' capacity and a block past the live region returns on its
        // inactive expert id.
        unsafe { builder.launch(cfg) }
    }

    /// The down projection of [`Self::ffn`]'s output — or of any `iq`,
    /// `iq_scales` and `iq_sums` laid out a row a dispatch slot — weighted
    /// into `partial`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn down(
        &self,
        stream: &Arc<CudaStream>,
        format: KqFormat,
        shape: KqShape,
        down: &CudaSlice<u8>,
        iq: &CudaSlice<i8>,
        iq_scales: &CudaSlice<f32>,
        iq_sums: &CudaSlice<f32>,
        topk_weights: &CudaSlice<f32>,
        dispatch: &KqDispatch<'_>,
        partial: &mut CudaSlice<f32>,
    ) -> Result<(), DriverError> {
        let cfg = LaunchDims {
            grid_dim: ((shape.hidden as u32).div_ceil(ROWS), shape.expert_blocks, 1),
            block_dim: (WARPS * 32, 1, 1),
            shared_mem_bytes: down_shared_bytes(SLOT_TILES[self.tile]),
        };
        let mut builder = Cuda::launch(stream, &self.down[format.index()][self.tile]);
        builder
            .arg(down)
            .arg(iq)
            .arg(iq_scales)
            .arg(iq_sums)
            .arg(topk_weights)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(partial);
        // SAFETY: as `ffn`; `partial` is a row a routed pair and is written
        // only at a live pair's index.
        unsafe { builder.launch(cfg) }
    }
}

impl MoeKqKernels {
    /// Gate, up and SwiGLU of a narrow pass in fp32: `inter`, a row a
    /// dispatch slot, as the `*_community` kernel writes it.
    ///
    /// `format` must be one [`KqFormat::has_gemv`] names.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ffn_gemv(
        &self,
        stream: &Arc<CudaStream>,
        format: KqFormat,
        shape: KqShape,
        gate: &CudaSlice<u8>,
        up: &CudaSlice<u8>,
        hidden_states: &CudaSlice<f32>,
        dispatch: &KqDispatch<'_>,
        inter: &mut CudaSlice<f32>,
    ) -> Result<(), DriverError> {
        let cfg = LaunchDims {
            grid_dim: (
                (shape.intermediate as u32).div_ceil(GEMV_ROWS * FFN_RPW),
                shape.expert_blocks,
                1,
            ),
            block_dim: (GEMV_ROWS * 32, 1, 1),
            shared_mem_bytes: gemv_shared_bytes(shape.hidden as usize),
        };
        let mut builder = Cuda::launch(stream, &self.ffn_gemv[format.gemv_index()]);
        builder
            .arg(gate)
            .arg(up)
            .arg(hidden_states)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(inter);
        // SAFETY: the `*_community` launch this replaces, with the same
        // tables and the same buffers: one warp an output row over a grid
        // returning past `intermediate`, a block past the live dispatch
        // region returning on its inactive expert id, and every slot's row
        // of `inter` inside the `sorted_capacity` rows the caller holds.
        unsafe { builder.launch(cfg) }
    }

    /// The down projection of a narrow pass in fp32, each slot weighted into
    /// its row of `partial`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn down_gemv(
        &self,
        stream: &Arc<CudaStream>,
        format: KqFormat,
        shape: KqShape,
        down: &CudaSlice<u8>,
        inter: &CudaSlice<f32>,
        topk_weights: &CudaSlice<f32>,
        dispatch: &KqDispatch<'_>,
        partial: &mut CudaSlice<f32>,
    ) -> Result<(), DriverError> {
        let cfg = LaunchDims {
            grid_dim: (
                (shape.hidden as u32).div_ceil(GEMV_ROWS * DOWN_RPW),
                shape.expert_blocks,
                1,
            ),
            block_dim: (GEMV_ROWS * 32, 1, 1),
            shared_mem_bytes: gemv_shared_bytes(0),
        };
        let mut builder = Cuda::launch(stream, &self.down_gemv[format.gemv_index()]);
        builder
            .arg(down)
            .arg(inter)
            .arg(topk_weights)
            .arg(dispatch.sorted_token_ids)
            .arg(dispatch.expert_ids)
            .arg(dispatch.valid_tokens)
            .arg(&shape.top_k)
            .arg(&shape.block_size)
            .arg(&shape.hidden)
            .arg(&shape.intermediate)
            .arg(partial);
        // SAFETY: as `ffn_gemv`; `partial` is written only at a live pair.
        unsafe { builder.launch(cfg) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_blocks_of_either_kernel_fit_an_sm() {
        // Turing has 64 KiB of shared memory an SM, and both kernels ask
        // for two blocks there.
        for m in SLOT_TILES {
            assert!(ffn_shared_bytes(m) * 2 <= 65_536, "gate/up at {m} slots");
            assert!(down_shared_bytes(m) * 2 <= 65_536, "down at {m} slots");
        }
    }
}
