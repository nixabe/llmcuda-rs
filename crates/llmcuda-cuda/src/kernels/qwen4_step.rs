//! `qwen4exp`'s narrow pass — a decode step, a batch of them, a prompt's
//! last rows — where it differs from the wide one: the stream mixer in two
//! launches, and the indexer's rotation across threads.
//!
//! [`super::qwen4`] has the operations one at a time, which is what a
//! differential test wants and what a wide pass can afford. A decode step
//! runs 81 mixers, and at one row each of them was seven launches whose
//! arithmetic the device finished faster than the host could issue them:
//! measured on the shipped file, the mixers were 4.2 ms of a 15.6 ms step's
//! kernel time and 570 of its 1,450 launches.
//!
//! - [`Qwen4StepKernels::mix_down`]: the bottleneck and the injection
//!   weights of every row, scaled, with the bottleneck's SiLU. One block per
//!   four output rows, its eight warps each taking an eighth of the 8,192
//!   inputs — the projection it replaces gave a row group one warp, which
//!   walked all of them serially.
//! - [`Qwen4StepKernels::mix_up`]: the gate projection, its sigmoid and the
//!   mean over streams, a warp per output channel over that channel's row of
//!   every stream. (A thread per channel, walking its rows alone, measured
//!   41 us a launch against this form's and the two launches it replaced.)
//! - [`Qwen4StepKernels::index_pool`] and
//!   [`Qwen4StepKernels::index_query`]: [`super::qwen4`]'s, with the rotary
//!   pairs — a double-precision power, sine and cosine each — split across a
//!   block's threads instead of walked by one.
//!
//! Both mixer kernels read a Q8_0 matrix in the split layout
//! ([`super::mma::MmaKernels::repack_q8_0_half`]): the quants contiguous,
//! one fp16 scale a 32-element block. A block's products are summed and the
//! scale applied to the sum, in fp32 throughout; the int8 reach the float
//! pipe through the mantissa of `2^23` rather than a conversion, which on
//! Turing issues at a quarter of the multiply-add rate.
//!
//! CUDA C++, compiled at load.

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::qwen4::{Indexer, Qwen4Error, Streams};
use crate::backend::Cuda;

/// Output rows one block of `q4s_mix_down` owns. Mirrors `Q4S_ROWS`.
const DOWN_ROWS: usize = 4;
/// Warps of that block, each an equal slice of the inputs.
const DOWN_WARPS: usize = 8;
/// Warps of a `q4s_mix_up` block, a channel each.
const UP_WARPS: usize = 8;
/// Most streams `q4s_mix_up` carries a sum for. Mirrors `Q4S_UP_STREAMS`.
const UP_STREAMS: usize = 4;
/// Positions a mixer block contracts at once. Mirrors `Q4S_TOKENS`.
const MIX_TOKENS: usize = 4;
/// Threads the indexer kernels split a rotation across.
const INDEX_THREADS: usize = 128;

/// Most positions [`Qwen4StepKernels::index_pool`] takes: it walks the
/// blocks a pass completes one after another, which is the right shape for
/// the one a decode step completes and the wrong one for a prefill pass's
/// hundred.
pub const INDEX_POOL_MAX_POSITIONS: usize = 8;

const STEP_SRC: &str = r#"
extern __shared__ __align__(16) float q4s_shared[];

#define Q4S_ROWS 4
// One step of a sum the reference takes in index order: the product rounded,
// then the sum, never contracted.
#define Q4S_MAC(acc, a, b) __fadd_rn((acc), __fmul_rn((a), (b)))
// Most streams `q4s_mix_up` carries a sum for.
// Positions a mixer block contracts at once, and most streams `q4s_mix_up`
// carries a sum for beside them.
#define Q4S_TOKENS 4
// Most heads the selection's scoring carries a sum for, a query row.
#define Q4S_SCORE_HEADS 4
#define Q4S_UP_STREAMS 4

__device__ __forceinline__ float q4s_half(unsigned short bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

// An int8 as a float, given its byte with the sign bit flipped (`v + 128`):
// that byte in the mantissa of 2^23 is `2^23 + v + 128` exactly, and the
// subtraction is exact too.
__device__ __forceinline__ float q4s_i8(unsigned int biased) {
    return __uint_as_float(0x4B000000u | biased) - 8388736.0f;
}

// Four int8 of one word against four floats.
__device__ __forceinline__ float q4s_dot4(unsigned int q, const float* __restrict__ x) {
    q ^= 0x80808080u;
    return q4s_i8(q & 255u) * x[0] + q4s_i8((q >> 8) & 255u) * x[1]
         + q4s_i8((q >> 16) & 255u) * x[2] + q4s_i8(q >> 24) * x[3];
}

extern "C" {

// The mixer's bottleneck and injection weights: rows `[0, rank)` of the
// output are `silu(inv * down . x)` and rows `[rank, rank + streams)` are
// `inv * inject . x`.
//
// grid: (ceil((rank + streams) / Q4S_ROWS), ceil(tokens / Q4S_TOKENS)).
// block: 8 warps. A warp owns an eighth of the `wide` inputs, in 32-element
// scale blocks dealt to its lanes; the warps' sums meet in shared memory, in
// warp order. A block contracts its rows against up to Q4S_TOKENS positions
// at once, so a batched step loads a weight word once for all of them; each
// position's sum is taken in the order a block of one position takes it.
}  // extern "C"

template<int TOK>
__device__ __forceinline__ void q4s_mix_down_impl(
    const signed char* __restrict__ dq, const unsigned short* __restrict__ ds,
    const signed char* __restrict__ jq, const unsigned short* __restrict__ js,
    const float* __restrict__ x,
    float* __restrict__ bottleneck, float* __restrict__ inject,
    int wide, int rank, int streams, float inv, int tokens
) {
    int t0 = blockIdx.y * TOK;
    int r0 = blockIdx.x * Q4S_ROWS;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps = blockDim.x >> 5;
    int rows = rank + streams;
    int kblocks = wide >> 5;
    int per = kblocks / warps;          // scale blocks a warp owns

    const signed char* wq[Q4S_ROWS];
    const unsigned short* ws[Q4S_ROWS];
    #pragma unroll
    for (int j = 0; j < Q4S_ROWS; ++j) {
        int n = r0 + j;
        wq[j] = 0;
        ws[j] = 0;
        if (n < rank) {
            wq[j] = dq + (long long)n * wide;
            ws[j] = ds + (long long)n * kblocks;
        } else if (n < rows) {
            wq[j] = jq + (long long)(n - rank) * wide;
            ws[j] = js + (long long)(n - rank) * kblocks;
        }
    }

    float acc[Q4S_ROWS][TOK];
    #pragma unroll
    for (int j = 0; j < Q4S_ROWS; ++j) {
        #pragma unroll
        for (int k = 0; k < TOK; ++k) acc[j][k] = 0.0f;
    }
    for (int b = warp * per + lane; b < (warp + 1) * per; b += 32) {
        float sum[Q4S_ROWS][TOK];
        #pragma unroll
        for (int j = 0; j < Q4S_ROWS; ++j) {
            #pragma unroll
            for (int k = 0; k < TOK; ++k) sum[j][k] = 0.0f;
        }
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            unsigned int q[Q4S_ROWS];
            #pragma unroll
            for (int j = 0; j < Q4S_ROWS; ++j) {
                q[j] = wq[j] ? *(const unsigned int*)(wq[j] + b * 32 + 4 * w) : 0x80808080u;
            }
            #pragma unroll
            for (int k = 0; k < TOK; ++k) {
                if (t0 + k < tokens) {
                    float4 v = *(const float4*)(x + (long long)(t0 + k) * wide + b * 32 + 4 * w);
                    const float xv[4] = {v.x, v.y, v.z, v.w};
                    #pragma unroll
                    for (int j = 0; j < Q4S_ROWS; ++j) {
                        if (wq[j]) sum[j][k] += q4s_dot4(q[j], xv);
                    }
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < Q4S_ROWS; ++j) {
            if (wq[j]) {
                float scale = q4s_half(ws[j][b]);
                #pragma unroll
                for (int k = 0; k < TOK; ++k) acc[j][k] += scale * sum[j][k];
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < Q4S_ROWS; ++j) {
        #pragma unroll
        for (int k = 0; k < TOK; ++k) {
            float a = acc[j][k];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_xor_sync(0xffffffff, a, off);
            if (lane == 0) q4s_shared[(warp * Q4S_ROWS + j) * TOK + k] = a;
        }
    }
    __syncthreads();
    if (threadIdx.x < Q4S_ROWS * TOK) {
        int j = threadIdx.x / TOK;
        int k = threadIdx.x % TOK;
        int n = r0 + j;
        int t = t0 + k;
        if (t >= tokens) return;
        float total = 0.0f;
        for (int w = 0; w < warps; ++w) total += q4s_shared[(w * Q4S_ROWS + j) * TOK + k];
        float v = total * inv;
        if (n < rank) {
            bottleneck[(long long)t * rank + n] = v / (1.0f + expf(-v));
        } else if (n < rows) {
            inject[(long long)t * streams + (n - rank)] = v;
        }
    }
}

extern "C" {

__global__ void q4s_mix_down(
    const signed char* __restrict__ dq, const unsigned short* __restrict__ ds,
    const signed char* __restrict__ jq, const unsigned short* __restrict__ js,
    const float* __restrict__ x,
    float* __restrict__ bottleneck, float* __restrict__ inject,
    int wide, int rank, int streams, float inv, int tokens
) {
    q4s_mix_down_impl<Q4S_TOKENS>(dq, ds, jq, js, x, bottleneck, inject, wide, rank, streams,
                                  inv, tokens);
}

// A step of one sequence: the same block without the three positions'
// registers it does not use, which cost it 14.2 us a launch against 9.9.
__global__ void q4s_mix_down_t1(
    const signed char* __restrict__ dq, const unsigned short* __restrict__ ds,
    const signed char* __restrict__ jq, const unsigned short* __restrict__ js,
    const float* __restrict__ x,
    float* __restrict__ bottleneck, float* __restrict__ inject,
    int wide, int rank, int streams, float inv, int tokens
) {
    q4s_mix_down_impl<1>(dq, ds, jq, js, x, bottleneck, inject, wide, rank, streams, inv,
                         tokens);
}

// The mixer's output: channel `i` of a position is the mean over streams of
// `xn[s][i] * sigmoid(up[s * hidden + i] . lo)`.
//
// grid: (ceil(hidden / 8), ceil(tokens / Q4S_TOKENS)). block: 8 warps, a
// warp an output channel. A lane owns `rank / 32` consecutive inputs — eight
// at the model's rank — of each of the channel's `streams` rows, so a warp's
// loads of a row are one contiguous run and a lane's inputs share one scale;
// it contracts them against up to Q4S_TOKENS positions' bottlenecks.
__global__ void q4s_mix_up(
    const signed char* __restrict__ uq, const unsigned short* __restrict__ us,
    const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ mixed,
    int hidden, int streams, int rank, float inv, int tokens
) {
    int t0 = blockIdx.y * Q4S_TOKENS;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= hidden) return;
    int epl = rank >> 5;
    int k0 = lane * epl;

    float sum[Q4S_UP_STREAMS][Q4S_TOKENS];
    #pragma unroll
    for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
        #pragma unroll
        for (int k = 0; k < Q4S_TOKENS; ++k) sum[s][k] = 0.0f;
    }
    for (int w = 0; w < epl; w += 4) {
        unsigned int q[Q4S_UP_STREAMS];
        #pragma unroll
        for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
            q[s] = s < streams
                ? *(const unsigned int*)(uq + ((long long)s * hidden + i) * rank + k0 + w)
                : 0x80808080u;
        }
        #pragma unroll
        for (int k = 0; k < Q4S_TOKENS; ++k) {
            if (t0 + k < tokens) {
                float4 v = *(const float4*)(lo + (long long)(t0 + k) * rank + k0 + w);
                const float bv[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
                    if (s < streams) sum[s][k] += q4s_dot4(q[s], bv);
                }
            }
        }
    }
    float scale[Q4S_UP_STREAMS];
    #pragma unroll
    for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
        scale[s] = s < streams
            ? q4s_half(us[((long long)s * hidden + i) * (rank >> 5) + (k0 >> 5)])
            : 0.0f;
    }
    #pragma unroll
    for (int k = 0; k < Q4S_TOKENS; ++k) {
        int t = t0 + k;
        if (t >= tokens) break;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
            if (s < streams) {
                float gate = scale[s] * sum[s][k];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    gate += __shfl_xor_sync(0xffffffff, gate, off);
                float x = xn[((long long)t * streams + s) * hidden + i];
                acc += x * (1.0f / (1.0f + expf(-gate)));
            }
        }
        if (lane == 0) mixed[(long long)t * hidden + i] = acc * inv;
    }
}

}  // extern "C"

// One key's rotary pairs, dealt to the block's threads. NEOX pairing (`j`
// with `j + half`), the frequency from the pair index, in double precision
// as `q4_index_pool` has it. Each pair is one thread's from start to end.
__device__ __forceinline__ void q4s_rotate(float* v, int half, double position, float theta) {
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        double freq = pow((double)theta, -2.0 * (double)j / (double)(2 * half));
        double angle = position * freq;
        float sin_a = (float)sin(angle);
        float cos_a = (float)cos(angle);
        float x0 = v[j];
        float x1 = v[j + half];
        v[j] = __fsub_rn(__fmul_rn(x0, cos_a), __fmul_rn(x1, sin_a));
        v[j + half] = __fadd_rn(__fmul_rn(x0, sin_a), __fmul_rn(x1, cos_a));
    }
}

// `x * w / sqrt(mean(x^2) + eps)` over a `d`-wide row in place. The sum of
// squares is one thread's, in index order, as the reference sums it.
__device__ __forceinline__ void q4s_normalize(float* v, const float* weight, int d, float eps) {
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int j = 0; j < d; ++j) sum = __fadd_rn(sum, __fmul_rn(v[j], v[j]));
        q4s_shared[0] = 1.0f / sqrtf(sum / (float)d + eps);
    }
    __syncthreads();
    float scale = q4s_shared[0];
    for (int j = threadIdx.x; j < d; j += blockDim.x)
        v[j] = __fmul_rn(__fmul_rn(v[j], scale), weight[j]);
    __syncthreads();
}

extern "C" {

// `q4_index_pool` for a pass of a few positions: the blocks it completes
// one after another, each across the block's threads, then the carry.
//
// grid: 1.
__global__ void q4s_index_pool(
    const float* __restrict__ raw, float* partial, float* pooled,
    const float* __restrict__ weight, const int* __restrict__ first_position,
    int t, int d, int block, float eps, int rotated, float theta
) {
    int p0 = *first_position;
    int first_block = p0 / block;
    int complete = (p0 + t) / block - first_block;
    for (int i = 0; i < complete; ++i) {
        int b = first_block + i;
        float* key = pooled + (long long)b * d;
        for (int j = threadIdx.x; j < d; j += blockDim.x) {
            // Members before the pass are in the carry, and only the first
            // block has any.
            float sum = i == 0 ? partial[j] : 0.0f;
            for (int m = 0; m < block; ++m) {
                int row = b * block + m - p0;
                if (row >= 0) sum += raw[(long long)row * d + j];
            }
            key[j] = sum / (float)block;
        }
        __syncthreads();
        q4s_normalize(key, weight, d, eps);
        q4s_rotate(key, rotated / 2, (double)(b * block), theta);
        __syncthreads();
    }
    int open = (first_block + complete) * block;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float sum = complete == 0 ? partial[j] : 0.0f;
        for (int row = open > p0 ? open - p0 : 0; row < t; ++row)
            sum += raw[(long long)row * d + j];
        partial[j] = sum;
    }
}

// `q4_index_query`: each head's row RMS-normalized and rotated to its
// position, in place.
//
// grid: (positions, heads).
__global__ void q4s_index_query(
    float* q, const float* __restrict__ weight, const int* __restrict__ first_position,
    int d, float eps, int rotated, float theta
) {
    int row = blockIdx.x;
    float* v = q + ((long long)row * gridDim.y + blockIdx.y) * d;
    q4s_normalize(v, weight, d, eps);
    q4s_rotate(v, rotated / 2, (double)(*first_position + row), theta);
}

// The indexer's rotation at an image sequence's positions, on rows the
// normalization left unrotated: pair `j` of each of a row's `gridDim.y`
// vectors goes to the component of the row's `(t, h, w)` that
// `llmcuda_kernels::mrope::apply_imrope` gives it — `h` for `j % 3 == 1`
// below `3 * s1`, `w` for `j % 3 == 2` below `3 * s2`, `t` otherwise —
// with `q4s_rotate`'s arithmetic. For a text row the three are equal and
// this is `q4s_rotate` at that position.
//
// grid: (rows, vectors a row). Row `r` is `x`'s row `first_row + r`, its
// triple `triples[3 r ..]`.
__global__ void q4s_mrope_rotate(
    float* x, const int* __restrict__ triples, int first_row, int d, int rotated,
    float theta, int s1, int s2
) {
    int row = blockIdx.x;
    float* v = x + ((long long)(first_row + row) * gridDim.y + blockIdx.y) * d;
    const int* triple = triples + 3 * row;
    int half = rotated / 2;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        int p = triple[0];
        if (j % 3 == 1 && j < 3 * s1) p = triple[1];
        else if (j % 3 == 2 && j < 3 * s2) p = triple[2];
        double freq = pow((double)theta, -2.0 * (double)j / (double)(2 * half));
        double angle = (double)p * freq;
        float sin_a = (float)sin(angle);
        float cos_a = (float)cos(angle);
        float x0 = v[j];
        float x1 = v[j + half];
        v[j] = __fsub_rn(__fmul_rn(x0, cos_a), __fmul_rn(x1, sin_a));
        v[j + half] = __fadd_rn(__fmul_rn(x0, sin_a), __fmul_rn(x1, cos_a));
    }
}

// The MTP block's input before its projection, one (position, stream) row
// a block: the position's token embedding RMS-normalized with `enorm` over
// `hidden`, then the stream's `hidden` of the position's trunk residual `h`,
// RMS-normalized with `hnorm` over the whole of its `streams * hidden`
// (llama.cpp qwen4exp.cpp `graph_mtp`: `e_norm` repeated a stream,
// concatenated with `h_norm`). `out` is `[positions][streams][2 * hidden]`.
// grid: `positions * streams`. block: a whole number of warps, at most 1,024.
__global__ void q4s_mtp_input(const float* __restrict__ e, const float* __restrict__ h,
                              const float* __restrict__ enorm, const float* __restrict__ hnorm,
                              float* __restrict__ out, int hidden, int streams, float eps) {
    __shared__ float red[2][32];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int t = row / streams, s = row % streams;
    const long long wide = (long long)hidden * streams;
    const float* er = e + (long long)t * hidden;
    const float* hr = h + (long long)t * wide;
    float pe = 0.0f, ph = 0.0f;
    for (int j = tid; j < hidden; j += blockDim.x) pe = fmaf(er[j], er[j], pe);
    for (long long j = tid; j < wide; j += blockDim.x) ph = fmaf(hr[j], hr[j], ph);
    for (int off = 16; off > 0; off >>= 1) {
        pe += __shfl_xor_sync(0xffffffff, pe, off);
        ph += __shfl_xor_sync(0xffffffff, ph, off);
    }
    const int warp = tid / 32, lane = tid % 32, warps = blockDim.x / 32;
    if (lane == 0) { red[0][warp] = pe; red[1][warp] = ph; }
    __syncthreads();
    if (warp == 0) {
        pe = lane < warps ? red[0][lane] : 0.0f;
        ph = lane < warps ? red[1][lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            pe += __shfl_xor_sync(0xffffffff, pe, off);
            ph += __shfl_xor_sync(0xffffffff, ph, off);
        }
        if (lane == 0) { red[0][0] = pe; red[1][0] = ph; }
    }
    __syncthreads();
    const float inv_e = 1.0f / sqrtf(red[0][0] / (float)hidden + eps);
    const float inv_h = 1.0f / sqrtf(red[1][0] / (float)wide + eps);
    float* o = out + (long long)row * 2 * hidden;
    const float* hs = hr + (long long)s * hidden;
    const float* gain = hnorm + (long long)s * hidden;
    for (int j = tid; j < hidden; j += blockDim.x) {
        o[j] = er[j] * inv_e * enorm[j];
        o[hidden + j] = hs[j] * inv_h * gain[j];
    }
}

}  // extern "C"

// `q4_index_select`'s scores: block `b` of row `r` scores
// `sum over heads of max(q_h . key_b, 0) / sqrt(d)`, each dot summed in index
// order and the heads in theirs, as that kernel and the reference sum them.
//
// grid: (ceil(blocks any row sees / blockDim.x), ceil(rows / R)). A thread
// owns one block key and carries the sums of every head of R query rows
// down it, so a key element is loaded once for all of them: scored a row at
// a time, a pass of 2,048 rows walked the sequence's block keys 2,048 times
// over, and that traffic, not the arithmetic, was its cost. The rows'
// queries are staged in shared memory.
template<int R>
__device__ __forceinline__ void q4s_index_score_impl(
    const float* __restrict__ queries, const float* __restrict__ pooled,
    float* __restrict__ scores, const int* __restrict__ first_position,
    int heads, int d, int block, int keep, int stride, int rows
) {
    int r0 = blockIdx.y * R;
    int nr = rows - r0 < R ? rows - r0 : R;
    int p0 = *first_position;
    // The most blocks any row of the group sees: its last row's.
    int visible = (p0 + r0 + nr) / block;
    if (visible <= keep) return;
    if ((int)(blockIdx.x * blockDim.x) >= visible) return;
    const float* q = queries + (long long)r0 * heads * d;
    for (int i = threadIdx.x; i < nr * heads * d; i += blockDim.x) q4s_shared[i] = q[i];
    __syncthreads();
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= visible) return;
    const float* key = pooled + (long long)b * d;
    float dot[R][Q4S_SCORE_HEADS];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int h = 0; h < Q4S_SCORE_HEADS; ++h) dot[r][h] = 0.0f;
    }
    for (int j = 0; j < d; ++j) {
        float kv = key[j];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
                if (r < nr && h < heads)
                    dot[r][h] = Q4S_MAC(dot[r][h], q4s_shared[(r * heads + h) * d + j], kv);
            }
        }
    }
    float scale = 1.0f / sqrtf((float)d);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= nr) break;
        int row = r0 + r;
        int row_visible = (p0 + row + 1) / block;
        if (row_visible <= keep || b >= row_visible) continue;
        float score = 0.0f;
        #pragma unroll
        for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
            if (h < heads && dot[r][h] > 0.0f) score = Q4S_MAC(score, dot[r][h], scale);
        }
        scores[(long long)row * stride + b] = score;
    }
}

extern "C" {

__global__ void q4s_index_score_r1(
    const float* __restrict__ queries, const float* __restrict__ pooled,
    float* __restrict__ scores, const int* __restrict__ first_position,
    int heads, int d, int block, int keep, int stride, int rows
) {
    q4s_index_score_impl<1>(queries, pooled, scores, first_position, heads, d, block, keep,
                            stride, rows);
}

__global__ void q4s_index_score_r8(
    const float* __restrict__ queries, const float* __restrict__ pooled,
    float* __restrict__ scores, const int* __restrict__ first_position,
    int heads, int d, int block, int keep, int stride, int rows
) {
    q4s_index_score_impl<8>(queries, pooled, scores, first_position, heads, d, block, keep,
                            stride, rows);
}

// `q4_index_select`'s selection over the scores `q4s_index_score` wrote: the
// `keep` best of a row's visible blocks, ascending, ties to the earlier.
//
// The threshold is bisected on the score's bit pattern (no score is
// negative). A thread counts its own contiguous chunk, a warp sums its
// lanes, and every thread adds the warps' counts for itself from one of two
// arrays that alternate by pass, so a pass is one barrier.
//
// grid: (rows,). block: 512 threads. shared: 2 * 16 + 2 * 512 + 1 words.
__global__ void q4s_index_pick(
    const float* __restrict__ scores, int* __restrict__ out,
    const int* __restrict__ first_position,
    int block, int keep, int stride
) {
    unsigned* warp_count = (unsigned*)q4s_shared;          // [2][16]
    unsigned* count_a = warp_count + 32;                    // [512]
    unsigned* count_b = count_a + 512;                      // [512]
    unsigned* shared_ties = count_b + 512;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int threads = blockDim.x;
    int warps = threads >> 5;
    int visible = (*first_position + row + 1) / block;
    int* o = out + (long long)row * keep;
    if (visible <= keep) {
        for (int b = tid; b < visible; b += threads) o[b] = b;
        return;
    }
    // Contiguous chunks, so that each thread's selected blocks are a run of
    // the ascending output.
    int chunk = (visible + threads - 1) / threads;
    int lo = tid * chunk;
    int hi = lo + chunk < visible ? lo + chunk : visible;
    const unsigned* keys = (const unsigned*)(scores + (long long)row * stride);

    unsigned threshold = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        unsigned candidate = threshold | (1u << bit);
        unsigned n = 0u;
        for (int b = lo; b < hi; ++b) n += keys[b] >= candidate ? 1u : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) n += __shfl_xor_sync(0xffffffff, n, off);
        unsigned* mine = warp_count + (bit & 1) * 16;
        if ((tid & 31) == 0) mine[tid >> 5] = n;
        __syncthreads();
        unsigned total = 0u;
        for (int w = 0; w < warps; ++w) total += mine[w];
        if (total >= (unsigned)keep) threshold = candidate;
    }
    // Everything above the threshold is kept, and the earliest of those at
    // it until `keep` are.
    unsigned above = 0u, at = 0u;
    for (int b = lo; b < hi; ++b) {
        unsigned key = keys[b];
        above += key > threshold ? 1u : 0u;
        at += key == threshold ? 1u : 0u;
    }
    count_a[tid] = above;
    count_b[tid] = at;
    __syncthreads();
    if (tid == 0) {
        unsigned all_above = 0u;
        for (int c = 0; c < threads; ++c) all_above += count_a[c];
        unsigned ties = (unsigned)keep - all_above;
        unsigned offset = 0u, before = 0u;
        for (int c = 0; c < threads; ++c) {
            unsigned a = count_a[c], e = count_b[c];
            unsigned after = before + e;
            unsigned taken = (after < ties ? after : ties) - (before < ties ? before : ties);
            count_a[c] = offset;
            count_b[c] = before;
            offset += a + taken;
            before = after;
        }
        *shared_ties = ties;
    }
    __syncthreads();
    unsigned ties = *shared_ties;
    unsigned offset = count_a[tid];
    unsigned before = count_b[tid];
    for (int b = lo; b < hi; ++b) {
        unsigned key = keys[b];
        if (key > threshold || (key == threshold && before < ties)) o[offset++] = b;
        if (key == threshold) ++before;
    }
}

}  // extern "C"
"#;

/// A Q8_0 matrix in the split layout: quants `[rows][k]`, scales
/// `[rows][k / 32]`.
#[derive(Clone, Copy)]
pub struct SplitMatrix<'a> {
    pub quants: &'a CudaSlice<i8>,
    pub scales: &'a CudaSlice<u16>,
}

/// The compiled kernels.
pub struct Qwen4StepKernels {
    /// A block of up to four positions, and a block of one.
    mix_down: [CudaFunction; 2],
    mix_up: CudaFunction,
    index_pool: CudaFunction,
    index_query: CudaFunction,
}

/// Threads of a `q4s_index_score` block, a block key each.
const SCORE_THREADS: usize = 128;
/// Threads of a `q4s_index_pick` block. Mirrors the kernel's arrays.
const PICK_THREADS: usize = 512;
/// Its shared words: two warp-count arrays, two per-thread arrays, a scalar.
const PICK_SHARED_WORDS: usize = 2 * 16 + 2 * PICK_THREADS + 1;

/// The indexer's selection at any width, in two launches: every visible
/// block scored across the card, then the best `keep` picked a row.
///
/// [`super::qwen4::Qwen4Kernels::index_select`] does both in one block a
/// row, which for one row is one block on one multiprocessor walking every
/// visible key: measured 741 us a call at 8,192 positions on an RTX 8000,
/// ten calls a decode step, and growing with the context. The scores are
/// summed in that kernel's order and the selection is the same.
pub struct Qwen4SelectKernels {
    /// One query row a block, and [`SCORE_ROWS`] of them.
    score: [CudaFunction; 2],
    pick: CudaFunction,
    query: CudaFunction,
    mrope: CudaFunction,
    mtp_input: CudaFunction,
}

/// Query rows a block of the wide scoring kernel carries. Mirrors
/// `q4s_index_score_r8`.
const SCORE_ROWS: usize = 8;
/// Most heads the scoring carries a sum for. Mirrors `Q4S_SCORE_HEADS`.
const SCORE_HEADS: usize = 4;

impl Qwen4SelectKernels {
    /// Compile the kernels.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, Qwen4Error> {
        let ptx = Cuda::compile(ctx, STEP_SRC, "qwen4_step").map_err(|_| {
            Qwen4Error::UnsupportedShape {
                what: "qwen4 selection kernels (compilation failed)",
                value: 0,
            }
        })?;
        let module = Cuda::load(ctx, &ptx)?;
        Ok(Self {
            score: [
                Cuda::kernel(&module, "q4s_index_score_r1")?,
                Cuda::kernel(&module, "q4s_index_score_r8")?,
            ],
            pick: Cuda::kernel(&module, "q4s_index_pick")?,
            query: Cuda::kernel(&module, "q4s_index_query")?,
            mrope: Cuda::kernel(&module, "q4s_mrope_rotate")?,
            mtp_input: Cuda::kernel(&module, "q4s_mtp_input")?,
        })
    }

    /// Whether the kernels serve this indexer: a head's sum each in a
    /// register, and the row's queries in a block's shared memory.
    pub fn serves(ix: Indexer) -> bool {
        ix.heads <= SCORE_HEADS && ix.heads * ix.dim * SCORE_ROWS <= 8192 && ix.block > 0
    }

    /// [`super::qwen4::Qwen4Kernels::index_select`], with the same contract
    /// and the same result.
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
        if !Self::serves(ix) {
            return Err(Qwen4Error::UnsupportedShape {
                what: "indexer heads for the two-launch selection",
                value: ix.heads,
            });
        }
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
        if visible > ix.keep {
            // A group of rows a block wherever the pass has a group to give.
            let (kernel, group) = if positions >= SCORE_ROWS {
                (&self.score[1], SCORE_ROWS)
            } else {
                (&self.score[0], 1)
            };
            let positions_i = positions as i32;
            let cfg = LaunchDims {
                grid_dim: (
                    visible.div_ceil(SCORE_THREADS) as u32,
                    positions.div_ceil(group) as u32,
                    1,
                ),
                block_dim: (SCORE_THREADS as u32, 1, 1),
                shared_mem_bytes: (group * ix.heads * ix.dim * size_of::<f32>()) as u32,
            };
            let mut builder = Cuda::launch(stream, kernel);
            builder
                .arg(queries)
                .arg(pooled)
                .arg(&*scores)
                .arg(first_position)
                .arg(&heads)
                .arg(&d)
                .arg(&block)
                .arg(&keep)
                .arg(&stride)
                .arg(&positions_i);
            // SAFETY: a thread scores one block key for a group of rows,
            // below the most blocks any of them sees, which is at most
            // `visible`: inside `pooled`; and writes a row's score only
            // below that row's own count, inside its `stride` scores.
            unsafe { builder.launch(cfg) }?;
        }
        let cfg = LaunchDims {
            grid_dim: (positions as u32, 1, 1),
            block_dim: (PICK_THREADS as u32, 1, 1),
            shared_mem_bytes: (PICK_SHARED_WORDS * size_of::<u32>()) as u32,
        };
        let mut builder = Cuda::launch(stream, &self.pick);
        builder
            .arg(&*scores)
            .arg(out)
            .arg(first_position)
            .arg(&block)
            .arg(&keep)
            .arg(&stride);
        // SAFETY: one block a row, 512 threads as its arrays are sized,
        // reading the row's visible scores and writing its `keep` slots.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// [`super::qwen4::Qwen4Kernels::index_query`], with the same contract
    /// and the same result: the rotary pairs of a row dealt across a block's
    /// threads. That kernel gives each row and head one thread for its 32
    /// double-precision rotations, 5.5 ms a launch for a 2,048-row pass.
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
            &self.query,
            stream,
            ix,
            q,
            weight,
            first_position,
            positions,
        )
    }
}

impl Qwen4SelectKernels {
    /// Rotate `rows` rows of `x`, from row `first_row`, each `vectors`
    /// vectors of `ix.dim` floats, to an image sequence's positions:
    /// `triples` holds a `(t, h, w)` a row, and `sections` are the model's
    /// rotary sections. The rows must be normalized and not yet rotated —
    /// the indexer's own kernels given `rope_dim` zero leave them so. The
    /// arithmetic is `llmcuda_kernels::mrope::apply_imrope`'s, which for a
    /// text row is the rotation those kernels make.
    ///
    /// Indexer queries are `vectors` = `ix.heads` a row; block keys one.
    #[allow(clippy::too_many_arguments)]
    pub fn mrope_rotate(
        &self,
        stream: &Arc<CudaStream>,
        ix: Indexer,
        x: &mut CudaSlice<f32>,
        triples: &CudaSlice<i32>,
        first_row: usize,
        rows: usize,
        vectors: usize,
        sections: [u32; 3],
    ) -> Result<(), Qwen4Error> {
        let pairs = (sections[0] + sections[1] + sections[2]) as usize;
        if ix.rope_dim != 2 * pairs || ix.rope_dim > ix.dim {
            return Err(Qwen4Error::UnsupportedShape {
                what: "indexer rotary dims for these sections",
                value: ix.rope_dim,
            });
        }
        need(
            "rotated rows",
            (first_row + rows) * vectors * ix.dim,
            x.len(),
        )?;
        need("rotary triples", 3 * rows, triples.len())?;
        if rows == 0 || vectors == 0 {
            return Ok(());
        }
        let (first_row, d, rotated) = (first_row as i32, ix.dim as i32, ix.rope_dim as i32);
        let (s1, s2) = (sections[1] as i32, sections[2] as i32);
        let cfg = LaunchDims {
            grid_dim: (rows as u32, vectors as u32, 1),
            block_dim: (pairs.next_power_of_two().min(INDEX_THREADS) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.mrope);
        builder
            .arg(x)
            .arg(triples)
            .arg(&first_row)
            .arg(&d)
            .arg(&rotated)
            .arg(&ix.theta)
            .arg(&s1)
            .arg(&s2);
        // SAFETY: one block a row and vector, inside `x` by the check above,
        // each reading its row's triple, inside `triples`.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// The MTP block's input before its projection, `positions` rows:
    /// `llmcuda_kernels::qwen4::mtp_input` for each. `e` is the rows' token
    /// embeddings, `[positions][hidden]`; `h` the trunk's residual each
    /// reads, `[positions][streams][hidden]`; `enorm` `[hidden]` and
    /// `hnorm` `[streams][hidden]` the gains. Writes
    /// `[positions][streams][2 * hidden]` into `out`. Compiled with the
    /// selection kernels because every pass has those.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_input(
        &self,
        stream: &Arc<CudaStream>,
        e: &CudaSlice<f32>,
        h: &CudaSlice<f32>,
        enorm: &CudaSlice<f32>,
        hnorm: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        positions: usize,
        hidden: usize,
        streams: usize,
        eps: f32,
    ) -> Result<(), Qwen4Error> {
        let wide = hidden * streams;
        need("mtp embeddings", positions * hidden, e.len())?;
        need("mtp residual", positions * wide, h.len())?;
        need("mtp enorm", hidden, enorm.len())?;
        need("mtp hnorm", wide, hnorm.len())?;
        need("mtp input", positions * 2 * wide, out.len())?;
        if positions == 0 || hidden == 0 || streams == 0 {
            return Ok(());
        }
        let (n, s) = (hidden as i32, streams as i32);
        let cfg = LaunchDims {
            grid_dim: ((positions * streams) as u32, 1, 1),
            block_dim: (hidden.next_multiple_of(32).min(1024) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.mtp_input);
        builder
            .arg(e)
            .arg(h)
            .arg(enorm)
            .arg(hnorm)
            .arg(out)
            .arg(&n)
            .arg(&s)
            .arg(&eps);
        // SAFETY: one block a (position, stream) row of `out`, reading its
        // position's row of `e` and of `h` and the gains, every extent
        // checked above; the block is whole warps, as the reduction needs.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}

fn launch_index_query(
    kernel: &CudaFunction,
    stream: &Arc<CudaStream>,
    ix: Indexer,
    q: &mut CudaSlice<f32>,
    weight: &CudaSlice<f32>,
    first_position: &CudaSlice<i32>,
    positions: usize,
) -> Result<(), Qwen4Error> {
    need("indexer queries", positions * ix.heads * ix.dim, q.len())?;
    need("indexer norm weight", ix.dim, weight.len())?;
    need("indexer position", 1, first_position.len())?;
    if positions == 0 {
        return Ok(());
    }
    let (d, rotated) = (ix.dim as i32, ix.rope_dim as i32);
    let cfg = LaunchDims {
        grid_dim: (positions as u32, ix.heads as u32, 1),
        block_dim: (INDEX_THREADS as u32, 1, 1),
        shared_mem_bytes: size_of::<f32>() as u32,
    };
    let mut builder = Cuda::launch(stream, kernel);
    builder
        .arg(q)
        .arg(weight)
        .arg(first_position)
        .arg(&d)
        .arg(&ix.eps)
        .arg(&rotated)
        .arg(&ix.theta);
    // SAFETY: one block per position and head, each owning its row.
    unsafe { builder.launch(cfg) }?;
    Ok(())
}

fn need(what: &'static str, needed: usize, got: usize) -> Result<(), Qwen4Error> {
    if got >= needed {
        Ok(())
    } else {
        Err(Qwen4Error::TooShort { what, needed, got })
    }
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
            ],
            mix_up: Cuda::kernel(&module, "q4s_mix_up")?,
            index_pool: Cuda::kernel(&module, "q4s_index_pool")?,
            index_query: Cuda::kernel(&module, "q4s_index_query")?,
        })
    }

    /// Whether the mixer kernels serve a residual of this shape: the wide
    /// input in whole 32-element blocks dealt equally to eight warps, and a
    /// bottleneck a warp's lanes share out in whole words with one scale a
    /// lane.
    pub fn serves(g: Streams) -> bool {
        g.wide().is_multiple_of(32 * DOWN_WARPS)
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
        } else {
            (&self.mix_down[0], MIX_TOKENS)
        };
        let cfg = LaunchDims {
            grid_dim: (
                (g.rank + streams).div_ceil(DOWN_ROWS) as u32,
                positions.div_ceil(group) as u32,
                1,
            ),
            block_dim: ((DOWN_WARPS * 32) as u32, 1, 1),
            shared_mem_bytes: (DOWN_WARPS * DOWN_ROWS * group * size_of::<f32>()) as u32,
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
        let cfg = LaunchDims {
            grid_dim: (
                g.hidden.div_ceil(UP_WARPS) as u32,
                positions.div_ceil(MIX_TOKENS) as u32,
                1,
            ),
            block_dim: ((UP_WARPS * 32) as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = Cuda::launch(stream, &self.mix_up);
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

    /// [`super::qwen4::Qwen4Kernels::index_pool`] for a pass of at most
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

    /// [`super::qwen4::Qwen4Kernels::index_query`], with the same contract.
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
