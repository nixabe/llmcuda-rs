extern __shared__ __align__(16) float q4s_shared[];

#define Q4S_DOWN_ROWS_Q8 1
#define Q4S_DOWN_ROWS_BF16 2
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

__device__ __forceinline__ unsigned int q4s_ldg4(const void* p) {
    unsigned int v;
    asm volatile("ld.global.nc.L2::128B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 q4s_ldg8(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L2::128B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 q4s_ldg16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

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
__device__ __forceinline__ float q4s_dot4(unsigned int q, float4 v) {
    q ^= 0x80808080u;
    return q4s_i8(q & 255u) * v.x + q4s_i8((q >> 8) & 255u) * v.y
         + q4s_i8((q >> 16) & 255u) * v.z + q4s_i8(q >> 24) * v.w;
}

// Eight little-endian bfloat16 weights in one 16-byte load against eight
// floats. Each bfloat16 is the high half of its binary32 representation.
__device__ __forceinline__ float q4s_bf16_dot8(uint4 w, float4 x0, float4 x1) {
    float s = __uint_as_float(w.x << 16) * x0.x;
    s += __uint_as_float(w.x & 0xffff0000u) * x0.y;
    s += __uint_as_float(w.y << 16) * x0.z;
    s += __uint_as_float(w.y & 0xffff0000u) * x0.w;
    s += __uint_as_float(w.z << 16) * x1.x;
    s += __uint_as_float(w.z & 0xffff0000u) * x1.y;
    s += __uint_as_float(w.w << 16) * x1.z;
    s += __uint_as_float(w.w & 0xffff0000u) * x1.w;
    return s;
}

extern "C" {

// The mixer's bottleneck and injection weights: rows `[0, rank)` of the
// output are `silu(inv * down . x)` and rows `[rank, rank + streams)` are
// `inv * inject . x`.
//
// grid: (rank + streams, ceil(tokens / TOK)), TOK the positions the entry
// point's block takes: one, three or Q4S_TOKENS.
// block: 4 warps. Each warp owns a quarter of the `wide` inputs; 8 consecutive
// lanes share one 32-element scale block (4 contiguous int8 bytes each -> 128
// contiguous bytes per warp load, 100% coalesced). Each position's sum is
// taken in the exact same order across TOK = 1, 3, 4.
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
    int n = blockIdx.x;
    int rows = rank + streams;
    if (n >= rows) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps = blockDim.x >> 5;
    int kblocks = wide >> 5;
    int per = kblocks / warps;          // scale blocks a warp owns
    int blk_in_w = lane >> 3;           // 0..3: 4 scale blocks per warp step
    int sub = (lane & 7) * 4;           // 0, 4, ..., 28: 4 consecutive bytes

    const signed char* wq = n < rank
        ? dq + (long long)n * wide
        : jq + (long long)(n - rank) * wide;
    const unsigned short* ws = n < rank
        ? ds + (long long)n * kblocks
        : js + (long long)(n - rank) * kblocks;

    float acc[TOK];
    #pragma unroll
    for (int k = 0; k < TOK; ++k) acc[k] = 0.0f;

    int b0 = warp * per;
    int b1 = b0 + per;
    for (int b = b0 + blk_in_w; b < b1; b += 4) {
        int kidx = b * 32 + sub;
        unsigned int q = q4s_ldg4(wq + kidx);
        float sc = q4s_half(ws[b]);
        float4 xv[TOK];
        #pragma unroll
        for (int k = 0; k < TOK; ++k) {
            int tk = t0 + k < tokens ? t0 + k : tokens - 1;
            xv[k] = *(const float4*)(x + (long long)tk * wide + kidx);
        }
        #pragma unroll
        for (int k = 0; k < TOK; ++k) {
            if (t0 + k < tokens) acc[k] += sc * q4s_dot4(q, xv[k]);
        }
    }
    #pragma unroll
    for (int k = 0; k < TOK; ++k) {
        float a = acc[k];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_xor_sync(0xffffffff, a, off);
        if (lane == 0) q4s_shared[warp * TOK + k] = a;
    }
    __syncthreads();
    if (threadIdx.x < TOK) {
        int k = threadIdx.x;
        int t = t0 + k;
        if (t >= tokens) return;
        float total = 0.0f;
        for (int w = 0; w < warps; ++w) total += q4s_shared[w * TOK + k];
        float v = total * inv;
        if (n < rank) {
            bottleneck[(long long)t * rank + n] = v / (1.0f + expf(-v));
        } else {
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

// Two or three positions: the same block without the fourth's registers,
// 15.5 us a launch at three against 19.2.
__global__ void q4s_mix_down_t3(
    const signed char* __restrict__ dq, const unsigned short* __restrict__ ds,
    const signed char* __restrict__ jq, const unsigned short* __restrict__ js,
    const float* __restrict__ x,
    float* __restrict__ bottleneck, float* __restrict__ inject,
    int wide, int rank, int streams, float inv, int tokens
) {
    q4s_mix_down_impl<3>(dq, ds, jq, js, x, bottleneck, inject, wide, rank, streams, inv,
                         tokens);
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

}  // extern "C"

// The mixer's output: channel `i` of a position is the mean over streams of
// `xn[s][i] * sigmoid(up[s * hidden + i] . lo)`.
//
// grid: (ceil(hidden / 4), ceil(tokens / TOK)). block: 4 warps, a warp an
// output channel. When `rank == 256` (`epl == 8`, the shipped geometry), each
// lane loads 8 consecutive int8 bytes in one `ldg8` (256 contiguous bytes per
// warp, 100% coalesced).
template<int TOK>
__device__ __forceinline__ void q4s_mix_up_impl(
    const signed char* __restrict__ uq, const unsigned short* __restrict__ us,
    const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ mixed,
    int hidden, int streams, int rank, float inv, int tokens
) {
    int t0 = blockIdx.y * TOK;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= hidden) return;
    int epl = rank >> 5;
    int k0 = lane * epl;
    int sb = k0 >> 5;

    if (epl == 8) {
        uint2 q[Q4S_UP_STREAMS];
        float scale[Q4S_UP_STREAMS];
        #pragma unroll
        for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
            if (s < streams) {
                q[s] = q4s_ldg8(uq + ((long long)s * hidden + i) * rank + k0);
                scale[s] = q4s_half(us[((long long)s * hidden + i) * (rank >> 5) + sb]);
            }
        }
        float4 lo0[TOK], lo1[TOK];
        #pragma unroll
        for (int k = 0; k < TOK; ++k) {
            int tk = t0 + k < tokens ? t0 + k : tokens - 1;
            const float* lp = lo + (long long)tk * rank + k0;
            lo0[k] = *(const float4*)(lp);
            lo1[k] = *(const float4*)(lp + 4);
        }
        #pragma unroll
        for (int k = 0; k < TOK; ++k) {
            int t = t0 + k;
            if (t >= tokens) break;
            float acc = 0.0f;
            #pragma unroll
            for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
                if (s < streams) {
                    float gate = scale[s] * (q4s_dot4(q[s].x, lo0[k]) + q4s_dot4(q[s].y, lo1[k]));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        gate += __shfl_xor_sync(0xffffffff, gate, off);
                    if (lane == 0) {
                        float x = xn[((long long)t * streams + s) * hidden + i];
                        acc += x * (1.0f / (1.0f + expf(-gate)));
                    }
                }
            }
            if (lane == 0) mixed[(long long)t * hidden + i] = acc * inv;
        }
        return;
    }

    float sum[Q4S_UP_STREAMS][TOK];
    #pragma unroll
    for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
        #pragma unroll
        for (int k = 0; k < TOK; ++k) sum[s][k] = 0.0f;
    }
    for (int w = 0; w < epl; w += 4) {
        unsigned int q[Q4S_UP_STREAMS];
        #pragma unroll
        for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
            q[s] = s < streams
                ? q4s_ldg4(uq + ((long long)s * hidden + i) * rank + k0 + w)
                : 0x80808080u;
        }
        #pragma unroll
        for (int k = 0; k < TOK; ++k) {
            if (t0 + k < tokens) {
                float4 v = *(const float4*)(lo + (long long)(t0 + k) * rank + k0 + w);
                #pragma unroll
                for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
                    if (s < streams) sum[s][k] += q4s_dot4(q[s], v);
                }
            }
        }
    }
    float scale[Q4S_UP_STREAMS];
    #pragma unroll
    for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
        scale[s] = s < streams
            ? q4s_half(us[((long long)s * hidden + i) * (rank >> 5) + sb])
            : 0.0f;
    }
    #pragma unroll
    for (int k = 0; k < TOK; ++k) {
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
                if (lane == 0) {
                    float x = xn[((long long)t * streams + s) * hidden + i];
                    acc += x * (1.0f / (1.0f + expf(-gate)));
                }
            }
        }
        if (lane == 0) mixed[(long long)t * hidden + i] = acc * inv;
    }
}

extern "C" {

__global__ void q4s_mix_up(
    const signed char* __restrict__ uq, const unsigned short* __restrict__ us,
    const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ mixed,
    int hidden, int streams, int rank, float inv, int tokens
) {
    q4s_mix_up_impl<Q4S_TOKENS>(uq, us, lo, xn, mixed, hidden, streams, rank, inv, tokens);
}

__global__ void q4s_mix_up_t3(
    const signed char* __restrict__ uq, const unsigned short* __restrict__ us,
    const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ mixed,
    int hidden, int streams, int rank, float inv, int tokens
) {
    q4s_mix_up_impl<3>(uq, us, lo, xn, mixed, hidden, streams, rank, inv, tokens);
}

__global__ void q4s_mix_up_t1(
    const signed char* __restrict__ uq, const unsigned short* __restrict__ us,
    const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ mixed,
    int hidden, int streams, int rank, float inv, int tokens
) {
    q4s_mix_up_impl<1>(uq, us, lo, xn, mixed, hidden, streams, rank, inv, tokens);
}

}  // extern "C"

template<int TOK>
__device__ __forceinline__ void q4s_mix_down_bf16_impl(
    const unsigned char* __restrict__ dw, const unsigned char* __restrict__ jw,
    const float* __restrict__ x,
    float* __restrict__ bottleneck, float* __restrict__ inject,
    int wide, int rank, int streams, float inv, int tokens
) {
    int t0 = blockIdx.y * TOK;
    int r0 = blockIdx.x * Q4S_DOWN_ROWS_BF16;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps = blockDim.x >> 5;
    int rows = rank + streams;
    int chunks = wide >> 3;
    int per = chunks / warps;

    const unsigned char* wp[Q4S_DOWN_ROWS_BF16];
    #pragma unroll
    for (int j = 0; j < Q4S_DOWN_ROWS_BF16; ++j) {
        int n = r0 + j;
        wp[j] = 0;
        if (n < rank) {
            wp[j] = dw + (long long)n * wide * 2;
        } else if (n < rows) {
            wp[j] = jw + (long long)(n - rank) * wide * 2;
        }
    }

    float acc[Q4S_DOWN_ROWS_BF16][TOK];
    #pragma unroll
    for (int j = 0; j < Q4S_DOWN_ROWS_BF16; ++j) {
        #pragma unroll
        for (int k = 0; k < TOK; ++k) acc[j][k] = 0.0f;
    }
    for (int c = warp * per + lane; c < (warp + 1) * per; c += 32) {
        uint4 w[Q4S_DOWN_ROWS_BF16];
        #pragma unroll
        for (int j = 0; j < Q4S_DOWN_ROWS_BF16; ++j) {
            w[j] = wp[j] ? q4s_ldg16(wp[j] + (long long)c * 16) : make_uint4(0, 0, 0, 0);
        }
        if (TOK == 1) {
            float4 x0 = *(const float4*)(x + (long long)t0 * wide + c * 8);
            float4 x1 = *(const float4*)(x + (long long)t0 * wide + c * 8 + 4);
            #pragma unroll
            for (int j = 0; j < Q4S_DOWN_ROWS_BF16; ++j) {
                if (wp[j]) acc[j][0] += q4s_bf16_dot8(w[j], x0, x1);
            }
        } else {
            float4 x0[TOK], x1[TOK];
            #pragma unroll
            for (int k = 0; k < TOK; ++k) {
                int tk = t0 + k < tokens ? t0 + k : tokens - 1;
                x0[k] = *(const float4*)(x + (long long)tk * wide + c * 8);
                x1[k] = *(const float4*)(x + (long long)tk * wide + c * 8 + 4);
            }
            #pragma unroll
            for (int k = 0; k < TOK; ++k) {
                if (t0 + k < tokens) {
                    #pragma unroll
                    for (int j = 0; j < Q4S_DOWN_ROWS_BF16; ++j) {
                        if (wp[j]) acc[j][k] += q4s_bf16_dot8(w[j], x0[k], x1[k]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < Q4S_DOWN_ROWS_BF16; ++j) {
        #pragma unroll
        for (int k = 0; k < TOK; ++k) {
            float a = acc[j][k];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a += __shfl_xor_sync(0xffffffff, a, off);
            if (lane == 0) q4s_shared[(warp * Q4S_DOWN_ROWS_BF16 + j) * TOK + k] = a;
        }
    }
    __syncthreads();
    if (threadIdx.x < Q4S_DOWN_ROWS_BF16 * TOK) {
        int j = threadIdx.x / TOK;
        int k = threadIdx.x % TOK;
        int n = r0 + j;
        int t = t0 + k;
        if (t >= tokens) return;
        float total = 0.0f;
        for (int w = 0; w < warps; ++w)
            total += q4s_shared[(w * Q4S_DOWN_ROWS_BF16 + j) * TOK + k];
        float v = total * inv;
        if (n < rank) {
            bottleneck[(long long)t * rank + n] = v / (1.0f + expf(-v));
        } else if (n < rows) {
            inject[(long long)t * streams + (n - rank)] = v;
        }
    }
}

template<int TOK>
__device__ __forceinline__ void q4s_mix_up_bf16_impl(
    const unsigned char* __restrict__ uw,
    const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ mixed,
    int hidden, int streams, int rank, float inv, int tokens
) {
    int t0 = blockIdx.y * TOK;
    int lane = threadIdx.x & 31;
    int i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= hidden) return;
    int chunks = rank >> 3;

    float sum[Q4S_UP_STREAMS][TOK];
    #pragma unroll
    for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
        #pragma unroll
        for (int k = 0; k < TOK; ++k) sum[s][k] = 0.0f;
    }
    for (int c = lane; c < chunks; c += 32) {
        uint4 w[Q4S_UP_STREAMS];
        #pragma unroll
        for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
            w[s] = s < streams
                ? *(const uint4*)(uw + ((long long)s * hidden + i) * rank * 2 + c * 16)
                : make_uint4(0, 0, 0, 0);
        }
        if (TOK == 1) {
            float4 b0 = *(const float4*)(lo + (long long)t0 * rank + c * 8);
            float4 b1 = *(const float4*)(lo + (long long)t0 * rank + c * 8 + 4);
            #pragma unroll
            for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
                if (s < streams) sum[s][0] += q4s_bf16_dot8(w[s], b0, b1);
            }
        } else {
            float4 b0[TOK], b1[TOK];
            #pragma unroll
            for (int k = 0; k < TOK; ++k) {
                int tk = t0 + k < tokens ? t0 + k : tokens - 1;
                b0[k] = *(const float4*)(lo + (long long)tk * rank + c * 8);
                b1[k] = *(const float4*)(lo + (long long)tk * rank + c * 8 + 4);
            }
            #pragma unroll
            for (int k = 0; k < TOK; ++k) {
                if (t0 + k < tokens) {
                    #pragma unroll
                    for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
                        if (s < streams) sum[s][k] += q4s_bf16_dot8(w[s], b0[k], b1[k]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < TOK; ++k) {
        int t = t0 + k;
        if (t >= tokens) break;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < Q4S_UP_STREAMS; ++s) {
            if (s < streams) {
                float gate = sum[s][k];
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

extern "C" {

__global__ void q4s_mix_down_bf16(
    const unsigned char* __restrict__ dw, const unsigned char* __restrict__ jw,
    const float* __restrict__ x,
    float* __restrict__ bottleneck, float* __restrict__ inject,
    int wide, int rank, int streams, float inv, int tokens
) {
    q4s_mix_down_bf16_impl<Q4S_TOKENS>(dw, jw, x, bottleneck, inject, wide, rank, streams, inv,
                                       tokens);
}

__global__ void q4s_mix_down_bf16_t3(
    const unsigned char* __restrict__ dw, const unsigned char* __restrict__ jw,
    const float* __restrict__ x,
    float* __restrict__ bottleneck, float* __restrict__ inject,
    int wide, int rank, int streams, float inv, int tokens
) {
    q4s_mix_down_bf16_impl<3>(dw, jw, x, bottleneck, inject, wide, rank, streams, inv, tokens);
}

__global__ void q4s_mix_down_bf16_t1(
    const unsigned char* __restrict__ dw, const unsigned char* __restrict__ jw,
    const float* __restrict__ x,
    float* __restrict__ bottleneck, float* __restrict__ inject,
    int wide, int rank, int streams, float inv, int tokens
) {
    q4s_mix_down_bf16_impl<1>(dw, jw, x, bottleneck, inject, wide, rank, streams, inv, tokens);
}

__global__ void q4s_mix_up_bf16(
    const unsigned char* __restrict__ uw,
    const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ mixed,
    int hidden, int streams, int rank, float inv, int tokens
) {
    q4s_mix_up_bf16_impl<Q4S_TOKENS>(uw, lo, xn, mixed, hidden, streams, rank, inv, tokens);
}

__global__ void q4s_mix_up_bf16_t3(
    const unsigned char* __restrict__ uw,
    const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ mixed,
    int hidden, int streams, int rank, float inv, int tokens
) {
    q4s_mix_up_bf16_impl<3>(uw, lo, xn, mixed, hidden, streams, rank, inv, tokens);
}

__global__ void q4s_mix_up_bf16_t1(
    const unsigned char* __restrict__ uw,
    const float* __restrict__ lo, const float* __restrict__ xn,
    float* __restrict__ mixed,
    int hidden, int streams, int rank, float inv, int tokens
) {
    q4s_mix_up_bf16_impl<1>(uw, lo, xn, mixed, hidden, streams, rank, inv, tokens);
}

// Fused combine + stream RMSNorm + fp16 staging for wide prefill passes:
// updates `residual` in place, writes fp32 `out` (for `q4_mix_gate`) and
// fp16 `out_half` (directly into `HalfStage`'s staged buffer, eliminating the
// subsequent `hg_to_half` pass over `[tokens, streams * hidden]`).
//
// grid: (tokens * streams), block: 512 (or <= 1024). When `width % 4 == 0`
// and `width <= blockDim.x * 4` (the shipped `hidden = 2048` with 512 threads),
// each thread holds its four floats in registers across the reduction so
// `residual` is read and written once.
__global__ void q4s_combine_norm_f16(
    float* __restrict__ residual,
    const float* __restrict__ output,
    const float* __restrict__ inject,
    const float* __restrict__ weight,
    float* __restrict__ out,
    unsigned short* __restrict__ out_half,
    int width,
    int streams,
    int inject_stride,
    int inject_offset,
    float eps
) {
    int row = blockIdx.x;
    int t = row / streams;
    int s = row % streams;
    long long base = (long long)row * width;
    long long from = (long long)t * width;
    long long gain = (long long)s * width;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int warps = blockDim.x >> 5;

    float w_raw = inject[(long long)t * inject_stride + inject_offset + s];
    float w = 2.0f * (1.0f / (1.0f + expf(-w_raw)));

    if ((width & 3) == 0 && width <= blockDim.x * 4) {
        int j4 = tid * 4;
        float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq = 0.0f;
        if (j4 < width) {
            r = *(const float4*)(residual + base + j4);
            float4 o = *(const float4*)(output + from + j4);
            r.x += o.x * w;
            r.y += o.y * w;
            r.z += o.z * w;
            r.w += o.w * w;
            *(float4*)(residual + base + j4) = r;
            sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            sq += __shfl_xor_sync(0xffffffff, sq, off);
        if (lane == 0) q4s_shared[warp] = sq;
        __syncthreads();
        float total = 0.0f;
        if (warp == 0) {
            float v = lane < warps ? q4s_shared[lane] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffff, v, off);
            if (lane == 0) q4s_shared[0] = rsqrtf(v / (float)width + eps);
        }
        __syncthreads();
        float inv = q4s_shared[0];
        if (j4 < width) {
            float4 g = *(const float4*)(weight + gain + j4);
            float4 n = make_float4(
                r.x * inv * g.x,
                r.y * inv * g.y,
                r.z * inv * g.z,
                r.w * inv * g.w
            );
            *(float4*)(out + base + j4) = n;
            unsigned short h0, h1, h2, h3;
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h0) : "f"(n.x));
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h1) : "f"(n.y));
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h2) : "f"(n.z));
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h3) : "f"(n.w));
            uint2 hp = make_uint2(
                (unsigned int)h0 | ((unsigned int)h1 << 16),
                (unsigned int)h2 | ((unsigned int)h3 << 16)
            );
            *(uint2*)(out_half + base + j4) = hp;
        }
        return;
    }

    float sq = 0.0f;
    for (int j = tid; j < width; j += blockDim.x) {
        float r = residual[base + j] + output[from + j] * w;
        residual[base + j] = r;
        sq += r * r;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffff, sq, off);
    if (lane == 0) q4s_shared[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = lane < warps ? q4s_shared[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) q4s_shared[0] = rsqrtf(v / (float)width + eps);
    }
    __syncthreads();
    float inv = q4s_shared[0];
    for (int j = tid; j < width; j += blockDim.x) {
        float n = residual[base + j] * inv * weight[gain + j];
        out[base + j] = n;
        unsigned short h;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(n));
        out_half[base + j] = h;
    }
}

}  // extern "C"

