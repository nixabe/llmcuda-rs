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
// grid: (ceil((rank + streams) / Q4S_ROWS), ceil(tokens / TOK)), TOK the
// positions the entry point's block takes: one, three or Q4S_TOKENS.
// block: 8 warps. A warp owns an eighth of the `wide` inputs, in 32-element
// scale blocks dealt to its lanes; the warps' sums meet in shared memory, in
// warp order. A block contracts its rows against up to TOK positions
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
        if (TOK == 1) {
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
        } else {
            // A batched block issues every load of the scale block before
            // any of its arithmetic. A thread waits on a load where it first
            // uses it, and read a word at a time the positions' activations
            // arrive one after another: 24.5 us a launch at three positions
            // against 15.5 with them in flight together (and 20.4 against
            // 14.2 at two). The sums are taken in the same order. One
            // position reads a third as much and is faster as it was, 10.1
            // us against 11.3.
            unsigned int qa[8][Q4S_ROWS];
            float4 xa[8][TOK];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                #pragma unroll
                for (int j = 0; j < Q4S_ROWS; ++j) {
                    qa[w][j] = wq[j] ? *(const unsigned int*)(wq[j] + b * 32 + 4 * w) : 0x80808080u;
                }
                // A position past the last reads the last's, so that the
                // load is not behind a branch; its sums are never taken.
                #pragma unroll
                for (int k = 0; k < TOK; ++k) {
                    int tk = t0 + k < tokens ? t0 + k : tokens - 1;
                    xa[w][k] = *(const float4*)(x + (long long)tk * wide + b * 32 + 4 * w);
                }
            }
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                #pragma unroll
                for (int k = 0; k < TOK; ++k) {
                    if (t0 + k < tokens) {
                        float4 v = xa[w][k];
                        const float xv[4] = {v.x, v.y, v.z, v.w};
                        #pragma unroll
                        for (int j = 0; j < Q4S_ROWS; ++j) {
                            if (wq[j]) sum[j][k] += q4s_dot4(qa[w][j], xv);
                        }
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

template<int TOK>
__device__ __forceinline__ void q4s_mix_down_bf16_impl(
    const unsigned char* __restrict__ dw, const unsigned char* __restrict__ jw,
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
    int chunks = wide >> 3;
    int per = chunks / warps;

    const unsigned char* wp[Q4S_ROWS];
    #pragma unroll
    for (int j = 0; j < Q4S_ROWS; ++j) {
        int n = r0 + j;
        wp[j] = 0;
        if (n < rank) {
            wp[j] = dw + (long long)n * wide * 2;
        } else if (n < rows) {
            wp[j] = jw + (long long)(n - rank) * wide * 2;
        }
    }

    float acc[Q4S_ROWS][TOK];
    #pragma unroll
    for (int j = 0; j < Q4S_ROWS; ++j) {
        #pragma unroll
        for (int k = 0; k < TOK; ++k) acc[j][k] = 0.0f;
    }
    for (int c = warp * per + lane; c < (warp + 1) * per; c += 32) {
        uint4 w[Q4S_ROWS];
        #pragma unroll
        for (int j = 0; j < Q4S_ROWS; ++j) {
            w[j] = wp[j] ? *(const uint4*)(wp[j] + (long long)c * 16) : make_uint4(0, 0, 0, 0);
        }
        if (TOK == 1) {
            float4 x0 = *(const float4*)(x + (long long)t0 * wide + c * 8);
            float4 x1 = *(const float4*)(x + (long long)t0 * wide + c * 8 + 4);
            #pragma unroll
            for (int j = 0; j < Q4S_ROWS; ++j) {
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
                    for (int j = 0; j < Q4S_ROWS; ++j) {
                        if (wp[j]) acc[j][k] += q4s_bf16_dot8(w[j], x0[k], x1[k]);
                    }
                }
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

}  // extern "C"

