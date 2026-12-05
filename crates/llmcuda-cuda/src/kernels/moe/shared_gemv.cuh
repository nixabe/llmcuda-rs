// The shared expert at one token, for the same reason as
// `moe_expert_ffn_gemv`: at this shape the tiled kernel's staging and barriers
// buy nothing, because each dequantized weight is multiplied once.
//
// Simpler than the routed pair — the shared expert consults no dispatch table
// and is applied to every token unconditionally, so there is no slot to look
// up and no routing weight to apply.
//
// **Split over the contraction, one output row per block.** The obvious shape
// — one warp per row, MOE_ROWS rows per block — gives this kernel 64 blocks
// at the real geometry, because the shared expert's intermediate is 512 and
// MOE_ROWS is 8. Sixty-four blocks on a 72-SM card leaves eight SMs with no
// work at all and the other sixty-four running one block of eight warps, a
// quarter of the threads sm_75 will hold. It measured at **16% of the card's
// streaming roofline**, the worst of any kernel in a decode step, while the
// routed pair next door — same arithmetic, same format, 512 blocks — reached
// 47%.
//
// So the block owns one row and its MOE_ROWS warps split the contraction
// between them, which multiplies the block count by MOE_ROWS instead of
// dividing the row count by it. The per-warp partial sums are combined
// through shared memory at the end: eight additions, once per row, against
// the eight-fold parallelism they buy.
//
// grid: (intermediate,). block: MOE_ROWS warps, all on one row.
}  // extern "C" -- a template cannot have C linkage

template<int GQ, int UQ>
__device__ __forceinline__ void moe_shared_ffn_gemv_impl(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    if (*valid_tokens < 1) return;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int r = blockIdx.x;
    if (r >= intermediate) return;
    long long wrow = (long long)r * hidden;

    // The launch path rejects a `hidden` this does not divide evenly.
    int chunk = hidden / MOE_SHARED_WARPS;
    int stop = warp * chunk + chunk;

    float ag[1] = {0.0f};
    float au[1] = {0.0f};
    // Two streams like the routed gate/up kernel, but its literal 2 was tuned
    // against a `hidden`-long contraction; this one walks only `hidden /
    // MOE_SHARED_WARPS`, so it has fewer passes to hide the same latency.
    #pragma unroll 2
    for (int j0 = warp * chunk; j0 < stop; j0 += MOE_TK) {
        float wg[MOE_TN];
        float wu[MOE_TN];
        dequant_tile_ct<GQ>(gate_q, wrow + j0, lane, wg);
        dequant_tile_ct<UQ>(up_q,   wrow + j0, lane, wu);
        float4 xv = *(const float4*)(hidden_states + j0 + 4 * lane);
        ag[0] += wg[0] * xv.x;  au[0] += wu[0] * xv.x;
        ag[0] += wg[1] * xv.y;  au[0] += wu[1] * xv.y;
        ag[0] += wg[2] * xv.z;  au[0] += wu[2] * xv.z;
        ag[0] += wg[3] * xv.w;  au[0] += wu[3] * xv.w;
    }
    warp_reduce_tile<1>(ag);
    warp_reduce_tile<1>(au);

    __shared__ float sg[MOE_SHARED_WARPS];
    __shared__ float su[MOE_SHARED_WARPS];
    if (lane == 0) { sg[warp] = ag[0]; su[warp] = au[0]; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        float u = 0.0f;
        for (int w = 0; w < MOE_SHARED_WARPS; ++w) { g += sg[w]; u += su[w]; }
        inter[r] = (g / (1.0f + expf(-g))) * u;
    }
}

extern "C" {

__global__ void moe_shared_ffn_gemv_q6k(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    moe_shared_ffn_gemv_impl<0, 0>(gate_q, up_q, hidden_states, valid_tokens, hidden, intermediate, inter);
}

__global__ void moe_shared_ffn_gemv_q8(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    moe_shared_ffn_gemv_impl<1, 1>(gate_q, up_q, hidden_states, valid_tokens, hidden, intermediate, inter);
}


// grid: (ceil(hidden / MOE_ROWS),).
}  // extern "C" -- a template cannot have C linkage

template<int Q>
__device__ __forceinline__ void moe_shared_down_gemv_impl(
    const unsigned char* __restrict__ down_q,
    const float* __restrict__ inter,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ out
) {
    if (*valid_tokens < 1) return;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int h = blockIdx.x * MOE_ROWS + warp;
    if (h >= hidden) return;
    long long wrow = (long long)h * intermediate;

    float ad[1] = {0.0f};
    // Same single-stream contraction as the routed down projection above.
    #pragma unroll MOE_DOWN_UNROLL
    for (int j0 = 0; j0 < intermediate; j0 += MOE_TK) {
        float wd[MOE_TN];
        dequant_tile_ct<Q>(down_q, wrow + j0, lane, wd);
        float4 xv = *(const float4*)(inter + j0 + 4 * lane);
        ad[0] += wd[0] * xv.x;
        ad[0] += wd[1] * xv.y;
        ad[0] += wd[2] * xv.z;
        ad[0] += wd[3] * xv.w;
    }
    warp_reduce_tile<1>(ad);

    if (lane == 0) out[h] = ad[0];
}

extern "C" {

__global__ void moe_shared_down_gemv_q6k(
    const unsigned char* __restrict__ down_q,
    const float* __restrict__ inter,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ out
) {
    moe_shared_down_gemv_impl<0>(down_q, inter, valid_tokens, hidden, intermediate, out);
}

__global__ void moe_shared_down_gemv_q8(
    const unsigned char* __restrict__ down_q,
    const float* __restrict__ inter,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ out
) {
    moe_shared_down_gemv_impl<1>(down_q, inter, valid_tokens, hidden, intermediate, out);
}


// The one-token shared-expert GEMV, tiled over tokens. `moe_shared_ffn`
// reduces the 2,048-term product in one warp; the GEMV splits it across
// `MOE_SHARED_WARPS` warps and adds the four partials in shared memory
// before the fused SwiGLU. Those two trees disagree in the last bits
// (`shared_gemv_and_tiled_isolate_the_one_live_token_case`). Column `i`
// sees the GEMV's own sequence of additions — other columns touch
// different registers.
//
// grid: (intermediate, ceil(max_tokens / TT)). block: MOE_SHARED_WARPS warps.
#define MOE_SHARED_FFN_GEMV_TILED(NAME, TT, GQ, UQ, MINB)                                  \
__launch_bounds__(GEMM_THREADS_CU, MINB)                                     \
__global__ void NAME(                                                        \
    const unsigned char* __restrict__ gate_q,                                \
    const unsigned char* __restrict__ up_q,                                  \
    const float* __restrict__ hidden_states,                                 \
    const int* __restrict__ valid_tokens,                                    \
    int hidden,                                                              \
    int intermediate,                                                        \
    float* __restrict__ inter                                                \
) {                                                                          \
    int nvalid = *valid_tokens;                                              \
    if (nvalid < 1) return;                                                  \
    int t0 = blockIdx.y * (TT);                                              \
    if (t0 >= nvalid) return;                                                \
    int live_t = nvalid - t0; if (live_t > (TT)) live_t = (TT);               \
    int lane = threadIdx.x & 31;                                             \
    int warp = threadIdx.x >> 5;                                             \
    int r = blockIdx.x;                                                      \
    if (r >= intermediate) return;                                           \
    long long wrow = (long long)r * hidden;                                  \
    int chunk = hidden / MOE_SHARED_WARPS;                                   \
    int stop = warp * chunk + chunk;                                         \
                                                                               \
    float ag[TT];                                                            \
    float au[TT];                                                            \
    _Pragma("unroll")                                                        \
    for (int i = 0; i < (TT); ++i) { ag[i] = 0.0f; au[i] = 0.0f; }           \
                                                                               \
    _Pragma("unroll 2")                                                      \
    for (int j0 = warp * chunk; j0 < stop; j0 += MOE_TK) {                   \
        float wg[MOE_TN];                                                    \
        float wu[MOE_TN];                                                    \
        dequant_tile_ct<GQ>(gate_q, wrow + j0, lane, wg);               \
        dequant_tile_ct<UQ>(up_q,   wrow + j0, lane, wu);               \
        _Pragma("unroll")                                                    \
        for (int i = 0; i < (TT); ++i) {                                     \
            int t = t0 + i;                                                  \
            float4 xv;                                                       \
            if (t < nvalid) {                                                \
                xv = *(const float4*)(hidden_states                          \
                    + (long long)t * hidden + j0 + 4 * lane);                \
            } else {                                                         \
                xv.x = 0.0f; xv.y = 0.0f; xv.z = 0.0f; xv.w = 0.0f;          \
            }                                                                \
            ag[i] += wg[0] * xv.x;  au[i] += wu[0] * xv.x;                   \
            ag[i] += wg[1] * xv.y;  au[i] += wu[1] * xv.y;                   \
            ag[i] += wg[2] * xv.z;  au[i] += wu[2] * xv.z;                   \
            ag[i] += wg[3] * xv.w;  au[i] += wu[3] * xv.w;                   \
        }                                                                    \
    }                                                                        \
    warp_reduce_tile<TT>(ag);                                                \
    warp_reduce_tile<TT>(au);                                                \
                                                                               \
    __shared__ float sg[MOE_SHARED_WARPS][TT];                               \
    __shared__ float su[MOE_SHARED_WARPS][TT];                               \
    if (lane == 0) {                                                         \
        _Pragma("unroll")                                                    \
        for (int i = 0; i < (TT); ++i) {                                     \
            sg[warp][i] = ag[i]; su[warp][i] = au[i];                        \
        }                                                                    \
    }                                                                        \
    __syncthreads();                                                         \
    if (threadIdx.x == 0) {                                                  \
        for (int i = 0; i < live_t; ++i) {                                   \
            float g = 0.0f;                                                  \
            float u = 0.0f;                                                  \
            for (int w = 0; w < MOE_SHARED_WARPS; ++w) {                     \
                g += sg[w][i]; u += su[w][i];                                \
            }                                                                \
            inter[(long long)(t0 + i) * intermediate + r] =                  \
                (g / (1.0f + expf(-g))) * u;                                 \
        }                                                                    \
    }                                                                        \
}

MOE_SHARED_FFN_GEMV_TILED(moe_shared_ffn_gemv_t2_q6k,  2, 0, 0, 4)
MOE_SHARED_FFN_GEMV_TILED(moe_shared_ffn_gemv_t2_q8,   2, 1, 1, 4)
MOE_SHARED_FFN_GEMV_TILED(moe_shared_ffn_gemv_t3_q6k,  3, 0, 0, 4)
MOE_SHARED_FFN_GEMV_TILED(moe_shared_ffn_gemv_t3_q8,   3, 1, 1, 4)
MOE_SHARED_FFN_GEMV_TILED(moe_shared_ffn_gemv_t4_q6k,  4, 0, 0, 3)
MOE_SHARED_FFN_GEMV_TILED(moe_shared_ffn_gemv_t4_q8,   4, 1, 1, 3)
MOE_SHARED_FFN_GEMV_TILED(moe_shared_ffn_gemv_t8_q6k,  8, 0, 0, 2)
MOE_SHARED_FFN_GEMV_TILED(moe_shared_ffn_gemv_t8_q8,   8, 1, 1, 2)
MOE_SHARED_FFN_GEMV_TILED(moe_shared_ffn_gemv_t16_q6k, 16, 0, 0, 1)
MOE_SHARED_FFN_GEMV_TILED(moe_shared_ffn_gemv_t16_q8,  16, 1, 1, 1)

// grid: (ceil(hidden / MOE_ROWS), ceil(max_tokens / TT)).
#define MOE_SHARED_DOWN_GEMV_TILED(NAME, TT, Q)                                 \
__global__ void NAME(                                                        \
    const unsigned char* __restrict__ down_q,                                \
    const float* __restrict__ inter,                                         \
    const int* __restrict__ valid_tokens,                                    \
    int hidden,                                                              \
    int intermediate,                                                        \
    float* __restrict__ out                                                  \
) {                                                                          \
    int nvalid = *valid_tokens;                                              \
    if (nvalid < 1) return;                                                  \
    int t0 = blockIdx.y * (TT);                                              \
    if (t0 >= nvalid) return;                                                \
    int live_t = nvalid - t0; if (live_t > (TT)) live_t = (TT);               \
    int lane = threadIdx.x & 31;                                             \
    int warp = threadIdx.x >> 5;                                             \
    int h = blockIdx.x * MOE_ROWS + warp;                                    \
    if (h >= hidden) return;                                                 \
    long long wrow = (long long)h * intermediate;                            \
                                                                               \
    float ad[TT];                                                            \
    _Pragma("unroll")                                                        \
    for (int i = 0; i < (TT); ++i) ad[i] = 0.0f;                             \
                                                                               \
    _Pragma("unroll 4")                                                      \
    for (int j0 = 0; j0 < intermediate; j0 += MOE_TK) {                      \
        float wd[MOE_TN];                                                    \
        dequant_tile_ct<Q>(down_q, wrow + j0, lane, wd);               \
        _Pragma("unroll")                                                    \
        for (int i = 0; i < (TT); ++i) {                                     \
            int t = t0 + i;                                                  \
            float4 xv;                                                       \
            if (t < nvalid) {                                                \
                xv = *(const float4*)(inter                                  \
                    + (long long)t * intermediate + j0 + 4 * lane);          \
            } else {                                                         \
                xv.x = 0.0f; xv.y = 0.0f; xv.z = 0.0f; xv.w = 0.0f;          \
            }                                                                \
            ad[i] += wd[0] * xv.x;                                           \
            ad[i] += wd[1] * xv.y;                                           \
            ad[i] += wd[2] * xv.z;                                           \
            ad[i] += wd[3] * xv.w;                                           \
        }                                                                    \
    }                                                                        \
    warp_reduce_tile<TT>(ad);                                                \
                                                                               \
    if (lane == 0) {                                                         \
        for (int i = 0; i < live_t; ++i) {                                   \
            out[(long long)(t0 + i) * hidden + h] = ad[i];                   \
        }                                                                    \
    }                                                                        \
}

MOE_SHARED_DOWN_GEMV_TILED(moe_shared_down_gemv_t2_q6k,  2, 0)
MOE_SHARED_DOWN_GEMV_TILED(moe_shared_down_gemv_t2_q8,   2, 1)
MOE_SHARED_DOWN_GEMV_TILED(moe_shared_down_gemv_t3_q6k,  3, 0)
MOE_SHARED_DOWN_GEMV_TILED(moe_shared_down_gemv_t3_q8,   3, 1)
MOE_SHARED_DOWN_GEMV_TILED(moe_shared_down_gemv_t4_q6k,  4, 0)
MOE_SHARED_DOWN_GEMV_TILED(moe_shared_down_gemv_t4_q8,   4, 1)
MOE_SHARED_DOWN_GEMV_TILED(moe_shared_down_gemv_t8_q6k,  8, 0)
MOE_SHARED_DOWN_GEMV_TILED(moe_shared_down_gemv_t8_q8,   8, 1)
MOE_SHARED_DOWN_GEMV_TILED(moe_shared_down_gemv_t16_q6k, 16, 0)
MOE_SHARED_DOWN_GEMV_TILED(moe_shared_down_gemv_t16_q8,  16, 1)

