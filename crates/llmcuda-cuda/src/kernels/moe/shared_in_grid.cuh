// -------------------------------------------------------------------------
// 3b. The shared expert under the routed grid.
// -------------------------------------------------------------------------
//
// At decode width the shared expert is two launches of a few microseconds
// each -- 2.2 MB of gate/up and 1.1 MB of down, at 6.8 and 4.1 us at one
// token, which is 240-330 GB/s: mostly the launch's own ramp and drain, on
// a card whose GEMVs stream at 500+. Forking them onto a side stream was
// measured and rejected (BENCHMARKS.md, WHY NOT: flat at N=3, -2.5-3% at
// N=1 -- the events cost more than the overlap). What costs nothing is
// putting the shared expert's blocks in the *same grid* as the routed
// expert's: both read `hidden_states`, both are ready at the same moment,
// and the routed launch is already several waves deep, so the extra blocks
// ride its ramp and its drain instead of paying their own.
//
// Blocks below `routed_y` on grid.y run the routed body unchanged -- it
// reads `blockIdx.y` directly, and those indices are exactly what the
// separate launch gave it. Blocks at and above it are re-based and run the
// shared body. Each body is the one the separate launch runs, operand for
// operand, so every output is bit-identical to the two-launch form;
// `moe_fused_shared_differential` asserts it rather than trusting this.
//
// The shared gate/up body has 128-thread blocks (MOE_SHARED_WARPS warps
// splitting one row's contraction) and the routed kernels 256. The fused
// entry keeps 256 threads and gives the shared body two rows per block:
// warps 0-3 own row `2b`, warps 4-7 row `2b+1`, each group summing its own
// four partials in the same order the 128-thread kernel does. The block
// barrier is shared by both groups; no thread returns before it, which is
// why the row bound is a predicate on the epilogue rather than an early
// return.

}  // extern "C" -- a template cannot have C linkage

// One shared-expert gate/up row pair per block, `TT` tokens, under a
// 256-thread block. `s` is the block's index among the shared blocks.
template<int TT, int GQ, int UQ>
__device__ __forceinline__ void moe_shared_ffn_rows_in_grid(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    int nvalid,
    int hidden,
    int intermediate,
    int rows_y,
    int s,
    float* __restrict__ inter
) {
    int tile = s / rows_y;
    int yb = s - tile * rows_y;
    int t0 = tile * TT;
    if (t0 >= nvalid) return;
    int live_t = nvalid - t0; if (live_t > TT) live_t = TT;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int group = warp / MOE_SHARED_WARPS;
    int gw = warp - group * MOE_SHARED_WARPS;
    int r = (yb * gridDim.x + blockIdx.x) * 2 + group;
    bool live = r < intermediate;
    long long wrow = (long long)r * hidden;
    int chunk = hidden / MOE_SHARED_WARPS;
    int stop = gw * chunk + chunk;

    float ag[TT];
    float au[TT];
    #pragma unroll
    for (int i = 0; i < TT; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }

    if (live) {
        #pragma unroll 2
        for (int j0 = gw * chunk; j0 < stop; j0 += MOE_TK) {
            float wg[MOE_TN];
            float wu[MOE_TN];
            dequant_tile_ct<GQ>(gate_q, wrow + j0, lane, wg);
            dequant_tile_ct<UQ>(up_q,   wrow + j0, lane, wu);
            #pragma unroll
            for (int i = 0; i < TT; ++i) {
                int t = t0 + i;
                float4 xv;
                if (t < nvalid) {
                    xv = *(const float4*)(hidden_states
                        + (long long)t * hidden + j0 + 4 * lane);
                } else {
                    xv.x = 0.0f; xv.y = 0.0f; xv.z = 0.0f; xv.w = 0.0f;
                }
                ag[i] += wg[0] * xv.x;  au[i] += wu[0] * xv.x;
                ag[i] += wg[1] * xv.y;  au[i] += wu[1] * xv.y;
                ag[i] += wg[2] * xv.z;  au[i] += wu[2] * xv.z;
                ag[i] += wg[3] * xv.w;  au[i] += wu[3] * xv.w;
            }
        }
    }
    warp_reduce_tile<TT>(ag);
    warp_reduce_tile<TT>(au);

    __shared__ float sg[2][MOE_SHARED_WARPS][TT];
    __shared__ float su[2][MOE_SHARED_WARPS][TT];
    if (lane == 0) {
        #pragma unroll
        for (int i = 0; i < TT; ++i) {
            sg[group][gw][i] = ag[i]; su[group][gw][i] = au[i];
        }
    }
    __syncthreads();
    if (gw == 0 && lane == 0 && live) {
        for (int i = 0; i < live_t; ++i) {
            float g = 0.0f;
            float u = 0.0f;
            for (int w = 0; w < MOE_SHARED_WARPS; ++w) {
                g += sg[group][w][i]; u += su[group][w][i];
            }
            inter[(long long)(t0 + i) * intermediate + r] =
                (g / (1.0f + expf(-g))) * u;
        }
    }
}

// One shared-expert down row per warp, `TT` tokens: the tiled shared down
// GEMV's body with the token tile taken from `s` instead of `blockIdx.y`.
template<int TT, int Q>
__device__ __forceinline__ void moe_shared_down_rows_in_grid(
    const unsigned char* __restrict__ down_q,
    const float* __restrict__ inter,
    int nvalid,
    int hidden,
    int intermediate,
    int s,
    float* __restrict__ out
) {
    int t0 = s * TT;
    if (t0 >= nvalid) return;
    int live_t = nvalid - t0; if (live_t > TT) live_t = TT;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int h = blockIdx.x * MOE_ROWS + warp;
    if (h >= hidden) return;
    long long wrow = (long long)h * intermediate;

    float ad[TT];
    #pragma unroll
    for (int i = 0; i < TT; ++i) ad[i] = 0.0f;

    #pragma unroll 4
    for (int j0 = 0; j0 < intermediate; j0 += MOE_TK) {
        float wd[MOE_TN];
        dequant_tile_ct<Q>(down_q, wrow + j0, lane, wd);
        #pragma unroll
        for (int i = 0; i < TT; ++i) {
            int t = t0 + i;
            float4 xv;
            if (t < nvalid) {
                xv = *(const float4*)(inter
                    + (long long)t * intermediate + j0 + 4 * lane);
            } else {
                xv.x = 0.0f; xv.y = 0.0f; xv.z = 0.0f; xv.w = 0.0f;
            }
            ad[i] += wd[0] * xv.x;
            ad[i] += wd[1] * xv.y;
            ad[i] += wd[2] * xv.z;
            ad[i] += wd[3] * xv.w;
        }
    }
    warp_reduce_tile<TT>(ad);

    if (lane == 0) {
        for (int i = 0; i < live_t; ++i) {
            out[(long long)(t0 + i) * hidden + h] = ad[i];
        }
    }
}

extern "C" {

// grid: (ceil(intermediate / MOE_ROWS), routed_y + rows_y * token tiles).
// block: GEMM_THREADS_CU. Routed blocks: `ROUTED` on `blockIdx.y <
// routed_y`; shared blocks: two rows each, re-based by `routed_y`.
#define MOE_FUSED_FFN_ENTRY(NAME, TT, BOUNDS, ROUTED_ARGS, ROUTED_CALL, SGQ, SUQ)   \
BOUNDS                                                                       \
__global__ void NAME(                                                        \
    ROUTED_ARGS                                                              \
    const unsigned char* __restrict__ s_gate_q,                              \
    const unsigned char* __restrict__ s_up_q,                                \
    float* __restrict__ s_inter,                                             \
    int routed_y,                                                            \
    int rows_y                                                               \
) {                                                                          \
    if ((int)blockIdx.y < routed_y) {                                        \
        ROUTED_CALL;                                                         \
        return;                                                              \
    }                                                                        \
    int nvalid = *valid_tokens;                                              \
    if (nvalid < 1) return;                                                  \
    moe_shared_ffn_rows_in_grid<TT, SGQ, SUQ>(                               \
        s_gate_q, s_up_q, hidden_states, nvalid, hidden, intermediate,       \
        rows_y, (int)blockIdx.y - routed_y, s_inter);                        \
}

// grid: (ceil(hidden / MOE_ROWS), routed_y + token tiles). block:
// GEMM_THREADS_CU. One shared row per warp, as the routed down kernels.
#define MOE_FUSED_DOWN_ENTRY(NAME, TT, ROUTED_ARGS, ROUTED_CALL, SQ)         \
__global__ void NAME(                                                        \
    ROUTED_ARGS                                                              \
    const unsigned char* __restrict__ s_down_q,                              \
    const float* __restrict__ s_inter,                                       \
    float* __restrict__ s_out,                                               \
    int routed_y                                                             \
) {                                                                          \
    if ((int)blockIdx.y < routed_y) {                                        \
        ROUTED_CALL;                                                         \
        return;                                                              \
    }                                                                        \
    int nvalid = *valid_tokens;                                              \
    if (nvalid < 1) return;                                                  \
    moe_shared_down_rows_in_grid<TT, SQ>(                                    \
        s_down_q, s_inter, nvalid, hidden, intermediate,                     \
        (int)blockIdx.y - routed_y, s_out);                                  \
}

#define MOE_GEMV_FFN_ARGS                                                    \
    const unsigned char* __restrict__ gate_q,                                \
    const unsigned char* __restrict__ up_q,                                  \
    const float* __restrict__ hidden_states,                                 \
    const int* __restrict__ sorted_token_ids,                                \
    const int* __restrict__ expert_ids,                                      \
    const int* __restrict__ valid_tokens,                                    \
    int top_k,                                                               \
    int block_size,                                                          \
    int hidden,                                                              \
    int intermediate,                                                        \
    float* __restrict__ inter,
#define MOE_GEMV_FFN_CALL(GQ, UQ)                                            \
    moe_expert_ffn_gemv_impl<GQ, UQ>(gate_q, up_q, hidden_states,            \
        sorted_token_ids, expert_ids, valid_tokens, top_k, block_size,       \
        hidden, intermediate, inter)
#define MOE_GEMV_DOWN_ARGS                                                   \
    const unsigned char* __restrict__ down_q,                                \
    const float* __restrict__ inter,                                         \
    const float* __restrict__ topk_weights,                                  \
    const int* __restrict__ sorted_token_ids,                                \
    const int* __restrict__ expert_ids,                                      \
    const int* __restrict__ valid_tokens,                                    \
    int top_k,                                                               \
    int block_size,                                                          \
    int hidden,                                                              \
    int intermediate,                                                        \
    float* __restrict__ partial,
#define MOE_GEMV_DOWN_CALL(Q)                                                \
    moe_expert_down_gemv_impl<Q>(down_q, inter, topk_weights,                \
        sorted_token_ids, expert_ids, valid_tokens, top_k, block_size,       \
        hidden, intermediate, partial)
#define MOE_FLAT_FFN_ARGS                                                    \
    const unsigned char* __restrict__ gate_q,                                \
    const unsigned char* __restrict__ up_q,                                  \
    const float* __restrict__ hidden_states,                                 \
    const int* __restrict__ topk_ids,                                        \
    const int* __restrict__ valid_tokens,                                    \
    int top_k,                                                               \
    int hidden,                                                              \
    int intermediate,                                                        \
    float* __restrict__ inter,
// Q6_K/Q6_K routed pairs take the hand-tuned direct body the separate
// launch takes (`moe_expert_ffn_flat_q6`); Q8_0 takes the template.
#define MOE_FLAT_FFN_CALL_Q6                                                 \
    moe_expert_ffn_flat_q6_body(gate_q, up_q, hidden_states, topk_ids,       \
        valid_tokens, top_k, hidden, intermediate, inter)
#define MOE_FLAT_FFN_CALL_Q8                                                 \
    moe_expert_ffn_flat_impl<1, 1>(gate_q, up_q, hidden_states, topk_ids,    \
        valid_tokens, top_k, hidden, intermediate, inter)
#define MOE_FLAT_DOWN_ARGS                                                   \
    const unsigned char* __restrict__ down_q,                                \
    const float* __restrict__ inter,                                         \
    const float* __restrict__ topk_weights,                                  \
    const int* __restrict__ topk_ids,                                        \
    const int* __restrict__ valid_tokens,                                    \
    int top_k,                                                               \
    int hidden,                                                              \
    int intermediate,                                                        \
    float* __restrict__ partial,
#define MOE_FLAT_DOWN_CALL(Q)                                                \
    moe_expert_down_flat_impl<Q>(down_q, inter, topk_weights, topk_ids,      \
        valid_tokens, top_k, hidden, intermediate, partial)

// Name: moe_fused_{ffn,down}_{gemv,flat}_t<TT>_<routed fmt>_<shared fmt>.
// Routed format index 0 is Q6_K and 1 is Q8_0, as `tuned_index`; the same
// for the shared expert's own tensors.
MOE_FUSED_FFN_ENTRY(moe_fused_ffn_gemv_t1_q6k_q6k, 1, , MOE_GEMV_FFN_ARGS, MOE_GEMV_FFN_CALL(0, 0), 0, 0)
MOE_FUSED_FFN_ENTRY(moe_fused_ffn_gemv_t1_q6k_q8,  1, , MOE_GEMV_FFN_ARGS, MOE_GEMV_FFN_CALL(0, 0), 1, 1)
MOE_FUSED_FFN_ENTRY(moe_fused_ffn_gemv_t1_q8_q6k,  1, , MOE_GEMV_FFN_ARGS, MOE_GEMV_FFN_CALL(1, 1), 0, 0)
MOE_FUSED_FFN_ENTRY(moe_fused_ffn_gemv_t1_q8_q8,   1, , MOE_GEMV_FFN_ARGS, MOE_GEMV_FFN_CALL(1, 1), 1, 1)
MOE_FUSED_DOWN_ENTRY(moe_fused_down_gemv_t1_q6k_q6k, 1, MOE_GEMV_DOWN_ARGS, MOE_GEMV_DOWN_CALL(0), 0)
MOE_FUSED_DOWN_ENTRY(moe_fused_down_gemv_t1_q6k_q8,  1, MOE_GEMV_DOWN_ARGS, MOE_GEMV_DOWN_CALL(0), 1)
MOE_FUSED_DOWN_ENTRY(moe_fused_down_gemv_t1_q8_q6k,  1, MOE_GEMV_DOWN_ARGS, MOE_GEMV_DOWN_CALL(1), 0)
MOE_FUSED_DOWN_ENTRY(moe_fused_down_gemv_t1_q8_q8,   1, MOE_GEMV_DOWN_ARGS, MOE_GEMV_DOWN_CALL(1), 1)

#define MOE_FUSED_FLAT_WIDTH(TT)                                                                              \
MOE_FUSED_FFN_ENTRY(moe_fused_ffn_flat_t##TT##_q6k_q6k, TT, , MOE_FLAT_FFN_ARGS, MOE_FLAT_FFN_CALL_Q6, 0, 0)  \
MOE_FUSED_FFN_ENTRY(moe_fused_ffn_flat_t##TT##_q6k_q8,  TT, , MOE_FLAT_FFN_ARGS, MOE_FLAT_FFN_CALL_Q6, 1, 1)  \
MOE_FUSED_FFN_ENTRY(moe_fused_ffn_flat_t##TT##_q8_q6k,  TT, , MOE_FLAT_FFN_ARGS, MOE_FLAT_FFN_CALL_Q8, 0, 0)  \
MOE_FUSED_FFN_ENTRY(moe_fused_ffn_flat_t##TT##_q8_q8,   TT, , MOE_FLAT_FFN_ARGS, MOE_FLAT_FFN_CALL_Q8, 1, 1)  \
MOE_FUSED_DOWN_ENTRY(moe_fused_down_flat_t##TT##_q6k_q6k, TT, MOE_FLAT_DOWN_ARGS, MOE_FLAT_DOWN_CALL(0), 0)   \
MOE_FUSED_DOWN_ENTRY(moe_fused_down_flat_t##TT##_q6k_q8,  TT, MOE_FLAT_DOWN_ARGS, MOE_FLAT_DOWN_CALL(0), 1)   \
MOE_FUSED_DOWN_ENTRY(moe_fused_down_flat_t##TT##_q8_q6k,  TT, MOE_FLAT_DOWN_ARGS, MOE_FLAT_DOWN_CALL(1), 0)   \
MOE_FUSED_DOWN_ENTRY(moe_fused_down_flat_t##TT##_q8_q8,   TT, MOE_FLAT_DOWN_ARGS, MOE_FLAT_DOWN_CALL(1), 1)

MOE_FUSED_FLAT_WIDTH(2)
MOE_FUSED_FLAT_WIDTH(3)
MOE_FUSED_FLAT_WIDTH(4)

