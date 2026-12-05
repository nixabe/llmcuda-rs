// -------------------------------------------------------------------------
// 5. The shared expert, hoisted out of the routed path.
// -------------------------------------------------------------------------
//
// No routing, no sorting, no indirection, no routing weight: one expert
// applied to every token unconditionally.
//
// It is tiled over tokens for the same reason the routed path is, and the
// payoff is larger: the shared expert's stack is *one* expert, so before
// tiling a 512-token step re-read the same 2.7 MiB 512 times. grid:
// (ceil(intermediate / MOE_ROWS), ceil(max_tokens / MOE_TM)) — both from the
// geometry, neither from the live token count, which is still the device
// scalar the staging gates on.
}  // extern "C" -- a template cannot have C linkage

template<int GQ, int UQ>
__device__ __forceinline__ void moe_shared_ffn_impl(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    float*     xs   = llmcuda_shared;                              // [MOE_TM][MOE_TK]
    long long* rows = (long long*)(xs + MOE_TM * MOE_TK);       // [MOE_TM]

    int nvalid = *valid_tokens;
    int t0 = blockIdx.y * MOE_TM;
    if (t0 >= nvalid) return;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int r = blockIdx.x * MOE_ROWS + warp;
    int live = r < intermediate;
    long long wrow = (long long)r * hidden;

    if (threadIdx.x < MOE_TM) {
        int token = t0 + threadIdx.x;
        rows[threadIdx.x] = token < nvalid ? (long long)token * hidden : -1;
    }
    __syncthreads();

    int bm = live_tile_rows(rows);
    float ag[MOE_TM];
    float au[MOE_TM];
#define MOE_SHARED_FFN_TILE(TM) tile_gemm_pair<TM, GQ, UQ>(                   \
        gate_q, up_q, hidden_states, rows, xs,                                \
        wrow, hidden, lane, live, ag, au)
    MOE_TILE_DISPATCH(MOE_SHARED_FFN_TILE)
#undef MOE_SHARED_FFN_TILE

    if (live && lane == 0) {
        #pragma unroll
        for (int m = 0; m < MOE_TM; ++m) {
            if (m < bm) {
                float act = ag[m] / (1.0f + expf(-ag[m]));
                inter[(long long)(t0 + m) * intermediate + r] = act * au[m];
            }
        }
    }
}

extern "C" {

__global__ void moe_shared_ffn_q6k(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    moe_shared_ffn_impl<0, 0>(gate_q, up_q, hidden_states, valid_tokens, hidden, intermediate, inter);
}

__global__ void moe_shared_ffn_q8(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    moe_shared_ffn_impl<1, 1>(gate_q, up_q, hidden_states, valid_tokens, hidden, intermediate, inter);
}


// grid: (ceil(hidden / MOE_ROWS), ceil(max_tokens / MOE_TM)).
}  // extern "C" -- a template cannot have C linkage

template<int Q>
__device__ __forceinline__ void moe_shared_down_impl(
    const unsigned char* __restrict__ down_q,
    const float* __restrict__ inter,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ out
) {
    float*     xs   = llmcuda_shared;                              // [MOE_TM][MOE_TK]
    long long* rows = (long long*)(xs + MOE_TM * MOE_TK);       // [MOE_TM]

    int nvalid = *valid_tokens;
    int t0 = blockIdx.y * MOE_TM;
    if (t0 >= nvalid) return;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int h = blockIdx.x * MOE_ROWS + warp;
    int live = h < hidden;
    long long wrow = (long long)h * intermediate;

    if (threadIdx.x < MOE_TM) {
        int token = t0 + threadIdx.x;
        rows[threadIdx.x] = token < nvalid ? (long long)token * intermediate : -1;
    }
    __syncthreads();

    int bm = live_tile_rows(rows);
    float ad[MOE_TM];
#define MOE_SHARED_DOWN_TILE(TM) tile_gemm_single<TM, Q>(                     \
        down_q, inter, rows, xs,                                              \
        wrow, intermediate, lane, live, ad)
    MOE_TILE_DISPATCH(MOE_SHARED_DOWN_TILE)
#undef MOE_SHARED_DOWN_TILE

    if (live && lane == 0) {
        #pragma unroll
        for (int m = 0; m < MOE_TM; ++m) {
            if (m < bm) out[(long long)(t0 + m) * hidden + h] = ad[m];
        }
    }
}

extern "C" {

__global__ void moe_shared_down_q6k(
    const unsigned char* __restrict__ down_q,
    const float* __restrict__ inter,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ out
) {
    moe_shared_down_impl<0>(down_q, inter, valid_tokens, hidden, intermediate, out);
}

__global__ void moe_shared_down_q8(
    const unsigned char* __restrict__ down_q,
    const float* __restrict__ inter,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ out
) {
    moe_shared_down_impl<1>(down_q, inter, valid_tokens, hidden, intermediate, out);
}


}
