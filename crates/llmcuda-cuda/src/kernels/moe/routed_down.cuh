// grid: (ceil(hidden / MOE_ROWS), expert_block_capacity). The same tiling as
// above with the contraction running over `intermediate` instead of `hidden`.
//
// Writes each (token, k) contribution to its own slice of `partial` rather
// than accumulating into the output with atomics. Two reasons: atomicAdd
// makes the summation order non-deterministic, so the same input would give
// bit-different output run to run; and the deterministic reduction
// (`moe_reduce`) can then sum in ascending k, matching the reference's
// per-token loop.
//
// Padding slots read `inter` as zero rather than as whatever the previous
// step left there, and `store_slot_contribution` drops their output entirely.
}  // extern "C" -- a template cannot have C linkage

template<int Q>
__device__ __forceinline__ void moe_expert_down_impl(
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
    float*     xs        = llmcuda_shared;                          // [MOE_TM][MOE_TK]
    long long* rows      = (long long*)(xs + MOE_TM * MOE_TK);   // [MOE_TM]
    int*       slot_flat = (int*)(rows + MOE_TM);                // [MOE_TM]

    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;

    int numel = (*valid_tokens) * top_k;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int h = blockIdx.x * MOE_ROWS + warp;
    int live = h < hidden;
    // [hidden x intermediate] per expert — GGUF `[intermediate, hidden, experts]`.
    long long wrow = ((long long)e * hidden + h) * intermediate;

    for (int m0 = 0; m0 < block_size; m0 += MOE_TM) {
        __syncthreads();
        if (threadIdx.x < MOE_TM) {
            int m = m0 + threadIdx.x;
            int flat = m < block_size
                ? sorted_token_ids[(long long)blk * block_size + m]
                : numel;
            slot_flat[threadIdx.x] = flat;
            rows[threadIdx.x] = flat < numel
                ? ((long long)blk * block_size + m) * intermediate
                : -1;
        }
        __syncthreads();

        int bm = live_tile_rows(rows);
        // Same wasted second pass as `moe_expert_ffn` above, and the same
        // fix: skip a tile that is entirely the padding sentinel rather than
        // dequantizing and contracting the down-projection stack against it.
        if (bm == 0) continue;
        float ad[MOE_TM];
#define MOE_DOWN_TILE(TM) tile_gemm_single<TM, Q>(                            \
            down_q, inter, rows, xs,                                          \
            wrow, intermediate, lane, live, ad)
        MOE_TILE_DISPATCH(MOE_DOWN_TILE)
#undef MOE_DOWN_TILE

        if (live && lane == 0) {
            #pragma unroll
            for (int m = 0; m < MOE_TM; ++m) {
                if (m < bm) {
                    store_slot_contribution(
                        partial, topk_weights, slot_flat[m], numel, hidden, h, ad[m]);
                }
            }
        }
    }
}

extern "C" {

__global__ void moe_expert_down_q6k(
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
    moe_expert_down_impl<0>(down_q, inter, topk_weights, sorted_token_ids, expert_ids, valid_tokens, top_k, block_size, hidden, intermediate, partial);
}

__global__ void moe_expert_down_q8(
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
    moe_expert_down_impl<1>(down_q, inter, topk_weights, sorted_token_ids, expert_ids, valid_tokens, top_k, block_size, hidden, intermediate, partial);
}


// Down half of the flat routed-pair mapping above. `inter` and `partial`
// share the same flat id, so neither dispatch table nor a sorted-slot-to-flat
// lookup participates in the hot contraction.
}  // extern "C" -- a template cannot have C linkage

template<int Q>
__device__ __forceinline__ void moe_expert_down_flat_impl(
    const unsigned char* __restrict__ down_q,
    const float* __restrict__ inter,
    const float* __restrict__ topk_weights,
    const int* __restrict__ topk_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int hidden,
    int intermediate,
    float* __restrict__ partial
) {
    int flat = blockIdx.y;
    if (flat >= (*valid_tokens) * top_k) return;
    int e = topk_ids[flat];

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int h = blockIdx.x * MOE_ROWS + warp;
    if (h >= hidden) return;
    long long wrow = ((long long)e * hidden + h) * intermediate;
    long long rows[1] = {(long long)flat * intermediate};
    float ad[1];
    tile_gemm_single_direct1<Q>(
        down_q, inter, rows, wrow, intermediate, lane, 1, ad);
    if (lane == 0) {
        partial[(long long)flat * hidden + h] = topk_weights[flat] * ad[0];
    }
}

extern "C" {

__global__ void moe_expert_down_flat_q6k(
    const unsigned char* __restrict__ down_q,
    const float* __restrict__ inter,
    const float* __restrict__ topk_weights,
    const int* __restrict__ topk_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int hidden,
    int intermediate,
    float* __restrict__ partial
) {
    moe_expert_down_flat_impl<0>(down_q, inter, topk_weights, topk_ids, valid_tokens, top_k, hidden, intermediate, partial);
}

__global__ void moe_expert_down_flat_q8(
    const unsigned char* __restrict__ down_q,
    const float* __restrict__ inter,
    const float* __restrict__ topk_weights,
    const int* __restrict__ topk_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int hidden,
    int intermediate,
    float* __restrict__ partial
) {
    moe_expert_down_flat_impl<1>(down_q, inter, topk_weights, topk_ids, valid_tokens, top_k, hidden, intermediate, partial);
}


