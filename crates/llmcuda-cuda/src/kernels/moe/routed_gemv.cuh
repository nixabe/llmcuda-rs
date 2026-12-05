// -------------------------------------------------------------------------
// 3a. The same two projections when there is exactly one token.
// -------------------------------------------------------------------------
//
// A decode step routes one token to `top_k` distinct experts, so every
// dispatch block holds exactly one live slot and fifteen of padding. The
// kernel above still runs its whole GEMM apparatus for that: it stages an
// activation tile in shared memory, crosses two `__syncthreads()` per
// 128-element slice of the contraction, and dispatches on a tile height that
// is always one. None of it buys anything when the weight is multiplied by a
// single token — there is no reuse to capture, because each dequantized value
// is used once and dropped.
//
// What is left after removing it is a GEMV: one warp per output row, streaming
// its weights and dotting them against an activation vector every warp in the
// grid shares. Measured against the tiled kernel it replaces, the MoE at one
// token goes from 27% of the card's streaming roofline toward what the LM
// head's own GEMV already reaches on the same card (54%).
//
// The per-lane accumulation and the `__shfl_xor` reduction are the tiled
// kernel's, operand for operand, so this is not a different summation order —
// only a different way of arriving at it.
//
// grid: (ceil(intermediate / MOE_ROWS), expert_block_capacity).
}  // extern "C" -- a template cannot have C linkage

template<int GQ, int UQ>
__device__ __forceinline__ void moe_expert_ffn_gemv_impl(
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

    // Slot 0 and no other: the Rust side launches this only when the pass is
    // one token wide, and one token cannot fill a second slot of a block that
    // belongs to a single expert.
    int flat = sorted_token_ids[(long long)blk * block_size];
    if (flat >= (*valid_tokens) * top_k) return;
    const float* xs = hidden_states + (long long)(flat / top_k) * hidden;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int r = blockIdx.x * MOE_ROWS + warp;
    if (r >= intermediate) return;
    long long wrow = ((long long)e * intermediate + r) * hidden;

    float ag[1] = {0.0f};
    float au[1] = {0.0f};
    // Two tiles in flight. The two `dequant_tile_ct` calls of one iteration are
    // already independent, but the *next* iteration's loads cannot issue
    // until this one's arithmetic has consumed its registers unless the loop
    // is unrolled — and this kernel moves its weights at 46% of the card's
    // streaming roofline, which is a memory-parallelism number rather than a
    // bandwidth one. Two is the measured knee: 0.65% of the whole decode
    // step, where four gave it back.
    #pragma unroll 2
    for (int j0 = 0; j0 < hidden; j0 += MOE_TK) {
        float wg[MOE_TN];
        float wu[MOE_TN];
        dequant_tile_ct<GQ>(gate_q, wrow + j0, lane, wg);
        dequant_tile_ct<UQ>(up_q,   wrow + j0, lane, wu);
        // `hidden` is a multiple of MOE_TK and the row base of a multiple of
        // it, so this 16-byte load is aligned by construction.
        float4 xv = *(const float4*)(xs + j0 + 4 * lane);
        ag[0] += wg[0] * xv.x;  au[0] += wu[0] * xv.x;
        ag[0] += wg[1] * xv.y;  au[0] += wu[1] * xv.y;
        ag[0] += wg[2] * xv.z;  au[0] += wu[2] * xv.z;
        ag[0] += wg[3] * xv.w;  au[0] += wu[3] * xv.w;
    }
    warp_reduce_tile<1>(ag);
    warp_reduce_tile<1>(au);

    if (lane == 0) {
        float act = ag[0] / (1.0f + expf(-ag[0]));
        inter[(long long)blk * block_size * intermediate + r] = act * au[0];
    }
}

extern "C" {

__global__ void moe_expert_ffn_gemv_q6k(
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
    moe_expert_ffn_gemv_impl<0, 0>(gate_q, up_q, hidden_states, sorted_token_ids, expert_ids, valid_tokens, top_k, block_size, hidden, intermediate, inter);
}

__global__ void moe_expert_ffn_gemv_q8(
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
    moe_expert_ffn_gemv_impl<1, 1>(gate_q, up_q, hidden_states, sorted_token_ids, expert_ids, valid_tokens, top_k, block_size, hidden, intermediate, inter);
}


// The down projection of the same step. Contracts over `intermediate` and
// writes through `store_slot_contribution`, exactly as the tiled kernel does.
//
// grid: (ceil(hidden / MOE_ROWS), expert_block_capacity).
}  // extern "C" -- a template cannot have C linkage

template<int Q>
__device__ __forceinline__ void moe_expert_down_gemv_impl(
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

    int numel = (*valid_tokens) * top_k;
    int flat = sorted_token_ids[(long long)blk * block_size];
    if (flat >= numel) return;
    const float* xs = inter + (long long)blk * block_size * intermediate;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int h = blockIdx.x * MOE_ROWS + warp;
    if (h >= hidden) return;
    long long wrow = ((long long)e * hidden + h) * intermediate;

    float ad[1] = {0.0f};
    // One dequantized matrix a pass, against the gate/up kernel's two, so this
    // loop starts with half the requests in flight and needs the deeper
    // unroll. Accumulation stays sequential into `ad[0]`, so the result is
    // bit-identical to the rolled form.
    #pragma unroll MOE_DOWN_UNROLL
    for (int j0 = 0; j0 < intermediate; j0 += MOE_TK) {
        float wd[MOE_TN];
        dequant_tile_ct<Q>(down_q, wrow + j0, lane, wd);
        float4 xv = *(const float4*)(xs + j0 + 4 * lane);
        ad[0] += wd[0] * xv.x;
        ad[0] += wd[1] * xv.y;
        ad[0] += wd[2] * xv.z;
        ad[0] += wd[3] * xv.w;
    }
    warp_reduce_tile<1>(ad);

    if (lane == 0) {
        store_slot_contribution(partial, topk_weights, flat, numel, hidden, h, ad[0]);
    }
}

extern "C" {

__global__ void moe_expert_down_gemv_q6k(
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
    moe_expert_down_gemv_impl<0>(down_q, inter, topk_weights, sorted_token_ids, expert_ids, valid_tokens, top_k, block_size, hidden, intermediate, partial);
}

__global__ void moe_expert_down_gemv_q8(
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
    moe_expert_down_gemv_impl<1>(down_q, inter, topk_weights, sorted_token_ids, expert_ids, valid_tokens, top_k, block_size, hidden, intermediate, partial);
}


