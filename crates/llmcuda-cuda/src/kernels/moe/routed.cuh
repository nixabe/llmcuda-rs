extern "C" {



// -------------------------------------------------------------------------
// 3. Grouped GEMM: gate/up + SwiGLU, then down.
// -------------------------------------------------------------------------
//
// grid: (ceil(intermediate / MOE_ROWS), expert_block_capacity). One block per
// (band of MOE_ROWS output rows, dispatch block). The grid is the fixed
// *capacity*, never `num_tokens_post_pad` — that value lives only on the
// device. Blocks past the live region carry INACTIVE_EXPERT and exit after
// one load. The predicate is uniform across the block, so the early `return`
// never strands a `__syncthreads()`.
//
// ## Why one block per dispatch block and not one per slot
//
// Giving every (row, slot) pair its own block makes the tokens sharing an
// expert each re-read that expert's whole weight stack: at a 512-token step
// that is 16x the traffic a tiled form needs, and it measured 6.5 GB/s
// against a 672 GB/s card. Here a block owns a whole
// `block_size` run — which by construction belongs to *one* expert — stages
// those slots' activations in shared memory, and multiplies each dequantized
// weight into all MOE_TM accumulators before dropping it. The stack is then
// read once per dispatch block instead of once per token, and the dequant
// work falls by the same factor.
//
// One warp per output row, MOE_TM accumulators per lane, contraction split
// across the warp's 32 lanes: consecutive lanes read consecutive weight
// elements, which is what makes the Q6_K `ql`/`qh` loads coalesce into whole
// sectors, and no partial sum ever has to cross a warp boundary.
//
// Padding slots are *not* branched around; their staged activation row is
// zeroed, which makes their contribution exactly zero and keeps the
// MOE_TM-wide accumulate unconditional and fully unrolled. Branching per slot
// would put a runtime index on the accumulator array and spill it to local
// memory, which costs far more than the wasted multiply-adds.
}  // extern "C" -- a template cannot have C linkage

template<int GQ, int UQ>
__device__ __forceinline__ void moe_expert_ffn_impl(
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
    float*     xs   = llmcuda_shared;                              // [MOE_TM][MOE_TK]
    long long* rows = (long long*)(xs + MOE_TM * MOE_TK);       // [MOE_TM]

    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;

    int numel = (*valid_tokens) * top_k;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int r = blockIdx.x * MOE_ROWS + warp;
    int live = r < intermediate;
    // Both projections are [intermediate x hidden] per expert, stacked over
    // experts — the GGUF layout `[hidden, intermediate, experts]` with
    // dims[0] fastest-varying.
    long long wrow = ((long long)e * intermediate + r) * hidden;

    for (int m0 = 0; m0 < block_size; m0 += MOE_TM) {
        __syncthreads();
        if (threadIdx.x < MOE_TM) {
            int m = m0 + threadIdx.x;
            int flat = m < block_size
                ? sorted_token_ids[(long long)blk * block_size + m]
                : numel;
            rows[threadIdx.x] =
                flat < numel ? (long long)(flat / top_k) * hidden : -1;
        }
        __syncthreads();

        int bm = live_tile_rows(rows);
        // At decode, `block_size` (a dispatch bucket) is wider than `MOE_TM`
        // (a tile pass), so a block with one live token still runs this loop
        // twice: once over the real row, once over a tile that is entirely
        // the padding sentinel. `live` above only bounds-checks the output
        // row, so without this it dequantizes and contracts the whole weight
        // stack a second time for a tile that could only ever contribute
        // zero. `bm` is uniform across the block (`live_tile_rows`'s own
        // guarantee), so every thread takes this branch together — skipping
        // straight to the next `m0` costs nothing but the wasted pass.
        if (bm == 0) continue;
        float ag[MOE_TM];
        float au[MOE_TM];
#define MOE_FFN_TILE(TM) tile_gemm_pair<TM, GQ, UQ>(                          \
            gate_q, up_q, hidden_states, rows, xs,                            \
            wrow, hidden, lane, live, ag, au)
        MOE_TILE_DISPATCH(MOE_FFN_TILE)
#undef MOE_FFN_TILE

        if (live && lane == 0) {
            #pragma unroll
            for (int m = 0; m < MOE_TM; ++m) {
                if (m < bm) {
                    // SwiGLU, written exactly as `llmcuda_kernels::norm::silu`:
                    // x / (1 + exp(-x)), not the algebraically equal
                    // x * sigmoid(x).
                    float act = ag[m] / (1.0f + expf(-ag[m]));
                    inter[((long long)blk * block_size + m0 + m) * intermediate + r] =
                        act * au[m];
                }
            }
        }
    }
}

extern "C" {

__launch_bounds__(GEMM_THREADS_CU, 3)
__global__ void moe_expert_ffn_q6k(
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
    moe_expert_ffn_impl<0, 0>(gate_q, up_q, hidden_states, sorted_token_ids, expert_ids, valid_tokens, top_k, block_size, hidden, intermediate, inter);
}

__launch_bounds__(GEMM_THREADS_CU, 3)
__global__ void moe_expert_ffn_q8(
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
    moe_expert_ffn_impl<1, 1>(gate_q, up_q, hidden_states, sorted_token_ids, expert_ids, valid_tokens, top_k, block_size, hidden, intermediate, inter);
}


// Decode-width direct mapping without the sorted dispatch indirection. One
// grid.y block names one routed pair directly, so all blocks below
// `valid_tokens * top_k` do useful work and collisions need no special case.
// The grid remains fixed at `max_tokens * top_k`; the device scalar only
// gates work, preserving graph capture.
// The body, as a device function so the fused shared-expert entries
// (section 3b) run the identical code on their routed blocks.
__device__ __forceinline__ void moe_expert_ffn_flat_q6_body(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ topk_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    int flat = blockIdx.y;
    if (flat >= (*valid_tokens) * top_k) return;
    int e = topk_ids[flat];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int r = blockIdx.x * MOE_ROWS + warp;
    if (r >= intermediate) return;
    long long wrow = ((long long)e * intermediate + r) * hidden;
    long long rows[1] = {(long long)(flat / top_k) * hidden};
    float ag[1];
    float au[1];
    tile_gemm_pair_direct1_q6(
        gate_q, up_q, hidden_states, rows, wrow, hidden, lane, 1, ag, au);
    if (lane == 0) {
        float act = ag[0] / (1.0f + expf(-ag[0]));
        inter[(long long)flat * intermediate + r] = act * au[0];
    }
}

__global__ void moe_expert_ffn_flat_q6(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ topk_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    moe_expert_ffn_flat_q6_body(gate_q, up_q, hidden_states, topk_ids,
                                valid_tokens, top_k, hidden, intermediate, inter);
}


}  // extern "C" -- a template cannot have C linkage

template<int GQ, int UQ>
__device__ __forceinline__ void moe_expert_ffn_flat_impl(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ topk_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    int flat = blockIdx.y;
    if (flat >= (*valid_tokens) * top_k) return;
    int e = topk_ids[flat];

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int r = blockIdx.x * MOE_ROWS + warp;
    if (r >= intermediate) return;
    long long wrow = ((long long)e * intermediate + r) * hidden;
    long long rows[1] = {(long long)(flat / top_k) * hidden};
    float ag[1];
    float au[1];
    tile_gemm_pair_direct1<GQ, UQ>(
        gate_q, up_q, hidden_states, rows,
        wrow, hidden, lane, 1, ag, au);
    if (lane == 0) {
        float act = ag[0] / (1.0f + expf(-ag[0]));
        inter[(long long)flat * intermediate + r] = act * au[0];
    }
}

extern "C" {

__global__ void moe_expert_ffn_flat_q6k(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ topk_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    moe_expert_ffn_flat_impl<0, 0>(gate_q, up_q, hidden_states, topk_ids, valid_tokens, top_k, hidden, intermediate, inter);
}

__global__ void moe_expert_ffn_flat_q8(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ hidden_states,
    const int* __restrict__ topk_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    moe_expert_ffn_flat_impl<1, 1>(gate_q, up_q, hidden_states, topk_ids, valid_tokens, top_k, hidden, intermediate, inter);
}


