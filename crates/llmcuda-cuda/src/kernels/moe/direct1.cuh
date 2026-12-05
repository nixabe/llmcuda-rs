// -------------------------------------------------------------------------
// 2a. The `bm == 1` case of the routed FFN/down tiles, without staging.
// -------------------------------------------------------------------------
//
// A first attempt at this added a `TM == 1` branch *inside*
// `tile_gemm_pair`/`tile_gemm_single` themselves (the templates just above),
// reasoning that a leaner branch could not cost more than the register-cliff
// a fourth *tiled* specialization already measured. It was wrong, and not
// for that reason: `moe_expert_ffn`/`moe_expert_down`'s own register counts
// did not move (`ptxas -v`: 80 and 77->75), but the change regressed N=8 by
// 9.5% anyway (170.7 -> 154.4 tok/s, `bench_decode_batch`, ctx 2,048) --
// even gated fully off at that width by a host-known `valid_tokens`
// threshold, so the branch was provably never *taken* there. `ptxas -v` on
// `moe_expert_ffn_mma`, a kernel this change's diff never touched a line
// of, explains it: 80 registers before, **126 after** -- adding text to
// `tile_gemm_pair`/`tile_gemm_single` shifted register allocation for an
// unrelated `__global__` function compiled from the same `MOE_SRC` string,
// and N=8 with Q6_K gate/up (`MMA_MIN_TOKENS` is 8) decodes through
// `moe_expert_ffn_mma`, not the tiled kernels the earlier diff's own
// differential and benchmark coverage was checking. See "MoE's small-bucket
// GEMV..." in docs/BENCHMARKS.md for the full account.
//
// One live row, read directly rather than staged through
// `prefetch_tile`/`commit_tile` -- the same pattern `moe_expert_ffn_gemv`
// already proves at N=1, generalized to the batched `bm == 1` case `N` 2-4
// hits almost every dispatch bucket. `bm == 1` (see `live_tile_rows`) is
// only reachable with `rows[0] >= 0`: the defensive `rows[0] < 0` branch
// below can never execute, kept only because a future change to
// `live_tile_rows`'s contract should fail loud rather than read garbage.
// Bit-exact with what `tile_gemm_pair<1>`/`tile_gemm_single<1>` would
// produce: the same `float4` value at row 0, position `j0 + 4*lane`, either
// staged through shared memory first or read directly, the same
// accumulation order, and `x + 0.0f == x` in IEEE 754 for a padding
// contribution either way.
template<int GQ, int UQ>
__device__ __forceinline__ void tile_gemm_pair_direct1(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ src, const long long* rows,
    long long wrow, int k_len, int lane, int live, float* ag, float* au
) {
    ag[0] = 0.0f;
    au[0] = 0.0f;
    if (!live) return;
    if (rows[0] < 0) {
        warp_reduce_tile<1>(ag);
        warp_reduce_tile<1>(au);
        return;
    }
    for (int j0 = 0; j0 < k_len; j0 += MOE_TK) {
        float wg[MOE_TN];
        float wu[MOE_TN];
        dequant_tile_ct<GQ>(gate_q, wrow + j0, lane, wg);
        dequant_tile_ct<UQ>(up_q,   wrow + j0, lane, wu);
        float4 xv = *(const float4*)(src + rows[0] + j0 + 4 * lane);
        ag[0] += wg[0] * xv.x;  au[0] += wu[0] * xv.x;
        ag[0] += wg[1] * xv.y;  au[0] += wu[1] * xv.y;
        ag[0] += wg[2] * xv.z;  au[0] += wu[2] * xv.z;
        ag[0] += wg[3] * xv.w;  au[0] += wu[3] * xv.w;
    }
    warp_reduce_tile<1>(ag);
    warp_reduce_tile<1>(au);
}

// As above for a single weight matrix: the down projection.
template<int Q>
__device__ __forceinline__ void tile_gemm_single_direct1(
    const unsigned char* __restrict__ w_q,
    const float* __restrict__ src, const long long* rows,
    long long wrow, int k_len, int lane, int live, float* ad
) {
    ad[0] = 0.0f;
    if (!live) return;
    if (rows[0] < 0) {
        warp_reduce_tile<1>(ad);
        return;
    }
    for (int j0 = 0; j0 < k_len; j0 += MOE_TK) {
        float wd[MOE_TN];
        dequant_tile_ct<Q>(w_q, wrow + j0, lane, wd);
        float4 xv = *(const float4*)(src + rows[0] + j0 + 4 * lane);
        ad[0] += wd[0] * xv.x;
        ad[0] += wd[1] * xv.y;
        ad[0] += wd[2] * xv.z;
        ad[0] += wd[3] * xv.w;
    }
    warp_reduce_tile<1>(ad);
}

// Q6-only decode contraction. The general direct helper above carries both
// unpack families because its quant code is a runtime argument; this entry
// point is selected only when setup has proved gate and up are both Q6_K,
// so it also fixes the aligned-delta unpack rather than templating on it.
__device__ __forceinline__ void tile_gemm_pair_direct1_q6(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ src, const long long* rows,
    long long wrow, int k_len, int lane, int live, float* ag, float* au
) {
    ag[0] = 0.0f;
    au[0] = 0.0f;
    if (!live) return;
    if (rows[0] < 0) {
        warp_reduce_tile<1>(ag);
        warp_reduce_tile<1>(au);
        return;
    }
    #pragma unroll 2
    for (int j0 = 0; j0 < k_len; j0 += MOE_TK) {
        float wg[MOE_TN];
        float wu[MOE_TN];
        dequant_tile_q6k_impl<true>(gate_q, wrow + j0, lane, wg);
        dequant_tile_q6k_impl<true>(up_q,   wrow + j0, lane, wu);
        float4 xv = *(const float4*)(src + rows[0] + j0 + 4 * lane);
        ag[0] += wg[0] * xv.x;  au[0] += wu[0] * xv.x;
        ag[0] += wg[1] * xv.y;  au[0] += wu[1] * xv.y;
        ag[0] += wg[2] * xv.z;  au[0] += wu[2] * xv.z;
        ag[0] += wg[3] * xv.w;  au[0] += wu[3] * xv.w;
    }
    warp_reduce_tile<1>(ag);
    warp_reduce_tile<1>(au);
}

