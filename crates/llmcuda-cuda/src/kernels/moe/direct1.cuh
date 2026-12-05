// -------------------------------------------------------------------------
// 2a. The `bm == 1` case of the routed FFN/down tiles, without staging.
// -------------------------------------------------------------------------
//
// These are separate helpers, not a `TM == 1` branch inside
// `tile_gemm_pair`/`tile_gemm_single`: that was tried and regressed N=8 by
// 9.5% (170.7 -> 154.4 tok/s, `bench_decode_batch`, ctx 2,048) even with the
// branch never taken there. `moe_expert_ffn`/`moe_expert_down`'s register
// counts did not move (`ptxas -v`: 80 and 77->75), but `moe_expert_ffn_mma`,
// untouched by the diff, went from 80 registers to 126: text added to those
// templates shifted register allocation for an unrelated `__global__`
// compiled from the same `MOE_SRC` string, and N=8 with Q6_K gate/up
// (`MMA_MIN_TOKENS` is 8) decodes through it. See "MoE's small-bucket
// GEMV..." in docs/BENCHMARKS.md.
//
// One live row, read directly rather than staged through
// `prefetch_tile`/`commit_tile` -- `moe_expert_ffn_gemv`'s N=1 pattern,
// generalized to the batched `bm == 1` case that N 2-4 hits in almost every
// dispatch bucket. `bm == 1` (see `live_tile_rows`) implies `rows[0] >= 0`;
// the `rows[0] < 0` branch is defensive, so a change to that contract reads
// zeros rather than garbage.
// Bit-exact with `tile_gemm_pair<1>`/`tile_gemm_single<1>`: the same
// `float4` at row 0, position `j0 + 4*lane`, the same accumulation order,
// and `x + 0.0f == x` for a padding contribution either way.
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

// Q6-only decode contraction, selected only when setup has proved gate and
// up are both Q6_K, so it fixes the aligned-delta unpack.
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

