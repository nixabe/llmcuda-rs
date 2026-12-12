// Stage MOE_TM rows x MOE_TK columns of activations into shared memory, in
// two halves so the global read of one pass overlaps the arithmetic of the
// previous one.
//
// Turing has no `cp.async`, so the double buffer is by hand, and it is the
// `pf` register array, not a second shared tile. `prefetch_tile` issues pass
// j+1's loads as soon as pass j's tile is visible; `commit_tile` writes them
// to shared at the top of pass j+1. Fused into one call, the block stalled on
// a global round trip at each of the 16 barriers per row.
//
// `rows[m]` is the flat element offset of tile row m's source row, or
// negative for a row that contributes nothing — a padding slot, or a token
// past `valid_tokens`. Those rows are zeroed rather than skipped, so their
// contribution is exactly zero and the inner product runs an unconditional,
// fully unrolled accumulate.
//
// A thread's column is `threadIdx.x % MOE_TK` for the whole kernel and only
// its row advances, so both halves are compile-time-bounded unrolled loops.
// Linear tile indexing would cost a software integer division by a runtime
// value (twenty-odd instructions on sm_75) per staged float; the row offsets
// are divided once per tile row, by the threads that fill `rows`.
//
// `TM` is the *live* tile height, which is not always MOE_TM — see
// `moe_rounded_rows`.
template<int TM>
__device__ __forceinline__ void prefetch_tile(
    const float* __restrict__ src, const long long* rows, int j0, float* pf
) {
    int k = threadIdx.x & (MOE_TK - 1);
    int m0 = threadIdx.x / MOE_TK;
    #pragma unroll
    for (int i = 0; i < TM / MOE_MSTEP; ++i) {
        long long row = rows[m0 + i * MOE_MSTEP];
        pf[i] = row < 0 ? 0.0f : src[row + j0 + k];
    }
}

template<int TM>
__device__ __forceinline__ void commit_tile(const float* pf, float* xs) {
    int k = threadIdx.x & (MOE_TK - 1);
    int m0 = threadIdx.x / MOE_TK;
    #pragma unroll
    for (int i = 0; i < TM / MOE_MSTEP; ++i) {
        xs[(m0 + i * MOE_MSTEP) * MOE_TK + k] = pf[i];
    }
}

// How many of a tile's MOE_TM rows carry a real token, and the compile-time
// tile height that covers them.
//
// Only the leading `count % block_size` slots of an expert's last dispatch
// block are real, and at decode a block holds one token: 15 of the tile's 16
// rows are padding, a 16x arithmetic overhead on the shape where the MoE is
// 77% of the step. The live height is one past the last non-negative
// `rows[m]` — computed rather than assumed to be a prefix, so a dispatch
// defect cannot silently drop tokens.
//
// The result is uniform across the block, so selecting a specialization on
// it never diverges.
__device__ __forceinline__ int live_tile_rows(const long long* rows) {
    int bm = 0;
    #pragma unroll
    for (int m = 0; m < MOE_TM; ++m) {
        if (rows[m] >= 0) bm = m + 1;
    }
    return bm;
}

// The four staged activations lane `wlane` needs from tile row `m`, as one
// 128-bit shared load. `llmcuda_shared` is 16-byte aligned and the row stride is
// MOE_TK floats, so both the base and the `4 * wlane` offset are multiples of
// 16 bytes; consecutive lanes then cover all 32 banks exactly once.
__device__ __forceinline__ float4 tile_row4(const float* xs, int m, int wlane) {
    return *(const float4*)(xs + m * MOE_TK + 4 * wlane);
}

// Shared-memory pool, one declaration for every kernel below: a second
// `extern __shared__` of another element type is a redeclaration error, so
// integer users cast. The alignment makes `tile_row4`'s 128-bit load legal.
extern __shared__ __align__(16) float llmcuda_shared[];

// Sum TM independent accumulators across a warp, leaving the totals in every
// lane. A warp owns a whole output row, so the epilogue needs no
// `__syncthreads`.
template<int TM>
__device__ __forceinline__ void warp_reduce_tile(float* acc) {
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[m] += __shfl_xor_sync(0xffffffff, acc[m], off);
        }
    }
}

// The gate/up half of one expert's FFN for a TM-row tile: contract two weight
// rows against the staged activations and leave the two dot products in every
// lane of the owning warp. Staging is double-buffered as `prefetch_tile`
// describes.
template<int TM, int GQ, int UQ>
__device__ __forceinline__ void tile_gemm_pair(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const float* __restrict__ src, const long long* rows, float* xs,
    long long wrow, int k_len, int lane, int live, float* ag, float* au
) {
    #pragma unroll
    for (int m = 0; m < TM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    float pf[TM / MOE_MSTEP];
    prefetch_tile<TM>(src, rows, 0, pf);

    for (int j0 = 0; j0 < k_len; j0 += MOE_TK) {
        __syncthreads();
        commit_tile<TM>(pf, xs);
        __syncthreads();
        if (j0 + MOE_TK < k_len) prefetch_tile<TM>(src, rows, j0 + MOE_TK, pf);
        if (live) {
            float wg[MOE_TN];
            float wu[MOE_TN];
            dequant_tile_ct<GQ>(gate_q, wrow + j0, lane, wg);
            dequant_tile_ct<UQ>(up_q,   wrow + j0, lane, wu);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                float4 xv = tile_row4(xs, m, lane);
                ag[m] += wg[0] * xv.x;  au[m] += wu[0] * xv.x;
                ag[m] += wg[1] * xv.y;  au[m] += wu[1] * xv.y;
                ag[m] += wg[2] * xv.z;  au[m] += wu[2] * xv.z;
                ag[m] += wg[3] * xv.w;  au[m] += wu[3] * xv.w;
            }
        }
    }
    warp_reduce_tile<TM>(ag);
    warp_reduce_tile<TM>(au);
}

// As above for a single weight matrix: the down projection.
template<int TM, int Q>
__device__ __forceinline__ void tile_gemm_single(
    const unsigned char* __restrict__ w_q,
    const float* __restrict__ src, const long long* rows, float* xs,
    long long wrow, int k_len, int lane, int live, float* ad
) {
    #pragma unroll
    for (int m = 0; m < TM; ++m) ad[m] = 0.0f;

    float pf[TM / MOE_MSTEP];
    prefetch_tile<TM>(src, rows, 0, pf);

    for (int j0 = 0; j0 < k_len; j0 += MOE_TK) {
        __syncthreads();
        commit_tile<TM>(pf, xs);
        __syncthreads();
        if (j0 + MOE_TK < k_len) prefetch_tile<TM>(src, rows, j0 + MOE_TK, pf);
        if (live) {
            float wd[MOE_TN];
            dequant_tile_ct<Q>(w_q, wrow + j0, lane, wd);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                float4 xv = tile_row4(xs, m, lane);
                ad[m] += wd[0] * xv.x;
                ad[m] += wd[1] * xv.y;
                ad[m] += wd[2] * xv.z;
                ad[m] += wd[3] * xv.w;
            }
        }
    }
    warp_reduce_tile<TM>(ad);
}

// Dispatch the two workhorses on the live tile height, rounded **up** to the
// nearest specialization.
//
// A `TM` below `bm` silently drops the rows past it, invisibly at small
// batches (`bm > 2 -> CALL(4)` was the fastest variant measured and wrong for
// tiles with five to eight live rows; `tests/moe_differential.rs` covers
// it). Every threshold below is `bm > TM_lower`.
//
// Three instantiations, by measurement: each is a full copy of the inner
// loop and ptxas budgets registers for the widest. At Qwen3.6's geometry,
// `grouped_forward` ms per layer:
//
// ```text
//   specializations   1 tok   19 tok   128 tok   512 tok
//   {16} only         0.405    4.53      8.68     13.29
//   {2,16}            0.172    2.03      7.59     12.70
//   {2,4,16}          0.172    1.87      6.05     12.04
//   {2,8,16}          0.174    2.00      5.37     11.92   <- this
//   {2,4,8,16}        0.415    4.72      8.68     13.29   <- register cliff
// ```
//
// The fourth copy pushed `moe_expert_ffn` past the register count that fits
// three blocks on an sm_75 SM; the occupancy loss ate the whole saving.
#define MOE_TILE_DISPATCH(CALL)        \
    if      (bm > 8) { CALL(16); }     \
    else if (bm > 2) { CALL(8);  }     \
    else             { CALL(2);  }

