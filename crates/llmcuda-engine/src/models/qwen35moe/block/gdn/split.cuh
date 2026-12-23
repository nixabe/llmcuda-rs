// The split-layout projection family: out[t][n] = sum_k w[n][k] * x[t][k]
// over `GdnLayerInt8`'s repacked layout (contiguous int8 quants, separate f32
// scales), for every decode and sub-tensor-core batch width.
//
// One template, every width. `run_batch_decode` at N sequences and
// single-stream decode at one are the same arithmetic per (row, token) by
// construction: the accumulation chain for a given (row, token) below never
// depends on TT or RT, which is what makes batch-vs-single bit-equality a
// property of the source rather than of a differential that happens to pass.
// `gdn_proj_differential.rs` still asserts it.
//
// What changed against the char4-per-lane predecessor, and why:
//
//   - **A lane owns 16 consecutive quants, loaded as one `uint4`.** The warp
//     still covers 512 contiguous, 16-byte-aligned weight bytes per step —
//     coalescing is unchanged — but in 1 load instruction per lane instead
//     of 4. A lane's 16 elements start at a multiple of 16 and a Q8_0 block
//     is 32 wide, so they never straddle a scale boundary: one scale load
//     covers the whole `uint4`.
//   - **RT adjacent rows per warp.** The activation `float4`s are loaded
//     once per step and feed all RT rows' FMAs from the same registers —
//     the LM head's row tile (`lm_head.rs`), which reaches 89% of the
//     streaming roofline on this card, applied to the shape where this
//     kernel was measured at 64%.
//   - **The next step's weights are prefetched into registers.** The card
//     has no `cp.async`; a register double buffer is what hand-rolled
//     prefetch looks like here, and it is what keeps enough bytes in flight
//     when the grid is only a wave or two deep: at 2,048 rows and RT = 4
//     there are 512 warps, and without the prefetch each has a single
//     16-byte load outstanding — an order of magnitude below what 672 GB/s
//     at DRAM latency requires in flight.
//
// The per-(row, token) chain is: for each 512-element step, for each of its
// four `uint4` words in order, `acc += w0*x0; acc += w1*x1; acc += w2*x2;
// acc += w3*x3` with `wN = (float)qN * d` — the same four sequential `+=`
// per four elements as before, over a different assignment of elements to
// lanes, closed by the same `warp_reduce_sum` butterfly. Reassociation of a
// plain dot product feeding a projection, the ordinary kind, re-gated by the
// golden capture.
//
// ADD fuses the residual: `summed[t][n] = sum + residual[t][n]`, and `out`
// is still written because it is a captured waypoint. The template fuses it
// at every width, which saves a `tensor_add` launch per GDN layer in the
// batched decode step.
//
// grid: (ceil(n_rows / (warps * RT)), ceil(tokens / TT)). block: (32, warps).
// Host guarantees `k_dim % 512 == 0` and `n_rows % RT == 0` (checked at
// launch), so no partially-live warp group exists and the early returns
// below are warp-uniform.
// One weight scale, widened from the fp16 the split layout stores.
//
// NVRTC compiles from a string with no include path, so <cuda_fp16.h> is
// unreachable and the conversion is the same inline `cvt` every other kernel
// in this workspace uses.
__device__ __forceinline__ float gdn_scale(const unsigned short* p, long long i) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(p[i]));
    return f;
}

// `n0` is the warp's first row, computed by the entry point rather than
// here so that `gdn_proj_split_pair` can put two matrices under one grid:
// the entry decides which matrix a warp group belongs to and hands the body
// that matrix's own row index, and the arithmetic per output is this body's
// either way. Callers guarantee `n0 < n_rows`.
template <int TT, int RT, bool ADD>
__device__ __forceinline__ void gdn_proj_split_rows(
    const signed char* __restrict__ wq,
    const unsigned short* __restrict__ ws,
    const float* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    float* __restrict__ summed,
    int k_dim,
    int n_rows,
    int n_tokens,
    int n0
) {
    int lane = threadIdx.x;
    int t0 = blockIdx.y * TT;
    if (t0 >= n_tokens) return;
    int live_t = n_tokens - t0; if (live_t > TT) live_t = TT;

    const signed char* row[RT];
    const unsigned short* sc[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        row[r] = wq + (long long)(n0 + r) * k_dim;
        sc[r]  = ws + (long long)(n0 + r) * (k_dim >> 5);
    }

    float acc[RT][TT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int i = 0; i < TT; ++i) acc[r][i] = 0.0f;
    }

    int off = 16 * lane;
    uint4 cur[RT];
    float dcur[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        cur[r]  = *(const uint4*)(row[r] + off);
        dcur[r] = gdn_scale(sc[r], off >> 5);
    }

    for (int c = 0; c < k_dim; c += 512) {
        int cn = c + 512;
        uint4 nxt[RT];
        float dnxt[RT];
        if (cn < k_dim) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                nxt[r]  = *(const uint4*)(row[r] + cn + off);
                dnxt[r] = gdn_scale(sc[r], (cn + off) >> 5);
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int e0 = c + off + 4 * u;
            float4 xv[TT];
            #pragma unroll
            for (int i = 0; i < TT; ++i) {
                int t = t0 + i;
                xv[i] = (t < n_tokens)
                    ? *(const float4*)(x + (long long)t * k_dim + e0)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                unsigned int wrd = ((const unsigned int*)&cur[r])[u];
                float d = dcur[r];
                // Low byte first: the split repack keeps quants in element
                // order, and narrowing through `unsigned char` first makes
                // the int8 sign-extend rather than taking an
                // implementation-defined conversion from a value above 127
                // — the same idiom as `lm_head.rs`.
                float w0 = (float)(signed char)(unsigned char)(wrd)       * d;
                float w1 = (float)(signed char)(unsigned char)(wrd >> 8)  * d;
                float w2 = (float)(signed char)(unsigned char)(wrd >> 16) * d;
                float w3 = (float)(signed char)(unsigned char)(wrd >> 24) * d;
                #pragma unroll
                for (int i = 0; i < TT; ++i) {
                    acc[r][i] += w0 * xv[i].x;
                    acc[r][i] += w1 * xv[i].y;
                    acc[r][i] += w2 * xv[i].z;
                    acc[r][i] += w3 * xv[i].w;
                }
            }
        }
        if (cn < k_dim) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) { cur[r] = nxt[r]; dcur[r] = dnxt[r]; }
        }
    }

    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        for (int i = 0; i < live_t; ++i) {
            float sum = warp_reduce_sum(acc[r][i]);
            if (lane == 0) {
                long long o = (long long)(t0 + i) * n_rows + (n0 + r);
                out[o] = sum;
                if (ADD) summed[o] = sum + residual[o];
            }
        }
    }
}

// The warp group's first row. Uniform across the warp, so the early return
// on a group past the matrix is warp-uniform too.
#define GDN_PROJ_SPLIT_ROW0(RT) ((blockIdx.x * blockDim.y + threadIdx.y) * (RT))

#define GDN_PROJ_SPLIT_ENTRY(NAME, TT, RT)                                   \
extern "C" __global__ void NAME(                                             \
    const signed char* __restrict__ wq,                                      \
    const unsigned short* __restrict__ ws,                                   \
    const float* __restrict__ x,                                             \
    float* __restrict__ out,                                                 \
    int k_dim,                                                               \
    int n_rows,                                                              \
    int n_tokens                                                             \
) {                                                                          \
    int n0 = GDN_PROJ_SPLIT_ROW0(RT);                                        \
    if (n0 >= n_rows) return;                                                \
    gdn_proj_split_rows<TT, RT, false>(                                      \
        wq, ws, x, nullptr, out, nullptr, k_dim, n_rows, n_tokens, n0);      \
}

// Two matrices that read the same activation under one grid: the `qkv` and
// `gate` input projections of the Gated DeltaNet block. Row groups below
// `n_rows0` belong to the first matrix and the rest, re-based, to the
// second. Each warp group runs the single-matrix body on its own matrix,
// so every output is the same chain of additions the separate launches
// produce — the tests assert it rather than trusting this sentence.
//
// Why one grid: at decode width the two launches are 1.78 and 0.89 waves
// of a 1,152-warp residency, each paying its own ramp and drain against a
// half-empty machine (BENCHMARKS.md, "Decode is a GEMV"). Forking the second
// onto a side stream was measured and reverted — the events cost more than
// the overlap at one token. One launch has no events to pay for.
//
// Host guarantees `n_rows0 % RT == 0`, so no warp group straddles the seam.
//
// `BOUNDS` pins the entry to the single-matrix kernel's residency where
// that is needed and possible. Left to itself ptxas spends the second
// pointer set on registers — 80 -> 96 at `t1` — which crosses a
// blocks-per-SM line for no arithmetic gain; `__launch_bounds__(128, 6)`
// puts it back at 80 with no spill, and `t2`..`t4` hold their counts under
// the same bound. The two widest tiles are left unbounded: at `t8` the
// bound that restores four blocks costs 24 bytes of spill, and at `t16`
// `(128, 2)` relaxes ptxas's own heuristic to 255 registers *and* spills,
// against 208 unbounded — the `(T, 1)` trap from BENCHMARKS.md, one notch
// up.
#define GDN_PROJ_SPLIT_PAIR_ENTRY(NAME, TT, RT, BOUNDS)                      \
extern "C" __global__ void BOUNDS NAME(                                      \
    const signed char* __restrict__ wq0,                                     \
    const unsigned short* __restrict__ ws0,                                  \
    float* __restrict__ out0,                                                \
    int n_rows0,                                                             \
    const signed char* __restrict__ wq1,                                     \
    const unsigned short* __restrict__ ws1,                                  \
    float* __restrict__ out1,                                                \
    int n_rows1,                                                             \
    const float* __restrict__ x,                                             \
    int k_dim,                                                               \
    int n_tokens                                                             \
) {                                                                          \
    int n0 = GDN_PROJ_SPLIT_ROW0(RT);                                        \
    const signed char* wq = wq0;                                             \
    const unsigned short* ws = ws0;                                          \
    float* out = out0;                                                       \
    int n_rows = n_rows0;                                                    \
    if (n0 >= n_rows0) {                                                     \
        n0 -= n_rows0;                                                       \
        wq = wq1; ws = ws1; out = out1; n_rows = n_rows1;                    \
    }                                                                        \
    if (n0 >= n_rows) return;                                                \
    gdn_proj_split_rows<TT, RT, false>(                                      \
        wq, ws, x, nullptr, out, nullptr, k_dim, n_rows, n_tokens, n0);      \
}

#define GDN_PROJ_SPLIT_ADD_ENTRY(NAME, TT, RT)                               \
extern "C" __global__ void NAME(                                             \
    const signed char* __restrict__ wq,                                      \
    const unsigned short* __restrict__ ws,                                   \
    const float* __restrict__ x,                                             \
    const float* __restrict__ residual,                                      \
    float* __restrict__ out,                                                 \
    float* __restrict__ summed,                                              \
    int k_dim,                                                               \
    int n_rows,                                                              \
    int n_tokens                                                             \
) {                                                                          \
    int n0 = GDN_PROJ_SPLIT_ROW0(RT);                                        \
    if (n0 >= n_rows) return;                                                \
    gdn_proj_split_rows<TT, RT, true>(                                       \
        wq, ws, x, residual, out, summed, k_dim, n_rows, n_tokens, n0);      \
}

// RT falls as TT rises to hold the accumulator array at or below 16 floats
// per thread; the tile selection lives in `split_tile_for`, which mirrors
// these pairs.
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t1,  1, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t2,  2, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t3,  3, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t4,  4, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t8,  8, 2)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t16, 16, 1)
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t1,  1, 4, __launch_bounds__(128, 6))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t2,  2, 4, __launch_bounds__(128, 5))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t3,  3, 4, __launch_bounds__(128, 4))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t4,  4, 4, __launch_bounds__(128, 4))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t8,  8, 2, )
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t16, 16, 1, )

GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t1_add,  1, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t2_add,  2, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t3_add,  3, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t4_add,  4, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t8_add,  8, 2)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t16_add, 16, 1)
