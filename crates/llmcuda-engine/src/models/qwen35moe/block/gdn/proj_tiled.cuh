// The same projection, tiled over tokens.
//
// `gdn_proj_q8_0` above gives each (output row, token) pair its own warp, so
// the weight matrix is re-read once per token. That is invisible at decode,
// where there is one token and the weight is read exactly once — and it is
// catastrophic at prefill, where 512 tokens re-read 1.07 GiB of Gated
// DeltaNet projections 512 times. Measured before this kernel existed:
// `gdn_proj_q8_0` was 1,491.6 ms of a 2,523 ms prefill pass, 59.1%, moving
// 548 GB at 367 GB/s — an efficient kernel doing 512x the necessary work.
//
// Here a warp owns one output row and PROJ_TILE *tokens*. The dequantized
// weight element is loaded once and multiplied into all PROJ_TILE
// accumulators before being dropped, so the stack is read once per tile of
// tokens rather than once per token. This is exactly the transformation that
// took the MoE grouped GEMM from 110.9 ms to 11.9 ms per layer at 512 tokens.
//
// The activations are *not* staged in shared memory. One tile is
// PROJ_TILE * k_dim * 4 = 64 KiB at k_dim 2048, which does not fit in the
// 48 KiB a block may request. They do not need to be: every block in a row
// band reads the same tile, so the 6 MiB L2 serves them, and lanes read
// consecutive `kidx` so each access is coalesced.
//
// grid: (ceil(N / warps), ceil(tokens / PROJ_TILE)). block: (32, warps).
// A warp owns RR output rows and TT tokens.
//
// Two reuses, and both are load-bearing:
//
//   - the dequantized weight element is multiplied into all TT accumulators
//     before being dropped, so the weight stack is read once per *token tile*
//     rather than once per token. Without it, 512 tokens re-read 1.07 GiB of
//     projections 512 times — 59.1% of a prefill pass.
//   - the activation column is loaded into registers once and reused across
//     all RR rows. Without it, every weight row re-reads x, which is ~2.1 GB
//     of L2 traffic per call at 512 tokens.
//
// The tile width is specialized rather than fixed, because a fixed width is
// wrong at one end or the other. Measured tok/s with a fixed width and RR = 1:
//
//   tokens    tile 8   tile 16   tile 32   tile 64
//       19    208.80    208.57    164.52    115.85
//      128    319.15    324.89    332.28    328.05
//      512    339.94    347.20    359.18    360.12
//
// A wide tile wins at 512 and collapses at 19. The cause is the guarded path:
// when fewer tokens are live than the tile is wide, every thread still carries
// the full accumulator array — the register pressure is paid and the work is
// not done. `proj_tile_for` picks the tile.
#define GDN_PROJ_TILED(NAME, TT, RR)                                          \
__global__ void NAME(                                                         \
    const unsigned char* __restrict__ weight,                                 \
    const float* __restrict__ x,                                              \
    float* __restrict__ out,                                                  \
    int k_dim,                                                                \
    int n_rows,                                                               \
    int n_tokens                                                              \
) {                                                                           \
    int lane = threadIdx.x;                                                   \
    int n0   = (blockIdx.x * blockDim.y + threadIdx.y) * (RR);                \
    if (n0 >= n_rows) return;                                                 \
    int t0 = blockIdx.y * (TT);                                               \
    if (t0 >= n_tokens) return;                                               \
                                                                              \
    int blocks = k_dim / 32;                                                  \
    int live_t = n_tokens - t0; if (live_t > (TT)) live_t = (TT);             \
    int live_r = n_rows  - n0; if (live_r > (RR)) live_r = (RR);              \
                                                                              \
    float acc[RR][TT];                                                        \
    _Pragma("unroll")                                                         \
    for (int r = 0; r < (RR); ++r)                                            \
        _Pragma("unroll")                                                     \
        for (int i = 0; i < (TT); ++i) acc[r][i] = 0.0f;                      \
                                                                              \
    if (live_t == (TT) && live_r == (RR)) {                                   \
        for (int b = 0; b < blocks; ++b) {                                    \
            int kidx = b * 32 + lane;                                         \
            /* One load of the activation column, reused across all RR    */  \
            /* weight rows. This is the whole point: without it each row   */  \
            /* re-reads x, and x is re-read ~500 times per pass at 512     */  \
            /* tokens -- 2.1 GB of L2 traffic per projection call.         */  \
            float xv[TT];                                                     \
            _Pragma("unroll")                                                 \
            for (int i = 0; i < (TT); ++i)                                    \
                xv[i] = x[(long long)(t0 + i) * k_dim + kidx];                \
            _Pragma("unroll")                                                 \
            for (int r = 0; r < (RR); ++r) {                                  \
                const unsigned char* blk =                                    \
                    weight + (long long)(n0 + r) * blocks * 34 + b * 34;      \
                float w = (float)(signed char)blk[2 + lane]                   \
                        * load_half_le(blk);                                  \
                _Pragma("unroll")                                             \
                for (int i = 0; i < (TT); ++i) acc[r][i] += w * xv[i];        \
            }                                                                 \
        }                                                                     \
    } else {                                                                  \
        /* Same TT/RR-wide unrolled shape as the fully-live branch above --  \
         * the live count gates each element with a predicate, never bounds \
         * the loop, so `acc`/`xv` stay register-resident instead of        \
         * spilling to local memory the way a runtime trip count forces.    \
         * Out-of-range activation slots read as zero, which makes their    \
         * contribution to `acc` exactly zero; out-of-range row slots       \
         * re-address a real, already-in-bounds row (`n0`) rather than walk \
         * off the end of `weight`, and are simply never read back below.   \
         * See docs/BENCHMARKS.md for the measured \
         * cost of the runtime-bound form this replaced. */                 \
        for (int b = 0; b < blocks; ++b) {                                    \
            int kidx = b * 32 + lane;                                         \
            float xv[TT];                                                     \
            _Pragma("unroll")                                                 \
            for (int i = 0; i < (TT); ++i)                                    \
                xv[i] = (t0 + i < n_tokens)                                    \
                    ? x[(long long)(t0 + i) * k_dim + kidx]                   \
                    : 0.0f;                                                    \
            _Pragma("unroll")                                                 \
            for (int r = 0; r < (RR); ++r) {                                  \
                int rr = (n0 + r < n_rows) ? (n0 + r) : n0;                    \
                const unsigned char* blk =                                    \
                    weight + (long long)rr * blocks * 34 + b * 34;            \
                float w = (float)(signed char)blk[2 + lane]                   \
                        * load_half_le(blk);                                  \
                _Pragma("unroll")                                             \
                for (int i = 0; i < (TT); ++i) acc[r][i] += w * xv[i];        \
            }                                                                 \
        }                                                                     \
    }                                                                         \
                                                                              \
    for (int r = 0; r < live_r; ++r) {                                        \
        for (int i = 0; i < live_t; ++i) {                                    \
            float sum = warp_reduce_sum(acc[r][i]);                           \
            if (lane == 0)                                                    \
                out[(long long)(t0 + i) * n_rows + (n0 + r)] = sum;           \
        }                                                                     \
    }                                                                         \
}

GDN_PROJ_TILED(gdn_proj_q8_0_t2,  2,  1)
GDN_PROJ_TILED(gdn_proj_q8_0_t4,  4,  1)
GDN_PROJ_TILED(gdn_proj_q8_0_t8,  8,  4)
GDN_PROJ_TILED(gdn_proj_q8_0_t16, 16, 4)

