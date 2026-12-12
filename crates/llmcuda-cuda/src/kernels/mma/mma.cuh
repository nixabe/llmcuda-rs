extern "C" {

// Assemble four bytes into an MMA operand register.
//
// A Q8_0 block is 34 bytes -- a 2-byte scale then 32 quants -- so the quants
// start at an odd offset and a block's stride is not a multiple of 4. A
// `*(const unsigned int*)` load of a weight fragment is therefore *never*
// guaranteed aligned and faults with CUDA_ERROR_MISALIGNED_ADDRESS. The
// activation stream has no such problem (plain int8, offsets are multiples of
// 4), so only the weight side needs this.
__device__ __forceinline__ unsigned int pack4(const unsigned char* p) {
    return (unsigned int)p[0]
         | ((unsigned int)p[1] << 8)
         | ((unsigned int)p[2] << 16)
         | ((unsigned int)p[3] << 24);
}

// Two little-endian bytes as an IEEE half, widened. NVRTC has no include path,
// so <cuda_fp16.h> is unreachable; `cvt.f32.f16` is the same hardware
// conversion `__half2float` lowers to.
__device__ __forceinline__ float load_half_le_mma(const unsigned char* p) {
    unsigned short bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

// out[t][n] = sum_k w[n][k] * x[t][k], with `w` a Q8_0 GGUF tensor and `x`
// pre-quantized by `mma_quantize_rows_q8`, computed on integer tensor cores.
//
// The scales cannot be folded into the operands -- they would not fit in int8
// -- so they are applied *after* each 32-element block's int32 accumulation,
// which is exactly where llama.cpp's MMQ applies them. One Q8_0 block is two
// m8n8k16 steps, and both share the same pair of scales, so the scaling costs
// 2 FMA per 4096 FLOP.
//
// Fragment roles: A is the activation tile (MMA's M axis is tokens), B is the
// weight tile (N axis is output rows). So lane l accumulates
// D[token t0 + (l>>2)][rows n0 + (l&3)*2 + {0,1}].
//
// A warp owns 8 tokens and MMA_ROWS output rows, so the activation fragment is
// loaded once and reused across every row tile -- the same reuse the fp32
// projection needed, for the same reason.
#define MMA_ROWS 64
#define MMA_TOKS 32

__global__ void mma_q8_0_proj(
    const unsigned char* __restrict__ weight,
    const signed char* __restrict__ xq,
    const float* __restrict__ xs,
    float* __restrict__ out,
    int k_dim,
    int n_rows,
    int n_tokens
) {
    int lane = threadIdx.x;
    int t0   = blockIdx.y * 8;
    int n0   = (blockIdx.x * blockDim.y + threadIdx.y) * MMA_ROWS;
    if (t0 >= n_tokens || n0 >= n_rows) return;

    int blocks = k_dim / 32;
    int trow = t0 + (lane >> 2);          // this lane's token, for A and D
    int quad = (lane & 3) * 4;            // its 4 consecutive k elements
    int dcol = (lane & 3) * 2;            // its 2 output rows within a tile

    const int tiles = MMA_ROWS / 8;
    float facc[tiles][2];
#pragma unroll
    for (int r = 0; r < tiles; ++r) { facc[r][0] = 0.0f; facc[r][1] = 0.0f; }

    bool live_t = trow < n_tokens;

    for (int b = 0; b < blocks; ++b) {
        // The activation half-blocks, loaded once for all MMA_ROWS rows.
        unsigned int a0 = 0, a1 = 0;
        float dx = 0.0f;
        if (live_t) {
            const signed char* xp = xq + (long long)trow * k_dim + b * 32 + quad;
            a0 = *(const unsigned int*)(xp);
            a1 = *(const unsigned int*)(xp + 16);
            dx = xs[(long long)trow * blocks + b];
        }

#pragma unroll
        for (int r = 0; r < tiles; ++r) {
            int nb = n0 + r * 8;
            // The lane's B fragment row, and the two D rows it accumulates.
            int brow = nb + (lane >> 2);
            unsigned int b0 = 0, b1 = 0;
            if (brow < n_rows) {
                const unsigned char* blk = weight + (long long)brow * blocks * 34 + b * 34;
                b0 = pack4(blk + 2 + quad);
                b1 = pack4(blk + 2 + 16 + quad);
            }

            int acc0 = 0, acc1 = 0;
            asm volatile(
                "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1}, {%2}, {%3}, {%0,%1};"
                : "+r"(acc0), "+r"(acc1) : "r"(a0), "r"(b0));
            asm volatile(
                "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1}, {%2}, {%3}, {%0,%1};"
                : "+r"(acc0), "+r"(acc1) : "r"(a1), "r"(b1));

            // Weight scales for the two output rows this lane holds. Read
            // after the MMA so the loads overlap the tensor-core latency.
            int r0 = nb + dcol, r1 = r0 + 1;
            float dw0 = 0.0f, dw1 = 0.0f;
            if (r0 < n_rows) dw0 = load_half_le_mma(weight + (long long)r0 * blocks * 34 + b * 34);
            if (r1 < n_rows) dw1 = load_half_le_mma(weight + (long long)r1 * blocks * 34 + b * 34);

            facc[r][0] += (float)acc0 * dx * dw0;
            facc[r][1] += (float)acc1 * dx * dw1;
        }
    }

    if (!live_t) return;
#pragma unroll
    for (int r = 0; r < tiles; ++r) {
        int r0 = n0 + r * 8 + dcol, r1 = r0 + 1;
        if (r0 < n_rows) out[(long long)trow * n_rows + r0] = facc[r][0];
        if (r1 < n_rows) out[(long long)trow * n_rows + r1] = facc[r][1];
    }
}

// The same projection over a *repacked* weight layout.
//
// `mma_q8_0_proj` reads GGUF Q8_0 in place, and that costs it everything: a
// block is 34 bytes -- a 2-byte scale then 32 quants -- so a fragment's four
// bytes are never word-aligned and must be assembled with four scalar loads.
// Counted per Q8_0 block per warp at MMA_ROWS = 32, that is ~48 memory
// instructions for 8 MMA instructions, and the tensor cores sit idle behind
// the load unit. Measured: 2.0 TOP/s, 1% of this part's ~198 TOP/s peak, and
// slower than the fp32 kernel it was meant to replace.
//
// Splitting the scales out of the quants makes every operand load aligned and
// contiguous: one `ld.global.u32` per fragment and one `ld.global.f32` per
// scale. This is why llama.cpp's MMQ, TurboMind and vLLM's Marlin all carry
// their own packed weight layouts rather than reading the on-disk format --
// the repack is a one-time cost at load and the alignment is worth it every
// pass afterwards.
//
//   quants: int8  [n_rows][k]
//   scales: fp16  [n_rows][k / 32]   (`mma_repack_q8_0_h`, a Rust kernel)

// Contraction the block stages per trip, and the padded row stride it stages
// into.
//
// Reading the B fragment straight from global on every 32-element block makes
// four warps sharing one row band fetch the same bytes four times, each a
// dependent global load: L1 catches most of the traffic and none of the
// latency.
//
// Staged, each weight byte is fetched once per block and the mainloop reads
// shared. `PROJ_WSTRIDE` is 144 rather than 128 because the fragment load is
// `row = lane >> 2`, four consecutive bytes per lane: at a 128-byte stride
// that is 32 words, every row lands on the same bank, and the access is an
// eight-way conflict. 144 bytes is 36 words and `36 mod 32 == 4`, which tiles
// the 32 banks exactly -- the same rule `kernels::moe` documents.
#define PROJ_KC      128
#define PROJ_WSTRIDE 144

extern __shared__ signed char llmcuda_proj_shared[];

}  // extern "C" -- a template cannot have C linkage, and the body below is
   // one so that the two scale widths share it. The `extern "C" __global__`
   // entry points that instantiate it are declared individually and keep
   // their unmangled names; `extern "C" {` reopens after them.

// One weight scale, from either width. The fp16 form is `mma_repack_q8_0_h`'s
// output: the file's own bits, so this widens and does not round.
__device__ __forceinline__ float llmcuda_proj_scale(const float* p, long long i) {
    return p[i];
}
__device__ __forceinline__ float llmcuda_proj_scale(const unsigned short* p, long long i) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(p[i]));
    return f;
}

template <typename ST>
__device__ __forceinline__ void mma_q8_0_proj_split_body(
    const signed char* __restrict__ wq,
    const ST* __restrict__ ws,
    const signed char* __restrict__ xq,
    const float* __restrict__ xs,
    float* __restrict__ out,
    int k_dim,
    int n_rows,
    int n_tokens
) {
    int lane = threadIdx.x;
    // The warps of a block walk **the same weight rows** and different tokens,
    // not the other way round.
    //
    // Every block in `y` re-reads the whole weight band, so giving a block's
    // warps one row band and four token tiles, rather than four disjoint row
    // bands, divides the band's DRAM traffic by `blockDim.y` -- at 512 tokens,
    // eight passes over the weights become two.
    int t0   = (blockIdx.y * blockDim.y + threadIdx.y) * MMA_TOKS;
    int n0   = blockIdx.x * MMA_ROWS;
    // No early return: the staging loop below is a block-wide barrier pair and
    // a warp that left would deadlock the rest. `t0 >= n_tokens` is instead
    // masked at the epilogue, and `n0 >= n_rows` cannot happen because the
    // grid is `ceil(n_rows / MMA_ROWS)`.
    if (n0 >= n_rows) return;

    int blocks = k_dim / 32;
    int quad = (lane & 3) * 4;
    int dcol = (lane & 3) * 2;
    int trow = lane >> 2;                 // token within a tile, for A and D
    int brow = lane >> 2;                 // row within a tile, for B

    const int ntile = MMA_ROWS / 8;
    const int ttile = MMA_TOKS / 8;

    // Arithmetic intensity is the whole game here. With one token tile a warp
    // does 8 tokens x 2 ops per weight byte = 16 OP/byte, against an int8
    // ridge point of 198e12 / 672e9 = 295 OP/byte -- deeply memory-bound, and
    // measured at 3.2% of peak. Each extra token tile multiplies the ops per
    // weight byte without changing the weight traffic at all, because the same
    // B fragment feeds every token tile.
    float facc[ttile][ntile][2];
#pragma unroll
    for (int t = 0; t < ttile; ++t)
#pragma unroll
        for (int r = 0; r < ntile; ++r) { facc[t][r][0] = 0.0f; facc[t][r][1] = 0.0f; }

    signed char* sw  = llmcuda_proj_shared;                            // [MMA_ROWS][PROJ_WSTRIDE]
    float*       sws = (float*)(sw + MMA_ROWS * PROJ_WSTRIDE);      // [MMA_ROWS][PROJ_KC/32]
    int tid      = threadIdx.y * 32 + lane;
    int nthreads = blockDim.y * 32;

    for (int kc = 0; kc < k_dim; kc += PROJ_KC) {
        __syncthreads();
        // Sixteen bytes a lane, so a row of the tile is eight instructions for
        // the whole block rather than four per warp per 32-element block.
        for (int idx = tid; idx < MMA_ROWS * (PROJ_KC / 16); idx += nthreads) {
            int r = idx / (PROJ_KC / 16);
            int c = (idx % (PROJ_KC / 16)) * 16;
            int wr = n0 + r;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (wr < n_rows) {
                v = *(const uint4*)(wq + (long long)wr * k_dim + kc + c);
            }
            *(uint4*)(sw + r * PROJ_WSTRIDE + c) = v;
        }
        for (int idx = tid; idx < MMA_ROWS * (PROJ_KC / 32); idx += nthreads) {
            int r = idx / (PROJ_KC / 32);
            int bb = idx % (PROJ_KC / 32);
            int wr = n0 + r;
            // A row past `n_rows` stages a zero scale, which is enough to make
            // every product it feeds exactly zero without zeroing its quants.
            sws[r * (PROJ_KC / 32) + bb] =
                wr < n_rows
                    ? llmcuda_proj_scale(ws, (long long)wr * blocks + (kc >> 5) + bb)
                    : 0.0f;
        }
        __syncthreads();

#pragma unroll
    for (int bb = 0; bb < PROJ_KC / 32; ++bb) {
        int b = (kc >> 5) + bb;
        // One A fragment pair and one scale per token tile.
        unsigned int a0[ttile], a1[ttile];
        float dx[ttile];
#pragma unroll
        for (int t = 0; t < ttile; ++t) {
            int tr = t0 + t * 8 + trow;
            if (tr < n_tokens) {
                const signed char* xp = xq + (long long)tr * k_dim + b * 32 + quad;
                a0[t] = *(const unsigned int*)(xp);
                a1[t] = *(const unsigned int*)(xp + 16);
                dx[t] = xs[(long long)tr * blocks + b];
            } else {
                a0[t] = 0; a1[t] = 0; dx[t] = 0.0f;
            }
        }

#pragma unroll
        for (int r = 0; r < ntile; ++r) {
            const signed char* wp =
                sw + (r * 8 + brow) * PROJ_WSTRIDE + bb * 32 + quad;
            unsigned int b0 = *(const unsigned int*)(wp);
            unsigned int b1 = *(const unsigned int*)(wp + 16);
            float dw0 = sws[(r * 8 + dcol) * (PROJ_KC / 32) + bb];
            float dw1 = sws[(r * 8 + dcol + 1) * (PROJ_KC / 32) + bb];

            // The B fragment is loaded once and consumed by every token tile.
#pragma unroll
            for (int t = 0; t < ttile; ++t) {
                int acc0 = 0, acc1 = 0;
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(acc0), "+r"(acc1) : "r"(a0[t]), "r"(b0));
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(acc0), "+r"(acc1) : "r"(a1[t]), "r"(b1));
                facc[t][r][0] += (float)acc0 * dx[t] * dw0;
                facc[t][r][1] += (float)acc1 * dx[t] * dw1;
            }
        }
    }
    }

#pragma unroll
    for (int t = 0; t < ttile; ++t) {
        int tr = t0 + t * 8 + trow;
        if (tr >= n_tokens) continue;
#pragma unroll
        for (int r = 0; r < ntile; ++r) {
            int r0 = n0 + r * 8 + dcol, r1 = r0 + 1;
            if (r0 < n_rows) out[(long long)tr * n_rows + r0] = facc[t][r][0];
            if (r1 < n_rows) out[(long long)tr * n_rows + r1] = facc[t][r][1];
        }
    }
}

#define MMA_PROJ_SPLIT_ENTRY(NAME, ST)                                       \
extern "C" __global__ void NAME(                                             \
    const signed char* __restrict__ wq,                                      \
    const ST* __restrict__ ws,                                               \
    const signed char* __restrict__ xq,                                      \
    const float* __restrict__ xs,                                            \
    float* __restrict__ out,                                                 \
    int k_dim,                                                               \
    int n_rows,                                                              \
    int n_tokens                                                             \
) {                                                                          \
    mma_q8_0_proj_split_body<ST>(wq, ws, xq, xs, out, k_dim, n_rows, n_tokens); \
}

MMA_PROJ_SPLIT_ENTRY(mma_q8_0_proj_split, float)
MMA_PROJ_SPLIT_ENTRY(mma_q8_0_proj_split_h, unsigned short)

extern "C" {

// d[m][n] = sum_k a[m][k] * b[n][k], int8 operands, int32 accumulate.
//
// `a` is [M][K] row-major and `b` is [N][K] row-major -- b is the transpose of
// the mathematical right operand, which is what `.col` means and what every
// quantized weight layout in this project already stores.
//
// One warp per output tile. grid.x tiles the N axis, grid.y the M axis, so the
// launch shape is a function of the declared geometry alone and stays
// capturable in a CUDA graph (AGENTS.md rule 5).
//
// K must be a multiple of 16. The caller checks it; a kernel-side check would
// have to be a branch on a host value in the inner loop.
__global__ void mma_int8_gemm(
    const signed char* __restrict__ a,
    const signed char* __restrict__ b,
    int* __restrict__ d,
    int m, int n, int k
) {
    int tile_n = blockIdx.x * 8;
    int tile_m = blockIdx.y * 8;
    int lane = threadIdx.x;

    // Operand slots. The `& 3` group indexes four *consecutive* contraction
    // elements, which is what makes each lane's load a single 4-byte access
    // rather than four scattered ones.
    int a_row = tile_m + (lane >> 2);
    int b_col = tile_n + (lane >> 2);
    int elem0 = (lane & 3) * 4;

    // The accumulator's column stride is 2, not 4. This is the asymmetry the
    // module docs warn about.
    int d_row = tile_m + (lane >> 2);
    int d_col = tile_n + (lane & 3) * 2;

    int acc0 = 0, acc1 = 0;

    for (int k0 = 0; k0 < k; k0 += 16) {
        // Rows past the end contribute zero rather than reading out of bounds.
        // Zero is the identity for this accumulation, so a padded tile is
        // arithmetically the same as a smaller one.
        unsigned int af = 0, bf = 0;
        if (a_row < m) {
            const signed char* p = a + (long long)a_row * k + k0 + elem0;
            af = *(const unsigned int*)p;
        }
        if (b_col < n) {
            const signed char* p = b + (long long)b_col * k + k0 + elem0;
            bf = *(const unsigned int*)p;
        }

        asm volatile(
            "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
            "{%0,%1}, {%2}, {%3}, {%0,%1};"
            : "+r"(acc0), "+r"(acc1)
            : "r"(af), "r"(bf)
        );
    }

    if (d_row < m) {
        if (d_col     < n) d[(long long)d_row * n + d_col    ] = acc0;
        if (d_col + 1 < n) d[(long long)d_row * n + d_col + 1] = acc1;
    }
}

}
