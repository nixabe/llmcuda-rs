
// ---------------------------------------------------------------------------
// The Q4_K product on integer tensor cores, for up to sixteen rows.
//
// The GEMV above contracts a row's four-bit codes with `dp4a`, three
// instructions for four weights a row of activations; past two rows it is
// bound by those instructions (a step of three sequences costs 1.32 of one,
// of eight 3.2). Here the same planes meet the codes in
// `mma.sync.m8n8k16`: eight rows of activations (A, row-major) against
// eight output rows (B, column-major), sixteen elements of one sub-block a
// step, an instruction a plane. A sub-block's dot product is two steps of
// each plane, an exact integer; it is scaled into the superblock's fp32
// sums by fused multiply-adds in sub-block order, and the superblock into
// the row's total -- `llmcuda_kernels::muse::q4k_planes_product`, bit for
// bit. Every output is that same sequence of operations whatever the
// width, so a row's result does not depend on the rows beside it.
//
// The k slots of a step are elements `8 t + 4 h .. + 3` of the sub-block,
// step `h` of its two, for lane `t = l & 3` of A and of B alike: a lane's
// activations and codes of a sub-block are eight adjacent bytes, one load
// each, and a code word of the file (low nibbles one sub-block, high
// nibbles the next) is a B fragment after one mask.
//
// A warp takes eight output rows. Its codes and headers are loaded 16
// bytes a lane, a superblock of its rows (1,152 bytes) in three loads, and
// put in fragment order through a slice of shared memory: the fragments
// read straight from global memory, eight bytes a lane from eight rows,
// streamed at 336-370 GB/s with every instruction of the arithmetic
// ablated, these at 545-590 (the GEMV's loads: 600). The loads of two
// superblocks go out together, 288 bytes of each row: one superblock's at a
// time streamed at 430-460.
//
// The block's warps take the superblocks in step, so the block stages a
// superblock's activations in shared memory once for them, the next one in
// registers during a superblock's arithmetic, the live rows only. One
// buffer and two barriers a superblock measured faster than two buffers and
// one at every width (by up to 26% at sixteen rows, where two left room
// for one block an SM).
//
// A block is `W` warps, four or eight. Past four rows the stage is what a
// wide matrix pays for: each block reads every row's activations again for
// its 8 W outputs, and eight warps halve that (gate and up 0.76-0.78 of
// four's time at nine to sixteen rows). A matrix of few outputs is then
// too few blocks to fill the card, and one row stages little, so those
// keep four. The warp count changes no output's operations.
// ---------------------------------------------------------------------------
// Bytes a staged activation row of one plane takes: 256 and 32 of padding,
// so that lanes `(g, t)` reading eight bytes at `32 b + 8 t` of row `g`
// meet no bank twice in a half-warp.
#define MUSE_MROW 288
// Bytes a row of a warp's code slice takes: 144 and 16 of padding, for the
// same reason.
#define MUSE_WROW 160

__device__ __forceinline__ void muse_imma_ss(int& c0, int& c1, unsigned int a, unsigned int b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(c0), "+r"(c1)
        : "r"(a), "r"(b));
}
__device__ __forceinline__ void muse_imma_us(int& c0, int& c1, unsigned int a, unsigned int b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(c0), "+r"(c1)
        : "r"(a), "r"(b));
}

// Bytes of the stage of `rows` rows of activations: three planes, scales and
// sums, the dynamic shared memory of a block of `muse_mma_q4k_m*`.
__host__ __device__ __forceinline__ int muse_mma_stage_bytes(int rows) {
    return rows * (3 * MUSE_MROW + 64);
}

// y[r][n] = sum_k x[r][k] w[n][k] for `rows <= 8 MT`. grid:
// (ceil(n_rows / (8 W))); block: W warps; dynamic shared memory:
// muse_mma_stage_bytes(rows). `n_rows % 8 == 0`, `k % 256 == 0`.
template <int MT, int W>
__device__ __forceinline__ void muse_mma_q4k_impl(
    const unsigned char* __restrict__ w, const signed char* __restrict__ xh,
    const unsigned char* __restrict__ xm, const unsigned char* __restrict__ xl,
    const float* __restrict__ xd, const float* __restrict__ xs, float* __restrict__ y, int rows,
    int n_rows, int k) {
    extern __shared__ __align__(16) unsigned char sx[];
    __shared__ __align__(16) unsigned char sw[W][8 * MUSE_WROW];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * W + warp) * 8;
    // A warp past the last row stages activations and meets every barrier.
    const bool idle = n0 >= n_rows;
    const int nsb = k >> 8;
    const int g = lane >> 2, t = lane & 3;
    const long long row_bytes = (long long)nsb * Q4K_BYTES;
    const int plane = rows * MUSE_MROW;

    // The codes: lane l loads sixteen-byte pieces `l + 32 j` of the warp's
    // superblock, nine a row (the header, then eight of codes).
    const unsigned char* bsrc[3];
    int bdst[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int u = min(lane + 32 * j, 71);
        bsrc[j] = w + (long long)min(n0 + u / 9, n_rows - 1) * row_bytes + 16 * (u % 9);
        bdst[j] = (u / 9) * MUSE_WROW + 16 * (u % 9);
    }
    const bool third = lane < 8;  // piece 64 + lane exists
    unsigned char* slice = sw[warp];

    // The activations: thread i of the block loads sixteen-byte pieces
    // `i + 32 W j` of a superblock's stage: the planes, sixteen a row, then
    // each row's scales and sums, four.
    constexpr int AN = (8 * MT * 52 + W * 32 - 1) / (W * 32);
    const unsigned char* asrc[AN];
    int adst[AN];
#pragma unroll
    for (int j = 0; j < AN; ++j) {
        const int e = threadIdx.x + j * W * 32;
        if (e < 48 * rows) {
            const int pl = e / (16 * rows), rem = e - pl * 16 * rows, r = rem >> 4, c = rem & 15;
            const unsigned char* base = pl == 0   ? (const unsigned char*)xh
                                        : pl == 1 ? xm
                                                  : xl;
            asrc[j] = base + (long long)r * k + 16 * c;
            adst[j] = pl * plane + r * MUSE_MROW + 16 * c;
        } else if (e < 52 * rows) {
            const int q = e - 48 * rows, r = q >> 2, h = q & 3;
            asrc[j] = (const unsigned char*)((h < 2 ? xd : xs) + (long long)r * (k >> 5) + 4 * (h & 1));
            adst[j] = 3 * plane + r * 64 + 16 * h;
        } else {
            asrc[j] = nullptr;
            adst[j] = -1;
        }
    }
    // A piece's source advances a superblock by 256 bytes in the planes and
    // by eight floats in the scales and sums.
    auto a_load = [&](uint4 (&st)[AN], int sb) {
#pragma unroll
        for (int j = 0; j < AN; ++j)
            if (adst[j] >= 0)
                st[j] = *(const uint4*)(asrc[j] + (adst[j] < 3 * plane ? 256 : 32) * sb);
    };
    auto a_store = [&](const uint4 (&st)[AN], unsigned char* to) {
#pragma unroll
        for (int j = 0; j < AN; ++j)
            if (adst[j] >= 0) *(uint4*)(to + adst[j]) = st[j];
    };

    float acc[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = 0.0f;

    uint4 bst[2][3];
    {
        uint4 st[AN];
        a_load(st, 0);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const long long o = (long long)min(p, nsb - 1) * Q4K_BYTES;
#pragma unroll
            for (int j = 0; j < 3; ++j)
                if (!idle && (j < 2 || third)) bst[p][j] = *(const uint4*)(bsrc[j] + o);
        }
        a_store(st, sx);
    }
    __syncthreads();

    // One superblock: `p` is `sb & 1`, the register stage its codes are in,
    // a constant at both calls. The second of a pair loads the next pair's
    // codes.
    auto step = [&](int sb, int p) {
        const bool more = sb + 1 < nsb;
        uint4 st[AN];
        if (more) a_load(st, sb + 1);
        uint2 bq[4];
        uint4 hd[2];
        if (!idle) {
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 3; ++j)
                if (j < 2 || third) *(uint4*)(slice + bdst[j]) = bst[p][j];
            __syncwarp();
#pragma unroll
            for (int j4 = 0; j4 < 4; ++j4)
                bq[j4] = *(const uint2*)(slice + g * MUSE_WROW + 16 + 32 * j4 + 8 * t);
#pragma unroll
            for (int e = 0; e < 2; ++e) hd[e] = *(const uint4*)(slice + (2 * t + e) * MUSE_WROW);
            if (p == 1) {
#pragma unroll
                for (int q = 0; q < 2; ++q)
                    if (sb + 1 + q < nsb) {
                        const long long o = (long long)(sb + 1 + q) * Q4K_BYTES;
#pragma unroll
                        for (int j = 0; j < 3; ++j)
                            if (j < 2 || third) bst[q][j] = *(const uint4*)(bsrc[j] + o);
                    }
            }
        }
        if (!idle) {
            float sumd[MT][2], summ[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) sumd[mt][0] = sumd[mt][1] = summ[mt][0] = summ[mt][1] = 0.0f;
#pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
                // Activations of sub-blocks 2 j4 and 2 j4 + 1, and their
                // scales and sums; a row past `rows` is zero.
                uint2 ah[MT][2], am[MT][2], al[MT][2];
                float2 d8[MT], f8[MT];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int r = 8 * mt + g;
                    const bool live = r < rows;
                    const unsigned char* row = sx + r * MUSE_MROW + 8 * t;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int o = 32 * (2 * j4 + i);
                        const uint2 z = make_uint2(0u, 0u);
                        ah[mt][i] = live ? *(const uint2*)(row + o) : z;
                        am[mt][i] = live ? *(const uint2*)(row + plane + o) : z;
                        al[mt][i] = live ? *(const uint2*)(row + 2 * plane + o) : z;
                    }
                    const float* q = (const float*)(sx + 3 * plane + r * 64);
                    d8[mt] = live ? *(const float2*)(q + 2 * j4) : make_float2(0.0f, 0.0f);
                    f8[mt] = live ? *(const float2*)(q + 8 + 2 * j4) : make_float2(0.0f, 0.0f);
                }
                // `get_scale_min_k4` for both sub-blocks (the GEMV's form):
                // low byte the first.
                const int pair = 16 * (j4 & 1);
                float sc[2][2], mn[2][2];
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const unsigned int p0 = hd[e].y >> pair, p1 = hd[e].z >> pair,
                                       p2 = hd[e].w >> pair;
                    const unsigned int scp =
                        j4 < 2 ? (p0 & 0x3F3Fu) : ((p2 & 0x0F0Fu) | ((p0 & 0xC0C0u) >> 2));
                    const unsigned int mnp =
                        j4 < 2 ? (p1 & 0x3F3Fu) : (((p2 >> 4) & 0x0F0Fu) | ((p1 & 0xC0C0u) >> 2));
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        sc[i][e] = muse_small((scp >> (8 * i)) & 255u);
                        mn[i][e] = muse_small((mnp >> (8 * i)) & 255u);
                    }
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const unsigned int b0 = (bq[j4].x >> (4 * i)) & 0x0F0F0F0Fu;
                    const unsigned int b1 = (bq[j4].y >> (4 * i)) & 0x0F0F0F0Fu;
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        int h0 = 0, h1 = 0, m0 = 0, m1 = 0, l0 = 0, l1 = 0;
                        muse_imma_ss(h0, h1, ah[mt][i].x, b0);
                        muse_imma_ss(h0, h1, ah[mt][i].y, b1);
                        muse_imma_us(m0, m1, am[mt][i].x, b0);
                        muse_imma_us(m0, m1, am[mt][i].y, b1);
                        muse_imma_us(l0, l1, al[mt][i].x, b0);
                        muse_imma_us(l0, l1, al[mt][i].y, b1);
                        const int dot[2] = {h0 * 65536 + m0 * 256 + l0, h1 * 65536 + m1 * 256 + l1};
                        const float dd = i ? d8[mt].y : d8[mt].x;
                        const float ff = i ? f8[mt].y : f8[mt].x;
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            sumd[mt][e] =
                                __fmaf_rn((float)dot[e], __fmul_rn(dd, sc[i][e]), sumd[mt][e]);
                            summ[mt][e] = __fmaf_rn(ff, mn[i][e], summ[mt][e]);
                        }
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float d = muse_h2f(hd[e].x & 0xffff);
                const float dmin = muse_h2f(hd[e].x >> 16);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    acc[mt][e] = __fmaf_rn(d, sumd[mt][e], acc[mt][e]);
                    acc[mt][e] = __fmaf_rn(-dmin, summ[mt][e], acc[mt][e]);
                }
            }
        }
        __syncthreads();
        if (more) a_store(st, sx);
        __syncthreads();
    };
    for (int sb = 0; sb < nsb; sb += 2) {
        step(sb, 0);
        if (sb + 1 < nsb) step(sb + 1, 1);
    }
    if (idle) return;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int r = 8 * mt + g, n = n0 + 2 * t + e;
            if (r < rows && n < n_rows) y[(long long)r * n_rows + n] = acc[mt][e];
        }
}

#define MUSE_MMA_Q4K(MT, W)                                                                      \
    extern "C" __global__ void __launch_bounds__(W * 32)                                         \
        muse_mma_q4k_m##MT##_w##W(const unsigned char* __restrict__ w,                           \
                           const signed char* __restrict__ xh,                                   \
                           const unsigned char* __restrict__ xm,                                 \
                           const unsigned char* __restrict__ xl, const float* __restrict__ xd,   \
                           const float* __restrict__ xs, float* __restrict__ y, int rows,        \
                           int n_rows, int k) {                                                  \
        muse_mma_q4k_impl<MT, W>(w, xh, xm, xl, xd, xs, y, rows, n_rows, k);                     \
    }
MUSE_MMA_Q4K(1, 4)
MUSE_MMA_Q4K(2, 4)
MUSE_MMA_Q4K(1, 8)
MUSE_MMA_Q4K(2, 8)

// ---------------------------------------------------------------------------
// The same product over IQ4_XS, its indices in sequence order (`iq4.cuh`).
//
// The activations are staged and laid into A fragments exactly as above:
// lane `(g, t)` holds elements `8 t .. 8 t + 7` of a sub-block, step `h`
// the four from `8 t + 4 h`. In sequence order those are word `t` of the
// sub-block's indices, so a B fragment is that word's table values, step 0
// the low word of the lookup and step 1 the high: one lookup a sub-block a
// lane. A warp's eight rows of a superblock (1,088 bytes) are loaded eight
// bytes a lane, 136-byte superblocks being eight-byte aligned only, into
// rows 144 bytes apart, so lanes `(g, t)` reading word `t` of row `g` meet
// no bank twice.
//
// A sub-block's dot is `fma(h, 65536, 256 m + l)` from the three planes'
// exact sums -- 32 table values against 22-bit activations can pass 2^31 --
// scaled in by `sumd += dot * (d8 * (ls - 32))` in sub-block order, and the
// superblock by `acc += d * sumd`: `llmcuda_kernels::muse::iq4xs_planes_product`
// bit for bit.
// ---------------------------------------------------------------------------
#define MUSE_WROW4 144

template <int MT, int W>
__device__ __forceinline__ void muse_mma_iq4_impl(
    const unsigned char* __restrict__ w, const signed char* __restrict__ xh,
    const unsigned char* __restrict__ xm, const unsigned char* __restrict__ xl,
    const float* __restrict__ xd, const float* __restrict__ xs, float* __restrict__ y, int rows,
    int n_rows, int k) {
    extern __shared__ __align__(16) unsigned char sx[];
    __shared__ __align__(16) unsigned char sw[W][8 * MUSE_WROW4];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int n0 = (blockIdx.x * W + warp) * 8;
    const bool idle = n0 >= n_rows;
    const int nsb = k >> 8;
    const int g = lane >> 2, t = lane & 3;
    const long long row_bytes = (long long)nsb * 136;
    const int plane = rows * MUSE_MROW;

    // The codes: lane l loads eight-byte pieces `l + 32 j` of the warp's
    // superblock, seventeen a row.
    const unsigned char* bsrc[5];
    int bdst[5];
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int u = min(lane + 32 * j, 135);
        bsrc[j] = w + (long long)min(n0 + u / 17, n_rows - 1) * row_bytes + 8 * (u % 17);
        bdst[j] = (u / 17) * MUSE_WROW4 + 8 * (u % 17);
    }
    const bool fifth = lane < 8;  // piece 128 + lane exists
    unsigned char* slice = sw[warp];

    constexpr int AN = (8 * MT * 52 + W * 32 - 1) / (W * 32);
    const unsigned char* asrc[AN];
    int adst[AN];
#pragma unroll
    for (int j = 0; j < AN; ++j) {
        const int e = threadIdx.x + j * W * 32;
        if (e < 48 * rows) {
            const int pl = e / (16 * rows), rem = e - pl * 16 * rows, r = rem >> 4, c = rem & 15;
            const unsigned char* base = pl == 0   ? (const unsigned char*)xh
                                        : pl == 1 ? xm
                                                  : xl;
            asrc[j] = base + (long long)r * k + 16 * c;
            adst[j] = pl * plane + r * MUSE_MROW + 16 * c;
        } else if (e < 52 * rows) {
            const int q = e - 48 * rows, r = q >> 2, h = q & 3;
            asrc[j] = (const unsigned char*)((h < 2 ? xd : xs) + (long long)r * (k >> 5) + 4 * (h & 1));
            adst[j] = 3 * plane + r * 64 + 16 * h;
        } else {
            asrc[j] = nullptr;
            adst[j] = -1;
        }
    }
    auto a_load = [&](uint4 (&st)[AN], int sb) {
#pragma unroll
        for (int j = 0; j < AN; ++j)
            if (adst[j] >= 0)
                st[j] = *(const uint4*)(asrc[j] + (adst[j] < 3 * plane ? 256 : 32) * sb);
    };
    auto a_store = [&](const uint4 (&st)[AN], unsigned char* to) {
#pragma unroll
        for (int j = 0; j < AN; ++j)
            if (adst[j] >= 0) *(uint4*)(to + adst[j]) = st[j];
    };

    float acc[MT][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt][0] = acc[mt][1] = 0.0f;

    uint2 bst[2][5];
    {
        uint4 st[AN];
        a_load(st, 0);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const long long o = (long long)min(p, nsb - 1) * 136;
#pragma unroll
            for (int j = 0; j < 5; ++j)
                if (!idle && (j < 4 || fifth)) bst[p][j] = *(const uint2*)(bsrc[j] + o);
        }
        a_store(st, sx);
    }
    __syncthreads();

    auto step = [&](int sb, int p) {
        const bool more = sb + 1 < nsb;
        uint4 st[AN];
        if (more) a_load(st, sb + 1);
        unsigned bw[8];
        uint2 hd[2];
        if (!idle) {
            __syncwarp();
#pragma unroll
            for (int j = 0; j < 5; ++j)
                if (j < 4 || fifth) *(uint2*)(slice + bdst[j]) = bst[p][j];
            __syncwarp();
#pragma unroll
            for (int s = 0; s < 8; ++s)
                bw[s] = *(const unsigned*)(slice + g * MUSE_WROW4 + 8 + 16 * s + 4 * t);
#pragma unroll
            for (int e = 0; e < 2; ++e) hd[e] = *(const uint2*)(slice + (2 * t + e) * MUSE_WROW4);
            if (p == 1) {
#pragma unroll
                for (int q = 0; q < 2; ++q)
                    if (sb + 1 + q < nsb) {
                        const long long o = (long long)(sb + 1 + q) * 136;
#pragma unroll
                        for (int j = 0; j < 5; ++j)
                            if (j < 4 || fifth) bst[q][j] = *(const uint2*)(bsrc[j] + o);
                    }
            }
        }
        if (!idle) {
            float sumd[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) sumd[mt][0] = sumd[mt][1] = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                unsigned b0, b1;
                iq4_lookup8(bw[s], b0, b1);
                const float sc[2] = {(float)iq4_scale(hd[0].x, hd[0].y, s),
                                     (float)iq4_scale(hd[1].x, hd[1].y, s)};
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int r = 8 * mt + g;
                    const bool live = r < rows;
                    const unsigned char* row = sx + r * MUSE_MROW + 8 * t + 32 * s;
                    const uint2 z = make_uint2(0u, 0u);
                    const uint2 ah = live ? *(const uint2*)row : z;
                    const uint2 am = live ? *(const uint2*)(row + plane) : z;
                    const uint2 al = live ? *(const uint2*)(row + 2 * plane) : z;
                    const float d8 = live ? ((const float*)(sx + 3 * plane + r * 64))[s] : 0.0f;
                    int h0 = 0, h1 = 0, m0 = 0, m1 = 0, l0 = 0, l1 = 0;
                    muse_imma_ss(h0, h1, ah.x, b0);
                    muse_imma_ss(h0, h1, ah.y, b1);
                    muse_imma_us(m0, m1, am.x, b0);
                    muse_imma_us(m0, m1, am.y, b1);
                    muse_imma_us(l0, l1, al.x, b0);
                    muse_imma_us(l0, l1, al.y, b1);
                    const float dot[2] = {
                        __fmaf_rn(__int2float_rn(h0), 65536.0f, __int2float_rn(m0 * 256 + l0)),
                        __fmaf_rn(__int2float_rn(h1), 65536.0f, __int2float_rn(m1 * 256 + l1))};
#pragma unroll
                    for (int e = 0; e < 2; ++e)
                        sumd[mt][e] = __fmaf_rn(dot[e], __fmul_rn(d8, sc[e]), sumd[mt][e]);
                }
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float d = muse_h2f(hd[e].x & 0xffff);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) acc[mt][e] = __fmaf_rn(d, sumd[mt][e], acc[mt][e]);
            }
        }
        __syncthreads();
        if (more) a_store(st, sx);
        __syncthreads();
    };
    for (int sb = 0; sb < nsb; sb += 2) {
        step(sb, 0);
        if (sb + 1 < nsb) step(sb + 1, 1);
    }
    if (idle) return;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int r = 8 * mt + g, n = n0 + 2 * t + e;
            if (r < rows && n < n_rows) y[(long long)r * n_rows + n] = acc[mt][e];
        }
}

#define MUSE_MMA_IQ4(MT, W)                                                                      \
    extern "C" __global__ void __launch_bounds__(W * 32)                                         \
        muse_mma_iq4_m##MT##_w##W(const unsigned char* __restrict__ w,                           \
                           const signed char* __restrict__ xh,                                   \
                           const unsigned char* __restrict__ xm,                                 \
                           const unsigned char* __restrict__ xl, const float* __restrict__ xd,   \
                           const float* __restrict__ xs, float* __restrict__ y, int rows,        \
                           int n_rows, int k) {                                                  \
        muse_mma_iq4_impl<MT, W>(w, xh, xm, xl, xd, xs, y, rows, n_rows, k);                     \
    }
MUSE_MMA_IQ4(1, 4)
MUSE_MMA_IQ4(2, 4)
MUSE_MMA_IQ4(1, 8)
MUSE_MMA_IQ4(2, 8)
