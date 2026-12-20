
// ---------------------------------------------------------------------------
// The Q4_K GEMV on integer dot products.
//
// The activations are quantized a block of 32 to 22-bit integers, held as
// three byte planes — a signed high byte of six bits and two unsigned bytes
// under it — with the block's scale and the scaled sum of its integers
// (`muse_q22_put`, by the kernel that produces them). A weight's four-bit
// code is contracted against each plane by `dp4a`: three instructions for
// four weights. The integer sums are exact; an activation is rounded at
// 2^-21 of its block's largest.
// The fp32 form it replaced, a warp an output row turning each code into a
// float, spent about seven instructions a weight: 14.6 tok/s at one
// sequence and 16.7 at three, against 33.2 and 80.3 for this.
//
// This is `moe_kq/narrow_int.cuh`'s form, which is llama.cpp's
// `vec_dot_q4_K_q8_1` (`ggml-cuda/vecdotq.cuh`) at 22 bits where it has 8,
// for a dense matrix: a thread takes sixteen weights of a superblock, a warp
// two superblocks a trip, and a warp `RPW` output rows, which share the
// trip's activation loads. Each row of activations is contracted the
// same way whatever R, and the lanes are summed by a fixed butterfly, so a
// row's result does not depend on the rows beside it.
// ---------------------------------------------------------------------------

#define MUSE_IWARPS 4

__device__ __forceinline__ int muse_dp4a_ss(unsigned int a, unsigned int b, int c) {
    int v;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c));
    return v;
}
__device__ __forceinline__ int muse_dp4a_su(unsigned int a, unsigned int b, int c) {
    int v;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c));
    return v;
}

// A small non-negative integer as a float without a conversion: it is the
// mantissa of 2^23.
__device__ __forceinline__ float muse_small(unsigned int v) {
    return __uint_as_float(0x4B000000u | v) - 8388608.0f;
}

// `x` `[rows][k]` into the planes (`muse_q22_put`), a warp a block of 32.
// grid: (ceil(k / 256), rows); block: 256. The producers that feed a GEMV
// write the planes themselves; this is for the rest.
extern "C" __global__ void muse_quant22(const float* __restrict__ x, MUSE_Q22_PARAMS, int k) {
    const long long row = blockIdx.y;
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= (k >> 5)) return;
    const long long at = row * k + b * 32 + (threadIdx.x & 31);
    muse_q22_put(q_hi, q_mid, q_lo, q_d, q_sum, at, x[at]);
}

// y[r][n] = sum_k x[r][k] * w[n][k], `x` in the planes. grid:
// (n_rows / (MUSE_IWARPS * RPW)); block: MUSE_IWARPS warps.
// `n_rows % RPW == 0`.
template <int R, int RPW>
__device__ __forceinline__ void muse_gemv_q4k_impl(
    const unsigned char* __restrict__ w, const signed char* __restrict__ xh,
    const unsigned char* __restrict__ xm, const unsigned char* __restrict__ xl,
    const float* __restrict__ xd, const float* __restrict__ xs, float* __restrict__ y, int n_rows,
    int k) {
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * MUSE_IWARPS + (threadIdx.x >> 5)) * RPW;
    if (n0 >= n_rows) return;
    const int nsb = k >> 8, nb = k >> 5;
    // Sub-blocks `2 j4` and the next; of each, elements `4 c ..` and the
    // four sixteen on.
    const int iq = lane & 15, j4 = iq >> 2, c = iq & 3;
    const int pair = 16 * (j4 & 1);
    float acc[RPW][R];
#pragma unroll
    for (int j = 0; j < RPW; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[j][r] = 0.0f;
    for (int sb = lane >> 4; sb < nsb; sb += 2) {
        uint4 hv[RPW];
        unsigned int v0[RPW], v1[RPW], scp[RPW], mnp[RPW];
#pragma unroll
        for (int j = 0; j < RPW; ++j) {
            const unsigned char* p = w + ((long long)(n0 + j) * nsb + sb) * Q4K_BYTES;
            hv[j] = *(const uint4*)p;
            v0[j] = *(const unsigned int*)(p + 16 + 32 * j4 + 4 * c);
            v1[j] = *(const unsigned int*)(p + 16 + 32 * j4 + 4 * c + 16);
            // `get_scale_min_k4` for both sub-blocks at once: their bytes of
            // the three scale words are adjacent (llama.cpp's
            // `vec_dot_q4_K_q8_1`). The low byte is the first sub-block's.
            const unsigned int p0 = hv[j].y >> pair, p1 = hv[j].z >> pair, p2 = hv[j].w >> pair;
            scp[j] = j4 < 2 ? (p0 & 0x3F3Fu) : ((p2 & 0x0F0Fu) | ((p0 & 0xC0C0u) >> 2));
            mnp[j] = j4 < 2 ? (p1 & 0x3F3Fu) : (((p2 >> 4) & 0x0F0Fu) | ((p1 & 0xC0C0u) >> 2));
        }
        const int s0 = sb * 8 + 2 * j4;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const long long xo = (long long)r * k + s0 * 32 + 4 * c;
            unsigned int uh[4], um[4], ul[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                uh[t] = *(const unsigned int*)(xh + xo + 16 * t);
                um[t] = *(const unsigned int*)(xm + xo + 16 * t);
                ul[t] = *(const unsigned int*)(xl + xo + 16 * t);
            }
            const float d8[2] = {xd[r * nb + s0], xd[r * nb + s0 + 1]};
            // One thread of the four that share a sub-block carries its sum.
            const float fs[2] = {c == 0 ? xs[r * nb + s0] : 0.0f,
                                 c == 0 ? xs[r * nb + s0 + 1] : 0.0f};
#pragma unroll
            for (int j = 0; j < RPW; ++j) {
                float sumd = 0.0f, summ = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const unsigned int w0 = (v0[j] >> (4 * i)) & 0x0F0F0F0Fu;
                    const unsigned int w1 = (v1[j] >> (4 * i)) & 0x0F0F0F0Fu;
                    const int h = muse_dp4a_ss(w1, uh[2 * i + 1], muse_dp4a_ss(w0, uh[2 * i], 0));
                    const int m = muse_dp4a_su(w1, um[2 * i + 1], muse_dp4a_su(w0, um[2 * i], 0));
                    const int l = muse_dp4a_su(w1, ul[2 * i + 1], muse_dp4a_su(w0, ul[2 * i], 0));
                    const float dot = (float)(int)(((unsigned int)h << 16) +
                                                   ((unsigned int)m << 8) + (unsigned int)l);
                    sumd += d8[i] * (dot * muse_small((scp[j] >> (8 * i)) & 255u));
                    summ += fs[i] * muse_small((mnp[j] >> (8 * i)) & 255u);
                }
                acc[j][r] += muse_h2f(hv[j].x & 0xffff) * sumd - muse_h2f(hv[j].x >> 16) * summ;
            }
        }
    }
#pragma unroll
    for (int j = 0; j < RPW; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[j][r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) y[(long long)r * n_rows + n0 + j] = v;
        }
}

// The same product, the same bits, with the activations staged: `k % 512
// == 0`.
//
// A trip is two superblocks, the same two for every warp of the block, so
// the block stages a trip's activations in shared memory once: the four
// warps read one copy where each read its own from L2. Every activation
// read L1-hot (an ablation) was worth 9% of the down projection at one
// row, whose 60 KB of planes no SM's L1 holds, and 3.5-5% of every
// projection at three. The stage is double buffered by hand -- the next
// trip's loads go to registers before a trip's arithmetic and to shared
// after it -- with one barrier a trip.
//
// One row only. Measured (nsys, a layer): at one row the down projection
// 141.4 -> 130.1 us, gate and up 261.3 -> 259.0, the head 1,283 -> 1,270;
// at two rows the down projection 144.7 -> 180.7 and every shape slower,
// at three 169.0 -> 186.5. Past one row the product is bound by its
// instructions, and a barrier a trip leaves a block's warps nothing to
// hide each other's latency with.
#define MUSE_XROW (3 * 512 + 2 * 16 * 4)  // bytes of one row's trip: planes, d, sum
template <int R>
struct MuseStage {
    static constexpr int N = (R * MUSE_XROW / 16 + MUSE_IWARPS * 32 - 1) / (MUSE_IWARPS * 32);
};

template <int R>
__device__ __forceinline__ void muse_stage_load(uint4 (&st)[MuseStage<R>::N],
                                                const signed char* __restrict__ xh,
                                                const unsigned char* __restrict__ xm,
                                                const unsigned char* __restrict__ xl,
                                                const float* __restrict__ xd,
                                                const float* __restrict__ xs, int k, int trip) {
#pragma unroll
    for (int i = 0; i < MuseStage<R>::N; ++i) {
        const int e = threadIdx.x + i * MUSE_IWARPS * 32;
        const int r = e / (MUSE_XROW / 16), q = e - r * (MUSE_XROW / 16);
        if (r < R) {
            const long long xo = (long long)r * k + trip * 512;
            const long long so = (long long)r * (k >> 5) + trip * 16;
            const void* src = q < 32   ? (const void*)(xh + xo + 16 * q)
                              : q < 64 ? (const void*)(xm + xo + 16 * (q - 32))
                              : q < 96 ? (const void*)(xl + xo + 16 * (q - 64))
                              : q < 100 ? (const void*)(xd + so + 4 * (q - 96))
                                        : (const void*)(xs + so + 4 * (q - 100));
            st[i] = *(const uint4*)src;
        }
    }
}

template <int R>
__device__ __forceinline__ void muse_stage_store(const uint4 (&st)[MuseStage<R>::N],
                                                 unsigned char* sx) {
#pragma unroll
    for (int i = 0; i < MuseStage<R>::N; ++i) {
        const int e = threadIdx.x + i * MUSE_IWARPS * 32;
        if (e < R * (MUSE_XROW / 16)) ((uint4*)sx)[e] = st[i];
    }
}

template <int R, int RPW>
__device__ __forceinline__ void muse_gemv_q4k_staged_impl(
    const unsigned char* __restrict__ w, const signed char* __restrict__ xh,
    const unsigned char* __restrict__ xm, const unsigned char* __restrict__ xl,
    const float* __restrict__ xd, const float* __restrict__ xs, float* __restrict__ y, int n_rows,
    int k) {
    __shared__ __align__(16) unsigned char sx[2][R * MUSE_XROW];
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * MUSE_IWARPS + (threadIdx.x >> 5)) * RPW;
    // Every warp takes the barriers, whether or not it has rows.
    const bool active = n0 < n_rows;
    const int nsb = k >> 8, trips = k >> 9;
    // Sub-blocks `2 j4` and the next; of each, elements `4 c ..` and the
    // four sixteen on.
    const int iq = lane & 15, j4 = iq >> 2, c = iq & 3;
    const int pair = 16 * (j4 & 1);
    float acc[RPW][R];
#pragma unroll
    for (int j = 0; j < RPW; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[j][r] = 0.0f;
    uint4 st[MuseStage<R>::N];
    muse_stage_load<R>(st, xh, xm, xl, xd, xs, k, 0);
    muse_stage_store<R>(st, sx[0]);
    __syncthreads();
    for (int trip = 0; trip < trips; ++trip) {
        if (trip + 1 < trips) muse_stage_load<R>(st, xh, xm, xl, xd, xs, k, trip + 1);
        const int sb = 2 * trip + (lane >> 4);
        if (active && sb < nsb) {
            uint4 hv[RPW];
            unsigned int v0[RPW], v1[RPW], scp[RPW], mnp[RPW];
#pragma unroll
            for (int j = 0; j < RPW; ++j) {
                const unsigned char* p = w + ((long long)(n0 + j) * nsb + sb) * Q4K_BYTES;
                hv[j] = *(const uint4*)p;
                v0[j] = *(const unsigned int*)(p + 16 + 32 * j4 + 4 * c);
                v1[j] = *(const unsigned int*)(p + 16 + 32 * j4 + 4 * c + 16);
                // `get_scale_min_k4` for both sub-blocks at once: their bytes
                // of the three scale words are adjacent (llama.cpp's
                // `vec_dot_q4_K_q8_1`). The low byte is the first sub-block's.
                const unsigned int p0 = hv[j].y >> pair, p1 = hv[j].z >> pair,
                                   p2 = hv[j].w >> pair;
                scp[j] = j4 < 2 ? (p0 & 0x3F3Fu) : ((p2 & 0x0F0Fu) | ((p0 & 0xC0C0u) >> 2));
                mnp[j] = j4 < 2 ? (p1 & 0x3F3Fu) : (((p2 >> 4) & 0x0F0Fu) | ((p1 & 0xC0C0u) >> 2));
            }
            // This thread's sub-blocks within the trip.
            const int s0 = (lane >> 4) * 8 + 2 * j4;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const unsigned char* xr = sx[trip & 1] + r * MUSE_XROW;
                const int xo = s0 * 32 + 4 * c;
                unsigned int uh[4], um[4], ul[4];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    uh[t] = *(const unsigned int*)(xr + xo + 16 * t);
                    um[t] = *(const unsigned int*)(xr + 512 + xo + 16 * t);
                    ul[t] = *(const unsigned int*)(xr + 1024 + xo + 16 * t);
                }
                const float* xdr = (const float*)(xr + 1536);
                const float* xsr = (const float*)(xr + 1600);
                const float d8[2] = {xdr[s0], xdr[s0 + 1]};
                // One thread of the four that share a sub-block carries its sum.
                const float fs[2] = {c == 0 ? xsr[s0] : 0.0f, c == 0 ? xsr[s0 + 1] : 0.0f};
#pragma unroll
                for (int j = 0; j < RPW; ++j) {
                    float sumd = 0.0f, summ = 0.0f;
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const unsigned int w0 = (v0[j] >> (4 * i)) & 0x0F0F0F0Fu;
                        const unsigned int w1 = (v1[j] >> (4 * i)) & 0x0F0F0F0Fu;
                        const int h = muse_dp4a_ss(w1, uh[2 * i + 1], muse_dp4a_ss(w0, uh[2 * i], 0));
                        const int m = muse_dp4a_su(w1, um[2 * i + 1], muse_dp4a_su(w0, um[2 * i], 0));
                        const int l = muse_dp4a_su(w1, ul[2 * i + 1], muse_dp4a_su(w0, ul[2 * i], 0));
                        const float dot = (float)(int)(((unsigned int)h << 16) +
                                                       ((unsigned int)m << 8) + (unsigned int)l);
                        sumd += d8[i] * (dot * muse_small((scp[j] >> (8 * i)) & 255u));
                        summ += fs[i] * muse_small((mnp[j] >> (8 * i)) & 255u);
                    }
                    acc[j][r] += muse_h2f(hv[j].x & 0xffff) * sumd - muse_h2f(hv[j].x >> 16) * summ;
                }
            }
        }
        if (trip + 1 < trips) muse_stage_store<R>(st, sx[(trip + 1) & 1]);
        __syncthreads();
    }
    if (!active) return;
#pragma unroll
    for (int j = 0; j < RPW; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[j][r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) y[(long long)r * n_rows + n0 + j] = v;
        }
}

// `R` rows of activations, `RPW` output rows a warp; the launcher's
// `GEMV_TILES` names the pairs. A wider tile shares a trip's activation
// loads among more rows and holds more weights in flight: at one row four
// is fastest (30.1 ms a step, against 33.5 at two and 32.6 at eight), past
// it eight (37.3 ms a step at three rows, against 51.0 at four).
#define MUSE_GEMV_I22(R, RPW)                                                                    \
    extern "C" __global__ void __launch_bounds__(MUSE_IWARPS * 32)                               \
        muse_gemv_q4k_r##R##_w##RPW(const unsigned char* w, const signed char* xh,               \
                                    const unsigned char* xm, const unsigned char* xl,            \
                                    const float* xd, const float* xs, float* y, int n_rows,      \
                                    int k) {                                                     \
        muse_gemv_q4k_impl<R, RPW>(w, xh, xm, xl, xd, xs, y, n_rows, k);                         \
    }
#define MUSE_GEMV_STAGED(R, RPW)                                                                 \
    extern "C" __global__ void __launch_bounds__(MUSE_IWARPS * 32)                               \
        muse_gemv_q4k_r##R##_w##RPW##_staged(const unsigned char* w, const signed char* xh,      \
                                             const unsigned char* xm, const unsigned char* xl,   \
                                             const float* xd, const float* xs, float* y,         \
                                             int n_rows, int k) {                                \
        muse_gemv_q4k_staged_impl<R, RPW>(w, xh, xm, xl, xd, xs, y, n_rows, k);                  \
    }
MUSE_GEMV_STAGED(1, 4)
MUSE_GEMV_I22(2, 8)
MUSE_GEMV_I22(3, 8)
MUSE_GEMV_I22(4, 8)
MUSE_GEMV_I22(5, 8)
MUSE_GEMV_I22(6, 8)
MUSE_GEMV_I22(7, 8)
MUSE_GEMV_I22(8, 8)

// ---------------------------------------------------------------------------
// The same product over IQ4_XS, its indices in sequence order (`iq4.cuh`).
//
// A thread takes sixteen adjacent weights, half a sub-block: lanes `2 j`
// and `2 j + 1` of a half-warp share sub-block `j` of a superblock, and a
// warp two superblocks a trip, as above. Its eight index bytes become four
// words of table values once, for every row of activations; a row's
// planes are then one 16-byte load each, against twelve 4-byte loads for
// Q4_K, whose thread spans two sub-blocks sixteen elements apart. The
// format has one scale a sub-block and no minimum, so a thread scales one
// dot product a row and the planes' sums go unread.
//
// Sixteen products of table values up to 127 with 22-bit activations can
// pass 2^31, so the dot is formed as `fma(h, 65536, 256 m + l)` in fp32 from
// the high plane's sum and the two lower planes' (each exact), the second
// rounded first -- `llmcuda_kernels::muse::iq4xs_planes_product`'s form,
// here over half a sub-block.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float muse_iq4_dot(const unsigned (&c)[4], uint4 uh, uint4 um, uint4 ul) {
    const int h = muse_dp4a_ss(c[3], uh.w, muse_dp4a_ss(c[2], uh.z,
                  muse_dp4a_ss(c[1], uh.y, muse_dp4a_ss(c[0], uh.x, 0))));
    const int m = muse_dp4a_su(c[3], um.w, muse_dp4a_su(c[2], um.z,
                  muse_dp4a_su(c[1], um.y, muse_dp4a_su(c[0], um.x, 0))));
    const int l = muse_dp4a_su(c[3], ul.w, muse_dp4a_su(c[2], ul.z,
                  muse_dp4a_su(c[1], ul.y, muse_dp4a_su(c[0], ul.x, 0))));
    return __fmaf_rn(__int2float_rn(h), 65536.0f, __int2float_rn(m * 256 + l));
}

// A row's sixteen weights of a superblock as table values, and the
// sub-block's step `d * (ls - 32)`.
__device__ __forceinline__ void muse_iq4_codes(const unsigned char* p, int j, int hh,
                                               unsigned (&c)[4], float& ds) {
    const uint2 hd = *(const uint2*)p;
    const uint2 q = *(const uint2*)(p + 8 + 16 * j + 8 * hh);
    iq4_lookup8(q.x, c[0], c[1]);
    iq4_lookup8(q.y, c[2], c[3]);
    ds = muse_h2f(hd.x & 0xffff) * (float)iq4_scale(hd.x, hd.y, j);
}

template <int R, int RPW>
__device__ __forceinline__ void muse_gemv_iq4_impl(
    const unsigned char* __restrict__ w, const signed char* __restrict__ xh,
    const unsigned char* __restrict__ xm, const unsigned char* __restrict__ xl,
    const float* __restrict__ xd, float* __restrict__ y, int n_rows, int k) {
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * MUSE_IWARPS + (threadIdx.x >> 5)) * RPW;
    if (n0 >= n_rows) return;
    const int nsb = k >> 8, nb = k >> 5;
    const int j = (lane & 15) >> 1, hh = lane & 1;
    float acc[RPW][R];
#pragma unroll
    for (int a = 0; a < RPW; ++a)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[a][r] = 0.0f;
    for (int sb = lane >> 4; sb < nsb; sb += 2) {
        unsigned c[RPW][4];
        float ds[RPW];
#pragma unroll
        for (int a = 0; a < RPW; ++a)
            muse_iq4_codes(w + ((long long)(n0 + a) * nsb + sb) * 136, j, hh, c[a], ds[a]);
        const int s0 = sb * 8 + j;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const long long xo = (long long)r * k + s0 * 32 + 16 * hh;
            const uint4 uh = *(const uint4*)(xh + xo);
            const uint4 um = *(const uint4*)(xm + xo);
            const uint4 ul = *(const uint4*)(xl + xo);
            const float d8 = xd[r * nb + s0];
#pragma unroll
            for (int a = 0; a < RPW; ++a)
                acc[a][r] = __fmaf_rn(muse_iq4_dot(c[a], uh, um, ul), ds[a] * d8, acc[a][r]);
        }
    }
#pragma unroll
    for (int a = 0; a < RPW; ++a)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[a][r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) y[(long long)r * n_rows + n0 + a] = v;
        }
}

// One row, the activations staged as `muse_gemv_q4k_staged_impl` stages
// them (the sums too, unread). `k % 512 == 0`.
template <int R, int RPW>
__device__ __forceinline__ void muse_gemv_iq4_staged_impl(
    const unsigned char* __restrict__ w, const signed char* __restrict__ xh,
    const unsigned char* __restrict__ xm, const unsigned char* __restrict__ xl,
    const float* __restrict__ xd, const float* __restrict__ xs, float* __restrict__ y, int n_rows,
    int k) {
    __shared__ __align__(16) unsigned char sx[2][R * MUSE_XROW];
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * MUSE_IWARPS + (threadIdx.x >> 5)) * RPW;
    const bool active = n0 < n_rows;
    const int nsb = k >> 8, trips = k >> 9;
    const int j = (lane & 15) >> 1, hh = lane & 1;
    float acc[RPW][R];
#pragma unroll
    for (int a = 0; a < RPW; ++a)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[a][r] = 0.0f;
    uint4 st[MuseStage<R>::N];
    muse_stage_load<R>(st, xh, xm, xl, xd, xs, k, 0);
    muse_stage_store<R>(st, sx[0]);
    __syncthreads();
    for (int trip = 0; trip < trips; ++trip) {
        if (trip + 1 < trips) muse_stage_load<R>(st, xh, xm, xl, xd, xs, k, trip + 1);
        const int sb = 2 * trip + (lane >> 4);
        if (active && sb < nsb) {
            unsigned c[RPW][4];
            float ds[RPW];
#pragma unroll
            for (int a = 0; a < RPW; ++a)
                muse_iq4_codes(w + ((long long)(n0 + a) * nsb + sb) * 136, j, hh, c[a], ds[a]);
            const int s0 = (lane >> 4) * 8 + j;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const unsigned char* xr = sx[trip & 1] + r * MUSE_XROW;
                const int xo = s0 * 32 + 16 * hh;
                const uint4 uh = *(const uint4*)(xr + xo);
                const uint4 um = *(const uint4*)(xr + 512 + xo);
                const uint4 ul = *(const uint4*)(xr + 1024 + xo);
                const float d8 = ((const float*)(xr + 1536))[s0];
#pragma unroll
                for (int a = 0; a < RPW; ++a)
                    acc[a][r] = __fmaf_rn(muse_iq4_dot(c[a], uh, um, ul), ds[a] * d8, acc[a][r]);
            }
        }
        if (trip + 1 < trips) muse_stage_store<R>(st, sx[(trip + 1) & 1]);
        __syncthreads();
    }
    if (!active) return;
#pragma unroll
    for (int a = 0; a < RPW; ++a)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[a][r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0) y[(long long)r * n_rows + n0 + a] = v;
        }
}

// The Q4_K entries' arguments, the sums unread.
#define MUSE_GEMV_IQ4(R, RPW)                                                                    \
    extern "C" __global__ void __launch_bounds__(MUSE_IWARPS * 32)                               \
        muse_gemv_iq4_r##R##_w##RPW(const unsigned char* w, const signed char* xh,               \
                                    const unsigned char* xm, const unsigned char* xl,            \
                                    const float* xd, const float* xs, float* y, int n_rows,      \
                                    int k) {                                                     \
        muse_gemv_iq4_impl<R, RPW>(w, xh, xm, xl, xd, y, n_rows, k);                             \
    }
#define MUSE_GEMV_IQ4_STAGED(R, RPW)                                                             \
    extern "C" __global__ void __launch_bounds__(MUSE_IWARPS * 32)                               \
        muse_gemv_iq4_r##R##_w##RPW##_staged(const unsigned char* w, const signed char* xh,      \
                                             const unsigned char* xm, const unsigned char* xl,   \
                                             const float* xd, const float* xs, float* y,         \
                                             int n_rows, int k) {                                \
        muse_gemv_iq4_staged_impl<R, RPW>(w, xh, xm, xl, xd, xs, y, n_rows, k);                  \
    }
MUSE_GEMV_IQ4_STAGED(1, 4)
MUSE_GEMV_IQ4(2, 8)
MUSE_GEMV_IQ4(3, 8)
MUSE_GEMV_IQ4(4, 8)
MUSE_GEMV_IQ4(5, 8)
MUSE_GEMV_IQ4(6, 8)
MUSE_GEMV_IQ4(7, 8)
MUSE_GEMV_IQ4(8, 8)
