
// ---------------------------------------------------------------------------
// The Q4_K GEMV on integer dot products.
//
// The activations are quantized a block of 32 to 22-bit integers, held as
// three byte planes — a signed high byte of six bits and two unsigned bytes
// under it — with the block's scale and the scaled sum of its integers
// (`muse_quant22`). A weight's four-bit code is contracted against each
// plane by `dp4a`: three instructions for four weights. The integer sums
// are exact; an activation is rounded at 2^-21 of its block's largest.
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

// `x` `[rows][k]` into the planes, a warp a block of 32. grid: (ceil(k /
// 256), rows); block: 256.
extern "C" __global__ void muse_quant22(const float* __restrict__ x, signed char* __restrict__ hi,
                                        unsigned char* __restrict__ mid,
                                        unsigned char* __restrict__ lo, float* __restrict__ d,
                                        float* __restrict__ fsum, int k) {
    const long long row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= (k >> 5)) return;
    const long long at = row * k + b * 32 + lane;
    const float v = x[at];
    float mx = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    const float dd = mx * (1.0f / 2097151.0f);
    const float id = dd > 0.0f ? 1.0f / dd : 0.0f;
    // The largest may round a step past the range.
    int xi = (int)rintf(v * id);
    xi = xi > 2097151 ? 2097151 : xi < -2097151 ? -2097151 : xi;
    hi[at] = (signed char)(xi >> 16);
    mid[at] = (unsigned char)((xi >> 8) & 255);
    lo[at] = (unsigned char)(xi & 255);
    int s = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if (lane == 0) {
        d[row * (k >> 5) + b] = dd;
        fsum[row * (k >> 5) + b] = dd * (float)s;
    }
}

// y[r][n] = sum_k x[r][k] * w[n][k], `x` as `muse_quant22` left it. grid:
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

// `R` rows of activations, `RPW` output rows a warp; the launcher's
// `GEMV_TILES` names the pairs. A wider tile shares a trip's activation
// loads among more rows and holds more weights in flight: at one row four
// is fastest (30.1 ms a step, against 33.5 at two and 32.6 at eight), past
// it eight (37.3 ms a step at three rows, against 51.0 at four).
#define MUSE_GEMV_I22(R, RPW)                                                                    \
    extern "C" __global__ void __launch_bounds__(MUSE_IWARPS * 32)                               \
        muse_gemv_q4k_r##R##_w##RPW(const unsigned char* w, const signed char* xh,           \
                                        const unsigned char* xm, const unsigned char* xl,        \
                                        const float* xd, const float* xs, float* y, int n_rows,  \
                                        int k) {                                                 \
        muse_gemv_q4k_impl<R, RPW>(w, xh, xm, xl, xd, xs, y, n_rows, k);                     \
    }
MUSE_GEMV_I22(1, 4)
MUSE_GEMV_I22(2, 8)
MUSE_GEMV_I22(3, 8)
MUSE_GEMV_I22(4, 8)
MUSE_GEMV_I22(5, 8)
MUSE_GEMV_I22(6, 8)
MUSE_GEMV_I22(7, 8)
MUSE_GEMV_I22(8, 8)
