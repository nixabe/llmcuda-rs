// A matrix times a few rows: the decode step's products over the formats
// `muse/gemv.cuh` does not read.
//
// The same contraction as there. The activations are 22-bit integers in
// three byte planes with a scale a block of 32 (`muse_q22_put`); a thread
// takes sixteen adjacent weights as four words of int8, meets each plane
// with `dp4a`, and adds the exact sum, scaled, to its fp32 accumulator. A
// warp covers two superblocks a trip and `RPW` output rows; its lanes are
// summed by a fixed butterfly, so a row's result does not depend on the
// rows beside it. What differs a format is where the sixteen int8 and
// their step come from.
//
// F 0..3 are the low-bit codebook formats by field (`low_bit.cuh`), `aux`
// their codebooks, and F 4 is Q6_K by field; F 5 is Q8_0 split, `aux` its
// fp16 scales `[n_rows][k / 32]`. `k % 256 == 0`, `n_rows % RPW == 0`.
#define NEMO_Q8 5
#define NEMO_GWARPS 4
#define NEMO_FEW 6  // rows of a narrow pass at most: `GEMV_MAX_ROWS`

template <int F>
__device__ __forceinline__ void nemo_codes(const unsigned char* __restrict__ w,
                                           const unsigned char* __restrict__ aux, int n_rows, int k,
                                           long long n, int g, int hh, unsigned (&c)[4], float& ds) {
    if (F == NEMO_Q8) {
        const uint4 v = *(const uint4*)(w + n * k + 32 * g + 16 * hh);
        c[0] = v.x;
        c[1] = v.y;
        c[2] = v.z;
        c[3] = v.w;
        ds = muse_h2f(((const unsigned short*)aux)[n * (k >> 5) + g]);
    } else if (F == LB_Q6K) {
        const LbRaw r = lb_load<LB_Q6K>(w, n_rows, k, n, g, hh);
        lb_q6_codes(r, c);
        ds = lb_q6_step(r, muse_h2f((unsigned short)r.d)) * 0.25f;
    } else {
        const LbRaw r = lb_load<F>(w, n_rows, k, n, g, hh);
        unsigned mult;
        lb_decode<F>(r, hh, aux, c, mult);
        const float unit = F == LB_IQ3S ? 1.0f : F == LB_IQ3XXS ? 0.25f : 0.125f;
        ds = muse_h2f(r.d) * ((float)mult * unit);
    }
}

// Sixteen int8 against three planes. The high plane's sum and the two lower
// planes' are each exact; the lower is rounded before they meet.
__device__ __forceinline__ float nemo_dot16(const unsigned (&c)[4], uint4 uh, uint4 um, uint4 ul) {
    const int h = muse_dp4a_ss(c[3], uh.w, muse_dp4a_ss(c[2], uh.z,
                  muse_dp4a_ss(c[1], uh.y, muse_dp4a_ss(c[0], uh.x, 0))));
    const int m = muse_dp4a_su(c[3], um.w, muse_dp4a_su(c[2], um.z,
                  muse_dp4a_su(c[1], um.y, muse_dp4a_su(c[0], um.x, 0))));
    const int l = muse_dp4a_su(c[3], ul.w, muse_dp4a_su(c[2], ul.z,
                  muse_dp4a_su(c[1], ul.y, muse_dp4a_su(c[0], ul.x, 0))));
    return __fmaf_rn(__int2float_rn(h), 65536.0f, __int2float_rn(m * 256 + l));
}

// `Y`, here and below, is as in `muse/gemv.cuh`.
template <int R, int RPW, class Y>
__device__ __forceinline__ void nemo_gemv_store(float (&acc)[RPW][R], Y y, int n_rows, int n0) {
#pragma unroll
    for (int a = 0; a < RPW; ++a)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[a][r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if ((threadIdx.x & 31) == 0) muse_out(y, r, n_rows, n0 + a, v);
        }
}

template <int F, int R, int RPW, class Y>
__device__ __forceinline__ void nemo_gemv(
    const unsigned char* __restrict__ w, const unsigned char* __restrict__ aux,
    const signed char* __restrict__ xh, const unsigned char* __restrict__ xm,
    const unsigned char* __restrict__ xl, const float* __restrict__ xd, Y y, int n_rows, int k,
    int block) {
    const int lane = threadIdx.x & 31;
    const int n0 = (block * NEMO_GWARPS + (threadIdx.x >> 5)) * RPW;
    if (n0 >= n_rows) return;
    const int nsb = k >> 8, nb = k >> 5;
    const int j = (lane & 15) >> 1, hh = lane & 1;
    float acc[RPW][R];
#pragma unroll
    for (int a = 0; a < RPW; ++a)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[a][r] = 0.0f;
    for (int sb = lane >> 4; sb < nsb; sb += 2) {
        const int g = sb * 8 + j;
        unsigned c[RPW][4];
        float ds[RPW];
#pragma unroll
        for (int a = 0; a < RPW; ++a) nemo_codes<F>(w, aux, n_rows, k, n0 + a, g, hh, c[a], ds[a]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const long long xo = (long long)r * k + g * 32 + 16 * hh;
            const uint4 uh = *(const uint4*)(xh + xo);
            const uint4 um = *(const uint4*)(xm + xo);
            const uint4 ul = *(const uint4*)(xl + xo);
            const float d8 = xd[r * nb + g];
#pragma unroll
            for (int a = 0; a < RPW; ++a)
                acc[a][r] = __fmaf_rn(nemo_dot16(c[a], uh, um, ul), ds[a] * d8, acc[a][r]);
        }
    }
    nemo_gemv_store(acc, y, n_rows, n0);
}

// One row, its activations staged a trip at a time in shared memory for the
// block's four warps, as `muse_gemv_iq4_staged_impl` does it and for its
// reason. A trip past an odd last superblock stages nothing for its half.
#define NEMO_XTRIP (3 * 512 + 16 * 4)  // bytes of a trip: planes, scales
#define NEMO_XLOADS (NEMO_XTRIP / 16)
template <int F, int RPW, class Y>
__device__ __forceinline__ void nemo_gemv_staged(
    unsigned char (*sx)[NEMO_XTRIP],
    const unsigned char* __restrict__ w, const unsigned char* __restrict__ aux,
    const signed char* __restrict__ xh, const unsigned char* __restrict__ xm,
    const unsigned char* __restrict__ xl, const float* __restrict__ xd, Y y, int n_rows, int k,
    int block) {
    const int tid = threadIdx.x, lane = tid & 31;
    const int n0 = (block * NEMO_GWARPS + (tid >> 5)) * RPW;
    const bool active = n0 < n_rows;
    const int nsb = k >> 8, trips = (nsb + 1) >> 1;
    const int j = (lane & 15) >> 1, hh = lane & 1;
    float acc[RPW][1];
#pragma unroll
    for (int a = 0; a < RPW; ++a) acc[a][0] = 0.0f;
    uint4 st;
    auto load = [&](int trip) {
        if (tid >= NEMO_XLOADS) return;
        const int plane = tid >> 5, at = trip * 512 + 16 * (tid & 31);
        if (plane < 3) {
            if (at >= k) return;
            st = *(const uint4*)((plane == 0 ? (const unsigned char*)xh : plane == 1 ? xm : xl) + at);
        } else if (trip * 512 + 128 * (tid & 31) < k) {
            st = *(const uint4*)(xd + trip * 16 + 4 * (tid & 31));
        }
    };
    load(0);
    if (tid < NEMO_XLOADS) ((uint4*)sx[0])[tid] = st;
    __syncthreads();
    for (int trip = 0; trip < trips; ++trip) {
        if (trip + 1 < trips) load(trip + 1);
        const int sb = 2 * trip + (lane >> 4);
        if (active && sb < nsb) {
            unsigned c[RPW][4];
            float ds[RPW];
#pragma unroll
            for (int a = 0; a < RPW; ++a)
                nemo_codes<F>(w, aux, n_rows, k, n0 + a, sb * 8 + j, hh, c[a], ds[a]);
            const unsigned char* xr = sx[trip & 1];
            const int gs = (lane >> 4) * 8 + j, xo = gs * 32 + 16 * hh;
            const uint4 uh = *(const uint4*)(xr + xo);
            const uint4 um = *(const uint4*)(xr + 512 + xo);
            const uint4 ul = *(const uint4*)(xr + 1024 + xo);
            const float d8 = ((const float*)(xr + 1536))[gs];
#pragma unroll
            for (int a = 0; a < RPW; ++a)
                acc[a][0] = __fmaf_rn(nemo_dot16(c[a], uh, um, ul), ds[a] * d8, acc[a][0]);
        }
        if (trip + 1 < trips && tid < NEMO_XLOADS) ((uint4*)sx[(trip + 1) & 1])[tid] = st;
        __syncthreads();
    }
    if (active) nemo_gemv_store(acc, y, n_rows, n0);
}

#define NEMO_GEMV_ARGS                                                                           \
    const unsigned char *w, const unsigned char *aux, const signed char *xh,                     \
        const unsigned char *xm, const unsigned char *xl, const float *xd, float *y, int n_rows, \
        int k
#define NEMO_GEMV_SET(NAME, F)                                                                   \
    extern "C" __global__ void __launch_bounds__(NEMO_GWARPS * 32) nemo_gemv_##NAME##_r1(        \
        NEMO_GEMV_ARGS) {                                                                        \
        __shared__ __align__(16) unsigned char sx[2][NEMO_XTRIP];                                \
        nemo_gemv_staged<F, 4>(sx, w, aux, xh, xm, xl, xd, y, n_rows, k, blockIdx.x);            \
    }                                                                                            \
    extern "C" __global__ void __launch_bounds__(NEMO_GWARPS * 32) nemo_gemv_##NAME##_r2(        \
        NEMO_GEMV_ARGS) {                                                                        \
        nemo_gemv<F, 2, 4>(w, aux, xh, xm, xl, xd, y, n_rows, k, blockIdx.x);                    \
    }                                                                                            \
    extern "C" __global__ void __launch_bounds__(NEMO_GWARPS * 32) nemo_gemv_##NAME##_r3(        \
        NEMO_GEMV_ARGS) {                                                                        \
        nemo_gemv<F, 3, 4>(w, aux, xh, xm, xl, xd, y, n_rows, k, blockIdx.x);                    \
    }                                                                                            \
    extern "C" __global__ void __launch_bounds__(NEMO_GWARPS * 32) nemo_gemv_##NAME##_r4(        \
        NEMO_GEMV_ARGS) {                                                                        \
        nemo_gemv<F, 4, 4>(w, aux, xh, xm, xl, xd, y, n_rows, k, blockIdx.x);                    \
    }
NEMO_GEMV_SET(iq2xxs, LB_IQ2XXS)
NEMO_GEMV_SET(iq2s, LB_IQ2S)
NEMO_GEMV_SET(iq3xxs, LB_IQ3XXS)
NEMO_GEMV_SET(iq3s, LB_IQ3S)
NEMO_GEMV_SET(q6k, LB_Q6K)
NEMO_GEMV_SET(q8, NEMO_Q8)

// Rows `row0 ..` of a matrix `[n_rows][k]` as binary16, `[..][k]`, for a
// library GEMM to contract: a code times its step is exact in fp32, and is
// rounded once, as `hgemm` rounds it (which leaves a format's power of two
// to its sums). A thread sixteen adjacent weights of the `count` sixteens.
// grid: (ceil(count / 256)).
template <int F>
__device__ __forceinline__ void nemo_half(const unsigned char* __restrict__ w,
                                          const unsigned char* __restrict__ aux,
                                          unsigned short* __restrict__ out, long long row0,
                                          long long count, int n_rows, int k) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    const int per = k >> 4, at = (int)(i % per);
    unsigned c[4];
    float step;
    nemo_codes<F>(w, aux, n_rows, k, row0 + i / per, at >> 1, at & 1, c, step);
    unsigned h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned v = c[j >> 1] >> (16 * (j & 1));
        const unsigned lo = muse_f2h((float)(signed char)v * step);
        h[j] = lo | (unsigned)muse_f2h((float)(signed char)(v >> 8) * step) << 16;
    }
    uint4* o = (uint4*)(out + 16 * i);
    o[0] = make_uint4(h[0], h[1], h[2], h[3]);
    o[1] = make_uint4(h[4], h[5], h[6], h[7]);
}
#define NEMO_HALF(NAME, F)                                                                    \
    extern "C" __global__ void __launch_bounds__(256) nemo_half_##NAME(                       \
        const unsigned char* w, const unsigned char* aux, unsigned short* out,                \
        long long row0, long long count, int n_rows, int k) {                                 \
        nemo_half<F>(w, aux, out, row0, count, n_rows, k);                                    \
    }
NEMO_HALF(iq2xxs, LB_IQ2XXS)
NEMO_HALF(iq2s, LB_IQ2S)
NEMO_HALF(iq3xxs, LB_IQ3XXS)
NEMO_HALF(iq3s, LB_IQ3S)
NEMO_HALF(q6k, LB_Q6K)
NEMO_HALF(q8, NEMO_Q8)

// y[r][n] = sum_k x[r][k] * w[n][k] in fp32 for a float matrix: bf16 (BF) or
// fp32. A warp an output row, a lane every thirty-second four adjacent
// weights, for `R` rows of activations from `row` on. `k % 128 == 0`.
// grid: (ceil(n_rows / 8), rows); block: eight warps.
template <bool BF, int R, class Y>
__device__ __forceinline__ void nemo_float_row(const void* __restrict__ w,
                                               const float* __restrict__ x, Y y, int n_rows, int k,
                                               int row, int n) {
    const int lane = threadIdx.x & 31;
    const float* xr = x + (long long)row * k;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int e = 4 * lane; e < k; e += 128) {
        float4 a[R], b;
#pragma unroll
        for (int r = 0; r < R; ++r) a[r] = *(const float4*)(xr + (long long)r * k + e);
        if (BF) {
            const uint2 v = *(const uint2*)((const unsigned short*)w + (long long)n * k + e);
            b.x = __uint_as_float(v.x << 16);
            b.y = __uint_as_float(v.x & 0xffff0000u);
            b.z = __uint_as_float(v.y << 16);
            b.w = __uint_as_float(v.y & 0xffff0000u);
        } else {
            b = *(const float4*)((const float*)w + (long long)n * k + e);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = __fmaf_rn(a[r].x, b.x, acc[r]);
            acc[r] = __fmaf_rn(a[r].y, b.y, acc[r]);
            acc[r] = __fmaf_rn(a[r].z, b.z, acc[r]);
            acc[r] = __fmaf_rn(a[r].w, b.w, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffff, acc[r], o);
        if (lane == 0) muse_out(y, row + r, n_rows, n, acc[r]);
    }
}
template <bool BF>
__device__ __forceinline__ void nemo_float_gemv(const void* w, const float* x, float* y,
                                                int n_rows, int k) {
    const int n = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (n < n_rows) nemo_float_row<BF, 1>(w, x, y, n_rows, k, blockIdx.y, n);
}
extern "C" __global__ void __launch_bounds__(256) nemo_gemv_bf16(const void* w, const float* x,
                                                                 float* y, int n_rows, int k) {
    nemo_float_gemv<true>(w, x, y, n_rows, k);
}
extern "C" __global__ void __launch_bounds__(256) nemo_gemv_f32(const void* w, const float* x,
                                                                float* y, int n_rows, int k) {
    nemo_float_gemv<false>(w, x, y, n_rows, k);
}

// `count` bf16 values, which are fp32's upper halves, as fp32: a multiple of
// four of them, which a thread takes.
extern "C" __global__ void nemo_widen(const unsigned short* __restrict__ w,
                                      float* __restrict__ out, long long count) {
    const long long i = 4 * ((long long)blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    const uint2 v = *(const uint2*)(w + i);
    *(uint4*)(out + i) = make_uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u);
}
