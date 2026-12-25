// Activations as 22-bit integers in three byte planes, and what meets
// them. Shared by `muse` and `nemo` (both concatenate it into their source).

// A Q4_K superblock of 256 weights.
#define Q4K_BYTES 144

__device__ __forceinline__ unsigned short muse_f2h(float x) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float muse_h2f(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

// Where a producer leaves the GEMV's activations (`gemv.cuh`): 22-bit
// integers in three byte planes — a signed high byte of six bits and two
// unsigned bytes under it — and each block of 32's scale and scaled sum.
// Called by all 32 lanes of a warp, lane `l` holding element `at` of a
// `[rows][k]` matrix with `at % 32 == l` and `k` a multiple of 32, so a
// warp is a block. An activation is rounded at 2^-21 of its block's
// largest.
__device__ __forceinline__ void muse_q22_put(signed char* __restrict__ hi,
                                             unsigned char* __restrict__ mid,
                                             unsigned char* __restrict__ lo,
                                             float* __restrict__ d, float* __restrict__ fsum,
                                             long long at, float v) {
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
    if ((threadIdx.x & 31) == 0) {
        d[at >> 5] = dd;
        fsum[at >> 5] = dd * (float)s;
    }
}

// A producer's planes, null `q_hi` for none; and its store of element `at`.
// Every lane of a warp reaches the store or none does. Only producers of
// many blocks a row write them: see `muse_post`.
#define MUSE_Q22_PARAMS                                                                        \
    signed char *__restrict__ q_hi, unsigned char *__restrict__ q_mid,                         \
        unsigned char *__restrict__ q_lo, float *__restrict__ q_d, float *__restrict__ q_sum
#define MUSE_Q22_PUT(at, v)                                                                     \
    if (q_hi) muse_q22_put(q_hi, q_mid, q_lo, q_d, q_sum, (at), (v))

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
