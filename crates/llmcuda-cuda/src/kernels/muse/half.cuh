// ---- Q4_K to binary16, for the library GEMM ----------------------------
//
// A thread a 32-element sub-block of a row: the scale and the offset in
// fp32 rounded once to fp16 each, then `q * d + m` as one fp16 fma — the
// instructions `hgemm` stages a Q4_K tile with (`hg_dequant4_affine`), so
// a weight is the same fp16 value through either path.

__device__ __forceinline__ void muse_q4_affine4(
    unsigned q, unsigned d2, unsigned m2, unsigned& lo, unsigned& hi
) {
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(q), "r"(0x64646464u), "r"(0x5150u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(q), "r"(0x64646464u), "r"(0x5352u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64006400u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64006400u));
    asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(lo) : "r"(d2), "r"(m2));
    asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(hi) : "r"(d2), "r"(m2));
}

extern "C" __global__ void __launch_bounds__(256) muse_q4k_half(
    const unsigned char* __restrict__ w,
    unsigned short* __restrict__ out,
    long long row0,
    long long subblocks,
    int k
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= subblocks) return;
    const int per_row = k >> 5;
    const long long n = i / per_row;
    const int kb = (int)(i - n * per_row);
    const int sb = kb >> 3, js = kb & 7, g = js >> 1;
    const unsigned char* p = w + ((row0 + n) * (k >> 8) + sb) * 144;
    const uint4 hdr = *(const uint4*)p;
    unsigned sc, mn;
    if (js < 4) {
        const int sh8 = js * 8;
        sc = (hdr.y >> sh8) & 63u;
        mn = (hdr.z >> sh8) & 63u;
    } else {
        const int sh8 = (js - 4) * 8;
        const unsigned q8 = (hdr.w >> sh8) & 0xFFu;
        const unsigned q0 = (hdr.y >> sh8) & 0xFFu;
        const unsigned q4 = (hdr.z >> sh8) & 0xFFu;
        sc = (q8 & 0x0Fu) | ((q0 >> 6) << 4);
        mn = (q8 >> 4) | ((q4 >> 6) << 4);
    }
    const float d1 = muse_h2f((unsigned short)(hdr.x & 0xFFFFu)) * (float)sc;
    const float m1 = -muse_h2f((unsigned short)(hdr.x >> 16)) * (float)mn;
    unsigned short sh_d, sh_m;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh_d) : "f"(d1));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh_m) : "f"(m1));
    const unsigned d2 = (unsigned)sh_d | ((unsigned)sh_d << 16);
    const unsigned m2 = (unsigned)sh_m | ((unsigned)sh_m << 16);
    const int sh = (js & 1) * 4;
    const uint4* qs = (const uint4*)(p + 16 + g * 32);
    uint4* o = (uint4*)(out + n * k + kb * 32);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint4 v = qs[h];
        uint4 a, b;
        muse_q4_affine4((v.x >> sh) & 0x0F0F0F0Fu, d2, m2, a.x, a.y);
        muse_q4_affine4((v.y >> sh) & 0x0F0F0F0Fu, d2, m2, a.z, a.w);
        muse_q4_affine4((v.z >> sh) & 0x0F0F0F0Fu, d2, m2, b.x, b.y);
        muse_q4_affine4((v.w >> sh) & 0x0F0F0F0Fu, d2, m2, b.z, b.w);
        o[2 * h] = a;
        o[2 * h + 1] = b;
    }
}
