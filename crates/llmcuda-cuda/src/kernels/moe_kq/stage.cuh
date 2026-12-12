extern __shared__ __align__(16) unsigned char kq_shared[];

#define KQ_WARPS  8
#define KQ_N      8
#define KQ_ROWS   (KQ_WARPS * KQ_N)
#define KQ_KC     128
// 144 bytes is 36 words, and 36 mod 32 is 4: the eight rows a fragment load
// or a staging store touches start four banks apart and tile the 32 banks
// once. See `MOE_MMA_ASTRIDE` in `kernels::moe` for the measurement.
#define KQ_STRIDE 144
// A staged row's record: fp32 `d`, fp32 `dmin`, eight int8 multipliers (one
// per 16 elements of the chunk), four int8 minimum multipliers (one per 32).
#define KQ_REC    20

// Format codes: the template argument of everything below.
#define KQ_Q4K   0
#define KQ_Q5K   1
#define KQ_Q6K   2
#define KQ_IQ4XS 3

__device__ __forceinline__ float kq_half(unsigned short bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

// Four `kvalues_iq4nl` entries for the four indices in the low nibbles of
// `n`'s bytes. The table rides in two 64-bit constants, a byte an entry:
//   -127 -104 -83 -65 -49 -35 -22 -10 | 1 13 25 38 53 69 89 113
__device__ __forceinline__ unsigned int kq_iq4_lookup4(unsigned int n) {
    const unsigned long long LO = 0xF6EADDCFBFAD9881ull;
    const unsigned long long HI = 0x7159453526190D01ull;
    unsigned int r = 0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        unsigned int idx = (n >> (8 * t)) & 15u;
        unsigned int k = (unsigned int)(((idx & 8u) ? HI : LO) >> (8 * (idx & 7u))) & 0xFFu;
        r |= k << (8 * t);
    }
    return r;
}

// `get_scale_min_k4` (`ggml-quants.c`): sub-block `j`'s 6-bit scale and
// minimum out of the twelve packed bytes at `s`.
__device__ __forceinline__ void kq_scale_min(
    const unsigned char* __restrict__ s, int j, int* sc, int* mn
) {
    if (j < 4) {
        *sc = s[j] & 63;
        *mn = s[j + 4] & 63;
    } else {
        *sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        *mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// Decode the 32 elements starting `c` sub-blocks into the chunk at element
// `idx` of `w` — a multiple of 128 — to int8 at `dst`, and write this
// sub-block's share of the row record at `rec`.
//
// A row past the matrix stages a zero `d` and `dmin` and nothing else: every
// product it feeds is multiplied by one of them.
template<int F>
__device__ __forceinline__ void kq_stage(
    const unsigned char* __restrict__ w, long long idx, int c, int live,
    unsigned char* dst, unsigned char* rec
) {
    if (!live) {
        if (c == 0) {
            *(float*)rec = 0.0f;
            *(float*)(rec + 4) = 0.0f;
        }
        return;
    }
    long long sb = idx >> 8;
    int half = (int)((idx & 255) >> 7);
    int j = half * 4 + c;
    uint4 lo, hi;

    if constexpr (F == KQ_Q4K || F == KQ_Q5K) {
        // d, dmin, twelve bytes of scales, [Q5_K: 32 bytes of high bits,]
        // 128 bytes of nibbles: byte `l` of pair `j / 2` holds element `l`
        // of sub-block `j` in the nibble `j & 1` selects.
        const unsigned char* p = w + sb * (F == KQ_Q4K ? 144 : 176);
        const uint4* qs = (const uint4*)(p + (F == KQ_Q4K ? 16 : 48) + (j >> 1) * 32);
        lo = qs[0];
        hi = qs[1];
        int sh = (j & 1) * 4;
        lo.x = (lo.x >> sh) & 0x0F0F0F0Fu; lo.y = (lo.y >> sh) & 0x0F0F0F0Fu;
        lo.z = (lo.z >> sh) & 0x0F0F0F0Fu; lo.w = (lo.w >> sh) & 0x0F0F0F0Fu;
        hi.x = (hi.x >> sh) & 0x0F0F0F0Fu; hi.y = (hi.y >> sh) & 0x0F0F0F0Fu;
        hi.z = (hi.z >> sh) & 0x0F0F0F0Fu; hi.w = (hi.w >> sh) & 0x0F0F0F0Fu;
        if constexpr (F == KQ_Q5K) {
            // Bit `j` of high byte `l` is element `l`'s fifth bit.
            const uint4* qh = (const uint4*)(p + 16);
            uint4 h0 = qh[0];
            uint4 h1 = qh[1];
            lo.x |= ((h0.x >> j) & 0x01010101u) << 4; lo.y |= ((h0.y >> j) & 0x01010101u) << 4;
            lo.z |= ((h0.z >> j) & 0x01010101u) << 4; lo.w |= ((h0.w >> j) & 0x01010101u) << 4;
            hi.x |= ((h1.x >> j) & 0x01010101u) << 4; hi.y |= ((h1.y >> j) & 0x01010101u) << 4;
            hi.z |= ((h1.z >> j) & 0x01010101u) << 4; hi.w |= ((h1.w >> j) & 0x01010101u) << 4;
        }
        int sc, mn;
        kq_scale_min(p + 4, j, &sc, &mn);
        rec[8 + 2 * c] = (unsigned char)sc;
        rec[9 + 2 * c] = (unsigned char)sc;
        rec[16 + c] = (unsigned char)mn;
        if (c == 0) {
            *(float*)rec = kq_half(*(const unsigned short*)p);
            *(float*)(rec + 4) = kq_half(*(const unsigned short*)(p + 2));
        }
    } else if constexpr (F == KQ_Q6K) {
        // The device layout (`moe::to_device_layout`): 224 bytes a
        // superblock, the 210 the file has and padding. 128 bytes of low
        // nibbles, 64 of high bit-pairs, sixteen int8 scales, `d`.
        const unsigned char* p = w + sb * 224;
        const uint4* ql = (const uint4*)(p + half * 64 + (c & 1) * 32);
        const uint4* qh = (const uint4*)(p + 128 + half * 32);
        lo = ql[0];
        hi = ql[1];
        uint4 h0 = qh[0];
        uint4 h1 = qh[1];
        int sh = (c >> 1) * 4;
        int hs = 2 * c;
        #define KQ_Q6(v, h) { \
            unsigned int t = (((v >> sh) & 0x0F0F0F0Fu) | (((h >> hs) & 0x03030303u) << 4)) \
                ^ 0x20202020u; \
            unsigned int s = t & 0x20202020u; \
            v = t | (s << 1) | (s << 2); }
        KQ_Q6(lo.x, h0.x) KQ_Q6(lo.y, h0.y) KQ_Q6(lo.z, h0.z) KQ_Q6(lo.w, h0.w)
        KQ_Q6(hi.x, h1.x) KQ_Q6(hi.y, h1.y) KQ_Q6(hi.z, h1.z) KQ_Q6(hi.w, h1.w)
        #undef KQ_Q6
        rec[8 + 2 * c] = p[192 + half * 8 + 2 * c];
        rec[9 + 2 * c] = p[192 + half * 8 + 2 * c + 1];
        rec[16 + c] = 0;
        if (c == 0) {
            *(float*)rec = kq_half(*(const unsigned short*)(p + 208));
            *(float*)(rec + 4) = 0.0f;
        }
    } else {
        // IQ4_XS: `d`, sixteen bits of scale high pairs, four bytes of scale
        // low nibbles, then sixteen index bytes a sub-block: byte `k` holds
        // elements `k` and `k + 16`. 136 bytes a superblock, so the indices
        // are 8-byte aligned and no wider.
        const unsigned char* p = w + sb * 136;
        const unsigned long long* qs = (const unsigned long long*)(p + 8 + j * 16);
        unsigned long long q0 = qs[0];
        unsigned long long q1 = qs[1];
        unsigned int a = (unsigned int)q0, b = (unsigned int)(q0 >> 32);
        unsigned int e = (unsigned int)q1, f = (unsigned int)(q1 >> 32);
        lo.x = kq_iq4_lookup4(a & 0x0F0F0F0Fu);
        lo.y = kq_iq4_lookup4(b & 0x0F0F0F0Fu);
        lo.z = kq_iq4_lookup4(e & 0x0F0F0F0Fu);
        lo.w = kq_iq4_lookup4(f & 0x0F0F0F0Fu);
        hi.x = kq_iq4_lookup4((a >> 4) & 0x0F0F0F0Fu);
        hi.y = kq_iq4_lookup4((b >> 4) & 0x0F0F0F0Fu);
        hi.z = kq_iq4_lookup4((e >> 4) & 0x0F0F0F0Fu);
        hi.w = kq_iq4_lookup4((f >> 4) & 0x0F0F0F0Fu);
        unsigned int scales_h = *(const unsigned short*)(p + 2);
        int ls = (int)((p[4 + (j >> 1)] >> (4 * (j & 1))) & 0xFu)
               | (int)(((scales_h >> (2 * j)) & 3u) << 4);
        rec[8 + 2 * c] = (unsigned char)(ls - 32);
        rec[9 + 2 * c] = (unsigned char)(ls - 32);
        rec[16 + c] = 0;
        if (c == 0) {
            *(float*)rec = kq_half(*(const unsigned short*)p);
            *(float*)(rec + 4) = 0.0f;
        }
    }
    *(uint4*)dst = lo;
    *(uint4*)(dst + 16) = hi;
}

// Stage `M` activation rows of this chunk: int8 words, one scale and one
// scaled sum per 32 elements. `rows[m] < 0` is a padding slot and stages
// zeros, which makes its every product zero.
template<int M>
__device__ __forceinline__ void kq_stage_activations(
    const signed char* __restrict__ q, const float* __restrict__ scale,
    const float* __restrict__ sum, const int* rows, int width, int kc,
    signed char* sa, float* sas, float* sxs, int tid, int threads
) {
    int kblocks = width >> 5;
    for (int idx = tid; idx < M * (KQ_KC / 4); idx += threads) {
        int m  = idx / (KQ_KC / 4);
        int k4 = (idx % (KQ_KC / 4)) * 4;
        long long row = rows[m];
        unsigned int v = row >= 0
            ? *(const unsigned int*)(q + row * width + kc + k4)
            : 0u;
        *(unsigned int*)(sa + m * KQ_STRIDE + k4) = v;
    }
    for (int idx = tid; idx < M * (KQ_KC / 32); idx += threads) {
        int m  = idx / (KQ_KC / 32);
        int kb = idx % (KQ_KC / 32);
        long long row = rows[m];
        long long at = row * kblocks + (kc >> 5) + kb;
        sas[idx] = row >= 0 ? scale[at] : 0.0f;
        sxs[idx] = row >= 0 ? sum[at] : 0.0f;
    }
}

// One staged chunk of one matrix into this lane's accumulators.
//
// The two sub-blocks of 16 that share an activation scale accumulate in
// int32 — exact: at most `2 * 16 * 127 * 127 * 32` — and convert once. Q6_K
// has a multiplier per 16, so it multiplies each half's products before
// they meet; the others have one per 32 and multiply the scale instead.
template<int F, int MF>
__device__ __forceinline__ void kq_contract(
    const unsigned char* sw, const unsigned char* rec, const signed char* sa,
    const float* sas, const float* sxs, int nload, int arow, int quad, int ccol,
    float acc[][2]
) {
    const unsigned char* r0 = rec + ccol * KQ_REC;
    const unsigned char* r1 = r0 + KQ_REC;
    float d0 = *(const float*)r0;
    float d1 = *(const float*)r1;
    #pragma unroll
    for (int kk = 0; kk < KQ_KC; kk += 32) {
        int b = kk >> 5;
        unsigned int w0 = *(const unsigned int*)(sw + nload * KQ_STRIDE + kk + quad);
        unsigned int w1 = *(const unsigned int*)(sw + nload * KQ_STRIDE + kk + 16 + quad);
        int ca0 = (signed char)r0[8 + 2 * b];
        int ca1 = (signed char)r1[8 + 2 * b];
        int cb0 = (signed char)r0[9 + 2 * b];
        int cb1 = (signed char)r1[9 + 2 * b];
        float f0, f1;
        if constexpr (F == KQ_Q6K) {
            f0 = d0;
            f1 = d1;
        } else {
            f0 = d0 * (float)ca0;
            f1 = d1 * (float)ca1;
        }
        float o0 = 0.0f, o1 = 0.0f;
        if constexpr (F == KQ_Q4K || F == KQ_Q5K) {
            o0 = -(*(const float*)(r0 + 4)) * (float)(signed char)r0[16 + b];
            o1 = -(*(const float*)(r1 + 4)) * (float)(signed char)r1[16 + b];
        }
        #pragma unroll
        for (int mf = 0; mf < MF; ++mf) {
            int m = mf * 8 + arow;
            float dx = sas[m * (KQ_KC / 32) + b];
            unsigned int a0 = *(const unsigned int*)(sa + m * KQ_STRIDE + kk + quad);
            unsigned int a1 = *(const unsigned int*)(sa + m * KQ_STRIDE + kk + 16 + quad);
            int s0 = 0, s1 = 0;
            if constexpr (F == KQ_Q6K) {
                int t0 = 0, t1 = 0;
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(s0), "+r"(s1) : "r"(a0), "r"(w0));
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(t0), "+r"(t1) : "r"(a1), "r"(w1));
                s0 = s0 * ca0 + t0 * cb0;
                s1 = s1 * ca1 + t1 * cb1;
            } else {
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(s0), "+r"(s1) : "r"(a0), "r"(w0));
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(s0), "+r"(s1) : "r"(a1), "r"(w1));
            }
            acc[mf][0] += (float)s0 * (dx * f0);
            acc[mf][1] += (float)s1 * (dx * f1);
            if constexpr (F == KQ_Q4K || F == KQ_Q5K) {
                float sx = sxs[m * (KQ_KC / 32) + b];
                acc[mf][0] += o0 * sx;
                acc[mf][1] += o1 * sx;
            }
        }
    }
}

