// -------------------------------------------------------------------------
// Weights as binary16, a register a step of `mma`.
// -------------------------------------------------------------------------

#define ML_WSCALE 64.0f

// Where activation `n` stands in a row of them. Step `s` of a superblock's
// 32 steps of `mma` takes pair `s` of each of its quarters: eights go a
// quarter at a time, and an eight as elements 0 2, 1 3, 4 6, 5 7, which are
// a word's bytes under two masks and have their signs under one.
__device__ __forceinline__ int ml_position(int n) {
    return (n & ~255) | ((n & 0x38) << 2) | ((n >> 3) & 0x18) | (n & 4) | ((n & 1) << 1) | ((n >> 1) & 1);
}
// The activation at position `p`.
__device__ __forceinline__ int ml_element(int p) {
    return (p & ~255) | ((p >> 2) & 0x38) | ((p & 0x18) << 3) | (p & 4) | ((p & 1) << 1) | ((p >> 1) & 1);
}

__device__ __forceinline__ unsigned ml_fma2(unsigned a, unsigned b, unsigned c) {
    unsigned v;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c));
    return v;
}
__device__ __forceinline__ unsigned ml_mul2(unsigned a, unsigned b) {
    unsigned v;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(v) : "r"(a), "r"(b));
    return v;
}

// Four bytes as `1024 + byte` in binary16, elements 0 and 2 and then 1 and
// 3. `k` is `ML_K1024` in a register.
#define ML_K1024 0x64006400u
__device__ __forceinline__ void ml_widen(unsigned g, unsigned k, unsigned& lo, unsigned& hi) {
    lo = (g & 0x00FF00FFu) | k;
    asm("prmt.b32 %0, %1, %2, 0x5351;" : "=r"(hi) : "r"(g), "r"(k));
}

// One row's quarter as a thread goes through it. `unit` is `d` times the
// format's fraction and ML_WSCALE, and -1024 of that, both exact for a `d`
// under one; the rest is the current sub-block's: its sign word, its step,
// and -1024 steps or Q4_K's minimum.
struct MlSide {
    MlRec w;
    uint2 unit;
    unsigned signs, s2, c2;
};

// The next superblock's, or half of one.
template<int F>
__device__ __forceinline__ void ml_enter(MlSide& t, MlRec w) {
    ml_settle<F>(w);
    t.w = w;
    if constexpr (ml_coded(F)) {
        constexpr float UNIT = ML_WSCALE * (F == ML_IQ2XXS || F == ML_IQ2S ? 0.125f : F == ML_IQ3XXS ? 0.25f : 1.0f);
        t.unit = make_uint2(kq_pack_f16x2(t.w.d * UNIT, t.w.d * UNIT),
                            kq_pack_f16x2(t.w.d * (-1024.0f * UNIT), t.w.d * (-1024.0f * UNIT)));
    }
}

// The signs of pair `n` of eight `m` of a sub-block, as binary16 has them.
template<int F>
__device__ __forceinline__ unsigned ml_sign2(unsigned signs, int m, int n) {
    if constexpr (ml_iq2(F)) {
        // The eight's even elements' signs, or its odd ones', at the tops of
        // four bytes; and two of those at the tops of two halves.
        unsigned v = signs << ((n & 1 ? 3 : 7) - m);
        v = __byte_perm(v, 0, n < 2 ? 0x1000 : 0x3020);
        return v & 0x80008000u;
    } else {
        return (signs << (2 * m + (n >> 1) + (n & 1 ? 0 : 8))) & 0x80008000u;
    }
}

// `ml_stage` for MXFP4. Its magnitudes have no more bits than binary16 keeps
// in its upper byte, and its scales are powers of two: so the table that
// `prmt` looks a nibble up in has the scaled weights themselves, and is made
// once a sub-block. One whose weights are all under 6e-6 is taken for zeros.
__device__ __forceinline__ void ml_stage_mx(MlSide& t, int i, int m, unsigned b[4]) {
    if (m == 0) {
        // As in `ml_steps`; ML_WSCALE is 2^6.
        const int e = (t.w.scales >> (8 * i)) & 255;
        const unsigned up = (unsigned)(e - 121);
        t.s2 = e < 108 ? 0u : 0x3E3C3800u + up * 0x04040400u;
        t.c2 = e < 108 ? 0u : 0x46444240u + up * 0x04040404u;
    }
    const unsigned odd = t.w.c[m], even = odd << 4, x = odd & 0x77777777u;
    const unsigned g[2] = {__byte_perm(t.s2, t.c2, x), __byte_perm(t.s2, t.c2, x >> 16)};
    // Two bytes to the tops of two halves, and the signs of their nibbles,
    // which are the tops of bytes in one of the words.
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const unsigned at = n == 0 ? 0x1404u : 0x3424u;
        b[2 * n] = __byte_perm(g[n], 0, 0x2404u) | (__byte_perm(even, 0, at) & 0x80008000u);
        b[2 * n + 1] = __byte_perm(g[n], 0, 0x3414u) | (__byte_perm(odd, 0, at) & 0x80008000u);
    }
}

// Eight `c` of quarter `q`, times ML_WSCALE, a register a step of `mma`.
// Every product is rounded once: a byte under 0x64 is `1024 + byte`, and
// -1024 steps are exact. By `HALVES` `t` has the eight's sub-block alone.
template<int F, bool HALVES>
__device__ __forceinline__ void ml_stage(
    MlSide& t, int q, int c, const unsigned char* book, unsigned k, unsigned b[4]
) {
    const int i = c >> 2, m = c & 3;
    if constexpr (HALVES && F == ML_MXFP4) return ml_stage_mx(t, i, m, b);
    unsigned g[2];
    if constexpr (HALVES) ml_codes<F>(t.w.c[m], m < 2 ? t.w.h.x : t.w.h.y, m, g);
    else ml_values<F>(t.w, i, m, book, g);
    if constexpr (ml_coded(F)) {
        if (m == 0) t.signs = ml_signs<F>(t.w, i);
        if (m == 0 || (F == ML_IQ2S && m == 2)) {
            unsigned x = ml_scale2<F>(t.w, i, m >> 1) | 1u;
            asm("prmt.b32 %0, %1, %2, 0x5050;" : "=r"(x) : "r"(x), "r"(k));
            t.s2 = ml_fma2(x, t.unit.x, t.unit.y);
            t.c2 = ml_mul2(t.s2, 0xE400E400u);
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            unsigned lo, hi;
            ml_widen(g[n], k, lo, hi);
            b[2 * n] = ml_fma2(lo, t.s2, t.c2) ^ ml_sign2<F>(t.signs, m, 2 * n);
            b[2 * n + 1] = ml_fma2(hi, t.s2, t.c2) ^ ml_sign2<F>(t.signs, m, 2 * n + 1);
        }
    } else {
        if (m == 0 || (F == ML_Q6K && m == 2)) {
            float step[2], low;
            ml_steps<F>(t.w, i, 2 * q + i, ML_WSCALE, step, low);
            t.s2 = kq_pack_f16x2(step[m >> 1], step[m >> 1]);
            t.c2 = F == ML_Q4K ? kq_pack_f16x2(-low, -low) : 0u;
        }
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const unsigned v = __byte_perm(g[n], 0, 0x3120);
            if constexpr (F == ML_Q4K) kq_dequant4_affine(v, t.s2, t.c2, b[2 * n], b[2 * n + 1]);
            else kq_dequant4_s8(v, t.s2, b[2 * n], b[2 * n + 1]);
        }
    }
}
