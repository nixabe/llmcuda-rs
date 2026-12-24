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

// A format's codebook in a block's shared memory, the device's bytes.
__host__ __device__ constexpr int ml_book_bytes(int f) {
    return f == ML_IQ2XXS ? 2048 : f == ML_IQ2S ? 8192 : f == ML_IQ3XXS ? 1024 : f == ML_IQ3S ? 2048 : 0;
}
__host__ __device__ constexpr int ml_shared_book(int a, int b) {
    return ml_book_bytes(a) + ml_book_bytes(b) == 0 ? 16
         : ml_book_bytes(a) + (a == b ? 0 : ml_book_bytes(b));
}
template<int F>
__device__ __forceinline__ void ml_fill_book(const unsigned char* __restrict__ cb, unsigned char* book) {
    for (int at = 16 * threadIdx.x; at < ml_book_bytes(F); at += 16 * blockDim.x)
        *(uint4*)(book + at) = kq_ldg16(cb + ml_book(F) + at);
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

// The next superblock's.
template<int F>
__device__ __forceinline__ void ml_enter(MlSide& t, const MlRec& w) {
    t.w = w;
    if constexpr (ml_coded(F)) {
        constexpr float UNIT = ML_WSCALE * (F == ML_IQ2XXS || F == ML_IQ2S ? 0.125f : F == ML_IQ3XXS ? 0.25f : 1.0f);
        t.unit = make_uint2(kq_pack_f16x2(t.w.d * UNIT, t.w.d * UNIT),
                            kq_pack_f16x2(t.w.d * (-1024.0f * UNIT), t.w.d * (-1024.0f * UNIT)));
    }
}

// Eight `c` of quarter `q`, times ML_WSCALE, a register a step of `mma`.
// Every product is rounded once: a byte under 0x64 is `1024 + byte`, and
// -1024 steps are exact.
template<int F>
__device__ __forceinline__ void ml_stage(
    MlSide& t, int q, int c, const unsigned char* book, unsigned k, unsigned b[4]
) {
    const int i = c >> 2, m = c & 3;
    unsigned g[2];
    ml_values<F>(t.w, i, m, book, g);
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
            b[2 * n] = ml_fma2(lo, t.s2, t.c2) ^ ((t.signs << (2 * m + n + 8)) & 0x80008000u);
            b[2 * n + 1] = ml_fma2(hi, t.s2, t.c2) ^ ((t.signs << (2 * m + n)) & 0x80008000u);
        }
    } else {
        if (m == 0) {
            float step[2], low;
            ml_steps<F>(t.w, i, 2 * q + i, ML_WSCALE, step, low);
            t.s2 = kq_pack_f16x2(step[0], step[0]);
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
