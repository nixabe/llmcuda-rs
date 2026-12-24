// -------------------------------------------------------------------------
// A sub-block of 32 weights, out of a stack's planes.
// -------------------------------------------------------------------------
//
// `StackLayout` (`format.rs`) has what each plane holds. A weight of every
// IQ format is `d * step * q` with `q` a signed codebook value, and of Q4_K
// `d * step * q - dmin * m`; `step` is the sub-block's but in IQ2_S, which
// has one a half.

// Bytes a superblock has in plane `i`. Mirrors `LowFormat::planes`.
__host__ __device__ constexpr int ml_plane(int f, int i) {
    return f == ML_IQ2XXS ? (i == 0 ? 64 : i == 1 ? 2 : 0)
         : f == ML_IQ2S   ? (i == 0 ? 64 : i == 1 ? 16 : i == 2 ? 2 : 0)
         : f == ML_IQ3XXS ? (i == 0 ? 64 : i == 1 ? 32 : i == 2 ? 2 : 0)
         : f == ML_IQ3S   ? (i == 0 ? 64 : i == 1 ? 32 : i == 2 ? 8 : i == 3 ? 4 : 2)
         : f == ML_IQ4XS  ? (i == 0 ? 128 : i == 1 ? 8 : 0)
         :                  (i == 0 ? 128 : i == 1 ? 16 : 0);
}
__host__ __device__ constexpr int ml_superblock(int f) {
    return ml_plane(f, 0) + ml_plane(f, 1) + ml_plane(f, 2) + ml_plane(f, 3) + ml_plane(f, 4);
}

// One output row of one expert's matrix: where its superblocks start in
// each plane.
struct MlRow { const unsigned char* p[5]; };

// Row `r` of expert `e` in a stack of `ROWS` by `COLS` experts.
template<int F, int ROWS, int COLS>
__device__ __forceinline__ MlRow ml_row(const unsigned char* __restrict__ stack, int e, int r) {
    constexpr int SBS = COLS / 256;
    const unsigned char* x = stack + (long long)e * ((long long)ROWS * SBS * ml_superblock(F));
    MlRow row;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        row.p[i] = x + r * (SBS * ml_plane(F, i));
        x += ROWS * SBS * ml_plane(F, i);
    }
    return row;
}

// A sub-block as loaded: index words, sign word, high index bits, and what
// its two halves multiply by. `dmin * m` for Q4_K.
struct MlUnit {
    unsigned q[4];
    unsigned s, h;
    float step[2];
    float low;
};

// Sub-block `u` of a row.
template<int F>
__device__ __forceinline__ MlUnit ml_load(const MlRow& row, int u) {
    MlUnit w;
    const int sb = u >> 3, j = u & 7;
    if constexpr (F == ML_IQ2XXS) {
        // Four index bytes; four times seven sign bits, and the scale.
        const uint2 v = ((const uint2*)row.p[0])[u];
        w.q[0] = v.x;
        w.s = v.y;
        const float d = ml_half(((const unsigned short*)row.p[1])[sb]);
        w.step[0] = w.step[1] = d * 0.125f * kq_small((v.y >> 27) | 1u);
    } else if constexpr (F == ML_IQ2S) {
        const uint2 v = ((const uint2*)row.p[0])[u];
        const unsigned hs = ((const unsigned short*)row.p[1])[u];
        const float d = ml_half(((const unsigned short*)row.p[2])[sb]) * 0.125f;
        w.q[0] = v.x;
        w.s = v.y;
        w.h = hs & 255u;
        w.step[0] = d * kq_small(((hs >> 7) & 30u) | 1u);
        w.step[1] = d * kq_small(((hs >> 11) & 30u) | 1u);
    } else if constexpr (F == ML_IQ3XXS) {
        const uint2 v = ((const uint2*)row.p[0])[u];
        w.q[0] = v.x;
        w.q[1] = v.y;
        w.s = ((const unsigned*)row.p[1])[u];
        const float d = ml_half(((const unsigned short*)row.p[2])[sb]);
        w.step[0] = w.step[1] = d * 0.25f * kq_small((w.s >> 27) | 1u);
    } else if constexpr (F == ML_IQ3S) {
        const uint2 v = ((const uint2*)row.p[0])[u];
        w.q[0] = v.x;
        w.q[1] = v.y;
        w.s = ((const unsigned*)row.p[1])[u];
        w.h = row.p[2][u];
        const unsigned sc = (unsigned)row.p[3][u >> 1] >> (4 * (u & 1));
        const float d = ml_half(((const unsigned short*)row.p[4])[sb]);
        w.step[0] = w.step[1] = d * kq_small(((sc & 15u) << 1) | 1u);
    } else if constexpr (F == ML_IQ4XS) {
        const uint4 v = ((const uint4*)row.p[0])[u];
        w.q[0] = v.x; w.q[1] = v.y; w.q[2] = v.z; w.q[3] = v.w;
        const uint2 hd = ((const uint2*)row.p[1])[sb];
        const unsigned ls = ((hd.y >> (4 * j)) & 15u) | (((hd.x >> (16 + 2 * j)) & 3u) << 4);
        w.step[0] = w.step[1] = ml_half((unsigned short)(hd.x & 0xFFFFu)) * (kq_small(ls) - 32.0f);
    } else {
        const uint4 v = ((const uint4*)row.p[0])[u];
        w.q[0] = v.x; w.q[1] = v.y; w.q[2] = v.z; w.q[3] = v.w;
        const uint4 hd = ((const uint4*)row.p[1])[sb];
        // `get_scale_min_k4` (`ggml-quants.c`).
        const int sh = 8 * (j & 3);
        const unsigned b0 = (hd.y >> sh) & 255u, b1 = (hd.z >> sh) & 255u, b2 = (hd.w >> sh) & 255u;
        const unsigned sc = j < 4 ? (b0 & 63u) : ((b2 & 15u) | ((b0 >> 6) << 4));
        const unsigned mn = j < 4 ? (b1 & 63u) : ((b2 >> 4) | ((b1 >> 6) << 4));
        w.step[0] = w.step[1] = ml_half((unsigned short)(hd.x & 0xFFFFu)) * kq_small(sc);
        w.low = ml_half((unsigned short)(hd.x >> 16)) * kq_small(mn);
    }
    return w;
}

// Four codebook magnitudes with bit `i` of `s` negating the `i`-th. The
// product puts each sign at the top of a byte, `prmt` spreads it over the
// byte, and a magnitude is never zero, so the ones added to complemented
// bytes cannot carry out of them.
__device__ __forceinline__ unsigned ml_signed4(unsigned g, unsigned s) {
    unsigned m;
    asm("prmt.b32 %0, %1, %1, 47768;" : "=r"(m) : "r"((s & 15u) * 0x10204080u));
    return (g ^ m) + (m & 0x01010101u);
}

// Seven stored signs and the eighth, which makes their number even.
__device__ __forceinline__ unsigned ml_signs8(unsigned s) {
    s &= 127u;
    return s | ((__popc(s) & 1u) << 7);
}

// First word of each codebook in `cb`. Mirror `codebooks.rs`.
#define ML_CB_IQ2XXS 0
#define ML_CB_IQ2S   512
#define ML_CB_IQ3XXS 2560
#define ML_CB_IQ3S   2816

// Weights `16 h ..` of a sub-block as sixteen bytes in order: signed
// codebook values, or for Q4_K its codes.
template<int F>
__device__ __forceinline__ void ml_half_unit(
    const MlUnit& w, int h, const unsigned* __restrict__ cb, unsigned out[4]
) {
    if constexpr (F == ML_IQ4XS) {
        const unsigned T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned n = (w.q[2 * h + (i >> 1)] >> (16 * (i & 1))) & 0xFFFFu;
            out[i] = __byte_perm(__byte_perm(T0, T1, n & 0x7777u), __byte_perm(T2, T3, n & 0x7777u),
                                 0x3210u | ((n & 0x8888u) >> 1));
        }
    } else if constexpr (F == ML_Q4K) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            out[i] = (w.q[2 * h + (i >> 1)] >> (4 * (i & 1))) & 0x0F0F0F0Fu;
    } else {
        #pragma unroll
        for (int l = 0; l < 2; ++l) {
            // Group of eight `g` of the sub-block's four.
            const int g = 2 * h + l;
            unsigned lo, hi, s;
            if constexpr (F == ML_IQ2XXS || F == ML_IQ2S) {
                unsigned at = (w.q[0] >> (8 * g)) & 255u;
                if constexpr (F == ML_IQ2S) at |= (w.h << (8 - 2 * g)) & 0x300u;
                const uint2 e = ((const uint2*)(cb + (F == ML_IQ2S ? ML_CB_IQ2S : ML_CB_IQ2XXS)))[at];
                lo = e.x;
                hi = e.y;
            } else {
                unsigned a = (w.q[h] >> (16 * l)) & 255u;
                unsigned b = (w.q[h] >> (16 * l + 8)) & 255u;
                if constexpr (F == ML_IQ3S) {
                    a |= (w.h << (8 - 2 * g)) & 256u;
                    b |= (w.h << (7 - 2 * g)) & 256u;
                }
                const unsigned* t = cb + (F == ML_IQ3S ? ML_CB_IQ3S : ML_CB_IQ3XXS);
                lo = t[a];
                hi = t[b];
            }
            if constexpr (F == ML_IQ2XXS || F == ML_IQ3XXS) s = ml_signs8(w.s >> (7 * g));
            else s = w.s >> (8 * g);
            out[2 * l] = ml_signed4(lo, s);
            out[2 * l + 1] = ml_signed4(hi, s >> 4);
        }
    }
}
