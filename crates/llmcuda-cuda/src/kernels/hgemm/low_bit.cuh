// The codebook formats of two and three bits, and Q6_K, sorted by field
// (`hgemm::LowBit::planes`, which has the layout), sixteen adjacent weights
// at a time: half of a group of 32, `hh` 0 or 1.
//
// Shared by `hgemm` and `nemo` (both concatenate it into their source).
#define LB_IQ2XXS 0
#define LB_IQ2S   1
#define LB_IQ3XXS 2
#define LB_IQ3S   3
#define LB_Q6K    4

// Byte offsets of the codebooks (`LowBit::codebooks`).
#define LB_GRID_IQ2S   0
#define LB_GRID_IQ2XXS 8192
#define LB_GRID_IQ3S   10240
#define LB_GRID_IQ3XXS 12288

struct LbRaw {
    unsigned idx;   // four indices of four weights, or two of eight
    unsigned sgn;   // sixteen sign bits, or the group's signs and scale
    unsigned meta;  // high index bits | scale << 8
    unsigned d;     // fp16 bits
    // Of Q6_K: the low nibbles of eight weights and of eight more, the high
    // bits of all, and `d | scale << 16`.
};

// The fields of weights [32 g + 16 hh, .. + 16) of row `n` of a matrix
// `[N][K]`. The indices ask L2 for their whole line, as `hg_ldg16` does.
template <int F>
__device__ __forceinline__ LbRaw lb_load(const unsigned char* __restrict__ w, long long N, int K,
                                         long long n, int g, int hh) {
    LbRaw r;
    const long long NK = N * K, nk = n * K;
    r.meta = 0;
    if (F == LB_Q6K) {
        const int s = 2 * g + hh;  // the row's sixteen
        const unsigned char* h = w + NK / 2;
        const unsigned char* c = h + NK / 4;
        uint2 q;
        asm volatile("ld.global.nc.L2::128B.v2.u32 {%0, %1}, [%2];"
                     : "=r"(q.x), "=r"(q.y) : "l"(w + nk / 2 + 8 * s));
        r.idx = q.x;
        r.sgn = q.y;
        r.meta = *(const unsigned*)(h + nk / 4 + 4 * s);
        r.d = *(const unsigned short*)(c + NK / 16 + nk / 128 + 2 * (s >> 4)) |
              (unsigned)c[nk / 16 + s] << 16;
        return r;
    }
    if (F == LB_IQ3S || F == LB_IQ3XXS) {
        asm volatile("ld.global.nc.L2::128B.u32 %0, [%1];"
                     : "=r"(r.idx) : "l"(w + nk / 4 + 8 * g + 4 * hh));
    } else {
        unsigned short i;
        asm volatile("ld.global.nc.L2::128B.u16 %0, [%1];"
                     : "=h"(i) : "l"(w + nk / 8 + 4 * g + 2 * hh));
        r.idx = i;
    }
    if (F == LB_IQ3S) {
        const unsigned char* s = w + NK / 4;
        const unsigned char* h = s + NK / 8;
        const unsigned char* c = h + NK / 32;
        r.sgn = *(const unsigned short*)(s + nk / 8 + 4 * g + 2 * hh);
        const unsigned ls = (c[nk / 64 + (g >> 1)] >> (4 * (g & 1))) & 15u;
        r.meta = ((h[nk / 32 + g] >> (4 * hh)) & 15u) | (ls << 8);
        r.d = *(const unsigned short*)(c + NK / 64 + nk / 128 + 2 * (g >> 3));
    } else if (F == LB_IQ3XXS) {
        const unsigned char* s = w + NK / 4;
        r.sgn = *(const unsigned*)(s + nk / 8 + 4 * g);
        r.d = *(const unsigned short*)(s + NK / 8 + nk / 128 + 2 * (g >> 3));
    } else if (F == LB_IQ2S) {
        const unsigned char* s = w + NK / 8;
        const unsigned char* h = s + NK / 8;
        const unsigned char* c = h + NK / 32;
        r.sgn = *(const unsigned short*)(s + nk / 8 + 4 * g + 2 * hh);
        const unsigned ls = (c[nk / 32 + g] >> (4 * hh)) & 15u;
        r.meta = ((h[nk / 32 + g] >> (4 * hh)) & 15u) | (ls << 8);
        r.d = *(const unsigned short*)(c + NK / 32 + nk / 128 + 2 * (g >> 3));
    } else {
        const unsigned char* s = w + NK / 8;
        r.sgn = *(const unsigned*)(s + nk / 8 + 4 * g);
        r.d = *(const unsigned short*)(s + NK / 8 + nk / 128 + 2 * (g >> 3));
    }
    return r;
}

// Q6_K's sixteen codes less 32, each times four: a two's complement of six
// bits in the top of its byte is that, with no sign to extend. And its
// step, `d` times a signed scale, which is so four times too large.
__device__ __forceinline__ void lb_q6_codes(const LbRaw& r, unsigned (&c)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned q = i < 2 ? r.idx : r.sgn;
        const unsigned low = i & 1 ? q >> 2 : q << 2;
        const unsigned high = i < 3 ? r.meta << (6 - 2 * i) : r.meta;
        c[i] = (low & 0x3C3C3C3Cu) | (high & 0xC0C0C0C0u);
    }
}
__device__ __forceinline__ float lb_q6_step(const LbRaw& r, float d) {
    return d * (float)(int)(signed char)(r.d >> 16);
}

// Four sign bits to four byte masks, and four magnitudes (none is zero, so
// no byte carries) negated under them.
__device__ __forceinline__ unsigned lb_negate(unsigned g, unsigned s) {
    const unsigned m = (((s & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
    return (g ^ m) + (m & 0x01010101u);
}

// Sixteen signed magnitudes, four a word in sequence order, and the odd
// multiplier of their scale. The two XXS formats store seven signs of
// eight, the last being their parity (ggml's `ksigns_iq2xs`), and keep the
// scale in the top four bits.
template <int F>
__device__ __forceinline__ void lb_decode(const LbRaw& r, int hh, const unsigned char* __restrict__ grids,
                                          unsigned (&c)[4], unsigned& mult) {
    unsigned s;
    if (F == LB_IQ2XXS || F == LB_IQ3XXS) {
        const unsigned a = (r.sgn >> (14 * hh)) & 127u, b = (r.sgn >> (14 * hh + 7)) & 127u;
        s = a | ((__popc(a) & 1u) << 7) | (b << 8) | ((__popc(b) & 1u) << 15);
        mult = 2u * (r.sgn >> 28) + 1u;
    } else {
        s = r.sgn;
        mult = 2u * (r.meta >> 8) + 1u;
    }
    if (F == LB_IQ3S || F == LB_IQ3XXS) {
        const unsigned* t =
            (const unsigned*)(grids + (F == LB_IQ3S ? LB_GRID_IQ3S : LB_GRID_IQ3XXS));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned x = (r.idx >> (8 * i)) & 255u;
            if (F == LB_IQ3S) x |= ((r.meta >> i) & 1u) << 8;
            c[i] = lb_negate(t[x], s >> (4 * i));
        }
    } else {
        const uint2* t = (const uint2*)(grids + (F == LB_IQ2S ? LB_GRID_IQ2S : LB_GRID_IQ2XXS));
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            unsigned x = (r.idx >> (8 * i)) & 255u;
            if (F == LB_IQ2S) x |= ((r.meta >> (2 * i)) & 3u) << 8;
            const uint2 v = t[x];
            c[2 * i] = lb_negate(v.x, s >> (8 * i));
            c[2 * i + 1] = lb_negate(v.y, s >> (8 * i + 4));
        }
    }
}
