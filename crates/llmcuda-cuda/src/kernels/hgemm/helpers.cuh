#define HG_BM 128
#define HG_BK 32
#define HG_GROUP 4

extern "C" {

__device__ __forceinline__ unsigned hg_smem_addr(const void* p) {
    unsigned a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

__device__ __forceinline__ void hg_ldsm_x4(unsigned addr, unsigned& r0, unsigned& r1,
                                           unsigned& r2, unsigned& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void hg_mma(float* d, unsigned a0, unsigned a1, unsigned b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Four int8 weights to two fp16 pairs, times one fp16 scale (both halves of
// `s2`). Biasing to unsigned and splicing each byte under 0x64 gives
// 1024 + (q + 128) exactly; subtracting 1152 leaves q exactly; the multiply
// is the one rounding, the correctly rounded fp16 of q * d.
__device__ __forceinline__ void hg_dequant4(unsigned q, unsigned s2, unsigned& lo, unsigned& hi) {
    q ^= 0x80808080u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(q), "r"(0x64646464u), "r"(0x5150u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(q), "r"(0x64646464u), "r"(0x5352u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64806480u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(s2));
}

// Eight fp16 values times one more scale (both halves of `s2`).
__device__ __forceinline__ void hg_scale4(uint4& v, unsigned s2) {
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(v.x) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(v.y) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(v.z) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(v.w) : "r"(s2));
}

// Four unsigned 6-bit codes in 0..63 to two fp16 pairs: `(u - 32) * s2`.
// Splicing each byte under 0x64 gives 1024 + u exactly; subtracting 1056
// (0x6420) leaves u - 32 in fp16; the multiply is the one rounding.
__device__ __forceinline__ void hg_dequant4_u6(unsigned u, unsigned s2, unsigned& lo, unsigned& hi) {
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(u), "r"(0x64646464u), "r"(0x5150u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(u), "r"(0x64646464u), "r"(0x5352u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64206420u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64206420u));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(s2));
}

// Four unsigned codes in 0..31 to two fp16 pairs: `code * d2 + m2`, where
// `d2` holds fp16(d * sc) and `m2` holds fp16(-(dmin * mn)). Splicing an
// unsigned byte under 0x64 gives 1024 + code exactly; subtracting 1024
// (0x6400) leaves code in fp16; the FMA is the one weight rounding.
__device__ __forceinline__ void hg_dequant4_affine(
    unsigned q, unsigned d2, unsigned m2, unsigned& lo, unsigned& hi
) {
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(q), "r"(0x64646464u), "r"(0x5150u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(q), "r"(0x64646464u), "r"(0x5352u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64006400u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64006400u));
    asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(lo) : "r"(d2), "r"(m2));
    asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(hi) : "r"(d2), "r"(m2));
}

// Two bf16 weights to one fp16 pair, each times `scale` (a power of two)
// before the one rounding. A bf16 significand is 8 bits, so the result is
// exact whenever the scaled value is an fp16 normal.
__device__ __forceinline__ unsigned hg_bf16x2(unsigned v, float scale) {
    float lo = __uint_as_float(v << 16) * scale, hi = __uint_as_float(v & 0xffff0000u) * scale;
    unsigned short l, h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l) : "f"(lo));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(hi));
    return (unsigned)l | ((unsigned)h << 16);
}

// One E2M1 nibble (sign in bit 3) to the fp16 bits of its doubled value:
// 0, 1, 2, 3, 4, 6, 8, 12. Codes 2..7 are (1 + f / 2) * 2^e with e = m >> 1.
__device__ __forceinline__ unsigned hg_fp4(unsigned nib) {
    const unsigned m = nib & 7u;
    const unsigned v = m < 2u ? m * 0x3C00u : (((15u + (m >> 1)) << 10) | ((m & 1u) << 9));
    return v | ((nib & 8u) << 12);
}

// An unsigned E4M3 sub-block scale, halved, as fp16 bits; exact. 0 and 0x7F
// decode to zero and the sign bit is ignored, as in ggml_ue4m3_to_fp32.
__device__ __forceinline__ unsigned hg_ue4m3(unsigned b) {
    const unsigned e = (b >> 3) & 15u, man = b & 7u;
    unsigned short sub;
    const float f = (float)man * 0.0009765625f;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sub) : "f"(f));
    const unsigned v = e ? (((e + 7u) << 10) | (man << 7)) : (unsigned)sub;
    return (b == 0u || b == 0x7Fu) ? 0u : v;
}

// Four NVFP4 bytes: the low nibbles are four consecutive elements and the
// high nibbles the four elements eight further on. Both come back as two
// fp16 pairs times one fp16 scale (both halves of `s2`); the E2M1 value and
// the E4M3 scale have four significand bits between them, so the product is
// exact.
__device__ __forceinline__ void hg_fp4x4(unsigned q, unsigned s2, unsigned& l0, unsigned& l1,
                                         unsigned& h0, unsigned& h1) {
    l0 = hg_fp4(q) | (hg_fp4(q >> 8) << 16);
    l1 = hg_fp4(q >> 16) | (hg_fp4(q >> 24) << 16);
    h0 = hg_fp4(q >> 4) | (hg_fp4(q >> 12) << 16);
    h1 = hg_fp4(q >> 20) | (hg_fp4(q >> 28) << 16);
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(l0) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(l1) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h0) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h1) : "r"(s2));
}

// Four sign bits to four byte masks, 0xFF where the bit is set.
__device__ __forceinline__ unsigned hg_signs4(unsigned s) {
    return (((s & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
}

// Four magnitudes in 1..127, negated where their mask byte is 0xFF: two's
// complement a byte at a time, and no byte carries because none is zero.
__device__ __forceinline__ unsigned hg_neg4(unsigned g, unsigned m) {
    return (g ^ m) + (m & 0x01010101u);
}

// One byte of Q2_0 (four 2-bit codes, low bits first) to four int8: the
// codes spread a byte apart, less one.
__device__ __forceinline__ unsigned hg_q2x4(unsigned b) {
    unsigned x = b & 0xFFu;
    x = (x | (x << 12)) & 0x000F000Fu;
    x = (x | (x << 6)) & 0x03030303u;
    return ((x | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

__device__ __forceinline__ float hg_half_to_float(unsigned bits) {
    float f;
    const unsigned short h = (unsigned short)bits;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

// A 16-byte (and a 2-byte) read-only load that asks L2 to fetch the whole
// 128-byte line. A stage reads 32 bytes of a Q8_0 weight row and 64 of an
// activation row, so without the hint each stage opens a fresh DRAM sector
// per row; with it, the next three (one) stages of that row hit L2. Worth
// 4-7% at the 27B's shapes. An explicit `prefetch.global.L2` a line ahead
// on top of it measured slower at every distance tried (128-512 elements).
__device__ __forceinline__ uint4 hg_ldg16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 hg_ldg8(const void* p) {
    uint2 v;
    // Two scalar loads: an NVFP4 sub-block sits four bytes past a multiple
    // of eight, so the address is only 4-aligned.
    asm volatile("ld.global.nc.L2::128B.u32 %0, [%1];" : "=r"(v.x) : "l"(p));
    asm volatile("ld.global.nc.L2::128B.u32 %0, [%1+4];" : "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned hg_ldg2(const unsigned short* p) {
    unsigned short v;
    asm volatile("ld.global.nc.L2::128B.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned hg_ldg1(const unsigned char* p) {
    unsigned short v;
    asm volatile("ld.global.nc.L2::128B.u8 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
// 16 bytes from any 2-byte-aligned address inside a Q6_K superblock's ql
// (bytes 0..127) or qh (bytes 128..191) section. Because the base weight
// buffer is 16-byte aligned and at least 18 bytes (scales + d) follow byte
// 191 within the same 210-byte superblock, rounding down to 16 bytes and
// loading at most two 16-byte words never reads before the buffer or past
// byte 205 of the superblock.
__device__ __forceinline__ uint4 hg_ldg16_u2(const unsigned char* p) {
    const unsigned long long addr = (unsigned long long)p;
    const unsigned int off = (unsigned int)(addr & 15ull);
    const unsigned char* base = (const unsigned char*)(addr & ~15ull);
    const uint4 lo = hg_ldg16(base);
    if (off == 0) return lo;
    const uint4 hi = hg_ldg16(base + 16);
    const unsigned a0 = (off & 8u) ? lo.z : lo.x;
    const unsigned a1 = (off & 8u) ? lo.w : lo.y;
    const unsigned a2 = (off & 8u) ? hi.x : lo.z;
    const unsigned a3 = (off & 8u) ? hi.y : lo.w;
    const unsigned a4 = (off & 8u) ? hi.z : hi.x;
    const unsigned a5 = (off & 8u) ? hi.w : hi.y;
    const unsigned b0 = (off & 4u) ? a1 : a0;
    const unsigned b1 = (off & 4u) ? a2 : a1;
    const unsigned b2 = (off & 4u) ? a3 : a2;
    const unsigned b3 = (off & 4u) ? a4 : a3;
    const unsigned b4 = (off & 4u) ? a5 : a4;
    if ((off & 2u) == 0) return make_uint4(b0, b1, b2, b3);
    return make_uint4(
        __funnelshift_r(b0, b1, 16),
        __funnelshift_r(b1, b2, 16),
        __funnelshift_r(b2, b3, 16),
        __funnelshift_r(b3, b4, 16)
    );
}

// Halves offset of 16-byte chunk `c` (0..3) of row `r` in a [rows][32] fp16
// tile. XOR-swizzling the chunk by bits 1..2 of the row puts the eight rows
// one `ldmatrix` phase reads -- and the eight a store phase writes -- on
// eight distinct 16-byte bank groups, without padding.
__device__ __forceinline__ int hg_sw(int r, int c) { return r * HG_BK + ((c ^ ((r >> 1) & 3)) << 3); }

}  // extern "C"

