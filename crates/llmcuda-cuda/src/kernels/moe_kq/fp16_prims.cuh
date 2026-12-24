// ---------------------------------------------------------------------------
// Wide routed-expert kernels on Turing's fp16 tensor cores (`mma.m16n8k8`).
// ---------------------------------------------------------------------------
//
// `wide.cuh` feeds int8 `mma.m8n8k16` after staging K-quant integers into
// shared memory, which pays two `I2F` conversions, two scale multiplies and
// (for Q4_K / Q5_K) two minimum FMAs per 32 contraction elements per warp
// accumulator, and spills 56-72 bytes of registers at M = 64.
//
// These kernels stage the weights dequantized directly to fp16 in XOR-swizzled
// double-buffered shared memory (the same primitives as `kernels::hgemm`),
// read fp16 activations, and run pure `ldmatrix.x4` + `mma.m16n8k8` over the
// whole K dimension with zero per-block scaling in the inner loop.
//
// Supported formats: Q4_K (raw 144 B), Q5_K (raw 176 B), Q6_K (device-padded
// 224 B), and IQ4_XS (raw 136 B). Matched gate/up formats take specialized
// zero-branch instantiations; mismatched (gate, up) pairs take the uniform-warp
// dynamic instantiation (warps 0..3 stage gate, warps 4..7 stage up).

#define KQ_FP16_BK 32
#define KQ_FP16_FFN_BN 64
#define KQ_FP16_DOWN_BN 128

__device__ __forceinline__ unsigned kq_smem_addr(const void* p) {
    unsigned a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

__device__ __forceinline__ void kq_ldsm_x4(
    unsigned addr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void kq_mma_f16(float* d, unsigned a0, unsigned a1, unsigned b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ uint4 kq_ldg16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 kq_ldg8_a8(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L2::128B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned kq_ldg2(const unsigned short* p) {
    unsigned short v;
    asm volatile("ld.global.nc.L2::128B.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ int kq_sw(int r, int c) {
    return r * KQ_FP16_BK + ((c ^ ((r >> 1) & 3)) << 3);
}

__device__ __forceinline__ unsigned kq_pack_f16x2(float a, float b) {
    unsigned short ha, hb;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
    return (unsigned)ha | ((unsigned)hb << 16);
}

// Small unsigned integer (0..255) to float without `I2F`.
__device__ __forceinline__ float kq_u8_f32(unsigned v) {
    return __uint_as_float(0x4B000000u | v) - 8388608.0f;
}

// Signed int8 byte (in low 8 bits) to float without `I2F`.
__device__ __forceinline__ float kq_s8_f32(unsigned v) {
    return __uint_as_float(0x4B000000u | ((v & 0xFFu) ^ 0x80u)) - 8388736.0f;
}

// Four signed int8 weights -> two fp16x2 words scaled by fp16x2 `s2`.
__device__ __forceinline__ void kq_dequant4_s8(
    unsigned q, unsigned s2, unsigned& lo, unsigned& hi
) {
    q ^= 0x80808080u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(q), "r"(0x64646464u), "r"(0x5150u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(q), "r"(0x64646464u), "r"(0x5352u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64806480u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(s2));
}

// Four unsigned codes in 0..31 -> two fp16x2 words: `code * d2 + m2`.
__device__ __forceinline__ void kq_dequant4_affine(
    unsigned q, unsigned d2, unsigned m2, unsigned& lo, unsigned& hi
) {
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(q), "r"(0x64646464u), "r"(0x5150u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(q), "r"(0x64646464u), "r"(0x5352u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64006400u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64006400u));
    asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(lo) : "r"(d2), "r"(m2));
    asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(hi) : "r"(d2), "r"(m2));
}

// Four IQ4_XS index bytes (eight nibbles) -> `lo4` (low nibbles of the four
// bytes) and `hi4` (high nibbles of the four bytes) mapped through
// `kvalues_iq4nl` to signed int8 bytes.
__device__ __forceinline__ void kq_iq4_table8(unsigned q4, unsigned& lo4, unsigned& hi4) {
    const unsigned T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu;
    const unsigned T2 = 0x26190D01u, T3 = 0x71594535u;
    unsigned q0 = q4 & 0xFFFFu;
    unsigned q1 = q4 >> 16;
    unsigned t0 = __byte_perm(
        __byte_perm(T0, T1, q0 & 0x7777u),
        __byte_perm(T2, T3, q0 & 0x7777u),
        0x3210u | ((q0 & 0x8888u) >> 1)
    );
    unsigned t1 = __byte_perm(
        __byte_perm(T0, T1, q1 & 0x7777u),
        __byte_perm(T2, T3, q1 & 0x7777u),
        0x3210u | ((q1 & 0x8888u) >> 1)
    );
    lo4 = __byte_perm(t0, t1, 0x6420u);
    hi4 = __byte_perm(t0, t1, 0x7531u);
}

