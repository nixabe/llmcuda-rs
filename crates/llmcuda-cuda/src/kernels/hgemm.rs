//! Weight-only GEMM on Turing's fp16 tensor cores, for prefill-width
//! projections whose weights are Q8_0 or bf16.
//!
//! `out[m][n] (+)= alpha * sum_k half(x[m][k]) * half(w[n][k])`, fp32
//! accumulate, where `half(w)` is the correctly rounded fp16 of the stored
//! weight: `q * d` for the split-int8 Q8_0 layout `MmaKernels::repack_q8_0_half`
//! produces (`wq` `[N][K]` int8, `ws` `[N][K/32]` fp16 bits), or the bf16 value
//! times a per-tensor power of two for a bf16 tensor, undone by `alpha`.
//!
//! # Why not the integer tensor cores
//!
//! `mma_q8_0_proj_split` feeds `m8n8k16` int8 MMAs, but Q8_0 carries a scale
//! per 32 weights and the activation carries one per 32 values, so every 8x8
//! accumulator is converted to float and rescaled after every two
//! instructions. Measured at the 27B's prefill shapes it reaches ~44 TOP/s;
//! cuBLASLt's fp16 GEMM over the same shapes sustains 62-83 TFLOP/s on the
//! same card (`bench_hgemm`). Dequantizing the *weights* to fp16 once per staged
//! tile moves the scale out of the contraction: each staged weight is reused
//! by every token in the block's tile, and the `m16n8k8` fp16 MMA accumulates
//! a whole K in fp32 with no epilogue until the end. It is also the more
//! accurate path — activations are rounded to fp16 (11-bit significand)
//! instead of quantized to int8 against a block absmax.
//!
//! A bf16 tensor has no tensor-core path on Turing at all; converting its
//! values to fp16 is exact once they are scaled into fp16's normal range, and
//! a power-of-two scale chosen from the tensor's own max-abs
//! ([`bf16_half_exponent`]) does that for all but a few subnormal-tiny values
//! of the shipped files.
//!
//! # Tiling
//!
//! 128 tokens by `4 * WN` weight rows per block, eight warps as 2 (tokens) x 4
//! (rows), 64 x `WN` per warp; `WN` is 64 for wide outputs and 32 where a
//! 256-row tile would leave the card's SMs idle. K advances 32 at a time
//! through two shared stages, XOR-swizzled rather than padded, with the next
//! stage prefetched into registers while the current one is consumed — Turing
//! has no `cp.async` — so a k-step costs one barrier. Blocks walk the output
//! in column groups of four so neighbours share weight tiles in L2, and a
//! grid that would leave the card's last wave mostly idle splits the
//! contraction across `blockIdx.z` into fp32 partials summed in a fixed order
//! ([`HgemmKernels::plan`]).

use std::sync::Arc;

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};

use super::compile;

/// Tokens per block tile.
pub const HGEMM_BM: usize = 128;
/// Contraction elements per stage; also the Q8_0 block, so one scale a row.
pub const HGEMM_BK: usize = 32;

const HGEMM_SRC: &str = r#"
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

// Halves offset of 16-byte chunk `c` (0..3) of row `r` in a [rows][32] fp16
// tile. XOR-swizzling the chunk by bits 1..2 of the row puts the eight rows
// one `ldmatrix` phase reads -- and the eight a store phase writes -- on
// eight distinct 16-byte bank groups, without padding.
__device__ __forceinline__ int hg_sw(int r, int c) { return r * HG_BK + ((c ^ ((r >> 1) & 3)) << 3); }

}  // extern "C"

// out[m][n] (+)= alpha * sum_k x[m][k] * w[n][k]; see the module
// documentation. FMT 0 is the split Q8_0 layout (`w` int8 [N][K], `ws` fp16
// [N][K/32]); FMT 1 is bf16 [N][K], converted as `w * wscale`; FMT 2 is NVFP4
// as ggml stores it, rows of K/64 36-byte blocks (K a multiple of 64), with
// any per-matrix scale left to `alpha`. FMT 3 is IQ2_S and FMT 4 Q2_0, both
// tile-major (`iq2s_tile_major`, `q2_0_tile_major`): each becomes sixteen
// int8 and one fp16 scale a thread and is staged as Q8_0 is. For IQ2_S `ws`
// is the codebook, 1,024 entries of eight magnitude bytes. WN is the warp
// tile's weight rows (64 or 32); a block is 2 x 4 warps, 128 tokens by 4 * WN
// rows. K must be a multiple of 32; M and N are masked.
//
// Split-K: with gridDim.z > 1, block z contracts k-blocks [z * kps, (z + 1) *
// kps) only and writes alpha times its sum to `part[z][m][n]` (row stride N),
// which `hg_splitk_reduce` adds up in z order. `kps` is a multiple of 8, so a
// split starts on a scale8 boundary.
//
// Grouped (G): the weight operand is a stack of matrices and each 128-token
// tile contracts with the one `owners[tile]` names, `wstride` bytes (and
// `wsstride` scales) into the stack, its result further scaled by
// `escale[owner]` when that is given. A tile whose owner is negative is
// skipped. This is how expert-sorted activations meet their experts: the
// grid is fixed by the tile capacity and the routing stays on the device.
template <int FMT, int WN, bool G>
__device__ __forceinline__ void hg_gemm(
    const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ ws,
    const unsigned short* __restrict__ x,
    float* __restrict__ out,
    float* __restrict__ part,
    int M, int N, int K, int ldo, int accumulate, float alpha, float wscale, int kps,
    const int* __restrict__ owners = nullptr, const float* __restrict__ escale = nullptr,
    long long wstride = 0, long long wsstride = 0
) {
    constexpr int BN = 4 * WN;
    constexpr int NT = WN / 8;            // n8 tiles a warp owns
    __shared__ __align__(16) unsigned short As[2][HG_BM * HG_BK];
    __shared__ __align__(16) unsigned short Ws[2][BN * HG_BK];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // Grouped rasterization: blocks are issued in launch order, and walking N
    // fastest makes every token tile re-stream the whole weight matrix from
    // DRAM — 32 bytes a row at a time. Walking HG_GROUP token tiles fastest
    // within each column of weight tiles lets those blocks share each weight
    // stage through L2 instead. At 2,048 tokens of the 27B's FFN gate this
    // was 35.6 -> 57.5 TFLOP/s.
    int m0, n0;
    {
        const int nt = gridDim.x, mt = gridDim.y;
        const int lin = blockIdx.y * nt + blockIdx.x;
        const int per = HG_GROUP * nt;
        const int first = (lin / per) * HG_GROUP;
        const int gs = min(HG_GROUP, mt - first);
        const int r = lin % per;
        m0 = (first + r % gs) * HG_BM;
        n0 = (r / gs) * BN;
    }
    if (G) {
        const int owner = owners[m0 / HG_BM];
        if (owner < 0) return;
        w += (long long)owner * wstride;
        if (FMT == 0) ws += (long long)owner * wsstride;
        if (escale) alpha *= escale[owner];
    }
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * WN;
    const int kblocks = K >> 5;
    const int kb0 = blockIdx.z * kps, kb1 = min(kb0 + kps, kblocks);

    // A: rows tid >> 2 and + 64, chunk tid & 3 (eight halves each).
    const int a_row = tid >> 2, a_ch = tid & 3;
    const bool a_ok0 = m0 + a_row < M, a_ok1 = m0 + a_row + 64 < M;
    const unsigned short* xa0 = x + (long long)(m0 + a_row) * K + a_ch * 8;
    const unsigned short* xa1 = xa0 + 64LL * K;
    const int a_st0 = hg_sw(a_row, a_ch), a_st1 = hg_sw(a_row + 64, a_ch);

    // W. Q8_0: rows tid >> 1 (+ 128 when BN is 256), sixteen int8 at
    // (tid & 1) * 16, plus the row's scale. bf16: rows tid >> 2 (+ 64, ...),
    // chunk tid & 3, eight values a chunk.
    // NVFP4: as Q8_0, sixteen elements a thread -- one sub-block, with its
    // scale byte.
    constexpr int WREP = FMT != 1 ? BN / 128 : BN / 64;
    constexpr int WSTEP = FMT != 1 ? 128 : 64;
    const int w_row = FMT != 1 ? tid >> 1 : tid >> 2;
    const int w_sub = FMT != 1 ? tid & 1 : tid & 3;

    uint4 ra0 = make_uint4(0, 0, 0, 0), ra1 = ra0;
    uint4 rw[WREP];
    unsigned rs[WREP];
    // Q8_0 scales, eight k-blocks of them a row: one 16-byte load every
    // eighth stage instead of a 2-byte load every stage, which touched as
    // many cache lines per warp instruction as the weights themselves for a
    // sixteenth of the bytes. Needs K / 32 to be a multiple of 8 (16-byte
    // alignment, and no read past the row); otherwise one scale a stage.
    uint4 rsv[WREP];
    const bool scale8 = (kblocks & 7) == 0;
#pragma unroll
    for (int i = 0; i < WREP; ++i) { rw[i] = ra0; rs[i] = 0; rsv[i] = ra0; }

    auto load = [&](int k0) {
        if (a_ok0) ra0 = hg_ldg16(xa0 + k0);
        if (a_ok1) ra1 = hg_ldg16(xa1 + k0);
#pragma unroll
        for (int i = 0; i < WREP; ++i) {
            const int n = n0 + w_row + i * WSTEP;
            if (n < N) {
                if (FMT == 0) {
                    rw[i] = hg_ldg16(w + (long long)n * K + k0 + w_sub * 16);
                    const int kb = k0 >> 5;
                    if (!scale8) {
                        rs[i] = hg_ldg2(ws + (long long)n * kblocks + kb);
                    } else if ((kb & 7) == 0) {
                        rsv[i] = hg_ldg16(ws + (long long)n * kblocks + kb);
                    }
                } else if (FMT == 2) {
                    const int sb = ((k0 >> 4) & 3) + w_sub;
                    // For NVFP4 `wsstride` is not a stride: it is the row
                    // distance between tile partners of a tile-major stack
                    // (nv4_tile_major), zero for rows as ggml stores them.
                    const int nvp = (int)wsstride;
                    if (nvp == 0) {
                        const unsigned char* blk = w + ((long long)n * (K >> 6) + (k0 >> 6)) * 36;
                        const uint2 q = hg_ldg8(blk + 4 + sb * 8);
                        rw[i].x = q.x;
                        rw[i].y = q.y;
                        rs[i] = blk[sb];
                    } else {
                        const int hb = nvp == 8 ? (n >> 3) & 1 : (n >= nvp);
                        const int r = nvp == 8 ? n : n - hb * nvp;
                        const int tile = nvp == 8 ? n >> 4 : r >> 3;
                        const int rec = (r & 7) * 4 + sb;
                        const unsigned char* tb =
                            w + ((long long)tile * (K >> 6) + (k0 >> 6)) * 576;
                        const uint2 q = hg_ldg8(tb + rec * 16 + hb * 8);
                        rw[i].x = q.x;
                        rw[i].y = q.y;
                        rs[i] = tb[512 + rec * 2 + hb];
                    }
                } else if (FMT == 3 || FMT == 4) {
                    // Tile-major, as NVFP4 above: `wsstride` is the row
                    // distance between tile partners.
                    const int sb = ((k0 >> 4) & 3) + w_sub;
                    const int nvp = (int)wsstride;
                    const int hb = nvp == 8 ? (n >> 3) & 1 : (n >= nvp);
                    const int r = nvp == 8 ? n : n - hb * nvp;
                    const int tile = nvp == 8 ? n >> 4 : r >> 3;
                    const int rec = (r & 7) * 4 + sb;
                    if (FMT == 3) {
                        const unsigned char* sp =
                            w + ((long long)tile * (K >> 8) + (k0 >> 8)) * 1312;
                        const int cin = (k0 >> 6) & 3;
                        const unsigned v = *(const unsigned*)(sp + cin * 256 + rec * 8 + hb * 4);
                        const unsigned meta = sp[1024 + cin * 64 + rec * 2 + hb];
                        const unsigned d =
                            *(const unsigned short*)(sp + 1280 + ((r & 7) * 2 + hb) * 2);
                        const unsigned long long* grid = (const unsigned long long*)ws;
                        const unsigned long long g0 = grid[(v & 0xFFu) | ((meta & 0x30u) << 4)];
                        const unsigned long long g1 =
                            grid[((v >> 8) & 0xFFu) | ((meta & 0xC0u) << 2)];
                        rw[i].x = hg_neg4((unsigned)g0, hg_signs4(v >> 16));
                        rw[i].y = hg_neg4((unsigned)(g0 >> 32), hg_signs4(v >> 20));
                        rw[i].z = hg_neg4((unsigned)g1, hg_signs4(v >> 24));
                        rw[i].w = hg_neg4((unsigned)(g1 >> 32), hg_signs4(v >> 28));
                        // d * (2 ls + 1) / 8 is exact in fp32; its fp16 is
                        // the first of the format's two roundings.
                        const float step =
                            hg_half_to_float(d) * (float)(2u * (meta & 15u) + 1u) * 0.125f;
                        unsigned short sh;
                        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh) : "f"(step));
                        rs[i] = sh;
                    } else {
                        const unsigned char* tb =
                            w + ((long long)tile * (K >> 6) + (k0 >> 6)) * 288;
                        const unsigned v = *(const unsigned*)(tb + rec * 8 + hb * 4);
                        rw[i].x = hg_q2x4(v);
                        rw[i].y = hg_q2x4(v >> 8);
                        rw[i].z = hg_q2x4(v >> 16);
                        rw[i].w = hg_q2x4(v >> 24);
                        rs[i] = *(const unsigned short*)(tb + 256 + ((r & 7) * 2 + hb) * 2);
                    }
                } else {
                    rw[i] = hg_ldg16(w + ((long long)n * K + k0 + w_sub * 8) * 2);
                }
            }
        }
    };
    auto store = [&](int s, int kb) {
        *(uint4*)(&As[s][a_st0]) = ra0;
        *(uint4*)(&As[s][a_st1]) = ra1;
#pragma unroll
        for (int i = 0; i < WREP; ++i) {
            const int r = w_row + i * WSTEP;
            if (FMT == 0 || FMT == 3 || FMT == 4) {
                unsigned sc = rs[i];
                if (FMT == 0 && scale8) {
                    const int q = (kb >> 1) & 3;
                    const unsigned wd = q == 0 ? rsv[i].x : q == 1 ? rsv[i].y : q == 2 ? rsv[i].z : rsv[i].w;
                    sc = (wd >> ((kb & 1) * 16)) & 0xffffu;
                }
                const unsigned s2 = sc | (sc << 16);
                uint4 h0, h1;
                hg_dequant4(rw[i].x, s2, h0.x, h0.y);
                hg_dequant4(rw[i].y, s2, h0.z, h0.w);
                hg_dequant4(rw[i].z, s2, h1.x, h1.y);
                hg_dequant4(rw[i].w, s2, h1.z, h1.w);
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2)]) = h0;
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2 + 1)]) = h1;
            } else if (FMT == 2) {
                const unsigned sc = hg_ue4m3(rs[i]);
                const unsigned s2 = sc | (sc << 16);
                uint4 h0, h1;
                hg_fp4x4(rw[i].x, s2, h0.x, h0.y, h1.x, h1.y);
                hg_fp4x4(rw[i].y, s2, h0.z, h0.w, h1.z, h1.w);
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2)]) = h0;
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2 + 1)]) = h1;
            } else {
                uint4 h;
                h.x = hg_bf16x2(rw[i].x, wscale);
                h.y = hg_bf16x2(rw[i].y, wscale);
                h.z = hg_bf16x2(rw[i].z, wscale);
                h.w = hg_bf16x2(rw[i].w, wscale);
                *(uint4*)(&Ws[s][hg_sw(r, w_sub)]) = h;
            }
        }
    };

    float acc[4][NT][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // Per-lane ldmatrix addresses. Rows advance in multiples of eight from a
    // lane's base, which leaves bits 1..2 of the row -- the swizzle -- equal
    // to the lane's own `lr`'s, so one chunk offset per k16 serves every tile.
    // A matrix j: rows (j & 1) * 8, chunk j >> 1 (a0/a1 then a2/a3 per k8).
    // B matrix j: rows (j >> 1) * 8 (the second n8 tile), chunk j & 1.
    const int lj = lane >> 3, lr = lane & 7, sw = (lr >> 1) & 3;
    const unsigned a_lane = (unsigned)((wm + (lj & 1) * 8 + lr) * HG_BK) * 2;
    const unsigned b_lane = (unsigned)((wn + (lj >> 1) * 8 + lr) * HG_BK) * 2;
    unsigned a_off[2], b_off[2];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        a_off[kh] = (unsigned)(((kh * 2 + (lj >> 1)) ^ sw) << 4);
        b_off[kh] = (unsigned)(((kh * 2 + (lj & 1)) ^ sw) << 4);
    }

    load(kb0 * HG_BK);
    store(0, kb0);
    __syncthreads();

    for (int kt = kb0; kt < kb1; ++kt) {
        const int s = (kt - kb0) & 1;
        const bool next = kt + 1 < kb1;
        if (next) load((kt + 1) * HG_BK);

        const unsigned a_base = hg_smem_addr(&As[s][0]) + a_lane;
        const unsigned b_base = hg_smem_addr(&Ws[s][0]) + b_lane;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned a[4][4], b[NT / 2][4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
                hg_ldsm_x4(a_base + mt * 16 * HG_BK * 2 + a_off[kh], a[mt][0], a[mt][1], a[mt][2], a[mt][3]);
#pragma unroll
            for (int np = 0; np < NT / 2; ++np)
                hg_ldsm_x4(b_base + np * 16 * HG_BK * 2 + b_off[kh], b[np][0], b[np][1], b[np][2], b[np][3]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    hg_mma(acc[mt][nt], a[mt][0], a[mt][1], b[nt >> 1][(nt & 1) * 2]);
                    hg_mma(acc[mt][nt], a[mt][2], a[mt][3], b[nt >> 1][(nt & 1) * 2 + 1]);
                }
        }
        if (next) store(s ^ 1, kt + 1);
        __syncthreads();
    }

    const int g = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int m = m0 + wm + mt * 16 + g + half * 8;
            if (m >= M) continue;
            const bool split = gridDim.z > 1;
            float* row = split ? part + ((long long)blockIdx.z * M + m) * N : out + (long long)m * ldo;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int n = n0 + wn + nt * 8 + t2;
                float v0 = acc[mt][nt][half * 2] * alpha, v1 = acc[mt][nt][half * 2 + 1] * alpha;
                if (split) {
                    // N is even (checked on the host), so a pair never straddles it.
                    if (n < N) *(float2*)(row + n) = make_float2(v0, v1);
                } else if (n + 1 < N) {
                    float2* p = (float2*)(row + n);
                    if (accumulate) { float2 o = *p; v0 += o.x; v1 += o.y; }
                    *p = make_float2(v0, v1);
                } else if (n < N) {
                    row[n] = accumulate ? row[n] + v0 : v0;
                }
            }
        }
    }
}

#define HG_ENTRY(NAME, FMT, WN, MINB)                                                   \
    extern "C" __global__ void __launch_bounds__(256, MINB) NAME(                       \
        const unsigned char* __restrict__ w, const unsigned short* __restrict__ ws,     \
        const unsigned short* __restrict__ x, float* __restrict__ out,                  \
        float* __restrict__ part, int M, int N, int K, int ldo, int accumulate,         \
        float alpha, float wscale, int kps) {                                           \
        hg_gemm<FMT, WN, false>(w, ws, x, out, part, M, N, K, ldo, accumulate, alpha, wscale, kps); \
    }

#define HG_ENTRY_G(NAME, FMT, WN, MINB)                                                 \
    extern "C" __global__ void __launch_bounds__(256, MINB) NAME(                       \
        const unsigned char* __restrict__ w, const unsigned short* __restrict__ ws,     \
        const unsigned short* __restrict__ x, float* __restrict__ out,                  \
        const int* __restrict__ owners, const float* __restrict__ escale,               \
        long long wstride, long long wsstride, int M, int N, int K,                     \
        float alpha, float wscale) {                                                    \
        hg_gemm<FMT, WN, true>(w, ws, x, out, out, M, N, K, N, 0, alpha, wscale, K >> 5, \
                               owners, escale, wstride, wsstride);                      \
    }

HG_ENTRY(hg_q8_256, 0, 64, 1)
HG_ENTRY(hg_q8_128, 0, 32, 2)
HG_ENTRY(hg_bf16_256, 1, 64, 1)
HG_ENTRY(hg_bf16_128, 1, 32, 2)
HG_ENTRY(hg_nv_256, 2, 64, 1)
HG_ENTRY(hg_nv_128, 2, 32, 2)
HG_ENTRY_G(hg_q8_g256, 0, 64, 1)
HG_ENTRY_G(hg_q8_g128, 0, 32, 2)
HG_ENTRY_G(hg_bf16_g256, 1, 64, 1)
HG_ENTRY_G(hg_bf16_g128, 1, 32, 2)
HG_ENTRY_G(hg_nv_g256, 2, 64, 1)
HG_ENTRY_G(hg_nv_g128, 2, 32, 2)
HG_ENTRY_G(hg_iq2s_g256, 3, 64, 1)
HG_ENTRY_G(hg_iq2s_g128, 3, 32, 2)
HG_ENTRY_G(hg_q2_g256, 4, 64, 1)
HG_ENTRY_G(hg_q2_g128, 4, 32, 2)
"#;

/// Errors from the weight-only GEMM.
#[derive(Debug)]
pub enum HgemmError {
    /// NVRTC rejected the source.
    Compile(String),
    /// A launch or allocation failed.
    Driver(DriverError),
    /// `k` is not a multiple of [`HGEMM_BK`].
    RaggedContraction { k: usize },
    /// A buffer is shorter than the shape it is launched with.
    Length {
        what: &'static str,
        need: usize,
        got: usize,
    },
    /// `ldo` is narrower than the output rows it must hold, or misaligned.
    Stride { ldo: usize, n: usize },
    /// cuBLASLt refused a call of the library path ([`HgemmKernels::enable_library`]).
    Library(cudarc::cublaslt::result::CublasError),
    /// A weight format this launch has no kernel for.
    Unsupported(&'static str),
}

impl core::fmt::Display for HgemmError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Compile(e) => write!(f, "fp16 GEMM compile: {e}"),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Library(e) => write!(f, "cuBLASLt: {e:?}"),
            Self::RaggedContraction { k } => {
                write!(f, "contraction {k} is not a multiple of {HGEMM_BK}")
            }
            Self::Length { what, need, got } => {
                write!(f, "{what}: need {need} elements, buffer has {got}")
            }
            Self::Stride { ldo, n } => write!(f, "output stride {ldo} for {n} columns"),
            Self::Unsupported(what) => write!(f, "{what}"),
        }
    }
}

impl core::error::Error for HgemmError {}

impl From<DriverError> for HgemmError {
    fn from(value: DriverError) -> Self {
        Self::Driver(value)
    }
}

impl From<cudarc::cublaslt::result::CublasError> for HgemmError {
    fn from(value: cudarc::cublaslt::result::CublasError) -> Self {
        Self::Library(value)
    }
}

fn need(what: &'static str, got: usize, need: usize) -> Result<(), HgemmError> {
    if got < need {
        return Err(HgemmError::Length { what, need, got });
    }
    Ok(())
}

/// The power of two a bf16 tensor is scaled by before its fp16 conversion:
/// the largest that keeps its max-abs `amax` under 2^15, so every value at
/// least 2^-30 of the max stays an fp16 normal and converts exactly. Zero
/// for an all-zero tensor.
pub fn bf16_half_exponent(bf16: &[u8]) -> i32 {
    let amax = bf16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16).abs())
        .filter(|v| v.is_finite())
        .fold(0.0f32, f32::max);
    if amax == 0.0 {
        return 0;
    }
    14 - amax.log2().floor() as i32
}

/// Which stored format a weight operand is in.
#[derive(Debug, Clone, Copy)]
pub enum HalfWeight<'a> {
    /// Split Q8_0: int8 `[N][K]` and fp16 scales `[N][K/32]`.
    Q8_0 {
        q: &'a CudaSlice<i8>,
        scales: &'a CudaSlice<u16>,
    },
    /// bf16 `[N][K]` as raw bytes, converted at `2^exponent` (see
    /// [`bf16_half_exponent`]) and rescaled in the epilogue.
    Bf16 {
        bytes: &'a CudaSlice<u8>,
        exponent: i32,
    },
    /// NVFP4 `[N][K]`: `K / 64` blocks of 36 bytes a row. The staged
    /// weights are the stored values exactly; `scale` (a per-matrix factor,
    /// such as an expert's) multiplies the fp32 result.
    ///
    /// `partner` is 0 for rows as ggml stores them, or the row distance
    /// between tile partners of a stack repacked by [`nv4_tile_major`]
    /// (grouped launches only).
    Nvfp4 {
        bytes: &'a CudaSlice<u8>,
        scale: f32,
        partner: usize,
    },
    /// IQ2_S `[N][K]`, tile-major ([`iq2s_tile_major`]) with partners
    /// `partner` rows apart; `grid` is the format's codebook, 1,024 entries
    /// of eight magnitude bytes. Staged as `fp16(code * fp16(step))`, the
    /// step being the sub-block's `d * (2 ls + 1) / 8`. Grouped and decode
    /// launches only.
    Iq2S {
        bytes: &'a CudaSlice<u8>,
        grid: &'a CudaSlice<u64>,
        scale: f32,
        partner: usize,
    },
    /// Q2_0 `[N][K]`, tile-major ([`q2_0_tile_major`]) with partners
    /// `partner` rows apart; the staged weights are the stored values
    /// exactly. Grouped and decode launches only.
    Q2_0 {
        bytes: &'a CudaSlice<u8>,
        scale: f32,
        partner: usize,
    },
}

/// Bytes of one IQ2_S superblock (256 elements).
pub const IQ2S_BLOCK_BYTES: usize = 82;
/// Bytes of one Q2_0 block (64 elements).
pub const Q2_0_BLOCK_BYTES: usize = 18;

/// The row of slot `(g, hb)` of tile `tile`: eight rows and, `partner` rows
/// on, their partners.
fn tile_row(tile: usize, g: usize, hb: usize, partner: usize) -> usize {
    if partner == 8 {
        tile * 16 + hb * 8 + g
    } else {
        tile * 8 + g + hb * partner
    }
}

/// One IQ2_S matrix `[rows][k]`, as ggml stores it, repacked tile-major
/// into `dst` (the same length), for the lanes of the tensor-core GEMMs.
///
/// A tile is sixteen rows, as in [`nv4_tile_major`], and a lane `g * 4 + t`
/// owns elements `[16 t, 16 t + 16)` of each 64-element chunk of row `g`
/// and of its partner. For each 256-element superblock of a tile, 1,312
/// bytes: per chunk, thirty-two 8-byte records — the lane's two index
/// bytes and two sign bytes for row `g`, then the same for the partner —
/// then per chunk thirty-two 2-byte records, one byte a row, holding the
/// lane's 4-bit sub-block scale low and its two groups' index high bits
/// above it; then the sixteen superblock scales, `g * 2 + hb`.
pub fn iq2s_tile_major(src: &[u8], dst: &mut [u8], rows: usize, k: usize, partner: usize) {
    let blocks = k / 256;
    assert!(k.is_multiple_of(256) && nv4_tiles_fit(rows, partner));
    assert_eq!(src.len(), rows * blocks * IQ2S_BLOCK_BYTES);
    assert_eq!(dst.len(), src.len());
    for (tile, out) in dst.chunks_exact_mut(blocks * 1312).enumerate() {
        for (b, out) in out.as_chunks_mut::<1312>().0.iter_mut().enumerate() {
            for g in 0..8 {
                for hb in 0..2 {
                    let row = tile_row(tile, g, hb, partner);
                    let blk = &src[(row * blocks + b) * IQ2S_BLOCK_BYTES..][..IQ2S_BLOCK_BYTES];
                    let (qs, signs) = blk[2..66].split_at(32);
                    let (qh, scales) = blk[66..].split_at(8);
                    out[1280 + (g * 2 + hb) * 2..][..2].copy_from_slice(&blk[..2]);
                    for c in 0..4 {
                        for t in 0..4 {
                            let lane = g * 4 + t;
                            let ib32 = c * 2 + t / 2;
                            let l = (t & 1) * 2;
                            let group = ib32 * 4 + l;
                            out[c * 256 + lane * 8 + hb * 4..][..4].copy_from_slice(&[
                                qs[group],
                                qs[group + 1],
                                signs[group],
                                signs[group + 1],
                            ]);
                            let nibble = (scales[ib32] >> (4 * (t & 1))) & 0xF;
                            let high = (qh[ib32] >> (2 * l)) & 0xF;
                            out[1024 + c * 64 + lane * 2 + hb] = nibble | high << 4;
                        }
                    }
                }
            }
        }
    }
}

/// One Q2_0 matrix `[rows][k]`, as ggml stores it, repacked tile-major into
/// `dst` (the same length). For each 64-element chunk of a tile, 288 bytes:
/// thirty-two 8-byte records, lane `g * 4 + t`'s four code bytes of row `g`
/// and then of its partner, and the sixteen block scales, `g * 2 + hb`.
pub fn q2_0_tile_major(src: &[u8], dst: &mut [u8], rows: usize, k: usize, partner: usize) {
    let chunks = k / 64;
    assert!(k.is_multiple_of(64) && nv4_tiles_fit(rows, partner));
    assert_eq!(src.len(), rows * chunks * Q2_0_BLOCK_BYTES);
    assert_eq!(dst.len(), src.len());
    for (tile, out) in dst.chunks_exact_mut(chunks * 288).enumerate() {
        for (c, out) in out.as_chunks_mut::<288>().0.iter_mut().enumerate() {
            for g in 0..8 {
                for hb in 0..2 {
                    let row = tile_row(tile, g, hb, partner);
                    let blk = &src[(row * chunks + c) * Q2_0_BLOCK_BYTES..][..Q2_0_BLOCK_BYTES];
                    out[256 + (g * 2 + hb) * 2..][..2].copy_from_slice(&blk[..2]);
                    for t in 0..4 {
                        out[(g * 4 + t) * 8 + hb * 4..][..4]
                            .copy_from_slice(&blk[2 + t * 4..][..4]);
                    }
                }
            }
        }
    }
}

/// Whether `rows` rows cut into whole sixteen-row tiles of partners
/// `partner` apart: `partner` is 8 (a tile is sixteen consecutive rows) or
/// half the rows (eight rows and the eight `rows / 2` after them).
pub fn nv4_tiles_fit(rows: usize, partner: usize) -> bool {
    rows.is_multiple_of(16) && (partner == 8 || partner * 2 == rows)
}

/// One NVFP4 matrix `[rows][k]`, as ggml stores it, repacked tile-major for
/// the decode GEMM, into `dst` (the same length).
///
/// A tile is sixteen rows: eight rows `g` and their partners `partner`
/// rows on. For each 64-element chunk of a tile, 576 bytes: thirty-two
/// 16-byte records, record `g * 4 + t` holding sub-block `t`'s eight data
/// bytes of row `g` and then of its partner, and after them thirty-two
/// 2-byte records of the two scale bytes. A decode lane's whole operand
/// for a chunk is one 16-byte load and one 2-byte load, and a warp walking
/// chunks reads one contiguous stream, where rows as stored are sixteen
/// streams of 36-byte blocks, three loads a row: measured 364 against 501
/// GB/s of gate/up weights (bench_inkling_dg).
pub fn nv4_tile_major(src: &[u8], dst: &mut [u8], rows: usize, k: usize, partner: usize) {
    let chunks = k / 64;
    assert!(k.is_multiple_of(64) && nv4_tiles_fit(rows, partner));
    assert_eq!(src.len(), rows * chunks * 36);
    assert_eq!(dst.len(), src.len());
    for (tile, out) in dst.chunks_exact_mut(chunks * 576).enumerate() {
        for (c, out) in out.as_chunks_mut::<576>().0.iter_mut().enumerate() {
            for g in 0..8 {
                for hb in 0..2 {
                    let row = if partner == 8 {
                        tile * 16 + hb * 8 + g
                    } else {
                        tile * 8 + g + hb * partner
                    };
                    let blk = &src[(row * chunks + c) * 36..][..36];
                    for t in 0..4 {
                        let rec = g * 4 + t;
                        out[rec * 16 + hb * 8..][..8].copy_from_slice(&blk[4 + t * 8..][..8]);
                        out[512 + rec * 2 + hb] = blk[t];
                    }
                }
            }
        }
    }
}

/// How one launch is shaped: the weight-row tile and the split-K factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HgemmPlan {
    /// 256 weight rows a block (one block an SM) rather than 128 (two).
    pub wide: bool,
    /// Contraction splits. Above one, each split writes fp32 partials to a
    /// workspace and a second launch sums them in split order.
    pub splits: usize,
}

/// The compiled GEMM module.
pub struct HgemmKernels {
    q8_256: CudaFunction,
    q8_128: CudaFunction,
    bf16_256: CudaFunction,
    bf16_128: CudaFunction,
    nv_256: CudaFunction,
    nv_128: CudaFunction,
    /// Grouped entries, `[format][wide]`: Q8_0, bf16, NVFP4, IQ2_S, Q2_0.
    grouped: [[CudaFunction; 2]; 5],
    to_half: CudaFunction,
    reduce: CudaFunction,
    q8_to_half_w: CudaFunction,
    sms: usize,
    /// cuBLASLt over resident fp16 weights, when enabled. See
    /// [`Self::enable_library`].
    library: Option<std::sync::Mutex<Library>>,
}

/// Bytes of scratch cuBLASLt is offered, per kernels object; an engine holds
/// one such object per block per prebuilt pass width, so this is multiplied
/// by a few dozen. An algorithm that wants more is not chosen by the
/// heuristic, rather than run short.
const LIBRARY_WORKSPACE_BYTES: usize = 4 << 20;

/// What [`HgemmKernels::enable_library`] holds: the cuBLASLt handle and
/// descriptors, its workspace, and the fp16 copy of every Q8_0 weight it has
/// been asked to contract.
struct Library {
    handle: cudarc::cublaslt::sys::cublasLtHandle_t,
    desc: cudarc::cublaslt::sys::cublasLtMatmulDesc_t,
    pref: cudarc::cublaslt::sys::cublasLtMatmulPreference_t,
    workspace: CudaSlice<u8>,
    /// fp16 `[N][K]` by the device address of the int8 weight it was made
    /// from. The owner of the kernels owns those weights for as long, so an
    /// address names one tensor; see [`HgemmKernels::enable_library`].
    weights: std::collections::HashMap<u64, Arc<CudaSlice<u16>>>,
    /// Layouts and the chosen algorithm by `(n_rows, k, tokens)`.
    shapes: std::collections::HashMap<(usize, usize, usize), LibraryShape>,
    /// Most tokens one call contracts; a wider launch is cut into equal
    /// calls. Zero is no limit.
    chunk: usize,
    resident_bytes: usize,
}

/// Every live fp16 copy, by the device address of its int8 weight.
///
/// An engine builds one kernels object per block per prebuilt pass width and
/// hands them all the same layer weights, so a copy per object would hold
/// each tensor several times over (measured: 27.7 GiB for a 9.1B model whose
/// fp16 weights are 17). Objects share a copy through this table and it is
/// freed when the last of them drops.
static LIBRARY_COPIES: std::sync::Mutex<
    Option<std::collections::HashMap<u64, std::sync::Weak<CudaSlice<u16>>>>,
> = std::sync::Mutex::new(None);

struct LibraryShape {
    a: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
    b: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
    c: cudarc::cublaslt::sys::cublasLtMatrixLayout_t,
    algo: cudarc::cublaslt::sys::cublasLtMatmulAlgo_t,
}

// SAFETY: the handles are opaque pointers into cuBLASLt objects that are not
// bound to a thread; every use is behind the `Mutex` that owns them and on
// the stream the caller passes.
unsafe impl Send for Library {}

impl Drop for Library {
    fn drop(&mut self) {
        use cudarc::cublaslt::result as lt;
        // SAFETY: each handle was created by this struct and is destroyed
        // once, here; failures at teardown have nowhere to go.
        unsafe {
            for shape in self.shapes.values() {
                let _ = lt::destroy_matrix_layout(shape.a);
                let _ = lt::destroy_matrix_layout(shape.b);
                let _ = lt::destroy_matrix_layout(shape.c);
            }
            let _ = lt::destroy_matmul_pref(self.pref);
            let _ = lt::destroy_matmul_desc(self.desc);
            let _ = lt::destroy_handle(self.handle);
        }
    }
}

/// Most splits a plan uses. Each one costs a `[tokens][n]` fp32 partial
/// written and read back, so past a few the reduction eats the wave gain.
const MAX_SPLITS: usize = 4;

impl HgemmKernels {
    /// Compile for the context's device.
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, HgemmError> {
        let ptx = compile(HGEMM_SRC, "hgemm").map_err(HgemmError::Compile)?;
        let module = ctx.load_module(ptx)?;
        let rust = ctx.load_module(cudarc::nvrtc::Ptx::from_src(super::RUST_KERNELS_PTX))?;
        let sms = ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )? as usize;
        Ok(Self {
            q8_256: module.load_function("hg_q8_256")?,
            q8_128: module.load_function("hg_q8_128")?,
            bf16_256: module.load_function("hg_bf16_256")?,
            bf16_128: module.load_function("hg_bf16_128")?,
            nv_256: module.load_function("hg_nv_256")?,
            nv_128: module.load_function("hg_nv_128")?,
            grouped: [
                [
                    module.load_function("hg_q8_g128")?,
                    module.load_function("hg_q8_g256")?,
                ],
                [
                    module.load_function("hg_bf16_g128")?,
                    module.load_function("hg_bf16_g256")?,
                ],
                [
                    module.load_function("hg_nv_g128")?,
                    module.load_function("hg_nv_g256")?,
                ],
                [
                    module.load_function("hg_iq2s_g128")?,
                    module.load_function("hg_iq2s_g256")?,
                ],
                [
                    module.load_function("hg_q2_g128")?,
                    module.load_function("hg_q2_g256")?,
                ],
            ],
            to_half: rust.load_function("hg_to_half")?,
            reduce: rust.load_function("hg_splitk_reduce")?,
            q8_to_half_w: rust.load_function("hg_q8_to_half_w")?,
            sms,
            library: None,
        })
    }

    /// Whether `LLMCUDA_LT_GEMM=1` asks for the library path.
    pub fn library_requested() -> bool {
        std::env::var("LLMCUDA_LT_GEMM").as_deref() == Ok("1")
    }

    /// Route Q8_0 contractions through cuBLASLt's fp16 GEMM over a resident
    /// fp16 copy of each weight, instead of `hg_q8_*` over the split int8.
    ///
    /// The operands are the same values: the copy is made by the conversion
    /// the GEMM stages with (`hg_dequant4`), the activations are the staged
    /// fp16, and the output is fp32 from an fp32 accumulation. What differs is
    /// the summation order, which is cuBLASLt's and may change with the token
    /// count, so a row is not promised bit-identical across batch widths.
    ///
    /// **It doubles the weight's footprint**: two bytes an element beside
    /// the 1.0625 of the split int8, which stays resident for the paths that
    /// read it. The copy is made on a weight's first contraction, so the
    /// first pass allocates; that is why this is opt-in and not a default.
    /// Copies are keyed by the int8 weight's device address and shared by
    /// every object given that weight, so the weights passed to
    /// [`Self::gemm`] must outlive every such object and not be replaced in
    /// place.
    ///
    /// `chunk` caps the tokens of one library call (zero for no cap).
    pub fn enable_library(
        &mut self,
        stream: &Arc<CudaStream>,
        chunk: usize,
    ) -> Result<(), HgemmError> {
        use cudarc::cublaslt::{result as lt, sys};
        let handle = lt::create_handle()?;
        let desc = lt::create_matmul_desc(
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cudaDataType_t::CUDA_R_32F,
        )?;
        let pref = lt::create_matmul_pref()?;
        let transpose: i32 = 1;
        let ws_bytes = LIBRARY_WORKSPACE_BYTES;
        // SAFETY: both objects were just created; each attribute buffer is
        // the size passed with it.
        unsafe {
            lt::set_matmul_desc_attribute(
                desc,
                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                (&transpose) as *const i32 as *const core::ffi::c_void,
                size_of::<i32>(),
            )?;
            lt::set_matmul_pref_attribute(
                pref,
                sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&ws_bytes) as *const usize as *const core::ffi::c_void,
                size_of::<usize>(),
            )?;
        }
        self.library = Some(std::sync::Mutex::new(Library {
            handle,
            desc,
            pref,
            workspace: stream.alloc_zeros::<u8>(ws_bytes)?,
            weights: std::collections::HashMap::new(),
            shapes: std::collections::HashMap::new(),
            chunk,
            resident_bytes: 0,
        }));
        Ok(())
    }

    /// Bytes of fp16 weight copies this object reads so far. Copies are
    /// shared between objects given the same weight, so the sum over objects
    /// overstates what is resident.
    pub fn library_resident_bytes(&self) -> usize {
        self.library
            .as_ref()
            .map_or(0, |l| l.lock().expect("library lock").resident_bytes)
    }

    /// One Q8_0 contraction through cuBLASLt. See [`Self::enable_library`].
    #[allow(clippy::too_many_arguments)]
    fn library_gemm(
        &self,
        library: &std::sync::Mutex<Library>,
        stream: &Arc<CudaStream>,
        q: &CudaSlice<i8>,
        scales: &CudaSlice<u16>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        tokens: usize,
        n_rows: usize,
        k: usize,
    ) -> Result<(), HgemmError> {
        use cudarc::cublaslt::{result as lt, sys};
        use cudarc::driver::{DevicePtr, DevicePtrMut};
        let mut guard = library.lock().expect("library lock");
        let lib = &mut *guard;
        let key = q.device_ptr(stream).0;
        if !lib.weights.contains_key(&key) {
            let elements = n_rows * k;
            let mut table = LIBRARY_COPIES.lock().expect("copy table lock");
            let table = table.get_or_insert_with(Default::default);
            table.retain(|_, copy| copy.strong_count() > 0);
            if let Some(shared) = table.get(&key).and_then(std::sync::Weak::upgrade) {
                need("shared fp16 weight", shared.len(), elements)?;
                lib.resident_bytes += elements * 2;
                lib.weights.insert(key, shared);
            }
        }
        if !lib.weights.contains_key(&key) {
            let elements = n_rows * k;
            let mut w16 = stream.alloc_zeros::<u16>(elements)?;
            let cfg = LaunchConfig {
                grid_dim: ((elements / 4).div_ceil(256) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let n_i = elements as i64;
            let mut b = stream.launch_builder(&self.q8_to_half_w);
            b.arg(q).arg(scales).arg(&mut w16).arg(&n_i);
            // SAFETY: `q` holds `n_rows * k` codes and `scales` one per 32
            // (checked by the caller); `w16` was allocated at that length and
            // the grid masks every index past it.
            unsafe { b.launch(cfg) }?;
            lib.resident_bytes += elements * 2;
            let w16 = Arc::new(w16);
            LIBRARY_COPIES
                .lock()
                .expect("copy table lock")
                .get_or_insert_with(Default::default)
                .insert(key, Arc::downgrade(&w16));
            lib.weights.insert(key, w16);
        }
        let calls = if lib.chunk == 0 {
            1
        } else {
            tokens.div_ceil(lib.chunk)
        };
        let per_call = tokens.div_ceil(calls);
        let (alpha, beta) = (1.0f32, 0.0f32);
        let mut done = 0;
        while done < tokens {
            let t = per_call.min(tokens - done);
            let shape_key = (n_rows, k, t);
            if !lib.shapes.contains_key(&shape_key) {
                // `w16` is `[N][K]` row-major, which is a column-major K x N
                // matrix; transposed it is the N x K left operand. The staged
                // activations are K x T the same way, and the N x T product
                // in column-major order is `out[t][n]`.
                let a = lt::create_matrix_layout(
                    sys::cudaDataType_t::CUDA_R_16F,
                    k as u64,
                    n_rows as u64,
                    k as i64,
                )?;
                let b = lt::create_matrix_layout(
                    sys::cudaDataType_t::CUDA_R_16F,
                    k as u64,
                    t as u64,
                    k as i64,
                )?;
                let c = lt::create_matrix_layout(
                    sys::cudaDataType_t::CUDA_R_32F,
                    n_rows as u64,
                    t as u64,
                    n_rows as i64,
                )?;
                // SAFETY: every handle is live.
                let heuristic = unsafe {
                    lt::get_matmul_algo_heuristic(lib.handle, lib.desc, a, b, c, c, lib.pref)
                }?;
                lib.shapes.insert(
                    shape_key,
                    LibraryShape {
                        a,
                        b,
                        c,
                        algo: heuristic.algo,
                    },
                );
            }
            let shape = &lib.shapes[&shape_key];
            let w16 = &lib.weights[&key];
            let (a_ptr, _ra) = w16.as_ref().device_ptr(stream);
            let xs = x.slice(done * k..(done + t) * k);
            let (b_ptr, _rb) = xs.device_ptr(stream);
            let mut os = out.slice_mut(done * n_rows..(done + t) * n_rows);
            let (c_ptr, _rc) = os.device_ptr_mut(stream);
            let (ws_ptr, _rw) = lib.workspace.device_ptr_mut(stream);
            // SAFETY: `w16` is `n_rows * k` fp16, the activation view `t * k`
            // fp16 and the output view `t * n_rows` fp32, matching the three
            // layouts; the workspace is the size the heuristic was offered.
            unsafe {
                lt::matmul(
                    lib.handle,
                    lib.desc,
                    (&alpha) as *const f32 as *const core::ffi::c_void,
                    (&beta) as *const f32 as *const core::ffi::c_void,
                    a_ptr as *const core::ffi::c_void,
                    shape.a,
                    b_ptr as *const core::ffi::c_void,
                    shape.b,
                    c_ptr as *const core::ffi::c_void,
                    shape.c,
                    c_ptr as *mut core::ffi::c_void,
                    shape.c,
                    (&shape.algo) as *const sys::cublasLtMatmulAlgo_t,
                    ws_ptr as *mut core::ffi::c_void,
                    LIBRARY_WORKSPACE_BYTES,
                    stream.cu_stream() as *mut _,
                )?;
            }
            done += t;
        }
        Ok(())
    }

    /// Round `n` fp32 values to fp16 bits.
    pub fn to_half(
        &self,
        stream: &Arc<CudaStream>,
        x: &CudaSlice<f32>,
        y: &mut CudaSlice<u16>,
        n: usize,
    ) -> Result<(), HgemmError> {
        need("to_half x", x.len(), n)?;
        need("to_half y", y.len(), n)?;
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: ((n as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_i = n as i64;
        let mut b = stream.launch_builder(&self.to_half);
        b.arg(x).arg(&mut *y).arg(&n_i);
        // SAFETY: both buffers hold at least `n` elements (checked above) and
        // the grid masks every index past `n`.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }

    /// The launch shape for `tokens x n_rows x k`, from wave arithmetic.
    ///
    /// A 256-row tile halves the activation traffic per weight but runs one
    /// block an SM; the 128-row tile runs two and hides more latency. Measured
    /// at the 27B's shapes (512 tokens, clocks warmed), the narrow tile wins
    /// up to about two and a half waves of the wide one — 10,240 rows at 2.2
    /// waves runs 0.98 ms narrow against 1.06 wide — and loses above it:
    /// 12,288 rows at 2.7 waves is 1.11 ms wide against 1.20 narrow.
    ///
    /// Then the split. A grid of `b` blocks over `slots` resident ones takes
    /// `ceil(b / slots)` rounds, so 160 blocks on 144 slots cost two rounds
    /// for 1.1 rounds of work; splitting the contraction `s` ways makes that
    /// `ceil(s * b / slots) / s` rounds of a full-K block, plus the partials'
    /// round trip, priced at 8% of a round per extra split. Only a grid under
    /// 1.25 waves is considered at all: above it the tail is cheaper than the
    /// model says and every split measured slower (10,240 rows: 0.98 ms whole,
    /// 1.02 / 1.11 / 1.15 split 2 / 3 / 4). Below it the 27B's FFN down
    /// projection goes 1.87 -> 1.61 ms and its 1,024-row k/v 0.20 -> 0.13.
    pub fn plan(&self, tokens: usize, n_rows: usize, k: usize) -> HgemmPlan {
        let m_tiles = tokens.div_ceil(HGEMM_BM);
        let wide = 2 * n_rows.div_ceil(256) * m_tiles >= 5 * self.sms;
        let (blocks, slots) = if wide {
            (n_rows.div_ceil(256) * m_tiles, self.sms)
        } else {
            (n_rows.div_ceil(128) * m_tiles, 2 * self.sms)
        };
        let kblocks = k / HGEMM_BK;
        // Splits start on a scale8 boundary and the partials are stored in
        // pairs; anything else runs whole.
        if blocks == 0
            || 4 * blocks >= 5 * slots
            || !kblocks.is_multiple_of(8)
            || !n_rows.is_multiple_of(2)
        {
            return HgemmPlan { wide, splits: 1 };
        }
        let cost =
            |s: usize| (s * blocks).div_ceil(slots) as f64 / s as f64 + 0.08 * (s - 1) as f64;
        let splits = (1..=MAX_SPLITS)
            .map(|s| Self::effective_splits(kblocks, s))
            .min_by(|&a, &b| cost(a).total_cmp(&cost(b)).then(a.cmp(&b)))
            .unwrap_or(1);
        HgemmPlan { wide, splits }
    }

    /// The split count `s` requested becomes, once each split is rounded up
    /// to a whole number of 8-block scale groups.
    fn effective_splits(kblocks: usize, s: usize) -> usize {
        kblocks.div_ceil(Self::kps(kblocks, s))
    }

    /// K-blocks per split: a multiple of 8, at least 8.
    fn kps(kblocks: usize, splits: usize) -> usize {
        kblocks.div_ceil(splits).next_multiple_of(8).max(8)
    }

    /// The fp32 workspace, in elements, that [`Self::gemm`] needs to split
    /// any `tokens <= max_tokens` launch of this shape: allocate it once at
    /// construction and the forward pass never has to.
    pub fn workspace_elems(&self, max_tokens: usize, n_rows: usize, k: usize) -> usize {
        (1..=max_tokens.div_ceil(HGEMM_BM))
            .map(|m_tiles| {
                let t = (m_tiles * HGEMM_BM).min(max_tokens);
                let p = self.plan(t, n_rows, k);
                if p.splits > 1 {
                    p.splits * t * n_rows
                } else {
                    0
                }
            })
            .max()
            .unwrap_or(0)
    }

    /// `out[m][n] (+)= sum_k x[m][k] * half(w)[n][k]` for `m < tokens`,
    /// `n < n_rows`; `out` rows are `ldo` apart. With `accumulate` the result
    /// is added to what `out` holds (a residual), otherwise it overwrites it.
    ///
    /// Shaped by [`Self::plan`]. A split needs `workspace`; without one, or
    /// with one too short, the launch runs whole — slower, same arithmetic
    /// class, never wrong.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        workspace: Option<&mut CudaSlice<f32>>,
        tokens: usize,
        n_rows: usize,
        k: usize,
        ldo: usize,
        accumulate: bool,
    ) -> Result<(), HgemmError> {
        if let (Some(library), HalfWeight::Q8_0 { q, scales }) = (self.library.as_ref(), w)
            && !accumulate
            && ldo == n_rows
            && tokens > 0
            && n_rows > 0
        {
            need("gemm x", x.len(), tokens * k)?;
            need("gemm out", out.len(), tokens * n_rows)?;
            need("gemm q8_0 weights", q.len(), n_rows * k)?;
            need("gemm q8_0 scales", scales.len(), n_rows * k / 32)?;
            return self.library_gemm(library, stream, q, scales, x, out, tokens, n_rows, k);
        }
        let mut plan = self.plan(tokens, n_rows, k);
        if workspace
            .as_ref()
            .is_none_or(|ws| ws.len() < plan.splits * tokens * n_rows)
        {
            plan.splits = 1;
        }
        self.gemm_with_plan(
            stream, w, x, out, workspace, tokens, n_rows, k, ldo, accumulate, plan,
        )
    }

    /// [`Self::gemm`] with the shape chosen by the caller. Each output's
    /// contraction is the same products in the same per-split order whatever
    /// the tile; a split changes where the fp32 sum is broken, which is why
    /// the differential test covers every plan rather than trusting one.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_with_plan(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        workspace: Option<&mut CudaSlice<f32>>,
        tokens: usize,
        n_rows: usize,
        k: usize,
        ldo: usize,
        accumulate: bool,
        plan: HgemmPlan,
    ) -> Result<(), HgemmError> {
        if !k.is_multiple_of(HGEMM_BK) {
            return Err(HgemmError::RaggedContraction { k });
        }
        if ldo < n_rows || !ldo.is_multiple_of(2) {
            return Err(HgemmError::Stride { ldo, n: n_rows });
        }
        need("gemm x", x.len(), tokens * k)?;
        need(
            "gemm out",
            out.len(),
            tokens.saturating_sub(1) * ldo + n_rows,
        )?;
        match w {
            HalfWeight::Q8_0 { q, scales } => {
                need("gemm q8_0 weights", q.len(), n_rows * k)?;
                need("gemm q8_0 scales", scales.len(), n_rows * k / 32)?;
            }
            HalfWeight::Bf16 { bytes, .. } => {
                need("gemm bf16 weights", bytes.len(), n_rows * k * 2)?
            }
            HalfWeight::Nvfp4 { bytes, .. } => {
                if !k.is_multiple_of(64) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                need("gemm nvfp4 weights", bytes.len(), n_rows * k / 64 * 36)?
            }
            HalfWeight::Iq2S { .. } | HalfWeight::Q2_0 { .. } => {
                return Err(HgemmError::Unsupported(
                    "IQ2_S and Q2_0 weights are contracted by the grouped and decode GEMMs only",
                ));
            }
        }
        if tokens == 0 || n_rows == 0 {
            return Ok(());
        }
        let kblocks = k / HGEMM_BK;
        let split = plan.splits > 1;
        if split && (!kblocks.is_multiple_of(8) || !n_rows.is_multiple_of(2)) {
            return Err(HgemmError::Stride { ldo, n: n_rows });
        }
        let kps = if split {
            Self::kps(kblocks, plan.splits)
        } else {
            kblocks
        };
        let splits = kblocks.div_ceil(kps);
        let mut workspace = if split {
            let ws = workspace.ok_or(HgemmError::Length {
                what: "gemm split-K workspace",
                need: splits * tokens * n_rows,
                got: 0,
            })?;
            need("gemm split-K workspace", ws.len(), splits * tokens * n_rows)?;
            Some(ws)
        } else {
            None
        };

        let m_tiles = tokens.div_ceil(HGEMM_BM);
        let bn = if plan.wide { 256 } else { 128 };
        let (func, exponent) = match (w, plan.wide) {
            (HalfWeight::Q8_0 { .. }, true) => (&self.q8_256, 0),
            (HalfWeight::Q8_0 { .. }, false) => (&self.q8_128, 0),
            (HalfWeight::Bf16 { exponent, .. }, true) => (&self.bf16_256, exponent),
            (HalfWeight::Bf16 { exponent, .. }, false) => (&self.bf16_128, exponent),
            (HalfWeight::Nvfp4 { .. }, true) => (&self.nv_256, 0),
            (HalfWeight::Nvfp4 { .. }, false) => (&self.nv_128, 0),
            (HalfWeight::Iq2S { .. } | HalfWeight::Q2_0 { .. }, _) => {
                unreachable!("rejected above")
            }
        };
        let cfg = LaunchConfig {
            grid_dim: (n_rows.div_ceil(bn) as u32, m_tiles as u32, splits as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (m_i, n_i, k_i, l_i, a_i, kps_i) = (
            tokens as i32,
            n_rows as i32,
            k as i32,
            ldo as i32,
            i32::from(accumulate),
            kps as i32,
        );
        let wscale = 2f32.powi(exponent);
        let alpha = match w {
            HalfWeight::Nvfp4 { scale, .. } => scale,
            _ => 2f32.powi(-exponent),
        };
        {
            let mut b = stream.launch_builder(func);
            match w {
                HalfWeight::Q8_0 { q, scales } => b.arg(q).arg(scales),
                // The bf16 entry points never read `ws`; any device pointer
                // will do.
                HalfWeight::Bf16 { bytes, .. }
                | HalfWeight::Nvfp4 { bytes, .. }
                | HalfWeight::Iq2S { bytes, .. }
                | HalfWeight::Q2_0 { bytes, .. } => b.arg(bytes).arg(x),
            };
            b.arg(x).arg(&mut *out);
            // Unsplit launches never touch `part`; any device pointer will do.
            match workspace.as_mut() {
                Some(ws) => b.arg(&mut **ws),
                None => b.arg(x),
            };
            b.arg(&m_i)
                .arg(&n_i)
                .arg(&k_i)
                .arg(&l_i)
                .arg(&a_i)
                .arg(&alpha)
                .arg(&wscale)
                .arg(&kps_i);
            // SAFETY: every buffer was length-checked against the launch shape
            // above — the workspace against `splits * tokens * n_rows` — the
            // kernel masks rows past `tokens` and columns past `n_rows`, and
            // `kps` whole k-blocks per split cover `k` exactly once.
            unsafe { b.launch(cfg) }?;
        }
        if let Some(ws) = workspace {
            let pairs = (tokens * n_rows / 2) as u32;
            let cfg = LaunchConfig {
                grid_dim: (pairs.div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let s_i = splits as i32;
            let mut b = stream.launch_builder(&self.reduce);
            b.arg(&*ws)
                .arg(&mut *out)
                .arg(&m_i)
                .arg(&n_i)
                .arg(&l_i)
                .arg(&s_i)
                .arg(&a_i);
            // SAFETY: `ws` holds `splits * tokens * n_rows` partials, `n_rows`
            // is even so every pair is in one row, and `out` holds `tokens`
            // rows of stride `ldo >= n_rows`; the grid stops at the last pair.
            unsafe { b.launch(cfg) }?;
        }
        Ok(())
    }

    /// One contraction per 128-token tile, each against the matrix its
    /// owner names in a stack of `stack` equally shaped ones:
    /// `out[m][n] = scale(owner) * sum_k x[m][k] * half(w[owner])[n][k]` for
    /// the rows `m` of every tile whose `owners` entry is not negative.
    /// Rows of other tiles are left as they were.
    ///
    /// `w` is the whole stack in one of the formats [`Self::gemm`] takes;
    /// an [`HalfWeight::Nvfp4`] `scale` applies to every matrix, on top of
    /// `scales[owner]` when that is given. The launch covers `owners.len()`
    /// tiles whatever they hold, so nothing about it depends on the routing.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_grouped(
        &self,
        stream: &Arc<CudaStream>,
        w: HalfWeight<'_>,
        stack: usize,
        owners: &CudaSlice<i32>,
        scales: Option<&CudaSlice<f32>>,
        x: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        n_rows: usize,
        k: usize,
        wide: bool,
    ) -> Result<(), HgemmError> {
        if !k.is_multiple_of(HGEMM_BK) {
            return Err(HgemmError::RaggedContraction { k });
        }
        let tiles = owners.len();
        let tokens = tiles * HGEMM_BM;
        need("grouped gemm x", x.len(), tokens * k)?;
        need("grouped gemm out", out.len(), tokens * n_rows)?;
        if let Some(s) = scales {
            need("grouped gemm scales", s.len(), stack)?;
        }
        let (format, exponent, factor, wstride, wsstride) = match w {
            HalfWeight::Q8_0 { q, scales } => {
                need("grouped gemm q8_0 weights", q.len(), stack * n_rows * k)?;
                need(
                    "grouped gemm q8_0 scales",
                    scales.len(),
                    stack * n_rows * k / 32,
                )?;
                (0, 0, 1.0, n_rows * k, n_rows * k / 32)
            }
            HalfWeight::Bf16 { bytes, exponent } => {
                need(
                    "grouped gemm bf16 weights",
                    bytes.len(),
                    stack * n_rows * k * 2,
                )?;
                (1, exponent, 1.0, n_rows * k * 2, 0)
            }
            HalfWeight::Nvfp4 {
                bytes,
                scale,
                partner,
            } => {
                if !k.is_multiple_of(64) || (partner != 0 && !nv4_tiles_fit(n_rows, partner)) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                let per = n_rows * k / 64 * 36;
                need("grouped gemm nvfp4 weights", bytes.len(), stack * per)?;
                // The kernel reads the partner distance where the Q8_0
                // entries read a scale stride.
                (2, 0, scale, per, partner)
            }
            HalfWeight::Iq2S {
                bytes,
                grid,
                scale,
                partner,
            } => {
                if !k.is_multiple_of(256) || !nv4_tiles_fit(n_rows, partner) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                let per = n_rows * k / 256 * IQ2S_BLOCK_BYTES;
                need("grouped gemm iq2_s weights", bytes.len(), stack * per)?;
                need("iq2_s codebook", grid.len(), 1024)?;
                (3, 0, scale, per, partner)
            }
            HalfWeight::Q2_0 {
                bytes,
                scale,
                partner,
            } => {
                if !k.is_multiple_of(64) || !nv4_tiles_fit(n_rows, partner) {
                    return Err(HgemmError::RaggedContraction { k });
                }
                let per = n_rows * k / 64 * Q2_0_BLOCK_BYTES;
                need("grouped gemm q2_0 weights", bytes.len(), stack * per)?;
                (4, 0, scale, per, partner)
            }
        };
        if tiles == 0 || n_rows == 0 {
            return Ok(());
        }
        let bn = if wide { 256 } else { 128 };
        let cfg = LaunchConfig {
            grid_dim: (n_rows.div_ceil(bn) as u32, tiles as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (m_i, n_i, k_i) = (tokens as i32, n_rows as i32, k as i32);
        let (wstride, wsstride) = (wstride as i64, wsstride as i64);
        let wscale = 2f32.powi(exponent);
        let alpha = 2f32.powi(-exponent) * factor;
        let null = 0u64;
        let mut b = stream.launch_builder(&self.grouped[format][usize::from(wide)]);
        match w {
            HalfWeight::Q8_0 { q, scales } => b.arg(q).arg(scales),
            // The IQ2_S entry points read the codebook there.
            HalfWeight::Iq2S { bytes, grid, .. } => b.arg(bytes).arg(grid),
            // No other entry point reads `ws`.
            HalfWeight::Bf16 { bytes, .. }
            | HalfWeight::Nvfp4 { bytes, .. }
            | HalfWeight::Q2_0 { bytes, .. } => b.arg(bytes).arg(x),
        };
        b.arg(x).arg(&mut *out).arg(owners);
        match scales {
            Some(s) => b.arg(s),
            None => b.arg(&null),
        };
        b.arg(&wstride)
            .arg(&wsstride)
            .arg(&m_i)
            .arg(&n_i)
            .arg(&k_i)
            .arg(&alpha)
            .arg(&wscale);
        // SAFETY: the stack was length-checked for every owner below `stack`
        // (the caller's routing names no other), `x` and `out` for every
        // tile, and the kernel masks columns past `n_rows`.
        unsafe { b.launch(cfg) }?;
        Ok(())
    }
}

#[cfg(test)]
mod tile_major_tests {
    use super::{nv4_tile_major, nv4_tiles_fit};

    /// Every stored byte lands once, where the kernels' address map reads
    /// it: record `g * 4 + t` of the tile's chunk, the partner's half
    /// eight bytes on, scales after the thirty-two records.
    #[test]
    fn tile_major_is_a_permutation_the_address_map_inverts() {
        let (rows, k) = (32usize, 128usize);
        let chunks = k / 64;
        // A byte that names its own place: wraps, so compare by position.
        let src: Vec<u8> = (0..rows * chunks * 36)
            .map(|i| (i * 7 + i / 251) as u8)
            .collect();
        for partner in [8, rows / 2] {
            assert!(nv4_tiles_fit(rows, partner));
            let mut dst = vec![0u8; src.len()];
            nv4_tile_major(&src, &mut dst, rows, k, partner);
            let mut hist = [[0usize; 256]; 2];
            for (a, b) in src.iter().zip(&dst) {
                hist[0][*a as usize] += 1;
                hist[1][*b as usize] += 1;
            }
            assert_eq!(hist[0], hist[1], "partner {partner}: not a permutation");
            for n in 0..rows {
                let hb = if partner == 8 {
                    (n >> 3) & 1
                } else {
                    usize::from(n >= partner)
                };
                let r = if partner == 8 { n } else { n - hb * partner };
                let tile = if partner == 8 { n >> 4 } else { r >> 3 };
                for c in 0..chunks {
                    let blk = &src[(n * chunks + c) * 36..][..36];
                    let tb = &dst[(tile * chunks + c) * 576..][..576];
                    for sb in 0..4 {
                        let rec = (r & 7) * 4 + sb;
                        assert_eq!(tb[rec * 16 + hb * 8..][..8], blk[4 + sb * 8..][..8]);
                        assert_eq!(tb[512 + rec * 2 + hb], blk[sb]);
                    }
                }
            }
        }
        assert!(!nv4_tiles_fit(130, 8) && !nv4_tiles_fit(32, 4));
    }
}
