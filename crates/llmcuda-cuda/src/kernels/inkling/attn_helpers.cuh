extern "C" {

__device__ __forceinline__ void am_mma(float* d, unsigned a0, unsigned a1, unsigned b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// A pair of fp32 as two binary16 pairs, `hi` the nearest binary16 and `lo`
// the binary16 of what that rounding dropped: hi + lo carries about 22
// bits. One binary16 a query element moved a score by ~1e-3 (the logits
// reach +-45 before the scale), which the fp32 scalar kernel and llama.cpp
// do not do.
__device__ __forceinline__ void am_split2(float lo, float hi, unsigned& H, unsigned& L) {
    unsigned short l, h, rl, rh;
    float bl, bh;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l) : "f"(lo));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(hi));
    asm("cvt.f32.f16 %0, %1;" : "=f"(bl) : "h"(l));
    asm("cvt.f32.f16 %0, %1;" : "=f"(bh) : "h"(h));
    const float dl = lo - bl, dh = hi - bh;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(rl) : "f"(dl));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(rh) : "f"(dh));
    H = (unsigned)l | ((unsigned)h << 16);
    L = (unsigned)rl | ((unsigned)rh << 16);
}

// Four int8 to two fp16 pairs times one fp16 scale (both halves of `s2`):
// hg_dequant4 of the fp16 GEMM, the one rounding the correctly rounded fp16
// of q * d.
__device__ __forceinline__ void am_q8x4(unsigned q, unsigned s2, unsigned& lo, unsigned& hi) {
    q ^= 0x80808080u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(q), "r"(0x64646464u), "r"(0x5150u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(q), "r"(0x64646464u), "r"(0x5352u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64806480u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(s2));
}

// A q8_0 cache row is `kv_heads * 136` bytes: every head's 128 int8, then
// every head's four fp16 scales, one a 32-element block (the Q8_0 block).
//
// Dims [32t, 32t + 32) of head `kv` of row `row` - one block - as the
// sixteen fp16 pairs the binary16 cache holds there.
__device__ __forceinline__ void am_keys_q8(const void* cache, long long row, int kv_heads,
                                           int kv, int t, uint4& k0, uint4& k1, uint4& k2,
                                           uint4& k3) {
    const unsigned char* base = (const unsigned char*)cache + row * (kv_heads * 136);
    const uint4* qp = (const uint4*)(base + kv * 128 + 32 * t);
    const uint4 a = qp[0], b = qp[1];
    unsigned s = *(const unsigned short*)(base + kv_heads * 128 + (kv * 4 + t) * 2);
    s |= s << 16;
    am_q8x4(a.x, s, k0.x, k0.y);
    am_q8x4(a.y, s, k0.z, k0.w);
    am_q8x4(a.z, s, k1.x, k1.y);
    am_q8x4(a.w, s, k1.z, k1.w);
    am_q8x4(b.x, s, k2.x, k2.y);
    am_q8x4(b.y, s, k2.z, k2.w);
    am_q8x4(b.z, s, k3.x, k3.y);
    am_q8x4(b.w, s, k3.z, k3.w);
}

// Dims [16g, 16g + 16) of head `kv` of row `row` as eight fp16 pairs.
__device__ __forceinline__ void am_vals_q8(const void* cache, long long row, int kv_heads,
                                           int kv, int g, unsigned* w) {
    const unsigned char* base = (const unsigned char*)cache + row * (kv_heads * 136);
    const uint4 a = *(const uint4*)(base + kv * 128 + 16 * g);
    unsigned s = *(const unsigned short*)(base + kv_heads * 128 + (kv * 4 + (g >> 1)) * 2);
    s |= s << 16;
    am_q8x4(a.x, s, w[0], w[1]);
    am_q8x4(a.y, s, w[2], w[3]);
    am_q8x4(a.z, s, w[4], w[5]);
    am_q8x4(a.w, s, w[6], w[7]);
}

// Rows of binary16 keys or values (`[rows][kv_heads * 128]`) quantized into
// q8_0 cache rows: per 32-element block d = amax / 127 and q = round(x / d),
// llama.cpp's quantize_row_q8_0_ref. Row `r` goes to `dst + r * row bytes`,
// or with `ptrs` to position `pos[r]` of the cache `ptrs[r * 6 + which]`
// names (a decode step's rows, each in its own sequence), at cache row
// `pos[r] & mask`.
//
// One thread a block. grid: ceil(rows * kv_heads * 4 / 128), 128 threads.
extern "C" __global__ void __launch_bounds__(128) ink_kv_q8_rows(
    const unsigned short* __restrict__ src, unsigned char* __restrict__ dst,
    const unsigned long long* __restrict__ ptrs, const int* __restrict__ pos,
    int rows, int kv_heads, int which, int mask
) {
    const int blocks = kv_heads * 4;
    const int idx = blockIdx.x * 128 + threadIdx.x;
    const int row = idx / blocks, b = idx - row * blocks;
    if (row >= rows) return;
    const unsigned short* x = src + (long long)row * kv_heads * 128 + b * 32;
    float v[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        asm("cvt.f32.f16 %0, %1;" : "=f"(v[i]) : "h"(x[i]));
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    unsigned char* out = ptrs
        ? (unsigned char*)ptrs[row * 6 + which] + (long long)(pos[row] & mask) * (kv_heads * 136)
        : dst + (long long)row * (kv_heads * 136);
    unsigned w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned word = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = (int)roundf(v[i * 4 + j] * id);
            word |= ((unsigned)q & 0xFFu) << (8 * j);
        }
        w[i] = word;
    }
    *(uint4*)(out + b * 32) = make_uint4(w[0], w[1], w[2], w[3]);
    *(uint4*)(out + b * 32 + 16) = make_uint4(w[4], w[5], w[6], w[7]);
    unsigned short dh;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(dh) : "f"(d));
    *(unsigned short*)(out + blocks * 32 + b * 2) = dh;
}

}  // extern "C"

