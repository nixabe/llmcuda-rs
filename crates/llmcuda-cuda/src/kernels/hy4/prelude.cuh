// Hy4.1-flash latent attention on sm_75: what the fragments share.
//
// The geometry is the architecture's and fixed: a cache row is 512 elements
// of latent and 64 of rotated key, a query head 192 + 64, an indexer head
// 128. The head count is a parameter: a card of a tensor-parallel set holds
// a run of the heads and every cache row whole.
//
// `rows` describes a pass, four ints a row:
//   x  the row's position, an index in its sequence
//   y  its sequence, an entry of every layer's `slots`
//   z  the pass row its sequence's rows start at
//   w  the pass row they end before
// A sequence's rows are consecutive and in order.
//
// `slots` is a layer's caches, three addresses a sequence: the latent cache,
// the keys of the complete pools, the ring of the open pool's members.

#define HY_NOPE 192
#define HY_ROPE 64
#define HY_QUERY 256
#define HY_LATENT 512
#define HY_KEY 576
#define HY_VALUE 256
#define HY_POOL 4
#define HY_PICKS 511
#define HY_IX_HEADS 16
#define HY_IX_DIM 128
// Positions the ring of indexer members holds, and the floats of one: its
// value, its gate, and its rotation.
#define HY_OPEN 32
#define HY_OPEN_ROW (2 * HY_IX_DIM + HY_ROPE)
// 1 / sqrt(256)
#define HY_SCALE 0.0625f
// Bytes of four consecutive q8_0 cache rows: 4 x 576 codes, then for each of
// the 18 blocks of a row the four rows' binary16 scales.
#define HY_Q8_POOL 2448
#define HY_Q8_SCALES 2304
#define HY_LOWEST -1.0e30f

__device__ __forceinline__ void hy_mma(float* d, unsigned a0, unsigned a1, unsigned b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ unsigned short hy_f2h(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float hy_h2f(unsigned h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((unsigned short)h));
    return f;
}

__device__ __forceinline__ unsigned hy_pack(float lo, float hi) {
    return (unsigned)hy_f2h(lo) | ((unsigned)hy_f2h(hi) << 16);
}

// Sixteen bytes of device memory, loaded here and now.
__device__ __forceinline__ uint4 hy_ask16(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// Two numbers within HY_FIXED of zero as sixteen bits each, to the nearest
// whole one: what a split read, in steps of its largest element over
// HY_FIXED. A split's mean is of fewer keys than the whole and so larger, and
// in binary16 their rounding was more than all other of a layer's together.
#define HY_FIXED 32767.0f
#define HY_FIXED_ZERO 8421376.0f
__device__ __forceinline__ unsigned hy_fix(float a, float b) {
    const unsigned x = __float_as_uint(a + HY_FIXED_ZERO), y = __float_as_uint(b + HY_FIXED_ZERO);
    return (x & 0xffffu) | (y << 16);
}
__device__ __forceinline__ float hy_unfix(unsigned half) {
    return __uint_as_float(0x4b000000u | half) - HY_FIXED_ZERO;
}

// Four int8 to two binary16 pairs times the binary16 scale in both halves of
// `s2`: `hg_dequant4` of the fp16 GEMM, the one rounding that of q * d.
__device__ __forceinline__ void hy_q8x4(unsigned q, unsigned s2, unsigned& lo, unsigned& hi) {
    q ^= 0x80808080u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(q), "r"(0x64646464u), "r"(0x5150u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(q), "r"(0x64646464u), "r"(0x5352u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64806480u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(s2));
}

// Where a sequence's pool keys lie: eight pools together, `[4][8][4]` of 16
// bytes — a stretch of the contraction, the pool, a lane quarter — so that a
// warp's load is one run of 512 bytes. Pool by pool the same load was half of
// each of sixteen lines, and the walk 18% slower with every key in L1.
__device__ __forceinline__ long long hy_pool_at(int pool, int stretch, int quarter) {
    return ((long long)(pool >> 3) << 11) + (stretch << 9) + ((pool & 7) << 6) + (quarter << 4);
}

// Two neighbours turned by one (cos, sin).
__device__ __forceinline__ float2 hy_turn(float a, float b, float2 cs) {
    return make_float2(a * cs.x - b * cs.y, a * cs.y + b * cs.x);
}

// The sum of `v` over a warp.
__device__ __forceinline__ float hy_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

// The rotation of every pass row, `[rows][32]` of (cos, sin), at the sparse
// layers' base and at the window layers'. Pair `i` takes the row's t, y, x in
// turn over thirty pairs and t on the last two. The angle is fp64: in fp32 it
// is off by up to 0.03 of a radian at a million positions.
//
// `freqs`: `[2][32]` fp64, `base^(-i / 32)`. grid: (rows,). block: 32.
extern "C" __global__ void hy4_turns(
    const int* __restrict__ positions, const double* __restrict__ freqs,
    float2* __restrict__ sparse, float2* __restrict__ window
) {
    const int row = blockIdx.x, i = threadIdx.x;
    const int axis = i < 30 ? i % 3 : 0;
    const double at = (double)positions[row * 3 + axis];
    double s, c;
    sincos(at * freqs[i], &s, &c);
    sparse[(long long)row * 32 + i] = make_float2((float)c, (float)s);
    sincos(at * freqs[32 + i], &s, &c);
    window[(long long)row * 32 + i] = make_float2((float)c, (float)s);
}

// A pass's cache rows from `kv_a`'s output, `[rows][576]`: the latent
// RMS-normalized, the key part turned, written at each row's position of its
// own sequence's cache — `position % ring` where `ring` is not zero.
//
// Q8: the row as q8_0, llama.cpp's `quantize_row_q8_0_ref` a block of 32:
// d = amax / 127, q = round(x / d). A block is eight threads.
//
// block: at least 160 threads, the first 144 with four elements each.
template <bool Q8>
__device__ __forceinline__ void hy4_append_row(
    int row, const float* __restrict__ kv, const float* __restrict__ norm,
    const float2* __restrict__ turns, const int4* __restrict__ rows,
    const unsigned long long* __restrict__ slots, float eps, int ring
) {
    __shared__ float sums[4];
    const int i = threadIdx.x, warp = i >> 5;
    const bool live = i < HY_KEY / 4;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) v = *(const float4*)(kv + (long long)row * HY_KEY + i * 4);
    const float mine = hy_warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if (warp < 4 && (i & 31) == 0) sums[warp] = mine;
    __syncthreads();
    if (i < HY_LATENT / 4) {
        const float mean = (sums[0] + sums[1] + sums[2] + sums[3]) * (1.0f / HY_LATENT);
        const float inv = 1.0f / sqrtf(mean + eps);
        const float4 w = *(const float4*)(norm + i * 4);
        v = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
    } else if (live) {
        const float2* cs = turns + (long long)row * 32 + (i - HY_LATENT / 4) * 2;
        const float2 a = hy_turn(v.x, v.y, cs[0]), b = hy_turn(v.z, v.w, cs[1]);
        v = make_float4(a.x, a.y, b.x, b.y);
    }
    const int4 r = rows[row];
    const int at = ring > 0 ? r.x % ring : r.x;
    unsigned char* cache = (unsigned char*)slots[r.y * 3];
    if (!Q8) {
        if (live)
            *(uint2*)(cache + (long long)at * (HY_KEY * 2) + i * 8) =
                make_uint2(hy_pack(v.x, v.y), hy_pack(v.z, v.w));
        return;
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    if (!live) return;
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const int member = at & 3, block = i >> 3;
    unsigned char* pool = cache + (long long)(at >> 2) * HY_Q8_POOL;
    *(unsigned*)(pool + member * HY_KEY + i * 4) =
        ((unsigned)(int)roundf(v.x * id) & 0xffu) |
        (((unsigned)(int)roundf(v.y * id) & 0xffu) << 8) |
        (((unsigned)(int)roundf(v.z * id) & 0xffu) << 16) |
        (((unsigned)(int)roundf(v.w * id) & 0xffu) << 24);
    if ((i & 7) == 0)
        *(unsigned short*)(pool + HY_Q8_SCALES + (block * 4 + member) * 2) = hy_f2h(d);
}

extern "C" __global__ void __launch_bounds__(160) hy4_append_half(
    const float* kv, const float* norm, const float2* turns, const int4* rows,
    const unsigned long long* slots, float eps, int ring
) {
    hy4_append_row<false>(blockIdx.x, kv, norm, turns, rows, slots, eps, ring);
}

extern "C" __global__ void __launch_bounds__(160) hy4_append_q8(
    const float* kv, const float* norm, const float2* turns, const int4* rows,
    const unsigned long long* slots, float eps, int ring
) {
    hy4_append_row<true>(blockIdx.x, kv, norm, turns, rows, slots, eps, ring);
}
