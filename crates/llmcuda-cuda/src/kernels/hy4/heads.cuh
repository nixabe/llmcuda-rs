// A matrix a head: `k_b` on the way into the latent, `v_b` on the way out.
//
// `[T][H][K] -> [T][H][M]`, head h of every row through its own `[M][K]` of
// Q8_0, split: the codes contiguous, one binary16 scale a 32-element block.
//
// A block is one head and NT consecutive pass rows. Their inputs are staged
// in shared memory as binary16 and stay; each warp walks bands of sixteen
// output rows, reading a band's weights once for all NT. A lane quarter t
// owns elements [16t, 16t + 16) of every 64 on both operands, so a weight
// row's share is one 16-byte load.
//
// The weights are most of what a narrow pass reads and nothing it computes
// decides their addresses, so they are asked for a step ahead, and the first
// before the inputs: a block then waits for memory once.
//
// grid: (ceil(rows / NT), H, parts), so that the blocks beside each other
// read one head's weights. block: 256 threads.
#define HY_HEADS_WARPS 8
// Halves of padding a staged row: its lanes' 16-byte loads then fall on
// eight different bank groups.
#define HY_HEADS_PAD 8

// A lane's share of a band's weights over 64 inputs: rows ra and rb.
struct HyBand {
    uint4 a, b;
    unsigned sa, sb;

    __device__ __forceinline__ void load(
        const signed char* quants, const unsigned short* scales, int width, int ra, int rb, int e
    ) {
        a = *(const uint4*)(quants + ra * width + e);
        b = *(const uint4*)(quants + rb * width + e);
        sa = scales[ra * (width / 32) + (e >> 5)];
        sb = scales[rb * (width / 32) + (e >> 5)];
    }
    __device__ __forceinline__ void decode(unsigned (&x)[8], unsigned (&y)[8]) const {
        const unsigned u = sa | (sa << 16), v = sb | (sb << 16);
        hy_q8x4(a.x, u, x[0], x[1]);
        hy_q8x4(a.y, u, x[2], x[3]);
        hy_q8x4(a.z, u, x[4], x[5]);
        hy_q8x4(a.w, u, x[6], x[7]);
        hy_q8x4(b.x, v, y[0], y[1]);
        hy_q8x4(b.y, v, y[2], y[3]);
        hy_q8x4(b.z, v, y[4], y[5]);
        hy_q8x4(b.w, v, y[6], y[7]);
    }
};

// Part `part` of `parts` of head h's outputs for NT staged rows. `fill`
// stages them, `ready(ra, rb)` runs before a band's products and `put(ra, rb,
// d)` after them: d[n] is of rows 8n + 2t and 8n + 2t + 1 of the block, ra's
// two and then rb's.
template <int K, int M, int NT, class Fill, class Ready, class Put>
__device__ __forceinline__ void hy_heads(
    const signed char* __restrict__ quants, const unsigned short* __restrict__ scales, int h,
    int part, int parts, const unsigned short* stage, Fill fill, Ready ready, Put put
) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int stride = K + HY_HEADS_PAD, steps = K / 64, bands = M / 16 / parts;
    const signed char* wq = quants + (long long)h * M * K;
    const unsigned short* ws = scales + (long long)h * M * (K / 32);
    // 64 inputs of a band, at c.
    const auto load = [&](HyBand& to, int band, int c) {
        const int m = (part * bands + band) * 16 + g;
        to.load(wq, ws, K, m, m + 8, c * 64 + 16 * t);
    };
    HyBand next;
    load(next, warp, 0);
    fill();
    __syncthreads();
    for (int band = warp; band < bands; band += HY_HEADS_WARPS) {
        const int ra = (part * bands + band) * 16 + g;
        ready(ra, ra + 8);
        float d[NT / 8][4];
#pragma unroll
        for (int n = 0; n < NT / 8; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) d[n][e] = 0.0f;
#pragma unroll(NT > 8 ? K / 64 : 1)
        for (int c = 0; c < steps; ++c) {
            const HyBand now = next;
            if (c + 1 < steps) load(next, band, c + 1);
            else if (band + HY_HEADS_WARPS < bands) load(next, band + HY_HEADS_WARPS, 0);
            unsigned a0[8], a1[8];
            now.decode(a0, a1);
#pragma unroll
            for (int n = 0; n < NT / 8; ++n) {
                const uint4* xp = (const uint4*)(stage + (n * 8 + g) * stride + c * 64 + 16 * t);
                const uint4 u = xp[0], v = xp[1];
                const unsigned bw[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
                for (int s = 0; s < 8; ++s) hy_mma(d[n], a0[s], a1[s], bw[s]);
            }
        }
        put(ra, ra + 8, d);
    }
}

// `x`: `[rows][heads][256]` fp32, of which `k_b` takes the first 192. `out`:
// `[rows][heads][512]` binary16.
template <int NT>
__device__ __forceinline__ void hy4_absorb(
    const signed char* __restrict__ quants, const unsigned short* __restrict__ scales,
    const float* __restrict__ x, unsigned short* __restrict__ out, int heads, int rows, int first,
    int h, int part, int parts, unsigned short* stage
) {
    const int t = threadIdx.x & 3;
    const auto fill = [&]() {
        // Four elements a step, so the loads are 16 bytes.
        for (int i = threadIdx.x; i < NT * (HY_NOPE / 4); i += HY_HEADS_WARPS * 32) {
            const int n = i / (HY_NOPE / 4), e = (i - n * (HY_NOPE / 4)) * 4;
            if (first + n >= rows) break;
            const float4 f =
                *(const float4*)(x + ((long long)(first + n) * heads + h) * HY_QUERY + e);
            *(uint2*)(stage + n * (HY_NOPE + HY_HEADS_PAD) + e) =
                make_uint2(hy_pack(f.x, f.y), hy_pack(f.z, f.w));
        }
    };
    hy_heads<HY_NOPE, HY_LATENT, NT>(
        quants, scales, h, part, parts, stage, fill, [](int, int) {},
        [&](int ra, int rb, const float (&d)[NT / 8][4]) {
#pragma unroll
            for (int n = 0; n < NT / 8; ++n)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int row = first + n * 8 + 2 * t + i;
                    if (row >= rows) continue;
                    unsigned short* o = out + ((long long)row * heads + h) * HY_LATENT;
                    o[ra] = hy_f2h(d[n][i]);
                    o[rb] = hy_f2h(d[n][2 + i]);
                }
        });
}

// What the heads read, on its way out: `x` and `tops` as `hy4_attn` leaves
// them. The splits are scaled to the largest of their maxima, added up, and
// divided by the sum of all the weights.
//
// `out32` and `out16`, `[rows][heads][256]`, are each written where there is
// one: times the sigmoid of `gate`, of the same shape, where there is one.
struct HyExpand {
    const signed char* quants;
    const unsigned short* scales;
    const unsigned short* x;
    const float4* tops;
    const float* gate;
    float* out32;
    unsigned short* out16;
    int heads, rows, splits;
};

// Eight elements' sum over splits, a thread's.
struct HySum {
    float v[8];

    __device__ __forceinline__ HySum() {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.0f;
    }
    __device__ __forceinline__ void add(float w, uint4 x) {
        v[0] += w * hy_unfix(x.x & 0xffffu);
        v[1] += w * hy_unfix(x.x >> 16);
        v[2] += w * hy_unfix(x.y & 0xffffu);
        v[3] += w * hy_unfix(x.y >> 16);
        v[4] += w * hy_unfix(x.z & 0xffffu);
        v[5] += w * hy_unfix(x.z >> 16);
        v[6] += w * hy_unfix(x.w & 0xffffu);
        v[7] += w * hy_unfix(x.w >> 16);
    }
    __device__ __forceinline__ uint4 packed() const {
        return make_uint4(hy_pack(v[0], v[1]), hy_pack(v[2], v[3]), hy_pack(v[4], v[5]),
                          hy_pack(v[6], v[7]));
    }
};

// A thread's eight elements of a position whose splits are more than it can
// hold: eight are on their way at a time. At most 32, whose maxima and sums
// a warp's lanes share out.
__device__ __forceinline__ uint4 hy_together(
    const unsigned short* x, const float4* tops, int splits
) {
    const int lane = threadIdx.x & 31;
    float4 top = make_float4(HY_LOWEST, 0.0f, 0.0f, 0.0f);
    if (lane < splits) top = tops[lane];
    uint4 held[8];
#pragma unroll
    for (int z = 0; z < 8; ++z)
        if (z < splits) held[z] = *(const uint4*)(x + z * HY_LATENT);
    float most = top.x;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, off));
    float weight = __expf(top.x - most);
    weight *= top.z * (1.0f / hy_warp_sum(weight * top.y));
    HySum sum;
    for (int z0 = 0; z0 < splits; z0 += 8) {
        uint4 now[8];
#pragma unroll
        for (int z = 0; z < 8; ++z) now[z] = held[z];
#pragma unroll
        for (int z = 0; z < 8; ++z)
            if (z0 + 8 + z < splits) held[z] = *(const uint4*)(x + (z0 + 8 + z) * HY_LATENT);
#pragma unroll
        for (int z = 0; z < 8; ++z) {
            if (z0 + z >= splits) break;
            sum.add(__shfl_sync(0xffffffff, weight, z0 + z), now[z]);
        }
    }
    return sum.packed();
}

// Where a thread's eight elements of a block's row n are staged.
__device__ __forceinline__ uint4* hy_staged(unsigned short* stage, int n) {
    return (uint4*)(stage + n * (HY_LATENT + HY_HEADS_PAD)) + (threadIdx.x & 63);
}

// Four rows at a time, a thread eight elements of one; with Z splits, R
// times as many: a wide pass's are few enough for more than one, and one at
// a time was half of what the launch took.
template <int NT, int R, int Z>
__device__ __forceinline__ void hy_stage_rows(
    const HyExpand& a, int h, int first, unsigned short* stage
) {
    for (int n = threadIdx.x >> 6; n < NT && first + n < a.rows; n += 4 * R) {
        uint4 held[R][Z];
        float4 top[R][Z];
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const int row = first + n + 4 * i;
            if (row >= a.rows) continue;
            const long long at = ((long long)row * a.heads + h) * Z;
#pragma unroll
            for (int z = 0; z < Z; ++z) {
                held[i][z] = ((const uint4*)(a.x + (at + z) * HY_LATENT))[threadIdx.x & 63];
                if (Z > 1) top[i][z] = a.tops[at + z];
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (first + n + 4 * i >= a.rows) continue;
            uint4 v = held[i][0];
            if (Z > 1) {
                float most = HY_LOWEST, all = 0.0f, weight[Z];
#pragma unroll
                for (int z = 0; z < Z; ++z) most = fmaxf(most, top[i][z].x);
#pragma unroll
                for (int z = 0; z < Z; ++z) {
                    weight[z] = __expf(top[i][z].x - most);
                    all += weight[z] * top[i][z].y;
                }
                HySum sum;
#pragma unroll
                for (int z = 0; z < Z; ++z) sum.add(weight[z] * (top[i][z].z * (1.0f / all)), held[i][z]);
                v = sum.packed();
            }
            *hy_staged(stage, n + 4 * i) = v;
        }
    }
}

// PLAIN has no gate and writes fp32 alone: asked at run time, the two cost a
// wide pass's launch 2%.
template <int NT, bool PLAIN>
__device__ __forceinline__ void hy4_expand(const HyExpand& a, unsigned short* stage) {
    const int tid = threadIdx.x, t = tid & 3;
    const int h = blockIdx.y, first = blockIdx.x * NT;
    const auto fill = [&]() {
        if (a.splits == 1) return hy_stage_rows<NT, NT / 8, 1>(a, h, first, stage);
        if (NT > 8 && a.splits == 2) return hy_stage_rows<NT, 4, 2>(a, h, first, stage);
        if (NT > 8 && a.splits == 4) return hy_stage_rows<NT, 2, 4>(a, h, first, stage);
        for (int n = tid >> 6; n < NT && first + n < a.rows; n += 4) {
            const long long at = ((long long)(first + n) * a.heads + h) * a.splits;
            *hy_staged(stage, n) =
                hy_together(a.x + at * HY_LATENT + (tid & 63) * 8, a.tops + at, a.splits);
        }
    };
    const auto place = [&](int n, int i) {
        return ((long long)(first + n * 8 + 2 * t + i) * a.heads + h) * HY_VALUE;
    };
    float gates[NT / 8][4];
    hy_heads<HY_LATENT, HY_VALUE, NT>(
        a.quants, a.scales, h, blockIdx.z, gridDim.z, stage, fill,
        [&](int ra, int rb) {
            if (PLAIN || !a.gate) return;
#pragma unroll
            for (int n = 0; n < NT / 8; ++n)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (first + n * 8 + 2 * t + i >= a.rows) continue;
                    gates[n][i] = a.gate[place(n, i) + ra];
                    gates[n][2 + i] = a.gate[place(n, i) + rb];
                }
        },
        [&](int ra, int rb, const float (&d)[NT / 8][4]) {
#pragma unroll
            for (int n = 0; n < NT / 8; ++n)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if (first + n * 8 + 2 * t + i >= a.rows) continue;
                    float u = d[n][i], v = d[n][2 + i];
                    if (!PLAIN && a.gate) {
                        u *= 1.0f / (1.0f + expf(-gates[n][i]));
                        v *= 1.0f / (1.0f + expf(-gates[n][2 + i]));
                    }
                    const long long at = place(n, i);
                    if (PLAIN || a.out32) {
                        a.out32[at + ra] = u;
                        a.out32[at + rb] = v;
                    }
                    if (!PLAIN && a.out16) {
                        a.out16[at + ra] = hy_f2h(u);
                        a.out16[at + rb] = hy_f2h(v);
                    }
                }
        });
}

// Two widths each: a wide pass's, as many rows as the staging leaves room
// for, and eight.
#define HY_ABSORB_ENTRY(name, NT)                                                           \
    extern "C" __global__ void __launch_bounds__(HY_HEADS_WARPS * 32) name(                 \
        const signed char* quants, const unsigned short* scales, const float* x,            \
        unsigned short* out, int heads, int rows                                            \
    ) {                                                                                     \
        __shared__ uint4 stage[NT * (HY_NOPE + HY_HEADS_PAD) / 8];                          \
        hy4_absorb<NT>(quants, scales, x, out, heads, rows, blockIdx.x * NT, blockIdx.y,    \
                       blockIdx.z, gridDim.z, (unsigned short*)stage);                      \
    }
HY_ABSORB_ENTRY(hy4_absorb_n64, 64)
HY_ABSORB_ENTRY(hy4_absorb_n8, 8)

#define HY_EXPAND_ENTRY(name, NT, PLAIN, BLOCKS)                                            \
    extern "C" __global__ void __launch_bounds__(HY_HEADS_WARPS * 32, BLOCKS) name(         \
        const signed char* quants, const unsigned short* scales, const unsigned short* x,   \
        const float4* tops, const float* gate, float* out32, unsigned short* out16,         \
        int heads, int rows, int splits                                                     \
    ) {                                                                                     \
        __shared__ uint4 stage[NT * (HY_LATENT + HY_HEADS_PAD) / 8];                        \
        const HyExpand a = {quants, scales, x, tops, gate, out32, out16, heads, rows,       \
                            splits};                                                        \
        hy4_expand<NT, PLAIN>(a, (unsigned short*)stage);                                   \
    }
// Left to itself the gated one takes registers for one block a
// multiprocessor.
HY_EXPAND_ENTRY(hy4_expand_n32, 32, true, 1)
HY_EXPAND_ENTRY(hy4_expand_n32_gated, 32, false, 2)
HY_EXPAND_ENTRY(hy4_expand_n8, 8, false, 1)
