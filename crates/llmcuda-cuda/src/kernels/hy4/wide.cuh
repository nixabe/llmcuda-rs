// The read of a window layer in a wide pass, from binary16 cache rows.
//
// A row reads at most HY_WIDE_KEYS positions, few enough to have all their
// scores at once. So a block is one row and 16U of its heads, and the read is
// two products with one softmax between them:
//
//   scores   each of eight warps has 64 of the keys for all the heads, the
//            sums over a row's 576 elements in registers;
//   weights  the maximum and the sum over the warps, the exponentials;
//   values   each warp has 64 of the 512 output elements for all the heads.
//
// `hy4_attn` splits a row's elements over its warps and goes down the keys
// 32 at a time, which takes any number of them and meets at three barriers a
// step. Here a warp has 8U products that do not wait for one another, and a
// block meets five times in all.
//
// Within 32 elements a lane quarter t owns [8t, 8t + 8), so that queries and
// keys load 16 bytes at a time.
#define HY_WIDE_WARPS 8
#define HY_WIDE_KEYS 512

// Where a row's window lies in its cache.
struct HyWindow {
    const unsigned char* cache;
    int ring, first, skip, last;

    __device__ __forceinline__ void set(const unsigned char* rows, int p, int window, int size) {
        cache = rows;
        ring = size > 0 ? size : 0x7fffffff;
        // The first of the HY_WIDE_KEYS places; the row sees none before
        // `skip`.
        const int from = p + 1 - HY_WIDE_KEYS, lowest = max(p + 1 - window, 0);
        skip = lowest - from;
        last = p % ring;
        first = last + 1 - HY_WIDE_KEYS;
    }
    // The cache row of a place. One that the row does not see is the row's
    // own, which is there: its weight is zero.
    __device__ __forceinline__ const unsigned char* row(int place) const {
        int at = first + place;
        at = at < 0 ? at + ring : at;
        at = place < skip ? last : at;
        return cache + (long long)at * (HY_KEY * 2);
    }
};

template <int U>
__device__ __forceinline__ void hy4_wide(
    const unsigned short* __restrict__ absorbed, const float* __restrict__ q,
    const float2* __restrict__ turns, const int4* __restrict__ rows,
    const unsigned long long* __restrict__ slots, const float* __restrict__ sinks,
    unsigned short* __restrict__ out, int heads, int window, int ring
) {
    // Half of the weights at a time, in the operand's order; before them,
    // the turned part of the queries.
    __shared__ uint4 staged[4][8][U / 2][32];
    __shared__ float parts[HY_WIDE_WARPS][16 * U];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row = blockIdx.y, h0 = blockIdx.x * 16 * U;
    const int4 r = rows[row];
    HyWindow keys;
    keys.set((const unsigned char*)slots[r.y * 3], r.x, window, ring);
    const long long at = (long long)row * heads;

    // Heads 8i + g of the block, i of 2U. One past the last is the last
    // again, and not written.
    uint4(*turned)[2 * U][32] = (uint4(*)[2 * U][32])staged;
#pragma unroll
    for (int n = 0; n < (4 * U + HY_WIDE_WARPS - 1) / HY_WIDE_WARPS; ++n) {
        const int item = warp + n * HY_WIDE_WARPS, s = item & 1, i = item >> 1;
        const int h = min(h0 + 8 * i + g, heads - 1), e = 32 * s + 8 * t;
        const float4* p = (const float4*)(q + (at + h) * HY_QUERY + HY_NOPE + e);
        const float4* cs = (const float4*)(turns + (long long)row * 32 + (e >> 1));
        const float4 a = p[0], b = p[1], c = cs[0], d = cs[1];
        const float2 x = hy_turn(a.x, a.y, make_float2(c.x, c.y));
        const float2 y = hy_turn(a.z, a.w, make_float2(c.z, c.w));
        const float2 z = hy_turn(b.x, b.y, make_float2(d.x, d.y));
        const float2 w = hy_turn(b.z, b.w, make_float2(d.z, d.w));
        turned[s][i][lane] =
            make_uint4(hy_pack(x.x, x.y), hy_pack(y.x, y.y), hy_pack(z.x, z.y), hy_pack(w.x, w.y));
    }

    // Scores: heads 16u + g and 16u + 8 + g by keys 8n + 2t and the next.
    float d[U][8][4];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) d[u][n][i] = 0.0f;
    for (int s = 0; s < HY_KEY / 32; ++s) {
        if (s == HY_LATENT / 32) __syncthreads();
        uint4 a[2 * U], k[8];
#pragma unroll
        for (int n = 0; n < 8; ++n)
            k[n] = *(const uint4*)(keys.row(64 * warp + 8 * n + g) + 64 * s + 16 * t);
#pragma unroll
        for (int i = 0; i < 2 * U; ++i) {
            const int h = min(h0 + 8 * i + g, heads - 1);
            if (s < HY_LATENT / 32)
                a[i] = *(const uint4*)(absorbed + (at + h) * HY_LATENT + 32 * s + 8 * t);
            else
                a[i] = turned[s - HY_LATENT / 32][i][lane];
        }
#pragma unroll
        for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const unsigned b = c == 0 ? k[n].x : c == 1 ? k[n].y : c == 2 ? k[n].z : k[n].w;
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const uint4 x = a[2 * u], y = a[2 * u + 1];
                    hy_mma(d[u][n], c == 0 ? x.x : c == 1 ? x.y : c == 2 ? x.z : x.w,
                           c == 0 ? y.x : c == 1 ? y.y : c == 2 ? y.z : y.w, b);
                }
            }
    }

    // Weights.
    float top[2 * U], total[2 * U];
#pragma unroll
    for (int i = 0; i < 2 * U; ++i) {
        float now = HY_LOWEST;
#pragma unroll
        for (int n = 0; n < 8; ++n)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                float& s = d[i >> 1][n][2 * (i & 1) + e];
                s = 64 * warp + 8 * n + 2 * t + e >= keys.skip ? s * HY_SCALE : HY_LOWEST;
                now = fmaxf(now, s);
            }
        now = fmaxf(now, __shfl_xor_sync(0xffffffff, now, 1));
        now = fmaxf(now, __shfl_xor_sync(0xffffffff, now, 2));
        if (t == 0) parts[warp][8 * i + g] = now;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2 * U; ++i) {
        float now = fmaxf(parts[2 * t][8 * i + g], parts[2 * t + 1][8 * i + g]);
        now = fmaxf(now, __shfl_xor_sync(0xffffffff, now, 1));
        now = fmaxf(now, __shfl_xor_sync(0xffffffff, now, 2));
        top[i] = fmaxf(now, sinks[min(h0 + 8 * i + g, heads - 1)]);
    }
    __syncthreads();
    unsigned p[8][2 * U];
#pragma unroll
    for (int i = 0; i < 2 * U; ++i) {
        float sum = 0.0f;
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const float* s = d[i >> 1][n] + 2 * (i & 1);
            const float x = s[0] > HY_LOWEST ? __expf(s[0] - top[i]) : 0.0f;
            const float y = s[1] > HY_LOWEST ? __expf(s[1] - top[i]) : 0.0f;
            sum += x + y;
            p[n][i] = hy_pack(x, y);
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        if (t == 0) parts[warp][8 * i + g] = sum;
    }

    // Values: element 64 warp + 16t + 8e + m is `acc[u][m][e]`, of heads
    // 16u + g, and `acc[u][m][2 + e]`, of heads 16u + 8 + g.
    float acc[U][8][4];
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
        for (int m = 0; m < 8; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[u][m][i] = 0.0f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half) __syncthreads();
        if ((warp >> 2) == half)
#pragma unroll
            for (int n = 0; n < 8; ++n)
#pragma unroll
                for (int u = 0; u < U; u += 2)
                    staged[warp & 3][n][u / 2][lane] =
                        make_uint4(p[n][2 * u], p[n][2 * u + 1], p[n][2 * u + 2], p[n][2 * u + 3]);
        __syncthreads();
        for (int n = 0; n < 32; ++n) {
            const int place = 256 * half + 8 * n + 2 * t;
            const uint4 va = *(const uint4*)(keys.row(place) + warp * 128 + 16 * g);
            const uint4 vb = *(const uint4*)(keys.row(place + 1) + warp * 128 + 16 * g);
            uint4 a[U / 2];
#pragma unroll
            for (int u = 0; u < U / 2; ++u) a[u] = staged[n >> 3][n & 7][u][lane];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const unsigned x = m < 2 ? va.x : m < 4 ? va.y : m < 6 ? va.z : va.w;
                const unsigned y = m < 2 ? vb.x : m < 4 ? vb.y : m < 6 ? vb.z : vb.w;
                const unsigned b = m & 1 ? (x >> 16) | (y & 0xffff0000u) : (x & 0xffffu) | (y << 16);
#pragma unroll
                for (int u = 0; u < U; ++u)
                    hy_mma(acc[u][m], u & 1 ? a[u / 2].z : a[u / 2].x,
                           u & 1 ? a[u / 2].w : a[u / 2].y, b);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2 * U; ++i) {
        float sum = parts[2 * t][8 * i + g] + parts[2 * t + 1][8 * i + g];
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        const int h = h0 + 8 * i + g;
        if (h >= heads) continue;
        // The sink: a weight and no value.
        const float inv = 1.0f / (sum + __expf(sinks[h] - top[i]));
        uint4* o = (uint4*)(out + (at + h) * HY_LATENT + 64 * warp + 16 * t);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int c = 2 * (i & 1) + e;
            const float(*a)[4] = acc[i >> 1];
            o[e] = make_uint4(hy_pack(a[0][c] * inv, a[1][c] * inv),
                              hy_pack(a[2][c] * inv, a[3][c] * inv),
                              hy_pack(a[4][c] * inv, a[5][c] * inv),
                              hy_pack(a[6][c] * inv, a[7][c] * inv));
        }
    }
}

// `absorbed`, `q`, `out`: as `hy4_attn`'s.
//
// grid: (ceil(heads / 16U), rows). block: 256 threads.
#define HY_WIDE_ENTRY(name, U, BLOCKS)                                                      \
    extern "C" __global__ void __launch_bounds__(HY_WIDE_WARPS * 32, BLOCKS) name(          \
        const unsigned short* absorbed, const float* q, const float2* turns,                \
        const int4* rows, const unsigned long long* slots, const float* sinks,              \
        unsigned short* out, int heads, int window, int ring                                \
    ) {                                                                                     \
        hy4_wide<U>(absorbed, q, turns, rows, slots, sinks, out, heads, window, ring);      \
    }
HY_WIDE_ENTRY(hy4_wide_u2, 2, 2)
HY_WIDE_ENTRY(hy4_wide_u4, 4, 1)
