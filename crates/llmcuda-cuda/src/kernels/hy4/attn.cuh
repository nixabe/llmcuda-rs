// Attention over the latent cache.
//
// Every head of a position reads the same rows, so the unit of work is one
// position: its heads are the sixteen rows of the tensor cores' A operand
// and a cache row is loaded once for all of them. A block is one position,
// U sixteens of its heads, and a run of what it reads.
//
// What a position reads is a list of pools — four consecutive cache rows —
// and a mask at its ends. A window is a run of them whose first is cut at
// the window's edge, `window` positions back or where `from` says; a sparse
// layer's is its picks and then its own pool;
// both are cut after the position itself. A tile is two pools, eight rows.
//
// Eight warps, each owning 64 of a row's 512 latent elements and 8 of its 64
// key ones for the whole walk: its share of the queries and of the output
// sums stay in registers, and so do the keys of a step, which it loaded
// during the step before. A step is HY_ATTN_TILES tiles:
//
//   products   each warp's part of `Q K^T`, left in shared memory;
//   weights    a warp a (tile, sixteen heads): the eight parts summed, the
//              mask, the running maximum a head, the exponentials;
//   values     each warp takes the weights to its share of the values: the
//              keys it holds, turned about between its lanes.
//
// Within the 64 elements a lane quarter t owns [16t, 16t + 16) of a key, and
// output column n of product m is element 8n + m, so both are 16 bytes wide.
//
// Scores, their softmax and every sum are fp32; queries, cache rows and the
// weights enter the products as binary16.
#define HY_ATTN_WARPS 8
#define HY_ATTN_TILES 4

// The pools a row reads.
struct HyReads {
    const int* picks;
    int first, count, own, lowest, last;

    __device__ __forceinline__ int pool(int n) const {
        if (!picks) return first + n;
        return n < count - 1 ? picks[n] : own;
    }
    // Whether the row sees a member of its n-th pool. The pools of a list
    // are whole, but for its own.
    __device__ __forceinline__ bool sees(int n, int member) const {
        if (n >= count) return false;
        const int j = (picks ? 0 : (first + n) * 4) + member;
        return n < count - 1 ? picks || j >= lowest
                             : own * 4 + member <= last && own * 4 + member >= lowest;
    }
};

// `from`, where there is one, is the first position a window layer's row
// reads.
__device__ __forceinline__ HyReads hy_reads(int p, int window, const int* from, const int* picks) {
    HyReads k;
    k.own = p >> 2;
    k.last = p;
    k.lowest = window > 0 && p + 1 > window ? p + 1 - window : 0;
    if (window > 0 && from) k.lowest = *from;
    k.first = k.lowest >> 2;
    k.picks = 0;
    k.count = k.own - k.first + 1;
    // A row that sees no more pools than it may keep reads them all.
    if (window == 0 && k.own > HY_PICKS) {
        k.picks = picks;
        k.count = HY_PICKS + 1;
    }
    return k;
}

// A warp's share of one cache row, as a lane holds it: elements
// [16t, 16t + 16) of the warp's 64 latent ones and [2t, 2t + 2) of its 8 key
// ones, as binary16 pairs.
struct HyShare {
    uint4 a, b;
    unsigned key;

    __device__ __forceinline__ unsigned pair(int s) const {
        return s < 4 ? (s == 0 ? a.x : s == 1 ? a.y : s == 2 ? a.z : a.w)
             : s < 8 ? (s == 4 ? b.x : s == 5 ? b.y : s == 6 ? b.z : b.w)
                     : key;
    }
};

// What a lane reads of the cache for it: q8_0 is decoded when it is used, so
// that a load asked for ahead is not waited for here.
template <bool Q8>
struct HyLoaded;

template <>
struct HyLoaded<false> {
    HyShare v;

    __device__ __forceinline__ void load(
        const unsigned char* cache, long long pool, int member, int warp, int t
    ) {
        const unsigned char* row = cache + (pool * 4 + member) * (HY_KEY * 2);
        const uint4* p = (const uint4*)(row + warp * 128 + 32 * t);
        v.a = p[0];
        v.b = p[1];
        v.key = *(const unsigned*)(row + HY_LATENT * 2 + warp * 16 + 4 * t);
    }
    __device__ __forceinline__ HyShare share() const { return v; }
};

template <>
struct HyLoaded<true> {
    uint4 q;
    unsigned scale, key, key_scale;

    __device__ __forceinline__ void load(
        const unsigned char* cache, long long pool, int member, int warp, int t
    ) {
        const unsigned char* base = cache + pool * HY_Q8_POOL;
        const unsigned short* scales = (const unsigned short*)(base + HY_Q8_SCALES);
        q = *(const uint4*)(base + member * HY_KEY + warp * 64 + 16 * t);
        scale = scales[(warp * 2 + (t >> 1)) * 4 + member];
        key = *(const unsigned short*)(base + member * HY_KEY + HY_LATENT + warp * 8 + 2 * t);
        key_scale = scales[(HY_LATENT / 32 + (warp >> 2)) * 4 + member];
    }
    __device__ __forceinline__ HyShare share() const {
        HyShare v;
        const unsigned s = scale | (scale << 16), k = key_scale | (key_scale << 16);
        unsigned rest;
        hy_q8x4(q.x, s, v.a.x, v.a.y);
        hy_q8x4(q.y, s, v.a.z, v.a.w);
        hy_q8x4(q.z, s, v.b.x, v.b.y);
        hy_q8x4(q.w, s, v.b.z, v.b.w);
        hy_q8x4(key, k, v.key, rest);
        return v;
    }
};

// A tile's keys from the scores' operand to the values': from elements
// [16t, 16t + 16) of key g to elements [8g, 8g + 8) of keys 2t and 2t + 1.
// Lane (g, t) has two keys' worth to take from lanes (2t, g / 2) and
// (2t + 1, g / 2), which each have one more to serve, so eight shuffles do.
__device__ __forceinline__ void hy_turn_keys(const HyShare& k, uint4& even, uint4& odd) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const bool mine = g & 1;
    const int from = 8 * t + (g >> 1);
    uint4 x, y;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned a = k.pair(j), b = k.pair(4 + j);
        const unsigned u = __shfl_sync(0xffffffff, mine ? b : a, from + (mine ? 4 : 0));
        const unsigned v = __shfl_sync(0xffffffff, mine ? a : b, from + (mine ? 0 : 4));
        (j == 0 ? x.x : j == 1 ? x.y : j == 2 ? x.z : x.w) = u;
        (j == 0 ? y.x : j == 1 ? y.y : j == 2 ? y.z : y.w) = v;
    }
    even = mine ? y : x;
    odd = mine ? x : y;
}

// `absorbed`: `[rows][heads][512]` binary16, `k_b`'s output. `q`:
// `[rows][heads][256]` fp32, `q_b`'s, whose last 64 are turned here.
//
// With one split `out` is `[rows][heads][512]` binary16, normalized. With
// more, `part` is `[rows][heads][splits][514]` fp32: a split's maximum, its
// sum of weights and its unnormalized output, for `hy4_attn_merge`. The sink
// is in the first split's.
//
// grid: (ceil(heads / 16U), rows, splits). block: 256 threads.
template <int U, bool Q8>
__device__ __forceinline__ void hy4_attn(
    const unsigned short* __restrict__ absorbed, const float* __restrict__ q,
    const float2* __restrict__ turns, const int4* __restrict__ rows,
    const unsigned long long* __restrict__ slots, const int* __restrict__ picks,
    const int* __restrict__ from, const float* __restrict__ sinks,
    unsigned short* __restrict__ out, float* __restrict__ part, int heads, int window, int ring
) {
    __shared__ float4 products[HY_ATTN_WARPS][HY_ATTN_TILES][U][32];
    __shared__ uint2 weights[HY_ATTN_TILES][U][32];
    __shared__ float tops[HY_ATTN_TILES][16 * U];
    // The pools of the run: a place in the cache, and in the top four bits
    // the members the row sees.
    __shared__ unsigned listed[HY_PICKS + 1 + 2 * HY_ATTN_TILES];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row = blockIdx.y, split = blockIdx.z, splits = gridDim.z;
    const int h0 = blockIdx.x * 16 * U;
    const int4 r = rows[row];
    const HyReads reads =
        hy_reads(r.x, window, from ? from + row : 0, picks + (long long)row * HY_PICKS);
    const unsigned char* cache = (const unsigned char*)slots[r.y * 3];
    const int size = ring >> 2;
    const long long at = (long long)row * heads;

    // Heads 16u + g and 16u + 8 + g of the block. One past the last is the
    // last again, and not written.
    unsigned qk[2 * U][9];
    float top[2 * U];
    float acc[U][8][4];
#pragma unroll
    for (int i = 0; i < 2 * U; ++i) {
        const int h = min(h0 + 8 * i + g, heads - 1);
        const uint4* p = (const uint4*)(absorbed + (at + h) * HY_LATENT + warp * 64 + 16 * t);
        const uint4 a = p[0], b = p[1];
        qk[i][0] = a.x; qk[i][1] = a.y; qk[i][2] = a.z; qk[i][3] = a.w;
        qk[i][4] = b.x; qk[i][5] = b.y; qk[i][6] = b.z; qk[i][7] = b.w;
        const float2 v = *(const float2*)(q + (at + h) * HY_QUERY + HY_NOPE + warp * 8 + 2 * t);
        const float2 o = hy_turn(v.x, v.y, turns[(long long)row * 32 + warp * 4 + t]);
        qk[i][8] = hy_pack(o.x, o.y);
        // The sink has a weight and no value.
        top[i] = split == 0 ? sinks[h] : HY_LOWEST;
    }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
        for (int m = 0; m < 8; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[u][m][i] = 0.0f;

    // What a warp weighs: tile mi of a step for heads 16 mu to 16 mu + 15.
    // `total` is their weights over the steps, by tile and not by warp, so
    // that a head's have one order of summation in any block.
    const int mi = warp / U, mu = warp % U;
    const bool weighs = warp < HY_ATTN_TILES * U;
    float total[2] = {0.0f, 0.0f};

    const int tiles = (reads.count + 1) >> 1;
    const int share = (tiles + splits - 1) / splits;
    const int end = min(tiles, (split + 1) * share);
    // Past the end of the list, and for a member the row does not see, a lane
    // has the row's own: it is there, and gets no weight.
    const int from_n = 2 * split * share, held = 2 * (end - split * share);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int e = threadIdx.x + j * HY_ATTN_WARPS * 32, n = from_n + e;
        if (e >= HY_PICKS + 1 + 2 * HY_ATTN_TILES || e >= held + 2 * HY_ATTN_TILES) break;
        const bool live = e < held && n < reads.count;
        const int pool = live ? reads.pool(n) : reads.own;
        unsigned seen = 0u;
#pragma unroll
        for (int m = 0; m < 4; ++m) seen |= (unsigned)(live && reads.sees(n, m)) << m;
        listed[e] = (unsigned)(size > 0 ? pool % size : pool) | (seen << 28);
    }
    __syncthreads();
    const auto load = [&](HyLoaded<Q8>& k, int e) {
        const unsigned p = listed[e + (g >> 2)];
        const bool seen = (p >> (28 + (g & 3))) & 1u;
        k.load(cache, p & 0x0fffffffu, seen ? g & 3 : reads.last & 3, warp, t);
    };
    HyLoaded<Q8> next[HY_ATTN_TILES];
#pragma unroll
    for (int i = 0; i < HY_ATTN_TILES; ++i) load(next[i], 2 * i);
    for (int s0 = split * share; s0 < end; s0 += HY_ATTN_TILES) {
        HyShare k[HY_ATTN_TILES];
#pragma unroll
        for (int i = 0; i < HY_ATTN_TILES; ++i) k[i] = next[i].share();
        const int e0 = 2 * s0 - from_n;
        if (s0 + HY_ATTN_TILES < end)
#pragma unroll
            for (int i = 0; i < HY_ATTN_TILES; ++i) load(next[i], e0 + 2 * (HY_ATTN_TILES + i));
        float d[HY_ATTN_TILES][U][4];
#pragma unroll
        for (int i = 0; i < HY_ATTN_TILES; ++i)
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int e = 0; e < 4; ++e) d[i][u][e] = 0.0f;
#pragma unroll
        for (int s = 0; s < 9; ++s)
#pragma unroll
            for (int i = 0; i < HY_ATTN_TILES; ++i)
#pragma unroll
                for (int u = 0; u < U; ++u)
                    hy_mma(d[i][u], qk[2 * u][s], qk[2 * u + 1][s], k[i].pair(s));
#pragma unroll
        for (int i = 0; i < HY_ATTN_TILES; ++i)
#pragma unroll
            for (int u = 0; u < U; ++u)
                products[warp][i][u][lane] = make_float4(d[i][u][0], d[i][u][1], d[i][u][2], d[i][u][3]);
        __syncthreads();

        float sc[4] = {HY_LOWEST, HY_LOWEST, HY_LOWEST, HY_LOWEST};
        if (weighs) {
            float4 sum = products[0][mi][mu][lane];
#pragma unroll
            for (int w = 1; w < HY_ATTN_WARPS; ++w) {
                const float4 part = products[w][mi][mu][lane];
                sum.x += part.x;
                sum.y += part.y;
                sum.z += part.z;
                sum.w += part.w;
            }
            const unsigned seen = listed[e0 + 2 * mi + (t >> 1)] >> (28 + ((2 * t) & 3));
            const bool x = seen & 1u, y = seen & 2u;
            sc[0] = x ? sum.x * HY_SCALE : HY_LOWEST;
            sc[1] = y ? sum.y * HY_SCALE : HY_LOWEST;
            sc[2] = x ? sum.z * HY_SCALE : HY_LOWEST;
            sc[3] = y ? sum.w * HY_SCALE : HY_LOWEST;
            float a = fmaxf(sc[0], sc[1]), b = fmaxf(sc[2], sc[3]);
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
                b = fmaxf(b, __shfl_xor_sync(0xffffffff, b, off));
            }
            if (t == 0) {
                tops[mi][16 * mu + g] = a;
                tops[mi][16 * mu + 8 + g] = b;
            }
        }
        __syncthreads();

        float fade[2 * U];
        bool raised = false;
#pragma unroll
        for (int i = 0; i < 2 * U; ++i) {
            float now = top[i];
#pragma unroll
            for (int n = 0; n < HY_ATTN_TILES; ++n) now = fmaxf(now, tops[n][8 * i + g]);
            raised |= now > top[i];
            fade[i] = __expf(top[i] - now);
            top[i] = now;
        }
        if (weighs) {
            float e[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float over = sc[i] - top[i >> 1];
                if (U > 1 && mu) over = sc[i] - top[(2 * (U - 1)) + (i >> 1)];
                e[i] = sc[i] > HY_LOWEST ? __expf(over) : 0.0f;
            }
            const float fa = U > 1 && mu ? fade[2 * (U - 1)] : fade[0];
            const float fb = U > 1 && mu ? fade[2 * (U - 1) + 1] : fade[1];
            total[0] = total[0] * fa + (e[0] + e[1]);
            total[1] = total[1] * fb + (e[2] + e[3]);
            weights[mi][mu][lane] = make_uint2(hy_pack(e[0], e[1]), hy_pack(e[2], e[3]));
        }
        __syncthreads();

        if (__any_sync(0xffffffff, raised)) {
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    acc[u][m][0] *= fade[2 * u];
                    acc[u][m][1] *= fade[2 * u];
                    acc[u][m][2] *= fade[2 * u + 1];
                    acc[u][m][3] *= fade[2 * u + 1];
                }
        }
#pragma unroll
        for (int i = 0; i < HY_ATTN_TILES; ++i) {
            uint4 va, vb;
            hy_turn_keys(k[i], va, vb);
            uint2 a[U];
#pragma unroll
            for (int u = 0; u < U; ++u) a[u] = weights[i][u][lane];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const unsigned x = m < 2 ? va.x : m < 4 ? va.y : m < 6 ? va.z : va.w;
                const unsigned y = m < 2 ? vb.x : m < 4 ? vb.y : m < 6 ? vb.z : vb.w;
                const unsigned b = m & 1 ? (x >> 16) | (y & 0xffff0000u) : (x & 0xffffu) | (y << 16);
#pragma unroll
                for (int u = 0; u < U; ++u) hy_mma(acc[u][m], a[u].x, a[u].y, b);
            }
        }
    }
    __syncthreads();

    float* sums = (float*)products;
    if (weighs)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float s = total[i];
            s += __shfl_xor_sync(0xffffffff, s, 1);
            s += __shfl_xor_sync(0xffffffff, s, 2);
            if (t == 0) sums[mi * 16 * U + 16 * mu + 8 * i + g] = s;
        }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2 * U; ++i) {
        float s = sums[t * 16 * U + 8 * i + g];
        s += __shfl_xor_sync(0xffffffff, s, 1);
        s += __shfl_xor_sync(0xffffffff, s, 2);
        const int h = h0 + 8 * i + g;
        if (h >= heads) continue;
        if (split == 0) s += __expf(sinks[h] - top[i]);
        const int e = warp * 64 + 16 * t;
        const float(*a)[4] = acc[i >> 1];
        const int c = 2 * (i & 1);
        if (splits == 1) {
            const float inv = 1.0f / s;
            uint4* o = (uint4*)(out + (at + h) * HY_LATENT + e);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                o[j] = make_uint4(hy_pack(a[0][c + j] * inv, a[1][c + j] * inv),
                                  hy_pack(a[2][c + j] * inv, a[3][c + j] * inv),
                                  hy_pack(a[4][c + j] * inv, a[5][c + j] * inv),
                                  hy_pack(a[6][c + j] * inv, a[7][c + j] * inv));
        } else {
            float* o = part + ((at + h) * splits + split) * (HY_LATENT + 2);
            if (warp == 0 && t == 0) {
                o[0] = top[i];
                o[1] = s;
            }
#pragma unroll
            for (int m = 0; m < 8; m += 2) {
                // Two past a multiple of sixteen bytes.
                *(float2*)(o + 2 + e + m) = make_float2(a[m][c], a[m + 1][c]);
                *(float2*)(o + 10 + e + m) = make_float2(a[m][c + 1], a[m + 1][c + 1]);
            }
        }
    }
}

#define HY_ATTN_ENTRY(name, U, Q8)                                                          \
    extern "C" __global__ void __launch_bounds__(HY_ATTN_WARPS * 32) name(                  \
        const unsigned short* absorbed, const float* q, const float2* turns,                \
        const int4* rows, const unsigned long long* slots, const int* picks,                \
        const int* from, const float* sinks, unsigned short* out, float* part, int heads,   \
        int window, int ring                                                                \
    ) {                                                                                     \
        hy4_attn<U, Q8>(absorbed, q, turns, rows, slots, picks, from, sinks, out, part,     \
                        heads, window, ring);                                               \
    }
HY_ATTN_ENTRY(hy4_attn_u1_half, 1, false)
HY_ATTN_ENTRY(hy4_attn_u2_half, 2, false)
HY_ATTN_ENTRY(hy4_attn_u1_q8, 1, true)
HY_ATTN_ENTRY(hy4_attn_u2_q8, 2, true)

// The splits of a (row, head) put together: each partial scaled to the
// largest of their maxima, summed, and divided by the sum of the weights.
//
// grid: (heads, rows). block: 128 threads, four elements each.
extern "C" __global__ void __launch_bounds__(128) hy4_attn_merge(
    const float* __restrict__ part, unsigned short* __restrict__ out, int heads, int splits
) {
    const int c = threadIdx.x;
    const long long at = (long long)blockIdx.y * heads + blockIdx.x;
    const float* p = part + at * splits * (HY_LATENT + 2);
    float top = HY_LOWEST;
    for (int z = 0; z < splits; ++z) top = fmaxf(top, p[(long long)z * (HY_LATENT + 2)]);
    float total = 0.0f;
    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int z = 0; z < splits; ++z) {
        const float* q = p + (long long)z * (HY_LATENT + 2);
        const float weight = __expf(q[0] - top);
        total += weight * q[1];
        // Two past a multiple of sixteen bytes: a pair at a time.
        const float2 u = *(const float2*)(q + 2 + 4 * c), v = *(const float2*)(q + 4 + 4 * c);
        a[0] += weight * u.x;
        a[1] += weight * u.y;
        a[2] += weight * v.x;
        a[3] += weight * v.y;
    }
    const float inv = 1.0f / total;
    *(uint2*)(out + at * HY_LATENT + 4 * c) =
        make_uint2(hy_pack(a[0] * inv, a[1] * inv), hy_pack(a[2] * inv, a[3] * inv));
}
