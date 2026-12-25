// Attention over the latent cache.
//
// Every head of a position reads the same rows, so the unit of work is one
// position: its heads are the sixteen rows of the tensor cores' A operand
// and a cache row is loaded once for all of them. A block is one position,
// U sixteens of its heads, and a run of what it reads.
//
// What a position reads is a list of cache rows cut after the position
// itself: a window's are consecutive, from `window` positions back or where
// `from` says; a sparse layer's are its picks', four a pool, and then its own
// pool's. A tile is eight rows of the list.
//
// Eight warps, each owning 64 of a row's 512 latent elements and 8 of its 64
// key ones for the whole walk: its share of the queries and of the output
// sums stay in registers, and so do the keys of a step, which it loaded
// during the step before. A step is T tiles, for U sixteens of heads:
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
//
// Eight warps weigh T U = 8 tiles of products a step: four for each of 32
// heads where a pass has rows enough to fill the card, eight for 16 heads
// where it has not, which is a narrow pass's whole split in one step.
#define HY_ATTN_WARPS 8

// The cache rows a pass row reads: `count` from `first`, or its picks' and
// then its own pool's.
struct HyReads {
    const int* picks;
    int first, count, last;

    // The pool of the list's n-th four.
    __device__ __forceinline__ int pool(int n) const { return n < HY_PICKS ? picks[n] : last >> 2; }
};

// `from`, where there is one, is the first position a window layer's row
// reads.
__device__ __forceinline__ HyReads hy_reads(int p, int window, const int* from, const int* picks) {
    HyReads k;
    k.last = p;
    k.picks = 0;
    k.first = window > 0 && p + 1 > window ? p + 1 - window : 0;
    if (window > 0 && from) k.first = *from;
    k.count = p + 1 - k.first;
    // A row that sees no more pools than it may keep reads them all.
    if (window == 0 && (p >> 2) > HY_PICKS) {
        k.picks = picks;
        k.count = HY_PICKS * 4 + (p & 3) + 1;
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

    __device__ __forceinline__ void load(const unsigned char* cache, int at, int warp, int t) {
        const unsigned char* row = cache + (long long)at * (HY_KEY * 2);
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

    __device__ __forceinline__ void load(const unsigned char* cache, int at, int warp, int t) {
        const int member = at & 3;
        const unsigned char* base = cache + (long long)(at >> 2) * HY_Q8_POOL;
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

// The queries of heads h0 + 16u + g and h0 + 16u + 8 + g over a warp's share
// of a cache row, a pair a word, the rotated last, and what their largest
// score starts from: the sink has a weight and no value, and is in the first
// split. A head past the last is the last again, and not written.
template <int N>
__device__ __forceinline__ void hy_queries(
    const unsigned short* absorbed, const float* q, const float2* turns, const float* sinks,
    int heads, int row, int h0, int split, unsigned (&qk)[N][9], float (&top)[N]
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const long long at = (long long)row * heads;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int h = min(h0 + 8 * i + g, heads - 1);
        const uint4* p = (const uint4*)(absorbed + (at + h) * HY_LATENT + warp * 64 + 16 * t);
        const uint4 a = p[0], b = p[1];
        qk[i][0] = a.x; qk[i][1] = a.y; qk[i][2] = a.z; qk[i][3] = a.w;
        qk[i][4] = b.x; qk[i][5] = b.y; qk[i][6] = b.z; qk[i][7] = b.w;
        const float2 v = *(const float2*)(q + (at + h) * HY_QUERY + HY_NOPE + warp * 8 + 2 * t);
        const float2 o = hy_turn(v.x, v.y, turns[(long long)row * 32 + warp * 4 + t]);
        qk[i][8] = hy_pack(o.x, o.y);
        top[i] = split == 0 ? sinks[h] : HY_LOWEST;
    }
}

// Four products' scores of keys n and n + 1, those from `to_n` on taken out.
__device__ __forceinline__ void hy_masked(float4 sum, int n, int to_n, float (&sc)[4]) {
    const bool x = n < to_n, y = n + 1 < to_n;
    sc[0] = x ? sum.x * HY_SCALE : HY_LOWEST;
    sc[1] = y ? sum.y * HY_SCALE : HY_LOWEST;
    sc[2] = x ? sum.z * HY_SCALE : HY_LOWEST;
    sc[3] = y ? sum.w * HY_SCALE : HY_LOWEST;
}

// A tile's largest scores of heads g and 8 + g of its sixteen, to `highest`.
__device__ __forceinline__ void hy_highest(const float (&sc)[4], float* highest) {
    const int lane = threadIdx.x & 31;
    float a = fmaxf(sc[0], sc[1]), b = fmaxf(sc[2], sc[3]);
#pragma unroll
    for (int off = 2; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
        b = fmaxf(b, __shfl_xor_sync(0xffffffff, b, off));
    }
    if ((lane & 3) == 0) {
        highest[lane >> 2] = a;
        highest[8 + (lane >> 2)] = b;
    }
}

// A tile's weights times its keys.
template <int U>
__device__ __forceinline__ void hy_values(
    const HyShare& k, const uint2 (&a)[U], float (&acc)[U][8][4]
) {
    uint4 va, vb;
    hy_turn_keys(k, va, vb);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const unsigned x = m < 2 ? va.x : m < 4 ? va.y : m < 6 ? va.z : va.w;
        const unsigned y = m < 2 ? vb.x : m < 4 ? vb.y : m < 6 ? vb.z : vb.w;
        const unsigned b = m & 1 ? (x >> 16) | (y & 0xffff0000u) : (x & 0xffffu) | (y << 16);
#pragma unroll
        for (int u = 0; u < U; ++u) hy_mma(acc[u][m], a[u].x, a[u].y, b);
    }
}

// What a block read, on its way out: `acc` a warp's share of it, `top` the
// largest scores, and `total` the sums of the weights warp `weighed` made, by
// tile and then sixteen heads, or none if it is negative. `sums` is shared
// memory for (T + HY_ATTN_WARPS) 16 U floats. A block meets once.
template <int U, int T>
__device__ __forceinline__ void hy_leave(
    const float (&acc)[U][8][4], const float (&top)[2 * U], const float (&total)[2], int weighed,
    const float* sinks, unsigned short* out, float4* tops, int heads, int row, int h0, int split,
    int splits, float* sums
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const long long at = (long long)row * heads;
    // The sum of a head's weights, tile by tile, and the size of the largest
    // element of each warp's share of its output.
    float* sizes = sums + T * 16 * U;
    if (splits > 1)
#pragma unroll
        for (int i = 0; i < 2 * U; ++i) {
            float most = 0.0f;
#pragma unroll
            for (int m = 0; m < 8; ++m)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    most = fmaxf(most, fabsf(acc[i >> 1][m][2 * (i & 1) + j]));
            most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, 1));
            most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, 2));
            if (t == 0) sizes[warp * 16 * U + 8 * i + g] = most;
        }
    if (weighed >= 0)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float s = total[i];
            s += __shfl_xor_sync(0xffffffff, s, 1);
            s += __shfl_xor_sync(0xffffffff, s, 2);
            if (t == 0) sums[weighed * 16 + 8 * i + g] = s;
        }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2 * U; ++i) {
        float s = sums[t * 16 * U + 8 * i + g];
        if (T == 8) s += sums[(t + 4) * 16 * U + 8 * i + g];
        s += __shfl_xor_sync(0xffffffff, s, 1);
        s += __shfl_xor_sync(0xffffffff, s, 2);
        const int h = h0 + 8 * i + g;
        if (h >= heads) continue;
        if (split == 0) s += __expf(sinks[h] - top[i]);
        const int e = warp * 64 + 16 * t;
        const float(*a)[4] = acc[i >> 1];
        const int c = 2 * (i & 1);
        uint4* o = (uint4*)(out + ((at + h) * splits + split) * HY_LATENT + e);
        if (splits == 1) {
            const float inv = 1.0f / s;
#pragma unroll
            for (int j = 0; j < 2; ++j)
                o[j] = make_uint4(hy_pack(a[0][c + j] * inv, a[1][c + j] * inv),
                                  hy_pack(a[2][c + j] * inv, a[3][c + j] * inv),
                                  hy_pack(a[4][c + j] * inv, a[5][c + j] * inv),
                                  hy_pack(a[6][c + j] * inv, a[7][c + j] * inv));
        } else {
            float most = 0.0f;
#pragma unroll
            for (int w = 0; w < HY_ATTN_WARPS; ++w)
                most = fmaxf(most, sizes[w * 16 * U + 8 * i + g]);
            const float step = most * (1.0f / HY_FIXED), inv = most > 0.0f ? 1.0f / step : 0.0f;
            if (warp == 0 && t == 0)
                tops[(at + h) * splits + split] = make_float4(top[i], s, step, 0.0f);
#pragma unroll
            for (int j = 0; j < 2; ++j)
                o[j] = make_uint4(hy_fix(a[0][c + j] * inv, a[1][c + j] * inv),
                                  hy_fix(a[2][c + j] * inv, a[3][c + j] * inv),
                                  hy_fix(a[4][c + j] * inv, a[5][c + j] * inv),
                                  hy_fix(a[6][c + j] * inv, a[7][c + j] * inv));
        }
    }
}

// `absorbed`: `[rows][heads][512]` binary16, `k_b`'s output. `q`:
// `[rows][heads][256]` fp32, `q_b`'s, whose last 64 are turned here.
//
// `out` is `[rows][heads][splits][512]`: what each split of a row's keys
// reads, in binary16 where there is one. Where there are more they are
// `hy_fix`'s, not normalized, for `hy4_expand` to put together, and `tops`
// `[rows][heads][splits]` has a split's largest score, its sum of weights and
// the size of a step. The sink is in the first split's.
//
// grid: (ceil(heads / 16U), rows, splits). block: 256 threads.
template <int U, int T, bool Q8>
__device__ __forceinline__ void hy4_attn(
    const unsigned short* __restrict__ absorbed, const float* __restrict__ q,
    const float2* __restrict__ turns, const int4* __restrict__ rows,
    const unsigned long long* __restrict__ slots, const int* __restrict__ picks,
    const int* __restrict__ from, const float* __restrict__ sinks,
    unsigned short* __restrict__ out, float4* __restrict__ tops,
    int heads, int window, int ring
) {
    __shared__ float4 products[HY_ATTN_WARPS][T][U][32];
    __shared__ uint2 weights[T][U][32];
    __shared__ float highest[T][16 * U];
    // The pools of a run of picks.
    __shared__ int listed[HY_PICKS + 1];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row = blockIdx.y, split = blockIdx.z, splits = gridDim.z;
    const int h0 = blockIdx.x * 16 * U;
    const int4 r = rows[row];
    const HyReads reads =
        hy_reads(r.x, window, from ? from + row : 0, picks + (long long)row * HY_PICKS);
    const unsigned char* cache = (const unsigned char*)slots[r.y * 3];
    const long long at = (long long)row * heads;

    // Heads 16u + g and 16u + 8 + g of the block.
    unsigned qk[2 * U][9];
    float top[2 * U];
    float acc[U][8][4];
    hy_queries(absorbed, q, turns, sinks, heads, row, h0, split, qk, top);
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
    const bool weighs = warp < T * U;
    float total[2] = {0.0f, 0.0f};

    const int tiles = (reads.count + 7) >> 3;
    const int share = (tiles + splits - 1) / splits;
    const int end = min(tiles, (split + 1) * share);
    // The run, `[from_n, to_n)` of the list; none where the row has less.
    const int from_n = split * share * 8, to_n = min(end * 8, reads.count);
    if (reads.picks) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int e = threadIdx.x + j * HY_ATTN_WARPS * 32, n = (from_n >> 2) + e;
            if (n * 4 < to_n) listed[e] = reads.pool(n);
        }
        __syncthreads();
    }
    // Where the ring has the row's first; the rest are less than a turn on.
    const int start = ring > 0 ? reads.first % ring : reads.first;
    const auto load = [&](HyLoaded<Q8>& k, int tile) {
        // Past the end of the run a lane has its last again: it is there, and
        // gets no weight.
        const int n = min(tile * 8 + g, to_n - 1);
        int at = start + n;
        if (reads.picks) at = listed[(n - from_n) >> 2] * 4 + (n & 3);
        else if (ring > 0 && at >= ring) at -= ring;
        k.load(cache, at, warp, t);
    };
    HyLoaded<Q8> next[T];
    if (from_n < to_n)
#pragma unroll
        for (int i = 0; i < T; ++i) load(next[i], split * share + i);
    for (int s0 = split * share; s0 < end; s0 += T) {
        HyShare k[T];
#pragma unroll
        for (int i = 0; i < T; ++i) k[i] = next[i].share();
        if (s0 + T < end)
#pragma unroll
            for (int i = 0; i < T; ++i) load(next[i], s0 + T + i);
        float d[T][U][4];
#pragma unroll
        for (int i = 0; i < T; ++i)
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int e = 0; e < 4; ++e) d[i][u][e] = 0.0f;
#pragma unroll
        for (int s = 0; s < 9; ++s)
#pragma unroll
            for (int i = 0; i < T; ++i)
#pragma unroll
                for (int u = 0; u < U; ++u)
                    hy_mma(d[i][u], qk[2 * u][s], qk[2 * u + 1][s], k[i].pair(s));
#pragma unroll
        for (int i = 0; i < T; ++i)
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
            hy_masked(sum, (s0 + mi) * 8 + 2 * t, to_n, sc);
            hy_highest(sc, highest[mi] + 16 * mu);
        }
        __syncthreads();

        float fade[2 * U];
        bool raised = false;
#pragma unroll
        for (int i = 0; i < 2 * U; ++i) {
            float now = top[i];
#pragma unroll
            for (int n = 0; n < T; ++n) now = fmaxf(now, highest[n][8 * i + g]);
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
        for (int i = 0; i < T; ++i) {
            uint2 a[U];
#pragma unroll
            for (int u = 0; u < U; ++u) a[u] = weights[i][u][lane];
            hy_values(k[i], a, acc);
        }
    }
    __syncthreads();

    hy_leave<U, T>(acc, top, total, weighs ? mi * U + mu : -1, sinks, out, tops, heads, row, h0,
                   split, splits, (float*)products);
}

#define HY_ATTN_ENTRY(name, U, T, Q8)                                                       \
    extern "C" __global__ void __launch_bounds__(HY_ATTN_WARPS * 32) name(                  \
        const unsigned short* absorbed, const float* q, const float2* turns,                \
        const int4* rows, const unsigned long long* slots, const int* picks,                \
        const int* from, const float* sinks, unsigned short* out, float4* tops,             \
        int heads, int window, int ring                                                     \
    ) {                                                                                     \
        hy4_attn<U, T, Q8>(absorbed, q, turns, rows, slots, picks, from, sinks, out, tops,  \
                           heads, window, ring);                                            \
    }
HY_ATTN_ENTRY(hy4_attn_u1_half, 1, 8, false)
HY_ATTN_ENTRY(hy4_attn_u2_half, 2, 4, false)
HY_ATTN_ENTRY(hy4_attn_u1_q8, 1, 8, true)
HY_ATTN_ENTRY(hy4_attn_u2_q8, 2, 4, true)
