// The attention of a draft layer: a block of a few rows, all of which read
// the same rows of the target's cache, and the block's own up to each.
//
// So the unit of work is not a row, as in the target's attention, but the
// whole block: `Q K^T`, a softmax a query, and `W V`, a launch each, over
// keys that lie end to end. The keys are put there once a pass, of every
// layer at once (`dfly_gather`); their format, the indexer's picks and the
// place a pool is cut at end there.
//
// `keys` is a layer's `[DF_KEYS][576]` binary16: what the target's row read,
// then the block's own rows. A query is one head of one row, `row * heads +
// head`; it sees `history + row + 1` of them.
//
// Fragments of m16n8k8 are as PTX has them (ISA 9.7.16.5.7): of A a lane
// (g, t) holds rows g and g + 8, columns 2t and 2t + 1; of B rows 2t and 2t +
// 1, column g; of C rows g and g + 8, columns 2t and 2t + 1. The order of a
// contraction is free, so over 64 elements lane quarter t has 16t to 16t +
// 15 of both operands, eight pairs that one 16-byte load or two bring.

// Rows a layer's keys have room for: the target's budget and a block.
#define DF_KEYS 2056
// Queries of a block of threads.
#define DF_QUERIES 32
// Halves of padding a staged query, so that its lanes' 16-byte loads fall on
// eight different bank groups.
#define DF_PAD 8

// The target's cache rows a draft reads, `[layers][DF_KEYS][576]`: for the
// target's row at position `source`, the pools it picked and its own up to
// itself, or every one while there are no more than it may read.
//
// `latents` has the address of each layer's cache; layer l's picks are the 511
// at `picks + l * stride`.
//
// grid: (64, layers), eight pools a block. block: 256 threads.
template <bool Q8>
__device__ __forceinline__ void dfly_gather(
    const unsigned long long* __restrict__ latents, const int* __restrict__ picks,
    unsigned short* __restrict__ keys, int stride, int source
) {
    const int layer = blockIdx.y, own = source >> 2;
    const bool picked = own > HY_PICKS;
    const int pools = picked ? HY_PICKS + 1 : own + 1;
    const unsigned char* cache = (const unsigned char*)latents[layer];
    unsigned short* to = keys + (long long)layer * DF_KEYS * HY_KEY;
    // Eight elements a step, 72 steps a row, 32 rows.
    for (int i = threadIdx.x; i < 32 * (HY_KEY / 8); i += blockDim.x) {
        const int row = i / (HY_KEY / 8), e = (i - row * (HY_KEY / 8)) * 8;
        const int n = blockIdx.x * 8 + (row >> 2), member = row & 3;
        if (n >= pools || (n == pools - 1 && member > (source & 3))) continue;
        const int pool = n == pools - 1 ? own : picked ? picks[(long long)layer * stride + n] : n;
        uint4 v;
        if (!Q8) {
            v = *(const uint4*)(cache + ((long long)pool * 4 + member) * (HY_KEY * 2) + e * 2);
        } else {
            const unsigned char* base = cache + (long long)pool * HY_Q8_POOL;
            const uint2 q = *(const uint2*)(base + member * HY_KEY + e);
            unsigned s = ((const unsigned short*)(base + HY_Q8_SCALES))[(e >> 5) * 4 + member];
            s |= s << 16;
            hy_q8x4(q.x, s, v.x, v.y);
            hy_q8x4(q.y, s, v.z, v.w);
        }
        *(uint4*)(to + (long long)(n * 4 + member) * HY_KEY + e) = v;
    }
}

extern "C" __global__ void dfly_gather_half(
    const unsigned long long* latents, const int* picks, unsigned short* keys, int stride,
    int source
) {
    dfly_gather<false>(latents, picks, keys, stride, source);
}
extern "C" __global__ void dfly_gather_q8(
    const unsigned long long* latents, const int* picks, unsigned short* keys, int stride,
    int source
) {
    dfly_gather<true>(latents, picks, keys, stride, source);
}

// `scores[query][key] = q . k / 16`, `[queries][DF_KEYS]` fp32.
//
// `absorbed`: `[queries][512]` binary16, `k_b`'s output. `q`: `[queries]
// [256]` fp32, `q_b`'s, whose last 64 are turned here by their row's
// rotation, `turns[row][32]`.
//
// A block stages 32 queries, and each of its warps walks tiles of eight keys.
//
// grid: (splits of the keys, ceil(queries / 32)). block: 256 threads.
extern "C" __global__ void __launch_bounds__(256) dfly_score(
    const unsigned short* __restrict__ absorbed, const float* __restrict__ q,
    const float2* __restrict__ turns, const unsigned short* __restrict__ keys,
    float* __restrict__ scores, int heads, int queries, int reads
) {
    __shared__ uint4 staged[DF_QUERIES * (HY_KEY + DF_PAD) / 8];
    unsigned short* stage = (unsigned short*)staged;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int first = blockIdx.y * DF_QUERIES;
    // A query is 64 steps of eight elements of its latent part and eight of
    // its turned one.
    const int STEPS = HY_KEY / 8;
    for (int i = tid; i < DF_QUERIES * STEPS; i += 256) {
        const int n = i / STEPS, e = (i - n * STEPS) * 8;
        const long long at = first + n;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (at < queries) {
            if (e < HY_LATENT) {
                v = *(const uint4*)(absorbed + at * HY_LATENT + e);
            } else {
                const float* tail = q + at * HY_QUERY + HY_NOPE + (e - HY_LATENT);
                const float4 a = ((const float4*)tail)[0], b = ((const float4*)tail)[1];
                const float2* cs = turns + (at / heads) * 32 + (e - HY_LATENT) / 2;
                const float2 x = hy_turn(a.x, a.y, cs[0]), y = hy_turn(a.z, a.w, cs[1]);
                const float2 z = hy_turn(b.x, b.y, cs[2]), w = hy_turn(b.z, b.w, cs[3]);
                v = make_uint4(hy_pack(x.x, x.y), hy_pack(y.x, y.y), hy_pack(z.x, z.y),
                               hy_pack(w.x, w.y));
            }
        }
        *(uint4*)(stage + n * (HY_KEY + DF_PAD) + e) = v;
    }
    __syncthreads();

    const int tiles = (reads + 7) >> 3, share = (tiles + gridDim.x - 1) / gridDim.x;
    const int end = min(tiles, (int)(blockIdx.x + 1) * share);
    for (int tile = blockIdx.x * share + warp; tile < end; tile += 8) {
        const int key = tile * 8 + g;
        float d[DF_QUERIES / 16][4];
#pragma unroll
        for (int m = 0; m < DF_QUERIES / 16; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) d[m][i] = 0.0f;
#pragma unroll 1
        for (int c = 0; c < HY_KEY / 64; ++c) {
            const int e = c * 64 + 16 * t;
            uint4 b[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
            if (key < reads) {
                const uint4* k = (const uint4*)(keys + (long long)key * HY_KEY + e);
                b[0] = k[0];
                b[1] = k[1];
            }
#pragma unroll
            for (int m = 0; m < DF_QUERIES / 16; ++m) {
                const unsigned short* a = stage + (16 * m + g) * (HY_KEY + DF_PAD) + e;
                const uint4* lo = (const uint4*)a;
                const uint4* hi = (const uint4*)(a + 8 * (HY_KEY + DF_PAD));
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint4 x = lo[j], y = hi[j];
                    hy_mma(d[m], x.x, y.x, b[j].x);
                    hy_mma(d[m], x.y, y.y, b[j].y);
                    hy_mma(d[m], x.z, y.z, b[j].z);
                    hy_mma(d[m], x.w, y.w, b[j].w);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < DF_QUERIES / 16; ++m)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int query = first + 16 * m + 8 * half + g;
                if (query >= queries) continue;
                *(float2*)(scores + (long long)query * DF_KEYS + tile * 8 + 2 * t) =
                    make_float2(d[m][2 * half] * HY_SCALE, d[m][2 * half + 1] * HY_SCALE);
            }
    }
}

// Each query's softmax with its sink: `weights[query][key]` binary16, scaled
// so that the largest of the query's, the sink's included, is one, and
// `totals[query]` what they add up to with the sink's. Past what a query
// sees they are zero, to the end of the last eight keys.
//
// grid: (ceil(queries / 8),), a query a warp. block: 256 threads.
extern "C" __global__ void dfly_weigh(
    const float* __restrict__ scores, const float* __restrict__ sinks,
    unsigned short* __restrict__ weights, float* __restrict__ totals, int heads, int queries,
    int history, int reads
) {
    const int query = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (query >= queries) return;
    const int sees = history + query / heads + 1, written = (reads + 7) & ~7;
    const float* s = scores + (long long)query * DF_KEYS;
    const float sink = sinks[query % heads];
    float top = sink;
    for (int k = 4 * lane; k < sees; k += 128) {
        const float4 v = *(const float4*)(s + k);
        top = fmaxf(top, v.x);
        if (k + 1 < sees) top = fmaxf(top, v.y);
        if (k + 2 < sees) top = fmaxf(top, v.z);
        if (k + 3 < sees) top = fmaxf(top, v.w);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, off));
    float total = 0.0f;
    unsigned short* w = weights + (long long)query * DF_KEYS;
    for (int k = 4 * lane; k < written; k += 128) {
        const float4 v = *(const float4*)(s + k);
        const float a = k < sees ? __expf(v.x - top) : 0.0f;
        const float b = k + 1 < sees ? __expf(v.y - top) : 0.0f;
        const float c = k + 2 < sees ? __expf(v.z - top) : 0.0f;
        const float d = k + 3 < sees ? __expf(v.w - top) : 0.0f;
        total += (a + b) + (c + d);
        *(uint2*)(w + k) = make_uint2(hy_pack(a, b), hy_pack(c, d));
    }
    total = hy_warp_sum(total) + __expf(sink - top);
    if (lane == 0) totals[query] = total;
}

// What each query reads of the latent: `[queries][512]` binary16, the
// weighted sum of the keys' first 512 elements over its total.
//
// A block has 32 queries and 32 of the elements, eight a warp, and stages
// those of 128 keys at a time: 64 for each half of its warps, whose sums are
// added at the end. A draft has few queries, so there are few blocks, and
// with all the keys to one warp they were half as many and twice as long.
//
// grid: (16, ceil(queries / 32)). block: 256 threads.
extern "C" __global__ void __launch_bounds__(256) dfly_read(
    const unsigned short* __restrict__ weights, const float* __restrict__ totals,
    const unsigned short* __restrict__ keys, unsigned short* __restrict__ out, int queries,
    int reads
) {
    __shared__ uint4 staged[128 * 4];
    __shared__ float4 other[DF_QUERIES / 16][128];
    const unsigned short* stage = (const unsigned short*)staged;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int side = warp >> 2, eight = warp & 3;
    const int first = blockIdx.y * DF_QUERIES, column = blockIdx.x * 32;
    const int written = (reads + 7) & ~7;
    float d[DF_QUERIES / 16][4];
#pragma unroll
    for (int m = 0; m < DF_QUERIES / 16; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i) d[m][i] = 0.0f;
    for (int from = 0; from < reads; from += 128) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = tid + 256 * j, key = from + (i >> 2);
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (key < reads)
                v = *(const uint4*)(keys + (long long)key * HY_KEY + column + (i & 3) * 8);
            staged[i] = v;
        }
        __syncthreads();
        // Keys 16t to 16t + 15 of this side's 64, of this warp's element g.
        const int own = 64 * side + 16 * t;
        unsigned b[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const unsigned short* v = stage + (own + 2 * s) * 32 + eight * 8 + g;
            b[s] = (unsigned)v[0] | ((unsigned)v[32] << 16);
        }
#pragma unroll
        for (int m = 0; m < DF_QUERIES / 16; ++m) {
            unsigned a[2][8];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int query = first + 16 * m + 8 * half + g;
                const uint4* w = (const uint4*)(weights + (long long)query * DF_KEYS + from + own);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (query < queries && from + own + 8 * j < written) v = w[j];
                    a[half][4 * j] = v.x;
                    a[half][4 * j + 1] = v.y;
                    a[half][4 * j + 2] = v.z;
                    a[half][4 * j + 3] = v.w;
                }
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) hy_mma(d[m], a[0][s], a[1][s], b[s]);
        }
        __syncthreads();
    }
    const int pair = eight * 32 + lane;
    if (side == 1)
#pragma unroll
        for (int m = 0; m < DF_QUERIES / 16; ++m)
            other[m][pair] = make_float4(d[m][0], d[m][1], d[m][2], d[m][3]);
    __syncthreads();
    if (side == 1) return;
#pragma unroll
    for (int m = 0; m < DF_QUERIES / 16; ++m) {
        const float4 o = other[m][pair];
        const float sum[4] = {d[m][0] + o.x, d[m][1] + o.y, d[m][2] + o.z, d[m][3] + o.w};
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int query = first + 16 * m + 8 * half + g;
            if (query >= queries) continue;
            const float inv = 1.0f / totals[query];
            *(unsigned*)(out + (long long)query * HY_LATENT + column + eight * 8 + 2 * t) =
                hy_pack(sum[2 * half] * inv, sum[2 * half + 1] * inv);
        }
    }
}
