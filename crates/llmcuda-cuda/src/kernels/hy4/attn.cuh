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
// Nine warps, each owning 64 of a row's 576 elements for the whole walk: its
// share of the queries and of the output sums stay in registers, and it
// loads its own share of the keys, and of the values, which are the first
// 512 elements of the same rows. A step is NS tiles:
//
//   products   each warp's 64 elements of `Q K^T`, left in shared memory;
//   weights    a warp a (tile, sixteen heads): the nine parts summed, the
//              mask, the running maximum a head, the exponentials;
//   values     the first eight warps each take the weights to their share
//              of the values.
//
// Within its 64 elements a lane quarter t owns [16t, 16t + 16) of a key, and
// output column n of product m is element 8n + m, so both loads of a tile
// are 16 bytes wide and cover the same lines.
//
// Scores, their softmax and every sum are fp32; queries, cache rows and the
// weights enter the products as binary16.
#define HY_ATTN_WARPS 9
#define HY_ATTN_TILES 4

// The pools a row reads.
struct HyReads {
    const int* picks;
    int first, count, own, lowest, last;

    __device__ __forceinline__ int pool(int i) const {
        if (!picks) return first + i;
        return i < count - 1 ? picks[i] : own;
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

// Elements [16t, 16t + 16) of a warp's 64 of one row, as binary16 pairs.
template <bool Q8>
__device__ __forceinline__ void hy_key_share(
    const unsigned char* cache, long long pool, int member, int warp, int t, unsigned* k
) {
    if (Q8) {
        const unsigned char* base = cache + pool * HY_Q8_POOL;
        const uint4 q = *(const uint4*)(base + member * HY_KEY + warp * 64 + 16 * t);
        unsigned s = *(const unsigned short*)(base + HY_Q8_SCALES +
                                              ((warp * 2 + (t >> 1)) * 4 + member) * 2);
        s |= s << 16;
        hy_q8x4(q.x, s, k[0], k[1]);
        hy_q8x4(q.y, s, k[2], k[3]);
        hy_q8x4(q.z, s, k[4], k[5]);
        hy_q8x4(q.w, s, k[6], k[7]);
    } else {
        const uint4* p =
            (const uint4*)(cache + (pool * 4 + member) * (HY_KEY * 2) + warp * 128 + 32 * t);
        const uint4 a = p[0], b = p[1];
        k[0] = a.x; k[1] = a.y; k[2] = a.z; k[3] = a.w;
        k[4] = b.x; k[5] = b.y; k[6] = b.z; k[7] = b.w;
    }
}

// Elements [8g, 8g + 8) of a warp's 64 of one row.
template <bool Q8>
__device__ __forceinline__ void hy_value_share(
    const unsigned char* cache, long long pool, int member, int warp, int g, unsigned* v
) {
    if (Q8) {
        const unsigned char* base = cache + pool * HY_Q8_POOL;
        const uint2 q = *(const uint2*)(base + member * HY_KEY + warp * 64 + 8 * g);
        unsigned s = *(const unsigned short*)(base + HY_Q8_SCALES +
                                              ((warp * 2 + (g >> 2)) * 4 + member) * 2);
        s |= s << 16;
        hy_q8x4(q.x, s, v[0], v[1]);
        hy_q8x4(q.y, s, v[2], v[3]);
    } else {
        const uint4 a = *(const uint4*)(cache + (pool * 4 + member) * (HY_KEY * 2) + warp * 128 +
                                        16 * g);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    }
}

// `absorbed`: `[rows][heads][512]` binary16, `k_b`'s output. `q`:
// `[rows][heads][256]` fp32, `q_b`'s, whose last 64 are turned here.
//
// With one split `out` is `[rows][heads][512]` binary16, normalized. With
// more, `part` is `[rows][heads][splits][514]` fp32: a split's maximum, its
// sum of weights and its unnormalized output, for `hy4_attn_merge`. The sink
// is in the first split's.
//
// grid: (ceil(heads / 16U), rows, splits). block: 288 threads.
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
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row = blockIdx.y, split = blockIdx.z, splits = gridDim.z;
    const int h0 = blockIdx.x * 16 * U;
    const int4 r = rows[row];
    const HyReads reads =
        hy_reads(r.x, window, from ? from + row : 0, picks + (long long)row * HY_PICKS);
    const unsigned char* cache = (const unsigned char*)slots[r.y * 3];
    const int pools = ring >> 2;

    // Heads 16u + g and 16u + 8 + g of the block.
    unsigned qk[2 * U][8];
    float top[2 * U], total[2 * U];
    float acc[U][8][4];
#pragma unroll
    for (int i = 0; i < 2 * U; ++i) {
        const int h = h0 + 8 * i + g;
#pragma unroll
        for (int s = 0; s < 8; ++s) qk[i][s] = 0u;
        top[i] = HY_LOWEST;
        total[i] = 0.0f;
        if (h >= heads) continue;
        const long long at = (long long)row * heads + h;
        if (warp < 8) {
            const uint4* p = (const uint4*)(absorbed + at * HY_LATENT + warp * 64 + 16 * t);
            const uint4 a = p[0], b = p[1];
            qk[i][0] = a.x; qk[i][1] = a.y; qk[i][2] = a.z; qk[i][3] = a.w;
            qk[i][4] = b.x; qk[i][5] = b.y; qk[i][6] = b.z; qk[i][7] = b.w;
        } else {
            const float2* p = (const float2*)(q + at * HY_QUERY + HY_NOPE) + 8 * t;
            const float2* cs = turns + (long long)row * 32 + 8 * t;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const float2 v = p[s];
                const float2 o = hy_turn(v.x, v.y, cs[s]);
                qk[i][s] = hy_pack(o.x, o.y);
            }
        }
        if (split == 0) {
            // The sink: a weight of one at its own maximum, and no value.
            top[i] = sinks[h];
            total[i] = warp == 0 && t == 0 ? 1.0f : 0.0f;
        }
    }
#pragma unroll
    for (int u = 0; u < U; ++u)
#pragma unroll
        for (int m = 0; m < 8; ++m)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[u][m][i] = 0.0f;

    const int tiles = (reads.count + 1) >> 1;
    const int share = (tiles + splits - 1) / splits;
    const int end = min(tiles, (split + 1) * share);
    for (int s0 = split * share; s0 < end; s0 += HY_ATTN_TILES) {
        // The cache pools of the step, and the positions they start at; a
        // place past the end has none.
        int at[HY_ATTN_TILES][2], first[HY_ATTN_TILES][2];
#pragma unroll
        for (int i = 0; i < HY_ATTN_TILES; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int n = (s0 + i) * 2 + j;
                const int pool = s0 + i < end && n < reads.count ? reads.pool(n) : -1;
                first[i][j] = pool < 0 ? 0x40000000 : pool * 4;
                at[i][j] = pool < 0 ? 0 : (pools > 0 ? pool % pools : pool);
            }
#pragma unroll
        for (int i = 0; i < HY_ATTN_TILES; ++i) {
            const int j = first[i][g >> 2] + (g & 3);
            unsigned k[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (j >= reads.lowest && j <= reads.last)
                hy_key_share<Q8>(cache, at[i][g >> 2], g & 3, warp, t, k);
#pragma unroll
            for (int u = 0; u < U; ++u) {
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int s = 0; s < 8; ++s) hy_mma(d, qk[2 * u][s], qk[2 * u + 1][s], k[s]);
                products[warp][i][u][lane] = make_float4(d[0], d[1], d[2], d[3]);
            }
        }
        __syncthreads();

        const int mi = warp / U, mu = warp % U;
        const bool weighs = warp < HY_ATTN_TILES * U;
        float sc[4] = {HY_LOWEST, HY_LOWEST, HY_LOWEST, HY_LOWEST};
        if (weighs) {
#pragma unroll
            for (int i = 0; i < 4; ++i) sc[i] = 0.0f;
#pragma unroll
            for (int w = 0; w < HY_ATTN_WARPS; ++w) {
                const float4 d = products[w][mi][mu][lane];
                sc[0] += d.x;
                sc[1] += d.y;
                sc[2] += d.z;
                sc[3] += d.w;
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int j = first[mi][t >> 1] + ((2 * t + i) & 3);
                const bool seen = j >= reads.lowest && j <= reads.last;
                sc[i] = seen ? sc[i] * HY_SCALE : HY_LOWEST;
                sc[2 + i] = seen ? sc[2 + i] * HY_SCALE : HY_LOWEST;
            }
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
#pragma unroll
        for (int i = 0; i < 2 * U; ++i) {
            float now = top[i];
#pragma unroll
            for (int n = 0; n < HY_ATTN_TILES; ++n) now = fmaxf(now, tops[n][8 * i + g]);
            fade[i] = __expf(top[i] - now);
            top[i] = now;
            total[i] *= fade[i];
        }
        if (weighs) {
            float e[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float over = sc[i] - top[2 * mu + (i >> 1)];
                e[i] = sc[i] > HY_LOWEST ? __expf(over) : 0.0f;
            }
            total[2 * mu] += e[0] + e[1];
            total[2 * mu + 1] += e[2] + e[3];
            weights[mi][mu][lane] = make_uint2(hy_pack(e[0], e[1]), hy_pack(e[2], e[3]));
        }
        __syncthreads();

        if (warp < 8) {
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    acc[u][m][0] *= fade[2 * u];
                    acc[u][m][1] *= fade[2 * u];
                    acc[u][m][2] *= fade[2 * u + 1];
                    acc[u][m][3] *= fade[2 * u + 1];
                }
#pragma unroll
            for (int i = 0; i < HY_ATTN_TILES; ++i) {
                const int half = t >> 1, member = (2 * t) & 3;
                const int j = first[i][half] + member;
                unsigned va[4] = {0u, 0u, 0u, 0u}, vb[4] = {0u, 0u, 0u, 0u};
                if (j >= reads.lowest && j <= reads.last)
                    hy_value_share<Q8>(cache, at[i][half], member, warp, g, va);
                if (j + 1 >= reads.lowest && j + 1 <= reads.last)
                    hy_value_share<Q8>(cache, at[i][half], member + 1, warp, g, vb);
                uint2 a[U];
#pragma unroll
                for (int u = 0; u < U; ++u) a[u] = weights[i][u][lane];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const unsigned sh = 16 * (m & 1);
                    const unsigned b = ((va[m >> 1] >> sh) & 0xffffu) |
                                       (((vb[m >> 1] >> sh) & 0xffffu) << 16);
#pragma unroll
                    for (int u = 0; u < U; ++u) hy_mma(acc[u][m], a[u].x, a[u].y, b);
                }
            }
        }
    }
    __syncthreads();

    // Every warp holds the sums of the weights it made.
#pragma unroll
    for (int i = 0; i < 2 * U; ++i) {
        float s = total[i];
        s += __shfl_xor_sync(0xffffffff, s, 1);
        s += __shfl_xor_sync(0xffffffff, s, 2);
        if (t == 0) ((float*)products)[warp * 16 * U + 8 * i + g] = s;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2 * U; ++i) {
        const int h = h0 + 8 * i + g;
        if (h >= heads || warp >= 8) continue;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < HY_ATTN_WARPS; ++w) s += ((const float*)products)[w * 16 * U + 8 * i + g];
        const long long at = (long long)row * heads + h;
        const float* a = acc[i >> 1][0] + 2 * (i & 1);
        const int e = warp * 64 + 16 * t;
        if (splits == 1) {
            const float inv = 1.0f / s;
            unsigned short* o = out + at * HY_LATENT + e;
#pragma unroll
            for (int m = 0; m < 8; m += 2) {
                *(unsigned*)(o + m) = hy_pack(a[4 * m] * inv, a[4 * m + 4] * inv);
                *(unsigned*)(o + 8 + m) = hy_pack(a[4 * m + 1] * inv, a[4 * m + 5] * inv);
            }
        } else {
            float* o = part + (at * splits + split) * (HY_LATENT + 2);
            if (warp == 0 && t == 0) {
                o[0] = top[i];
                o[1] = s;
            }
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                o[2 + e + m] = a[4 * m];
                o[2 + e + 8 + m] = a[4 * m + 1];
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
