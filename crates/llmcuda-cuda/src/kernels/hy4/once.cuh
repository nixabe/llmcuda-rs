// `hy4_attn` for sixteen heads and a split of no more than 64 keys, which is
// what every row of a narrow pass has: one step of it, the same sums in the
// same order and so the same bits. Nothing is kept from one step to the next,
// and the tiles' products take turns in shared memory, which leaves both it
// and the registers for two blocks a multiprocessor. One waits for memory
// while the other works, and a pass of two rows is still one wave.
//
// The launch is long and its bus idle, so it takes the pass's pools along
// where no row of it reads them: `raw`, `indexer` and `indexer_eps` are
// `hy4_pools_and_ring`'s, and used by the entries that have POOLS.
//
// grid: (ceil(heads / 16) by rows by splits; then, with POOLS, one a row).
// block: 256 threads.
struct HyOnce {
    const unsigned short* absorbed;
    const float* q;
    const float2* turns;
    const int4* rows;
    const unsigned long long* slots;
    const int* picks;
    const float* sinks;
    unsigned short* out;
    float4* tops;
    const float* raw;
    const float* indexer;
    float indexer_eps;
    int heads, row_count, splits, window, ring;
};

template <bool Q8>
__device__ __forceinline__ void hy4_attn_once(
    const HyOnce& a, int block, int row, int split,
    float4 (&products)[HY_ATTN_WARPS][HY_ATTN_WARPS / 2][32]
) {
    const int T = HY_ATTN_WARPS;
    __shared__ uint2 weights[T][32];
    __shared__ float highest[T][16];
    __shared__ int listed[2 * T];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int splits = a.splits, h0 = block * 16;
    unsigned qk[2][9];
    float top[2];
    hy_queries(a.absorbed, a.q, a.turns, a.sinks, a.heads, row, h0, split, qk, top);

    // The run, `[from, to)` of what the row reads; none where it has less.
    const int4 r = a.rows[row];
    const HyReads reads = hy_reads(r.x, a.window, 0, a.picks + (long long)row * HY_PICKS);
    const int tiles = (reads.count + 7) >> 3, share = (tiles + splits - 1) / splits;
    const int from = split * share * 8, to = min(from + share * 8, reads.count);
    float acc[1][8][4], total[2] = {0.0f, 0.0f};
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[0][m][i] = 0.0f;
    if (from < to) {
        const unsigned char* cache = (const unsigned char*)a.slots[r.y * 3];
        if (reads.picks) {
            if (threadIdx.x < 2 * T && from + (int)threadIdx.x * 4 < to)
                listed[threadIdx.x] = reads.pool((from >> 2) + threadIdx.x);
            __syncthreads();
        }
        const int ring = a.ring, start = ring > 0 ? reads.first % ring : reads.first;
        HyLoaded<Q8> asked[T];
#pragma unroll
        for (int i = 0; i < T; ++i) {
            const int n = min(from + i * 8 + g, to - 1);
            int at = start + n;
            if (reads.picks) at = listed[(n - from) >> 2] * 4 + (n & 3);
            else if (ring > 0 && at >= ring) at -= ring;
            asked[i].load(cache, at, warp, t);
        }
        HyShare k[T];
#pragma unroll
        for (int i = 0; i < T; ++i) k[i] = asked[i].share();

        // Half the tiles, and the other half once those are summed. A warp
        // sums the tile it weighs.
        float sc[4];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            float d[T / 2][4];
#pragma unroll
            for (int i = 0; i < T / 2; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) d[i][e] = 0.0f;
#pragma unroll
            for (int s = 0; s < 9; ++s)
#pragma unroll
                for (int i = 0; i < T / 2; ++i)
                    hy_mma(d[i], qk[0][s], qk[1][s], k[half * T / 2 + i].pair(s));
            if (half) __syncthreads();
#pragma unroll
            for (int i = 0; i < T / 2; ++i)
                products[warp][i][lane] = make_float4(d[i][0], d[i][1], d[i][2], d[i][3]);
            __syncthreads();
            if (warp / (T / 2) != half) continue;
            float4 sum = products[0][warp % (T / 2)][lane];
#pragma unroll
            for (int w = 1; w < HY_ATTN_WARPS; ++w) {
                const float4 part = products[w][warp % (T / 2)][lane];
                sum.x += part.x;
                sum.y += part.y;
                sum.z += part.z;
                sum.w += part.w;
            }
            hy_masked(sum, from + warp * 8 + 2 * t, to, sc);
            hy_highest(sc, highest[warp]);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int n = 0; n < T; ++n) top[i] = fmaxf(top[i], highest[n][8 * i + g]);
        float e[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) e[i] = sc[i] > HY_LOWEST ? __expf(sc[i] - top[i >> 1]) : 0.0f;
        total[0] = e[0] + e[1];
        total[1] = e[2] + e[3];
        weights[warp][lane] = make_uint2(hy_pack(e[0], e[1]), hy_pack(e[2], e[3]));
        __syncthreads();
#pragma unroll
        for (int i = 0; i < T; ++i) {
            const uint2 w[1] = {weights[i][lane]};
            hy_values(k[i], w, acc);
        }
        __syncthreads();
    }
    hy_leave<1, T>(acc, top, total, warp, a.sinks, a.out, a.tops, a.heads, row, h0, split,
                   splits, (float*)products);
}

template <bool Q8, bool POOLS>
__device__ __forceinline__ void hy4_once(const HyOnce& a) {
    // A block is one or the other, and so is its shared memory.
    __shared__ float4 products[HY_ATTN_WARPS][HY_ATTN_WARPS / 2][32];
    const int across = (a.heads + 15) / 16, reads = across * a.row_count * a.splits;
    const int b = blockIdx.x;
    if (!POOLS || b < reads)
        hy4_attn_once<Q8>(a, b % across, b / across % a.row_count, b / (across * a.row_count),
                          products);
    else
        hy4_pool_row<3>(*(HyPoolRoom*)products, b - reads, a.raw, a.indexer, a.turns, a.rows,
                        a.slots, a.indexer_eps);
}

// Without the pools' code in it the read is 2 us faster (`front.cuh`).
#define HY_ONCE_ENTRY(name, Q8, POOLS)                                                      \
    extern "C" __global__ void __launch_bounds__(256, 2) name(HyOnce a) {                   \
        hy4_once<Q8, POOLS>(a);                                                             \
    }
HY_ONCE_ENTRY(hy4_once_half, false, false)
HY_ONCE_ENTRY(hy4_once_q8, true, false)
HY_ONCE_ENTRY(hy4_once_pools_half, false, true)
HY_ONCE_ENTRY(hy4_once_pools_q8, true, true)
