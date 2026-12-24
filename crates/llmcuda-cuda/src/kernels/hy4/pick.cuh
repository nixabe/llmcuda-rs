// The HY_PICKS best pools of every row, exactly: ascending, and of equal
// scores the earlier. This file picks from every score of a row that sees at
// most HY_PICK_THREADS * HY_HELD pools, which a block holds in registers;
// `deep.cuh` has the rows that see more.
//
// The threshold is the HY_PICKS-th largest score, found a bit pair a pass
// over the scores' order-preserving integers, `qwen4_step/pick.cuh`'s way.
//
// block: 512 threads.
#define HY_PICK_THREADS 512
#define HY_PICK_WARPS 16
#define HY_HELD 16

// Larger scores to larger integers.
__device__ __forceinline__ unsigned hy_order(float f) {
    const unsigned u = __float_as_uint(f);
    return u ^ ((unsigned)((int)u >> 31) | 0x80000000u);
}

// Three counts summed over the block, none over 16 a thread: a warp's fit ten
// bits each, so they go through its shuffles and shared memory as one word.
// A lane then reads one warp's.
__device__ __forceinline__ int3 hy_block_sum(int3 v, int3* warps) {
    unsigned* words = (unsigned*)warps;
    const int lane = threadIdx.x & 31;
    unsigned mine = (unsigned)v.x | ((unsigned)v.y << 10) | ((unsigned)v.z << 20);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) mine += __shfl_xor_sync(0xffffffff, mine, off);
    if (lane == 0) words[threadIdx.x >> 5] = mine;
    __syncthreads();
    mine = lane < HY_PICK_WARPS ? words[lane] : 0u;
    unsigned xy = (mine & 1023u) | (((mine >> 10) & 1023u) << 16), z = mine >> 20;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        xy += __shfl_xor_sync(0xffffffff, xy, off);
        z += __shfl_xor_sync(0xffffffff, z, off);
    }
    __syncthreads();
    return make_int3((int)(xy & 0xffffu), (int)(xy >> 16), (int)z);
}

// The sums over the threads before this one, and over the block.
__device__ __forceinline__ int2 hy_block_before(int2 v, int2* warps, int2* all) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int2 upto = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int a = __shfl_up_sync(0xffffffff, upto.x, off);
        const int b = __shfl_up_sync(0xffffffff, upto.y, off);
        if (lane >= off) {
            upto.x += a;
            upto.y += b;
        }
    }
    if (lane == 31) warps[warp] = upto;
    __syncthreads();
    int2 before = make_int2(upto.x - v.x, upto.y - v.y);
    all->x = 0;
    all->y = 0;
#pragma unroll
    for (int w = 0; w < HY_PICK_WARPS; ++w) {
        const int2 s = warps[w];
        if (w < warp) {
            before.x += s.x;
            before.y += s.y;
        }
        all->x += s.x;
        all->y += s.y;
    }
    __syncthreads();
    return before;
}

// A level that no fewer than `keep` of the block's keys reach and fewer than
// `keep` pass: exactly `keep` reach it, or it is the `keep`-th largest. A
// key that is not there is 0.
template <int N>
__device__ __forceinline__ unsigned hy_threshold(
    const unsigned (&held)[N], int keep, int3* warps
) {
    unsigned level = 0u;
    for (int bit = 30; bit >= 0; bit -= 2) {
        const unsigned c1 = level | (1u << bit), c2 = level | (2u << bit), c3 = level | (3u << bit);
        int3 n = make_int3(0, 0, 0);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            n.x += held[i] >= c1;
            n.y += held[i] >= c2;
            n.z += held[i] >= c3;
        }
        n = hy_block_sum(n, warps);
        if (n.x == keep) return c1;
        if (n.y == keep) return c2;
        if (n.z == keep) return c3;
        level = n.z >= keep ? c3 : n.y >= keep ? c2 : n.x >= keep ? c1 : level;
    }
    return level;
}

// The selection from a row's `n` scores, a run of HELD a thread.
template <int HELD>
__device__ __forceinline__ void hy_choose_run(
    const float* scores, int n, int* __restrict__ out, int3* warps
) {
    const int share = (n + HY_PICK_THREADS - 1) / HY_PICK_THREADS;
    const int lo = min((int)threadIdx.x * share, n), hi = min(lo + share, n);
    unsigned held[HELD];
#pragma unroll
    for (int i = 0; i < HELD; ++i) held[i] = lo + i < hi ? hy_order(scores[lo + i]) : 0u;
    const unsigned level = hy_threshold(held, HY_PICKS, warps);
    int2 mine = make_int2(0, 0), all;
#pragma unroll
    for (int i = 0; i < HELD; ++i) {
        mine.x += lo + i < hi && held[i] > level;
        mine.y += lo + i < hi && held[i] == level;
    }
    const int2 before = hy_block_before(mine, (int2*)warps, &all);
    // The ties kept are the first `spare` of the row's.
    const int spare = HY_PICKS - all.x;
    int ties = before.y;
    int place = before.x + min(before.y, spare);
#pragma unroll
    for (int i = 0; i < HELD; ++i) {
        if (lo + i >= hi || held[i] < level) continue;
        if (held[i] == level && ties++ >= spare) continue;
        out[place++] = lo + i;
    }
}

// `scores`: `[blocks][stride]`, `hy4_score`'s, for the rows from `row0`.
// `picks`: `[rows][HY_PICKS]`. A row that sees no more pools than it may keep
// has nothing written: it reads them all.
//
// grid: (rows of the slice,). block: 512 threads.
extern "C" __global__ void __launch_bounds__(HY_PICK_THREADS) hy4_pick(
    const float* __restrict__ scores, const int4* __restrict__ rows, int* __restrict__ picks,
    int row0, long long stride
) {
    __shared__ int3 warps[HY_PICK_WARPS];
    const int row = row0 + blockIdx.x;
    const int n = rows[row].x >> 2;
    if (n <= HY_PICKS) return;
    const float* s = scores + (long long)blockIdx.x * stride;
    int* out = picks + (long long)row * HY_PICKS;
    if (n <= HY_PICK_THREADS * 4) hy_choose_run<4>(s, n, out, warps);
    else hy_choose_run<HY_HELD>(s, n, out, warps);
}
