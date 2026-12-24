// The HY_PICKS best pools of every row, exactly: ascending, and of equal
// scores the earlier.
//
// The threshold is the HY_PICKS-th largest score, found a bit pair a pass
// over the scores' order-preserving integers. What a thread holds of the row
// decides the cost. To HY_HELD scores a thread they sit in its registers.
// Past that the row is screened: a level guessed from a sample of it that at
// least HY_PICKS scores must reach, counted in one read, and what reaches it
// staged in shared memory, in order, in a second. Where the guess fails twice
// or the staging overflows — thousands of equal scores — the row is walked in
// memory every pass, which is slow and as exact. The scheme is
// `qwen4_step/pick.cuh`'s, for four times its pools.
//
// block: 512 threads.
#define HY_PICK_THREADS 512
#define HY_PICK_WARPS 16
#define HY_HELD 16
#define HY_STAGED 4096
#define HY_SAMPLED 8

// Larger scores to larger integers.
__device__ __forceinline__ unsigned hy_order(float f) {
    const unsigned u = __float_as_uint(f);
    return u ^ ((unsigned)((int)u >> 31) | 0x80000000u);
}

// A thread's run of a row: in registers, or `HELD == 0` where it lies.
template <int HELD>
struct HyRun {
    const float* scores;
    int lo, hi;
    unsigned held[HELD ? HELD : 1];

    __device__ __forceinline__ void load() {
#pragma unroll
        for (int i = 0; i < HELD; ++i) held[i] = lo + i < hi ? hy_order(scores[lo + i]) : 0u;
    }
    template <class Each>
    __device__ __forceinline__ void each(Each f) const {
        if (HELD) {
#pragma unroll
            for (int i = 0; i < HELD; ++i) f(held[i], lo + i, lo + i < hi);
        } else {
            for (int i = lo; i < hi; ++i) f(hy_order(scores[i]), i, true);
        }
    }
};

// Sums over the block, and over the threads before this one.
__device__ __forceinline__ int3 hy_block_sum(int3 v, int3* warps) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v.x += __shfl_xor_sync(0xffffffff, v.x, off);
        v.y += __shfl_xor_sync(0xffffffff, v.y, off);
        v.z += __shfl_xor_sync(0xffffffff, v.z, off);
    }
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = v;
    __syncthreads();
    int3 all = make_int3(0, 0, 0);
#pragma unroll
    for (int w = 0; w < HY_PICK_WARPS; ++w) {
        all.x += warps[w].x;
        all.y += warps[w].y;
        all.z += warps[w].z;
    }
    __syncthreads();
    return all;
}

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

// The `keep`-th largest of the block's scores.
template <int HELD>
__device__ __forceinline__ unsigned hy_threshold(const HyRun<HELD>& run, int keep, int3* warps) {
    unsigned level = 0u;
    for (int bit = 30; bit >= 0; bit -= 2) {
        const unsigned c1 = level | (1u << bit), c2 = level | (2u << bit), c3 = level | (3u << bit);
        int3 n = make_int3(0, 0, 0);
        run.each([&](unsigned key, int, bool valid) {
            n.x += valid && key >= c1;
            n.y += valid && key >= c2;
            n.z += valid && key >= c3;
        });
        n = hy_block_sum(n, warps);
        level = n.z >= keep ? c3 : n.y >= keep ? c2 : n.x >= keep ? c1 : level;
    }
    return level;
}

// The selection over the block's runs. `ids` maps a place to its pool, or is
// null where they are the same.
template <int HELD>
__device__ __forceinline__ void hy_choose(
    HyRun<HELD>& run, const int* ids, int* __restrict__ out, int3* warps
) {
    run.load();
    const unsigned level = hy_threshold(run, HY_PICKS, warps);
    int2 mine = make_int2(0, 0), all;
    run.each([&](unsigned key, int, bool valid) {
        mine.x += valid && key > level;
        mine.y += valid && key == level;
    });
    const int2 before = hy_block_before(mine, (int2*)warps, &all);
    // The ties kept are the first `spare` of the row's.
    const int spare = HY_PICKS - all.x;
    int ties = before.y;
    int place = before.x + min(before.y, spare);
    run.each([&](unsigned key, int at, bool valid) {
        if (!valid || key < level) return;
        if (key == level && ties++ >= spare) return;
        out[place++] = ids ? ids[at] : at;
    });
}

// Down a row a warp a stretch, a lane a score, eight loads asked for
// together; `f` in every lane the same number of times.
template <class Each>
__device__ __forceinline__ void hy_walk(const float* scores, int n, Each f) {
    const int steps = (n + HY_PICK_THREADS - 1) / HY_PICK_THREADS;
    const int base = (threadIdx.x >> 5) * steps * 32 + (threadIdx.x & 31);
    for (int j = 0; j < steps; j += 8) {
        unsigned key[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int at = base + (j + i) * 32;
            key[i] = j + i < steps && at < n ? hy_order(scores[at]) : 0u;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int at = base + (j + i) * 32;
            f(key[i], at, j + i < steps && at < n);
        }
    }
}

// Stages what can still be chosen, in the row's order; how many, or -1.
__device__ __forceinline__ int hy_screen(
    const float* scores, int n, float* staged, int* ids, int3* warps
) {
    const int most = HY_PICK_THREADS * HY_SAMPLED;
    const int step = (n + most - 1) / most, sampled = (n + step - 1) / step;
    HyRun<HY_SAMPLED> sample;
#pragma unroll
    for (int i = 0; i < HY_SAMPLED; ++i) {
        const int at = threadIdx.x + i * HY_PICK_THREADS;
        sample.held[i] = at < sampled ? hy_order(scores[(long long)at * step]) : 0u;
    }
    sample.lo = 0;
    sample.hi = 0;
#pragma unroll
    for (int i = 0; i < HY_SAMPLED; ++i)
        sample.hi += (int)threadIdx.x + i * HY_PICK_THREADS < sampled;
    int rank = (HY_PICKS + HY_PICKS / 2 + step - 1) / step + 4;
    unsigned level = 0u;
    for (int attempt = 0;; ++attempt) {
        rank = min(rank, sampled);
        level = hy_threshold(sample, rank, warps);
        int mine = 0;
        hy_walk(scores, n, [&](unsigned key, int, bool valid) { mine += valid && key >= level; });
        int2 all;
        const int2 before = hy_block_before(make_int2(mine, 0), (int2*)warps, &all);
        if (all.x > HY_STAGED) return -1;
        if (all.x >= HY_PICKS) {
            // A lane's places are not its own run's: its warp's lanes take
            // turns a step.
            int place = before.x;
            place = __shfl_sync(0xffffffff, place, 0);
            const int lane = threadIdx.x & 31;
            hy_walk(scores, n, [&](unsigned key, int at, bool valid) {
                const bool in = valid && key >= level;
                const unsigned lanes = __ballot_sync(0xffffffff, in);
                if (in) {
                    const int to = place + __popc(lanes & ((1u << lane) - 1u));
                    staged[to] = scores[at];
                    ids[to] = at;
                }
                place += __popc(lanes);
            });
            __syncthreads();
            return all.x;
        }
        if (attempt == 1 || rank == sampled) return -1;
        rank *= 3;
    }
}

template <int HELD>
__device__ __forceinline__ void hy_choose_run(
    const float* scores, const int* ids, int n, int* __restrict__ out, int3* warps
) {
    HyRun<HELD> run;
    const int share = (n + HY_PICK_THREADS - 1) / HY_PICK_THREADS;
    run.scores = scores;
    run.lo = min((int)threadIdx.x * share, n);
    run.hi = min(run.lo + share, n);
    hy_choose(run, ids, out, warps);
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
    __shared__ float staged[HY_STAGED];
    __shared__ int ids[HY_STAGED];
    const int row = row0 + blockIdx.x;
    const int n = rows[row].x >> 2;
    if (n <= HY_PICKS) return;
    const float* s = scores + (long long)blockIdx.x * stride;
    int* out = picks + (long long)row * HY_PICKS;
    if (n <= HY_PICK_THREADS * 4) {
        hy_choose_run<4>(s, 0, n, out, warps);
    } else if (n <= HY_PICK_THREADS * HY_HELD) {
        hy_choose_run<HY_HELD>(s, 0, n, out, warps);
    } else {
        const int kept = hy_screen(s, n, staged, ids, warps);
        if (kept < 0) hy_choose_run<0>(s, 0, n, out, warps);
        else if (kept <= HY_PICK_THREADS * 4) hy_choose_run<4>(staged, ids, kept, out, warps);
        else hy_choose_run<HY_STAGED / HY_PICK_THREADS>(staged, ids, kept, out, warps);
    }
}
