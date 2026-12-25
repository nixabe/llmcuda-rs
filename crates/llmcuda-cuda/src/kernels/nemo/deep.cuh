// The positions a wide pass's rows read, picked without keeping their
// scores: at a million positions a pass of 2,048 rows would write eight
// gigabytes of them a layer, and read them back five times. The method is
// Hy4.1's (`hy4/deep.cuh`), over four heads a row and single positions:
//
//   nemo_deep_sample  scores a sample of the positions, one of every `step`;
//   nemo_deep_floor   takes for a row's floor the sample's `rank`-th best,
//                     low enough that `budget` of all are at least as good;
//   nemo_deep_scan    scores every position and lists those at the floor or
//                     over;
//   nemo_deep_choose  picks from the list, exactly.
//
// Floors and picks are of one total order, the larger score and of equal
// ones the earlier position, so a row of nothing but equal scores lists no
// more than another. A floor is a guess all the same: a list that came out
// too long or too short is made again by `nemo_deep_choose`, on one SM, from
// the `budget`-th best it holds or from no floor.
//
// CPU reference: `llmcuda_kernels::nemochonk::{indexer_score,
// sparse_selection}`. The scores are `nemo_score_wide`'s products, summed in
// another order.
#define NP_THREADS 512
#define NP_WARPS 16
#define NP_SAMPLED 16384  // scores of a sample at most: a list has their room
#define NP_LIST 8184      // a row's list: a head of 16 words, keys, positions
#define NP_LIST_WORDS 16384
#define NP_BUDGET 2048    // picks a row at most
#define NP_NONE 0x7fffffff

// The position at a place of a walk: one of every `step`, not at one beat,
// which a text that repeats itself could keep.
__device__ __forceinline__ int np_position(int place, int step) {
    if (step == 1) return place;
    return place * step + (int)(((((unsigned)place * 0x9E3779B1u) >> 16) * (unsigned)step) >> 16);
}

// The last a list or a selection keeps, in the total order.
struct NpFloor {
    unsigned key;
    int position;
    __device__ __forceinline__ bool under(unsigned k, int p) const {
        return k > key || (k == key && p <= position);
    }
};

struct NpList {
    unsigned* head;
    __device__ __forceinline__ NpList(unsigned* lists, int row)
        : head(lists + (long long)row * NP_LIST_WORDS) {}
    __device__ __forceinline__ NpFloor floor() const { return NpFloor{head[1], (int)head[2]}; }
    __device__ __forceinline__ unsigned* keys() const { return head + 16; }
    __device__ __forceinline__ int* positions() const { return (int*)(head + 16 + NP_LIST); }
    // What does not fit is counted.
    __device__ __forceinline__ void put(int at, unsigned key, int position) const {
        if (at >= NP_LIST) return;
        keys()[at] = key;
        positions()[at] = position;
    }
};

// Sixteen places' keys as a lane loads them: of place `g` of each octet,
// eight dimensions of every 32, those `t` names, so that a warp's load is 64
// bytes in a row of each key. Past the last place it is the last again, for
// a caller that drops what it scores there.
struct NpKeys {
    uint4 k[2][4];
    __device__ __forceinline__ void load(const unsigned short* keys, int place, int to, int step) {
        const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            const long long at = np_position(min(place + 8 * o + g, to - 1), step);
            const uint4* p = (const uint4*)(keys + at * NI_DIM) + t;
#pragma unroll
            for (int i = 0; i < 4; ++i) k[o][i] = p[4 * i];
        }
    }
};

// S sets of four rows' queries as a warp holds them: a set's sixteen heads
// are the sixteen rows of `mma.m16n8k8`, keys its eight columns.
//
// A lane has two heads of a set, and the products of two keys with each. Four
// lanes have the four heads of the same two rows; their sums are folded so
// that each ends with one row's score of one key: lane `h` of the four has
// row `(g >> 2) + 2 * (h >> 1)` of the set and the later key when `h & 1`.
// The four partial sums meet in the same tree whatever the row's place, so
// a score has the same bits in every kernel here.
template <int S>
struct NpQueries {
    unsigned a[S][16], b[S][16];
    float wa[S], wb[S];

    // A row that is not there is loaded as another and weighs nothing: no
    // load waits behind a branch.
    __device__ __forceinline__ void load(int s, const unsigned short* q, const float* w,
                                         const int (&row)[4], int rows, float scale) {
        const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
        const int ra = row[g >> 2], rb = row[2 + (g >> 2)], head = g & 3;
        const bool la = ra < rows, lb = rb < rows;
        const long long ia = la ? ra : 0, ib = lb ? rb : 0;
        const uint4* pa = (const uint4*)(q + (ia * NI_HEADS + head) * NI_DIM) + t;
        const uint4* pb = (const uint4*)(q + (ib * NI_HEADS + head) * NI_DIM) + t;
        uint4 x[4], y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = pa[4 * i];
            y[i] = pb[4 * i];
        }
        const float va = w[ia * NI_HEADS + head], vb = w[ib * NI_HEADS + head];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[s][4 * i] = x[i].x, a[s][4 * i + 1] = x[i].y;
            a[s][4 * i + 2] = x[i].z, a[s][4 * i + 3] = x[i].w;
            b[s][4 * i] = y[i].x, b[s][4 * i + 1] = y[i].y;
            b[s][4 * i + 2] = y[i].z, b[s][4 * i + 3] = y[i].w;
        }
        wa[s] = la ? va * scale : 0.0f;
        wb[s] = lb ? vb * scale : 0.0f;
    }

    __device__ __forceinline__ void score(const NpKeys& keys, float (&out)[S][2]) const {
        const int lane = threadIdx.x & 31;
        float d[S][2][4];
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int o = 0; o < 2; ++o) d[s][o][0] = d[s][o][1] = d[s][o][2] = d[s][o][3] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    const uint4 k = keys.k[o][i];
                    const unsigned v = j == 0 ? k.x : j == 1 ? k.y : j == 2 ? k.z : k.w;
#pragma unroll
                    for (int s = 0; s < S; ++s) na_mma(d[s][o], a[s][4 * i + j], b[s][4 * i + j], v);
                }
        const bool high = lane & 8, odd = lane & 4;
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
            for (int o = 0; o < 2; ++o) {
                const float* e = d[s][o];
                const float x0 = fmaxf(e[0], 0.0f) * wa[s], x1 = fmaxf(e[1], 0.0f) * wa[s];
                const float y0 = fmaxf(e[2], 0.0f) * wb[s], y1 = fmaxf(e[3], 0.0f) * wb[s];
                float p = high ? y0 : x0, r = high ? y1 : x1;
                p += __shfl_xor_sync(0xffffffff, high ? x0 : y0, 8);
                r += __shfl_xor_sync(0xffffffff, high ? x1 : y1, 8);
                out[s][o] = (odd ? r : p) + __shfl_xor_sync(0xffffffff, odd ? p : r, 4);
            }
    }
};

// A warp's walk of the places `[from, to)`: `each(place, scores)` a step, a
// lane's own place of the first octet, its second eight after. The next
// keys are asked for before the current are scored.
template <int S, class Each>
__device__ __forceinline__ void np_walk(const NpQueries<S>& q, const unsigned short* keys,
                                        int from, int to, int step, Each each) {
    const int lane = threadIdx.x & 31, own = 2 * (lane & 3) + ((lane >> 2) & 1);
    NpKeys now, next;
    next.load(keys, from, to, step);
    for (int j = from; j < to; j += 16) {
        now = next;
        next.load(keys, j + 16, to, step);
        float s[S][2];
        q.score(now, s);
        each(j + own, s);
    }
}

// The rows of a block's warps, S sets each, down the chunk of places
// blockIdx.y names: `each(set, row, visible, place, scores)`, the caller to
// drop the places a row does not have. Row `r` sees `visible + r` positions.
template <int S, class Each>
__device__ __forceinline__ void np_rows_walk(const unsigned short* q, const float* w,
                                             const unsigned short* keys, int visible, int rows,
                                             int chunk, int step, float scale, Each each) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 4 * S;
    if (row0 >= rows) return;
    const int from = blockIdx.y * chunk;
    const int last = (visible + min(row0 + 4 * S, rows) - 1) / step;
    if (from >= last) return;
    NpQueries<S> held;
    int mine[S], seen[S];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const int r = row0 + 4 * s;
        const int four[4] = {r, r + 1, r + 2, r + 3};
        held.load(s, q, w, four, rows, scale);
        mine[s] = r + (lane >> 4) + 2 * ((lane >> 3) & 1);
        seen[s] = mine[s] < rows ? (visible + mine[s]) / step : 0;
    }
    np_walk(held, keys, from, min(from + chunk, last), step, [&](int place, const float (&s)[S][2]) {
#pragma unroll
        for (int i = 0; i < S; ++i) each(i, mine[i], seen[i], place, s[i]);
    });
}

// The sample's scores, a row's where its list goes.
// grid: (ceil(rows / (4 S warps)), chunks), so that blocks beside each other
// read the same keys.
extern "C" __global__ void __launch_bounds__(128, 2) nemo_deep_sample(
    const unsigned short* __restrict__ q, const float* __restrict__ w,
    const unsigned short* __restrict__ keys, float* __restrict__ lists, int visible, int rows,
    int chunk, int step, float scale) {
    np_rows_walk<2>(q, w, keys, visible, rows, chunk, step, scale,
                    [&](int, int row, int seen, int place, const float (&s)[2]) {
        float* out = lists + (long long)row * NP_LIST_WORDS;
        if (place < seen) out[place] = s[0];
        if (place + 8 < seen) out[place + 8] = s[1];
    });
}

// grid: as the sample's, over every position.
extern "C" __global__ void __launch_bounds__(128, 2) nemo_deep_scan(
    const unsigned short* __restrict__ q, const float* __restrict__ w,
    const unsigned short* __restrict__ keys, unsigned* __restrict__ lists, int visible, int rows,
    int chunk, float scale) {
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 8;
    NpFloor floors[2];
#pragma unroll
    for (int s = 0; s < 2; ++s)
        floors[s] = NpList(lists, min(row0 + 4 * s + (lane >> 4) + 2 * ((lane >> 3) & 1), rows - 1))
                        .floor();
    np_rows_walk<2>(q, w, keys, visible, rows, chunk, 1, scale,
                    [&](int i, int row, int seen, int position, const float (&s)[2]) {
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            const unsigned key = ns_key(s[o]);
            const int p = position + 8 * o;
            if (p >= seen || !floors[i].under(key, p)) continue;
            const NpList list(lists, row);
            list.put((int)atomicAdd(list.head, 1u), key, p);
        }
    });
}

// Three counts summed over the block, none over 32 a thread.
__device__ __forceinline__ int3 np_sum(int3 v, uint2* warps) {
    const int lane = threadIdx.x & 31;
    unsigned xy = (unsigned)v.x | (unsigned)v.y << 16, z = (unsigned)v.z;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        xy += __shfl_xor_sync(0xffffffff, xy, o);
        z += __shfl_xor_sync(0xffffffff, z, o);
    }
    if (lane == 0) warps[threadIdx.x >> 5] = make_uint2(xy, z);
    __syncthreads();
    const uint2 t = lane < NP_WARPS ? warps[lane] : make_uint2(0u, 0u);
    xy = t.x, z = t.y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        xy += __shfl_xor_sync(0xffffffff, xy, o);
        z += __shfl_xor_sync(0xffffffff, z, o);
    }
    __syncthreads();
    return make_int3((int)(xy & 0xffffu), (int)(xy >> 16), (int)z);
}

// A level that no fewer than `keep` of the block's keys reach and fewer than
// `keep` pass: exactly `keep` reach it, or it is the `keep`-th largest. A
// key that is not there is 0.
template <int N>
__device__ __forceinline__ unsigned np_threshold(const unsigned (&held)[N], int keep,
                                                 uint2* warps) {
    unsigned level = 0u;
    for (int bit = 30; bit >= 0; bit -= 2) {
        const unsigned c1 = level | 1u << bit, c2 = level | 2u << bit, c3 = level | 3u << bit;
        int3 n = make_int3(0, 0, 0);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            n.x += held[i] >= c1;
            n.y += held[i] >= c2;
            n.z += held[i] >= c3;
        }
        n = np_sum(n, warps);
        if (n.x == keep) return c1;
        if (n.y == keep) return c2;
        if (n.z == keep) return c3;
        level = n.z >= keep ? c3 : n.y >= keep ? c2 : n.x >= keep ? c1 : level;
    }
    return level;
}

// Where the total order of the block's entries ends after its first `keep`,
// which there are. An entry that is not there has position -1 and key 0.
template <int N>
__device__ __forceinline__ NpFloor np_cut(const unsigned (&keys)[N], const int (&positions)[N],
                                          int keep, uint2* warps) {
    NpFloor cut;
    cut.key = np_threshold(keys, keep, warps);
    int3 n = make_int3(0, 0, 0);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        n.x += positions[i] >= 0 && keys[i] > cut.key;
        n.y += positions[i] >= 0 && keys[i] == cut.key;
    }
    n = np_sum(n, warps);
    cut.position = NP_NONE;
    if (n.x + n.y > keep) {
        // The earliest of the equals.
        unsigned early[N];
#pragma unroll
        for (int i = 0; i < N; ++i)
            early[i] = positions[i] >= 0 && keys[i] == cut.key ? (unsigned)(NP_NONE - positions[i])
                                                                 : 0u;
        cut.position = NP_NONE - (int)np_threshold(early, keep - n.x, warps);
    }
    return cut;
}

// A row's floor from its sample, of which a thread holds up to HELD.
template <int HELD>
__device__ __forceinline__ void np_make_floor(unsigned* __restrict__ lists, int visible, int step,
                                              int rank, uint2* warps) {
    const int tid = threadIdx.x, sampled = (visible + (int)blockIdx.x) / step;
    const NpList list(lists, blockIdx.x);
    NpFloor floor = {0u, NP_NONE};
    if (sampled > rank) {
        unsigned keys[HELD];
        int positions[HELD];
#pragma unroll
        for (int i = 0; i < HELD; ++i) {
            const int at = tid + i * NP_THREADS;
            keys[i] = at < sampled ? ns_key(((const float*)list.head)[at]) : 0u;
            positions[i] = at < sampled ? np_position(at, step) : -1;
        }
        floor = np_cut(keys, positions, rank, warps);
    }
    if (tid == 0) {
        list.head[0] = 0u;
        list.head[1] = floor.key;
        list.head[2] = (unsigned)floor.position;
    }
}

// A row whose whole sample is no more than `rank` lists all it sees. The
// first is for samples of up to half of NP_SAMPLED.
// grid: (rows); block: 512 threads.
extern "C" __global__ void __launch_bounds__(NP_THREADS) nemo_deep_floor_half(
    unsigned* __restrict__ lists, int visible, int step, int rank) {
    __shared__ uint2 warps[NP_WARPS];
    np_make_floor<NP_SAMPLED / NP_THREADS / 2>(lists, visible, step, rank, warps);
}
extern "C" __global__ void __launch_bounds__(NP_THREADS) nemo_deep_floor(
    unsigned* __restrict__ lists, int visible, int step, int rank) {
    __shared__ uint2 warps[NP_WARPS];
    np_make_floor<NP_SAMPLED / NP_THREADS>(lists, visible, step, rank, warps);
}

// The sum of `v` over the threads before this one.
__device__ __forceinline__ int np_before(int v, uint2* warps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int upto = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffff, upto, o);
        if (lane >= o) upto += u;
    }
    if (lane == 31) warps[warp].x = (unsigned)upto;
    __syncthreads();
    int before = upto - v;
#pragma unroll
    for (int w = 0; w < NP_WARPS; ++w) before += w < warp ? (int)warps[w].x : 0;
    __syncthreads();
    return before;
}

// The block's NP_BUDGET values in ascending order, four a thread: a bitonic
// network whose steps are a thread's own, a warp's, or go through `line`.
__device__ __forceinline__ void np_sort(int (&v)[4], int* line) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int k = 2; k <= NP_BUDGET; k <<= 1)
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            int u[4];
            if (j < 4) {
#pragma unroll
                for (int e = 0; e < 4; ++e) u[e] = v[e ^ j];
            } else if (j < 128) {
#pragma unroll
                for (int e = 0; e < 4; ++e) u[e] = __shfl_xor_sync(0xffffffff, v[e], j >> 2);
            } else {
                __syncthreads();
                *(int4*)(line + 4 * tid) = make_int4(v[0], v[1], v[2], v[3]);
                __syncthreads();
                const int4 o = *(const int4*)(line + 4 * (tid ^ (j >> 2)));
                u[0] = o.x, u[1] = o.y, u[2] = o.z, u[3] = o.w;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int at = 4 * tid + e;
                v[e] = ((at & k) == 0) == ((at & j) == 0) ? min(v[e], u[e]) : max(v[e], u[e]);
            }
        }
}

// `sel` `[rows][budget]`, ascending. A row that sees no more than `budget`
// has nothing written.
// grid: (rows); block: 512 threads.
extern "C" __global__ void __launch_bounds__(NP_THREADS) nemo_deep_choose(
    const unsigned short* __restrict__ q, const float* __restrict__ w,
    const unsigned short* __restrict__ index, unsigned* lists, int* __restrict__ sel, int visible,
    int rows, int budget, float scale) {
    __shared__ uint2 warps[NP_WARPS];
    __shared__ __align__(16) int line[NP_BUDGET];
    __shared__ int listed;
    const int HELD = (NP_LIST + NP_THREADS - 1) / NP_THREADS;
    const int row = blockIdx.x, tid = threadIdx.x, n = visible + row;
    if (n <= budget) return;
    const NpList list(lists, row);
    int count = (int)list.head[0];
    unsigned keys[HELD];
    int positions[HELD];
    for (;;) {
#pragma unroll
        for (int i = 0; i < HELD; ++i) {
            const int at = tid + i * NP_THREADS;
            const bool live = at < min(count, NP_LIST);
            keys[i] = live ? list.keys()[at] : 0u;
            positions[i] = live ? list.positions()[at] : -1;
        }
        NpFloor cut = {0u, NP_NONE};
        if (count >= budget) cut = np_cut(keys, positions, budget, warps);
        if (count >= budget && count <= NP_LIST) {
            int mine = 0;
#pragma unroll
            for (int i = 0; i < HELD; ++i)
                mine += positions[i] >= 0 && cut.under(keys[i], positions[i]);
            int to = np_before(mine, warps);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if (4 * tid + e >= budget) line[4 * tid + e] = NP_NONE;
#pragma unroll
            for (int i = 0; i < HELD; ++i)
                if (positions[i] >= 0 && cut.under(keys[i], positions[i])) line[to++] = positions[i];
            __syncthreads();
            int v[4] = {line[4 * tid], line[4 * tid + 1], line[4 * tid + 2], line[4 * tid + 3]};
            np_sort(v, line);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if (4 * tid + e < budget) sel[(long long)row * budget + 4 * tid + e] = v[e];
            return;
        }
        // Again, a share of the positions a warp.
        __syncthreads();
        listed = 0;
        __syncthreads();
        const int share = ((n + NP_WARPS - 1) / NP_WARPS + 15) & ~15, from = (tid >> 5) * share;
        if (from < n) {
            const int four[4] = {row, rows, rows, rows};
            NpQueries<1> held;
            held.load(0, q, w, four, rows, scale);
            // The lanes whose fold ends with the first row of the set.
            const bool first = (tid & 24) == 0;
            np_walk(held, index, from, min(from + share, n), 1,
                    [&](int position, const float (&s)[1][2]) {
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    const unsigned key = ns_key(s[0][o]);
                    const int p = position + 8 * o;
                    if (first && p < min(from + share, n) && cut.under(key, p))
                        list.put(atomicAdd(&listed, 1), key, p);
                }
            });
        }
        __syncthreads();
        count = listed;
        __syncthreads();
    }
}
