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

// Queries `[rows][NI_HEADS][NI_DIM]` in binary16, or in fp32 to be rounded to
// it: dimensions `8 i` to `8 i + 7` of a head.
struct NpHalves {
    const unsigned short* q;
    __device__ __forceinline__ uint4 at(long long head, int i) const {
        return ((const uint4*)(q + head * NI_DIM))[i];
    }
};
struct NpFloats {
    const float* q;
    __device__ __forceinline__ uint4 at(long long head, int i) const {
        const float4* p = (const float4*)(q + head * NI_DIM) + 2 * i;
        const float4 a = p[0], b = p[1];
        return make_uint4((unsigned)muse_f2h(a.x) | (unsigned)muse_f2h(a.y) << 16,
                          (unsigned)muse_f2h(a.z) | (unsigned)muse_f2h(a.w) << 16,
                          (unsigned)muse_f2h(b.x) | (unsigned)muse_f2h(b.y) << 16,
                          (unsigned)muse_f2h(b.z) | (unsigned)muse_f2h(b.w) << 16);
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
    template <class Q>
    __device__ __forceinline__ void load(int s, const Q& q, const float* w, const int (&row)[4],
                                         int rows, float scale) {
        const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
        const int ra = row[g >> 2], rb = row[2 + (g >> 2)], head = g & 3;
        const bool la = ra < rows, lb = rb < rows;
        const long long ia = la ? ra : 0, ib = lb ? rb : 0;
        uint4 x[4], y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = q.at(ia * NI_HEADS + head, 4 * i + t);
            y[i] = q.at(ib * NI_HEADS + head, 4 * i + t);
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
        held.load(s, NpHalves{q}, w, four, rows, scale);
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
