// The HY_PICKS best pools of rows that see too many to keep every score of:
// at a million positions a pass of 2,048 rows would write and read back two
// gigabytes of them a layer.
//
//   hy4_score   scores a sample of each row's pools, one of every `step`;
//   hy4_floor   takes for a row's floor the sample's `rank`-th best, low
//               enough that HY_PICKS of all its pools are at least as good;
//   hy4_scan    scores every pool and lists the ones at the floor or over;
//   hy4_choose  picks from the list, exactly.
//
// Floors and picks are of one total order — the larger score, and of equal
// ones the earlier pool — so a row of nothing but equal scores lists as few
// pools as any other. A floor is a guess all the same. A list that came out
// too short or too long is made again by `hy4_choose`, on one SM: too long,
// from the HY_PICKS-th best of what it holds, which no more than the row's
// own HY_PICKS-th best can be; too short, from no floor.
// Scores of a sample, at most: a row's list has their room.
#define HY_SAMPLED 8192

// A row's list: a head of 16 words, HY_LIST keys, as many pools.
#define HY_LIST 4088
#define HY_LIST_WORDS 8192

// The last a list or a selection keeps, in the total order.
struct HyFloor {
    unsigned key;
    int pool;

    __device__ __forceinline__ bool under(unsigned k, int p) const {
        return k > key || (k == key && p <= pool);
    }
};

struct HyList {
    unsigned* head;

    __device__ __forceinline__ HyList(unsigned* lists, int at)
        : head(lists + (long long)at * HY_LIST_WORDS) {}
    __device__ __forceinline__ unsigned* count() const { return head; }
    __device__ __forceinline__ HyFloor floor() const {
        return HyFloor{head[1], (int)head[2]};
    }
    __device__ __forceinline__ unsigned* keys() const { return head + 16; }
    __device__ __forceinline__ int* pools() const { return (int*)(head + 16 + HY_LIST); }
    // What does not fit is counted.
    __device__ __forceinline__ void put(int at, unsigned key, int pool) const {
        if (at >= HY_LIST) return;
        keys()[at] = key;
        pools()[at] = pool;
    }
};

// Where the total order of the block's entries ends after its first `keep`.
// An entry that is not there has pool -1 and key 0; `keep` are.
template <int N>
__device__ __forceinline__ HyFloor hy_cut(
    const unsigned (&keys)[N], const int (&pools)[N], int keep, int3* warps
) {
    HyFloor cut;
    cut.key = hy_threshold(keys, keep, warps);
    int3 n = make_int3(0, 0, 0);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        n.x += pools[i] >= 0 && keys[i] > cut.key;
        n.y += pools[i] >= 0 && keys[i] == cut.key;
    }
    n = hy_block_sum(n, warps);
    cut.pool = 0x7fffffff;
    if (n.x + n.y > keep) {
        // The earliest of the equals.
        unsigned early[N];
#pragma unroll
        for (int i = 0; i < N; ++i)
            early[i] = pools[i] >= 0 && keys[i] == cut.key ? 0x7fffffffu - pools[i] : 0u;
        cut.pool = 0x7fffffff - (int)hy_threshold(early, keep - n.x, warps);
    }
    return cut;
}

// The row of a block a row, of a run or of those that are named; under zero
// where there is none.
__device__ __forceinline__ int hy_row_of(const unsigned* named, int row0, int end) {
    const HyRows<true> some = {named, row0, end};
    const int at = blockIdx.x;
    return !named ? row0 + at : some.has(at) ? some[at] : -1;
}

// `lists` holds the sample's scores, a row's where its list goes. A row whose
// whole sample is no more than `rank` sees few enough pools to list them all.
//
// grid: (rows of the slice,). block: 512 threads.
extern "C" __global__ void __launch_bounds__(HY_PICK_THREADS) hy4_floor(
    const int4* __restrict__ rows, unsigned* __restrict__ lists, const unsigned* named, int row0,
    int end, int step, int rank
) {
    __shared__ int3 warps[HY_PICK_WARPS];
    const int row = hy_row_of(named, row0, end);
    if (row < 0) return;
    const int tid = threadIdx.x, n = rows[row].x >> 2, sampled = n / step;
    if (n <= HY_PICKS) return;
    const HyList list(lists, blockIdx.x);
    HyFloor floor = {0u, 0x7fffffff};
    if (sampled > rank) {
        unsigned keys[HY_SAMPLED / HY_PICK_THREADS];
        int pools[HY_SAMPLED / HY_PICK_THREADS];
#pragma unroll
        for (int i = 0; i < HY_SAMPLED / HY_PICK_THREADS; ++i) {
            const int at = tid + i * HY_PICK_THREADS;
            keys[i] = at < sampled ? hy_order(((const float*)list.head)[at]) : 0u;
            pools[i] = at < sampled ? hy_place_pool(at, step) : -1;
        }
        floor = hy_cut(keys, pools, rank, warps);
    }
    if (tid == 0) {
        list.head[0] = 0u;
        list.head[1] = floor.key;
        list.head[2] = (unsigned)floor.pool;
    }
}

// `first` is the chunk the grid begins at: of cards that share a row's pools
// each lists its own.
//
// grid: as `hy4_score`'s.
#define HY_SCAN_ENTRY(name, R, NAMED)                                                       \
    extern "C" __global__ void HY_SCORE_BOUNDS name(                                        \
        const float* index_q, const float* index_w, const float2* turns, const int4* rows,  \
        const unsigned long long* slots, unsigned* lists, const unsigned* named, int row0,  \
        int end, int chunk, int first                                                       \
    ) {                                                                                     \
        const HyRows<NAMED> which = {named, row0, end};                                     \
        HyFloor floors[R];                                                                  \
        const int own = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * R;          \
        const int beyond = which.beyond();                                                  \
        if (row0 + own >= beyond) return;                                                   \
        for (int r = 0; r < R; ++r)                                                         \
            floors[r] = HyList(lists, min(own + r, beyond - row0 - 1)).floor();             \
        const auto list_two = [&](int r, int at, int pool, int visible, float2 s) {         \
            const unsigned x = hy_order(s.x), y = hy_order(s.y);                            \
            const HyFloor& floor = floors[r];                                               \
            const bool a = pool < visible && floor.under(x, pool);                          \
            const bool b = pool + 1 < visible && floor.under(y, pool + 1);                  \
            if (!(a || b)) return;                                                          \
            const HyList list(lists, at);                                                   \
            int to = (int)atomicAdd(list.count(), (unsigned)a + (unsigned)b);               \
            if (a) list.put(to++, x, pool);                                                 \
            if (b) list.put(to, y, pool + 1);                                               \
        };                                                                                  \
        hy_rows_walk<R>(index_q, index_w, turns, rows, slots, which,                        \
                        first + blockIdx.y, chunk, 1, list_two);                            \
    }
HY_SCAN_ENTRY(hy4_scan_r1, 1, false)
HY_SCAN_ENTRY(hy4_scan_r2, 2, false)
HY_SCAN_ENTRY(hy4_scan_named, 2, true)

// The block's values in order, ascending: a bitonic network, a value a
// thread.
__device__ __forceinline__ int hy_sorted(int v, int* line) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int k = 2; k <= HY_PICK_THREADS; k <<= 1)
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            int u;
            if (j < 32) {
                u = __shfl_xor_sync(0xffffffff, v, j);
            } else {
                __syncthreads();
                line[tid] = v;
                __syncthreads();
                u = line[tid ^ j];
            }
            v = ((tid & k) == 0) == ((tid & j) == 0) ? min(v, u) : max(v, u);
        }
    return v;
}

// `picks`: `[rows][HY_PICKS]`, ascending. A row that sees no more pools than
// that has nothing written. A row's list is in `parts`, `apart` lists from one
// another, each of other pools.
//
// grid: (rows of the slice,). block: 512 threads.
extern "C" __global__ void __launch_bounds__(HY_PICK_THREADS) hy4_choose(
    const float* __restrict__ index_q, const float* __restrict__ index_w,
    const float2* __restrict__ turns, const int4* __restrict__ rows,
    const unsigned long long* __restrict__ slots, unsigned* lists, int* __restrict__ picks,
    const unsigned* named, int row0, int end, int parts, int apart
) {
    __shared__ int3 warps[HY_PICK_WARPS];
    __shared__ int line[HY_PICK_THREADS];
    __shared__ int listed;
    const int HELD = (HY_LIST + HY_PICK_THREADS - 1) / HY_PICK_THREADS;
    const int row = hy_row_of(named, row0, end), tid = threadIdx.x;
    if (row < 0) return;
    const int4 v = rows[row];
    const int n = v.x >> 2;
    if (n <= HY_PICKS) return;
    const HyList list(lists, blockIdx.x);
    int count = 0;
    for (int p = 0; p < parts; ++p)
        count += (int)*HyList(lists, blockIdx.x + p * apart).count();
    unsigned keys[HELD];
    int pools[HELD];
    for (;;) {
#pragma unroll
        for (int i = 0; i < HELD; ++i) {
            int at = tid + i * HY_PICK_THREADS, p = 0;
            keys[i] = 0u;
            pools[i] = -1;
            if (at >= min(count, HY_LIST)) continue;
            for (; p < parts - 1; ++p) {
                const int in = min((int)*HyList(lists, blockIdx.x + p * apart).count(), HY_LIST);
                if (at < in) break;
                at -= in;
            }
            const HyList from(lists, blockIdx.x + p * apart);
            keys[i] = from.keys()[at];
            pools[i] = from.pools()[at];
        }
        HyFloor cut = {0u, 0x7fffffff};
        if (count >= HY_PICKS) cut = hy_cut(keys, pools, HY_PICKS, warps);
        if (count >= HY_PICKS && count <= HY_LIST) {
            int2 mine = make_int2(0, 0), all;
#pragma unroll
            for (int i = 0; i < HELD; ++i)
                mine.x += pools[i] >= 0 && cut.under(keys[i], pools[i]);
            int to = hy_block_before(mine, (int2*)warps, &all).x;
            if (tid == HY_PICKS) line[tid] = 0x7fffffff;
#pragma unroll
            for (int i = 0; i < HELD; ++i)
                if (pools[i] >= 0 && cut.under(keys[i], pools[i])) line[to++] = pools[i];
            __syncthreads();
            const int pick = hy_sorted(line[tid], line);
            if (tid < HY_PICKS) picks[(long long)row * HY_PICKS + tid] = pick;
            return;
        }
        __syncthreads();
        listed = 0;
        __syncthreads();
        const int share = ((n + HY_PICK_WARPS - 1) / HY_PICK_WARPS + 15) & ~15;
        const int from = (tid >> 5) * share;
        if (from < n) {
            const int g = (tid & 31) >> 2, t = tid & 3;
            HyQueries<1> q;
            q.load(0, index_q, index_w, turns, row, true);
            hy_score_walk(q, (const unsigned char*)slots[v.y * 3 + 1], from, min(from + share, n),
                          1, [&](int j, const float2 (&s)[1][HY_OCTETS]) {
                if (g >= HY_OCTETS) return;
                const int pool = j + 8 * g + 2 * t;
                const float2 two = g ? s[0][1] : s[0][0];
                const unsigned x = hy_order(two.x), y = hy_order(two.y);
                if (pool < n && cut.under(x, pool)) list.put(atomicAdd(&listed, 1), x, pool);
                if (pool + 1 < n && cut.under(y, pool + 1))
                    list.put(atomicAdd(&listed, 1), y, pool + 1);
            });
        }
        __syncthreads();
        count = listed;
        parts = 1;
        __syncthreads();
    }
}
