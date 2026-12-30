// The floors and the exact choices of the picks that `deep.cuh` and `few.cuh`
// make from lists: a block of NP_THREADS a row.

// What a block of NP_THREADS that makes a floor or a choice shares.
struct NpRoom {
    __align__(16) int line[NP_BUDGET];
    int warps[NP_WARPS];
    uint2 ends[NP_WARPS];
    int3 found;
    int listed;
};

// The block's largest `most` and its least `least`.
__device__ __forceinline__ uint2 np_ends(unsigned most, unsigned least, NpRoom& room) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        most = max(most, __shfl_xor_sync(0xffffffff, most, o));
        least = min(least, __shfl_xor_sync(0xffffffff, least, o));
    }
    if (lane == 0) room.ends[threadIdx.x >> 5] = make_uint2(most, least);
    __syncthreads();
    const uint2 t = room.ends[lane & (NP_WARPS - 1)];
    most = t.x, least = t.y;
#pragma unroll
    for (int o = NP_WARPS / 2; o > 0; o >>= 1) {
        most = max(most, __shfl_xor_sync(0xffffffff, most, o));
        least = min(least, __shfl_xor_sync(0xffffffff, least, o));
    }
    return make_uint2(most, least);
}

// A key that `keep` of the block's reach, how many of those that equal it are
// among the first `keep`, and how many equal it: the `keep`-th largest, or a
// smaller one that no more than `keep` and `spare` reach, and then the last
// two are the same. The block must have as many. A key that is not there is 0.
//
// A histogram of the keys in the range that is left settles eleven bits of it
// at a time. With `each`, for a `keep` of at most NP_THREADS and a key in every
// thread, the range begins at the least of the threads' largest keys, which
// are as many as are looked for: the many keys below, which may well be equal,
// are not counted into one bin.
template <int N>
__device__ __forceinline__ uint3 np_threshold(const unsigned (&held)[N], int keep, int spare,
                                              bool each, NpRoom& room) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int per = NP_BUDGET / NP_THREADS;
    unsigned most = 0u, least = ~0u;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        most = max(most, held[i]);
        if (held[i]) least = min(least, held[i]);
    }
    const uint2 ends = np_ends(most, each ? most : least, room);
    unsigned lo = ends.y, hi = ends.x;
    for (;;) {
        const unsigned span = hi - lo;
        const int shift = max(0, 21 - __clz((int)span));
        __syncthreads();
#pragma unroll
        for (int i = 0; i < per; ++i) room.line[per * tid + i] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < N; ++i)
            if (held[i] && held[i] - lo <= span) atomicAdd(&room.line[(held[i] - lo) >> shift], 1);
        __syncthreads();
        // The counts of the bins from a thread's own up.
        int c[per], mine = 0;
#pragma unroll
        for (int i = 0; i < per; ++i) mine += c[i] = room.line[per * tid + i];
        int from = mine;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_down_sync(0xffffffff, from, o);
            if (lane + o < 32) from += u;
        }
        if (lane == 0) room.warps[warp] = from;
        __syncthreads();
#pragma unroll
        for (int w = 0; w < NP_WARPS; ++w) from += w > warp ? room.warps[w] : 0;
        int over = from - mine;
        if (over < keep && from >= keep) {
            int i = per - 1;
            for (; i > 0 && over + c[i] < keep; --i) over += c[i];
            room.found = make_int3(per * tid + i, keep - over, c[i]);
        }
        __syncthreads();
        const int3 found = room.found;
        lo += (unsigned)found.x << shift;
        keep = found.y;
        if (found.z - keep <= spare) return make_uint3(lo, 0u, 0u);
        if (shift == 0) return make_uint3(lo, (unsigned)keep, (unsigned)found.z);
        hi = min(hi, lo + ((1u << shift) - 1u));
    }
}

// Where the total order of the block's entries ends after its first `keep`,
// which there are, or up to `spare` later. An entry that is not there has
// position -1 and key 0.
template <int N>
__device__ __forceinline__ NpFloor np_cut(const unsigned (&keys)[N], const int (&positions)[N],
                                          int keep, int spare, bool each, NpRoom& room) {
    const uint3 at = np_threshold(keys, keep, spare, each, room);
    NpFloor cut = {at.x, NP_NONE};
    if (at.z > at.y) {
        // The earliest of the equals.
        unsigned early[N];
#pragma unroll
        for (int i = 0; i < N; ++i)
            early[i] = positions[i] >= 0 && keys[i] == cut.key ? (unsigned)(NP_NONE - positions[i])
                                                                 : 0u;
        cut.position = NP_NONE - (int)np_threshold(early, (int)at.y, 0, false, room).x;
    }
    return cut;
}

// A row's floor from its sample, of which a thread holds up to HELD.
template <int HELD>
__device__ __forceinline__ void np_make_floor(unsigned* __restrict__ lists, int seen, int step,
                                              int rank, NpRoom& room) {
    const int tid = threadIdx.x, sampled = seen / step;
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
        // A little low costs a longer list, and is found sooner.
        floor = np_cut(keys, positions, rank, rank / 8, sampled >= NP_THREADS, room);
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
    __shared__ NpRoom room;
    np_make_floor<NP_SAMPLED / NP_THREADS / 2>(lists, visible + blockIdx.x, step, rank, room);
}
extern "C" __global__ void __launch_bounds__(NP_THREADS) nemo_deep_floor(
    unsigned* __restrict__ lists, int visible, int step, int rank) {
    __shared__ NpRoom room;
    np_make_floor<NP_SAMPLED / NP_THREADS>(lists, visible + blockIdx.x, step, rank, room);
}

// The sum of `v` over the threads before this one.
__device__ __forceinline__ int np_before(int v, int* warps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int upto = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffff, upto, o);
        if (lane >= o) upto += u;
    }
    if (lane == 31) warps[warp] = upto;
    __syncthreads();
    int before = upto - v;
#pragma unroll
    for (int w = 0; w < NP_WARPS; ++w) before += w < warp ? warps[w] : 0;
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

// Row `row`'s best `budget` of the `n` positions it sees, into its place in
// `sel` `[rows][budget]`, ascending. Of a row whose positions two cards walked
// a half each of, `take` and `leave` are the messages in which the list of
// either goes to the other: a row's room is NP_LIST_WORDS, how many it lists,
// then the keys and the positions. `count` are listed on this card.
#define NP_HELD ((NP_LIST + NP_THREADS - 1) / NP_THREADS)
template <class Q>
__device__ __forceinline__ void np_choose(const Q& q, const float* __restrict__ w,
                                          const unsigned short* __restrict__ index,
                                          unsigned* lists, int* __restrict__ sel, int row, int n,
                                          int count, int budget, float scale, const WireIn& take,
                                          const WireOut& leave, NpRoom& room) {
    const int tid = threadIdx.x;
    const NpList list(lists, row);
    unsigned keys[NP_HELD];
    int positions[NP_HELD];
    auto hold = [&]() {
#pragma unroll
        for (int i = 0; i < NP_HELD; ++i) {
            const int at = tid + i * NP_THREADS;
            const bool live = at < min(count, NP_LIST);
            keys[i] = live ? list.keys()[at] : 0u;
            positions[i] = live ? list.positions()[at] : -1;
        }
    };
    hold();
    if (take.turn) {
        const long long words = (long long)row * NP_LIST_WORDS;
        if (tid == 0) wire_put(leave, words, (u32)count);
#pragma unroll
        for (int i = 0; i < NP_HELD; ++i) {
            if (positions[i] < 0) break;
            wire_put(leave, words + 1 + tid + i * NP_THREADS, keys[i]);
            wire_put(leave, words + 1 + NP_LIST + tid + i * NP_THREADS, (u32)positions[i]);
        }
        __syncthreads();
        if (tid == 0) {
            u32 other[1];
            room.listed = wire_get(take, words, 1, words + 1, other) ? (int)other[0] : -1;
        }
        __syncthreads();
        const int other = room.listed;
        if (other < 0) return;
        // Theirs go behind this card's own, as far as there is room.
        const int all = min(count + min(other, NP_LIST), NP_LIST);
        u32 word[NP_HELD];
        bool whole = true;
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const long long from = words + 1 + part * NP_LIST - count;
            u64 got[NP_HELD];
            const volatile u64* inbox = (const volatile u64*)take.at + from;
#pragma unroll
            for (int i = 0; i < NP_HELD; ++i) {
                const int at = tid + i * NP_THREADS;
                got[i] = at >= count && at < all ? inbox[at] : 0;
            }
#pragma unroll
            for (int i = 0; i < NP_HELD; ++i) {
                const int at = tid + i * NP_THREADS;
                if (at < count) continue;
                if (at >= all) break;
                word[i] = (u32)got[i];
                if ((u32)(got[i] >> 32) != take.turn)
                    whole = whole && take_tagged(inbox + at, take.turn, take.from, take.halt,
                                                 take.late, take.patience, word + i);
                if (part == 0) keys[i] = word[i];
                else positions[i] = (int)word[i];
            }
        }
        // All of the block or none: a choice from what only some of it has
        // may have no end.
        if (!__syncthreads_and(whole)) return;
        count += other;
    }
    for (;;) {
        NpFloor cut = {0u, NP_NONE};
        if (count >= budget) cut = np_cut(keys, positions, budget, 0, false, room);
        if (count >= budget && count <= NP_LIST) {
            int mine = 0;
#pragma unroll
            for (int i = 0; i < NP_HELD; ++i)
                mine += positions[i] >= 0 && cut.under(keys[i], positions[i]);
            int to = np_before(mine, room.warps);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if (4 * tid + e >= budget) room.line[4 * tid + e] = NP_NONE;
#pragma unroll
            for (int i = 0; i < NP_HELD; ++i)
                if (positions[i] >= 0 && cut.under(keys[i], positions[i]))
                    room.line[to++] = positions[i];
            __syncthreads();
            int v[4] = {room.line[4 * tid], room.line[4 * tid + 1], room.line[4 * tid + 2],
                        room.line[4 * tid + 3]};
            np_sort(v, room.line);
#pragma unroll
            for (int e = 0; e < 4; ++e)
                if (4 * tid + e < budget) sel[(long long)row * budget + 4 * tid + e] = v[e];
            return;
        }
        // Again, a share of the positions a warp, and all of them here: what
        // another card lists is not asked for twice.
        __syncthreads();
        room.listed = 0;
        __syncthreads();
        const int share = ((n + NP_WARPS - 1) / NP_WARPS + 15) & ~15, from = (tid >> 5) * share;
        if (from < n) {
            const int four[4] = {row, row + 1, row + 1, row + 1};
            NpQueries<1> held;
            held.load(0, q, w, four, row + 1, scale);
            // The lanes whose fold ends with the first row of the set.
            const bool first = (tid & 24) == 0;
            np_walk(held, index, from, min(from + share, n), 1,
                    [&](int position, const float (&s)[1][2]) {
#pragma unroll
                for (int o = 0; o < 2; ++o) {
                    const unsigned key = ns_key(s[0][o]);
                    const int p = position + 8 * o;
                    if (first && p < min(from + share, n) && cut.under(key, p))
                        list.put(atomicAdd(&room.listed, 1), key, p);
                }
            });
        }
        __syncthreads();
        count = room.listed;
        __syncthreads();
        hold();
    }
}

// A row that sees no more than `budget` has nothing written.
// grid: (rows); block: 512 threads.
extern "C" __global__ void __launch_bounds__(NP_THREADS) nemo_deep_choose(
    const unsigned short* __restrict__ q, const float* __restrict__ w,
    const unsigned short* __restrict__ index, unsigned* lists, int* __restrict__ sel, int visible,
    int budget, float scale) {
    __shared__ NpRoom room;
    const int row = blockIdx.x, n = visible + row;
    if (n <= budget) return;
    const int count = (int)NpList(lists, row).head[0];
    const WireIn none = {};
    np_choose(NpHalves{q}, w, index, lists, sel, row, n, count, budget, scale, none, WireOut{},
              room);
}
