// The second half of `sift.cuh`: the floor its lists are made by, and the
// picks from them.

// Candidates a row may have scored, and how many are before it is known what
// a score has to reach.
#define HY_SETTLE_ROOM 3584
#define HY_SETTLE_FIRST 1024

// Values looked at by where they lie between the least and the largest of a
// block's, in 512 bins from the best down.
#define HY_SIFT_BINS 512
struct HyBins {
    float most, by;

    __device__ __forceinline__ void set(float least, float largest) {
        most = largest;
        by = largest > least ? (HY_SIFT_BINS - 1) / (largest - least) : 0.0f;
    }
    __device__ __forceinline__ int of(float v) const {
        return min((int)((most - v) * by), HY_SIFT_BINS - 1);
    }
};

struct HySiftRoom {
    unsigned bins[HY_SIFT_BINS];
    unsigned warps[8];
    float2 ends[8];
    int3 found;
};

// The sum of what the block's eight warps have, the same in a warp's lanes.
__device__ __forceinline__ float hy_shared_sum(float mine, float2* warps) {
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5].x = mine;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += warps[w].x;
    __syncthreads();
    return sum;
}

// The least and the largest of the block's, 256 threads'.
__device__ __forceinline__ float2 hy_ends(float least, float largest, float2* warps) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        least = fminf(least, __shfl_xor_sync(0xffffffff, least, off));
        largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, off));
    }
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x >> 5] = make_float2(least, largest);
    __syncthreads();
    float2 v = warps[threadIdx.x & 7];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        v.x = fminf(v.x, __shfl_xor_sync(0xffffffff, v.x, off));
        v.y = fmaxf(v.y, __shfl_xor_sync(0xffffffff, v.y, off));
    }
    __syncthreads();
    return v;
}

// Which bin the block's `keep`-th best is in, how many are in better ones and
// how many in it, once every thread has counted its own in `room.bins`.
__device__ __forceinline__ int3 hy_find(int keep, HySiftRoom& room) {
    __syncthreads();
    const unsigned count[2] = {room.bins[2 * threadIdx.x], room.bins[2 * threadIdx.x + 1]};
    return hy_bin_of(count, keep, room.warps, &room.found);
}
__device__ __forceinline__ void hy_clear(HySiftRoom& room) {
    room.bins[2 * threadIdx.x] = room.bins[2 * threadIdx.x + 1] = 0u;
}

// A thread's scores of a sample: fours, four at a time. What is past its end
// is loaded and left out.
template <class See>
__device__ __forceinline__ void hy_sampled(const float4* fours, int sampled, See see) {
    for (int at = threadIdx.x; at * 4 < sampled; at += 4 * 256) {
        float4 v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = fours[at + i * 256];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int left = sampled - (at + i * 256) * 4;
            if (left > 0) see(v[i].x);
            if (left > 1) see(v[i].y);
            if (left > 2) see(v[i].z);
            if (left > 3) see(v[i].w);
        }
    }
}

// `hy4_floor` for a long run's rows: the lower edge of the bin the sample's
// `rank`-th best is in. HY_SIFT_LEFT where the list would have no room, to go
// by how many of the sample are as far under the floor as the bound is wide
// for some 256 of the pools.
//
// grid: (rows,). block: 256 threads.
extern "C" __global__ void __launch_bounds__(256, 2) hy4_sift_floor(HySift a, int rank) {
    __shared__ HySiftRoom room;
    const int tid = threadIdx.x, n = a.rows[a.row0 + blockIdx.x].x >> 2, sampled = n / a.step;
    if (n <= HY_PICKS) return;
    unsigned* const head = a.list(blockIdx.x);
    hy_clear(room);
    float least = 3.0e38f, largest = -3.0e38f;
    hy_sampled((const float4*)head, sampled, [&](float v) {
        least = fminf(least, v);
        largest = fmaxf(largest, v);
    });
    const float2 ends = hy_ends(least, largest, room.ends);
    HyBins bins;
    bins.set(ends.x, ends.y);
    hy_sampled((const float4*)head, sampled,
               [&](float v) { atomicAdd(&room.bins[bins.of(v)], 1u); });
    float floor = -3.0e38f;
    if (sampled > rank) {
        const int at = hy_find(rank, room).x;
        floor = bins.by > 0.0f ? ends.y - (at + 1) / bins.by : ends.x;
    }
    __syncthreads();
    const float2 bound = a.bounds[blockIdx.x];
    const float4 pool = a.measures[(int)((long long)n * tid >> 8)];
    const float wide = hy_warp_sum(bound.x * pool.z + bound.y * pool.w) * (1.0f / 32.0f);
    const int down = bins.of(floor - hy_shared_sum(wide, room.ends) * (1.0f / 8.0f));
    const unsigned listed = (2 * tid <= down ? room.bins[2 * tid] : 0u) +
                            (2 * tid + 1 <= down ? room.bins[2 * tid + 1] : 0u);
    const unsigned before = hy_before(listed, room.warps);
    if (tid == 255) {
        const bool fits = (long long)(before + listed) * a.step <= a.words - HY_SIFT_HEAD;
        head[0] = 0u;
        *(float*)&head[1] = fits ? floor : HY_SIFT_LEFT;
    }
}

// Scores the pools `pools[from]` to `pools[to - 1]` of a row, to `scores`;
// returns the least and the largest a thread wrote.
__device__ __forceinline__ float2 hy_settle_score(
    const HyQueries<1>& q, const unsigned char* keys, const int* pools, float* scores, int from,
    int to
) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    float2 ends = make_float2(3.0e38f, -3.0e38f);
    for (int j = from + 16 * warp; j < to; j += 16 * 8) {
        HyKeys k;
#pragma unroll
        for (int o = 0; o < HY_OCTETS; ++o) {
            const int pool = pools[min(j + 8 * o + g, to - 1)];
            const uint4* p = (const uint4*)(keys + hy_pool_at(pool, 0, t));
#pragma unroll
            for (int i = 0; i < 4; ++i) k.k[o][i] = p[i * 32];
        }
        float2 s[1][HY_OCTETS];
        q.score(k, s);
        if (g >= HY_OCTETS) continue;
        const float2 two = g ? s[0][1] : s[0][0];
        const int place = j + 8 * g + 2 * t;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            if (place + i < to) {
                const float x = i ? two.y : two.x;
                scores[place + i] = x;
                ends.x = fminf(ends.x, x);
                ends.y = fmaxf(ends.y, x);
            }
    }
    return ends;
}

// A row's picks from its list of what its pools may score. Some thousand that
// may score most are scored; what the 511th best of them does is a level the
// row's own 511th best is not under, so of the rest only those that may reach
// it are.
//
// A row whose list or whose candidates do not fit, or whose floor proves to
// have been too high, has nothing picked and is left (`HySift::left`).
//
// grid: (rows,). block: 256 threads.
extern "C" __global__ void __launch_bounds__(256, 2) hy4_settle(HySift a) {
    __shared__ HySiftRoom room;
    __shared__ int pools[HY_SETTLE_ROOM];
    __shared__ float scores[HY_SETTLE_ROOM];
    __shared__ int total;
    const int HELD = 32, EACH = HY_SETTLE_ROOM / 256, FEW = 64;
    const int tid = threadIdx.x, row = a.row0 + blockIdx.x;
    const unsigned* list = a.list(blockIdx.x);
    const uint4 head = *(const uint4*)list;
    const int4 v = a.rows[row];
    const int count = (int)head.x, n = v.x >> 2;
    if (n <= HY_PICKS) return;
    int* picks = a.picks + (long long)row * HY_PICKS;
    const auto leave = [&] {
        if (tid == 0) a.left[1 + atomicAdd(a.left, 1u)] = row;
    };
    if (count < HY_PICKS || count > a.words - HY_SIFT_HEAD) return leave();
    HyQueries<1> q;
    q.load(0, a.index_q, a.index_w, a.turns, row, true);
    const unsigned char* keys = (const unsigned char*)a.slots[v.y * 3 + 1];
    hy_clear(room);

    // A part of the list, in fours: what a pool may score over the floor, and
    // which it is. A long list is in two, and none is held while pools are
    // scored.
    const int parts = (count + 256 * HELD - 1) / (256 * HELD);
    unsigned entry[HELD];
    const auto listed = [&](int part) {
        const int first = part * 256 * HELD + 4 * tid;
        const uint4* fours = (const uint4*)(list + HY_SIFT_HEAD + first);
        unsigned there = 0u;
#pragma unroll
        for (int i = 0; i < HELD / 4; ++i) {
            const int left = count - first - i * 1024;
            uint4 four = make_uint4(0u, 0u, 0u, 0u);
            if (left > 0) {
                four = hy_ask16(fours + i * 256);
                there |= (left < 4 ? (1u << left) - 1u : 15u) << (4 * i);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) entry[4 * i + j] = hy_word_of(four, j);
        }
        return there;
    };
    float least = 3.0e38f, largest = -3.0e38f;
    for (int part = 0; part < parts; ++part) {
        const unsigned there = listed(part);
#pragma unroll
        for (int i = 0; i < HELD; ++i)
            if (there >> i & 1u) {
                least = fminf(least, hy_listed_over(entry[i]));
                largest = fmaxf(largest, hy_listed_over(entry[i]));
            }
    }
    float2 ends = hy_ends(least, largest, room.ends);
    HyBins bins;
    bins.set(ends.x, ends.y);
    for (int part = 0; part < parts; ++part) {
        const unsigned there = listed(part);
#pragma unroll
        for (int i = 0; i < HELD; ++i)
            if (there >> i & 1u) atomicAdd(&room.bins[bins.of(hy_listed_over(entry[i]))], 1u);
    }
    const int3 cut = hy_find(min(count, HY_SETTLE_FIRST), room);
    // After the `end` pools that are there, those of the list that are in the
    // bins down to the cut's (`best`), or under them and as far over the floor
    // as `least`: from the `done`-th on and as many as there is room for.
    // Returns how many are.
    int end = 0;
    const auto gather = [&](int done, bool best, float least) {
        int all = 0;
        for (int part = 0; part < parts; ++part) {
            const unsigned there = listed(part);
            unsigned take = 0u;
#pragma unroll
            for (int i = 0; i < HELD; ++i) {
                const float over = hy_listed_over(entry[i]);
                const bool in = bins.of(over) <= cut.x;
                take |= (unsigned)(best ? in : !in && over >= least) << i;
            }
            take &= there;
            const int before = (int)hy_before(__popc(take), room.warps);
            if (tid == 255) total = before + __popc(take);
            __syncthreads();
            int to = end + all + before - done;
#pragma unroll
            for (int i = 0; i < HELD; ++i)
                if (take >> i & 1u) {
                    if (to >= end && to < HY_SETTLE_ROOM) pools[to] = hy_listed_pool(entry[i]);
                    ++to;
                }
            all += total;
            __syncthreads();
        }
        return all;
    };
    // The bins down to the cut's, and from them the level.
    const float floor = __uint_as_float(head.y);
    end = gather(0, true, 0.0f);
    if (end > HY_SETTLE_ROOM) return leave();
    float2 own = hy_settle_score(q, keys, pools, scores, 0, end);
    ends = hy_ends(own.x, own.y, room.ends);
    float low = ends.x, high = ends.y;
    {
        HyBins levels;
        levels.set(ends.x, ends.y);
        hy_clear(room);
        __syncthreads();
        for (int i = tid; i < end; i += 256) atomicAdd(&room.bins[levels.of(scores[i])], 1u);
        const int at = hy_find(HY_PICKS, room).x;
        // What is under a bin's edge by rounding is over it by a hundredth of
        // one.
        if (levels.by > 0.0f) low = fmaxf(ends.y - (at + 1.01f) / levels.by, ends.x);
    }
    // Then those under them that may reach it. Where there is no room for all
    // at once, what is under the level makes some.
    float score[EACH];
    int pool[EACH];
    for (int done = 0;;) {
        const int all = gather(done, false, low - floor);
        const int from = end;
        end += min(all - done, HY_SETTLE_ROOM - from);
        done += end - from;
        own = hy_settle_score(q, keys, pools, scores, from, end);
        ends = hy_ends(own.x, own.y, room.ends);
        high = fmaxf(high, ends.y);
        if (done >= all) break;
        unsigned keep = 0u;
#pragma unroll
        for (int i = 0; i < EACH; ++i) {
            const int at = tid + i * 256;
            score[i] = scores[at];
            pool[i] = pools[at];
            keep |= (unsigned)(at < end && score[i] >= low) << i;
        }
        int to = (int)hy_before(__popc(keep), room.warps);
        if (tid == 255) total = to + __popc(keep);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < EACH; ++i)
            if (keep >> i & 1u) {
                scores[to] = score[i];
                pools[to++] = pool[i];
            }
        end = total;
        __syncthreads();
        if (end > HY_SETTLE_ROOM - 256) return leave();
    }

    // Of all that are scored, by bins from `low` up; the one with the 511th
    // by comparing its few.
    hy_clear(room);
    int where[EACH];
    bins.set(low, high);
#pragma unroll
    for (int i = 0; i < EACH; ++i) {
        const int at = tid + i * 256;
        score[i] = at < end ? scores[at] : -3.0e38f;
        pool[i] = at < end ? pools[at] : -1;
        where[i] = at < end && score[i] >= low ? bins.of(score[i]) : -1;
    }
    if (tid == 0) total = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < EACH; ++i)
        if (where[i] >= 0) atomicAdd(&room.bins[where[i]], 1u);
    const int3 last = hy_find(HY_PICKS, room);
    const int spare = HY_PICKS - last.y;
    if (last.z > spare) {
        if (last.z > FEW) return leave();
#pragma unroll
        for (int i = 0; i < EACH; ++i)
            if (where[i] == last.x) {
                const int to = atomicAdd(&total, 1);
                scores[to] = score[i];
                pools[to] = pool[i];
            }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < EACH; ++i)
            if (where[i] == last.x) {
                int better = 0;
                for (int j = 0; j < last.z; ++j)
                    better += scores[j] > score[i] || (scores[j] == score[i] && pools[j] < pool[i]);
                if (better >= spare) where[i] = -1;
            }
    }
    // What is not listed may not score the floor; so no pick may be under it.
    // Then the picks in order, by bins of their places, and within a bin by
    // comparing again.
    hy_clear(room);
    if (tid == 0) total = 0;
    __syncthreads();
    const int shift = max(23 - __clz(n), 0);
    unsigned kept = 0u;
    bool under = false;
#pragma unroll
    for (int i = 0; i < EACH; ++i)
        if (where[i] >= 0 && where[i] <= last.x) {
            kept |= 1u << i;
            under |= score[i] < floor;
            atomicAdd(&room.bins[pool[i] >> shift], 1u);
        }
    if (under) total = 1;
    __syncthreads();
    if (total) return leave();
    const unsigned two[2] = {room.bins[2 * tid], room.bins[2 * tid + 1]};
    const unsigned start = hy_before(two[0] + two[1], room.warps);
    // `scores` has where a bin starts; the bins themselves how far each is.
    unsigned* starts = (unsigned*)scores;
    starts[2 * tid] = room.bins[2 * tid] = start;
    starts[2 * tid + 1] = room.bins[2 * tid + 1] = start + two[0];
    if (tid == 0) starts[HY_SIFT_BINS] = HY_PICKS;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < EACH; ++i)
        if (kept >> i & 1u) pools[atomicAdd(&room.bins[pool[i] >> shift], 1u)] = pool[i];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int at = 2 * tid + i;
        if (at >= HY_PICKS) continue;
        const int p = pools[at], b = p >> shift, to = starts[b + 1];
        int rank = starts[b];
        for (int j = rank; j < to; ++j) rank += pools[j] < p;
        picks[rank] = p;
    }
}
