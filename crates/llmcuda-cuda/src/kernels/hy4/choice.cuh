// The choice of what a decoded row reads, while other blocks of the launch
// are still scoring: `hy4_pick` for a row of up to 8,192 pools, and for one
// that sees more `hy4_floor`, over a sample of as many.
//
// A row's board is what its scoring blocks leave for the one that chooses:
// how many scores have each value of their order's top twelve bits, and then
// how many blocks are done. The choice leaves it at zero again.
#define HY_BOARD_BINS 4096
#define HY_BOARD_WORDS 4112
// Scores a thread holds, and those the threshold is looked for among once
// the board has said which bin it is in.
#define HY_CHOICE_HELD 32
#define HY_CHOICE_FEW 1024

struct HyChoice {
    // `indexer_q_b`'s and `indexer_proj`'s output.
    const float* index_q;
    const float* index_w;
    // `[rows][stride]`; a row that keeps a list instead has its sample there
    // and then its head.
    float* scores;
    unsigned* board;
    int* picks;
    long long stride;
    // Places a warp scores, blocks a row's scores are made by, pools a place,
    // and the rank of what is looked for: HY_PICKS where the places are all
    // of a row's pools, and its floor's where they are a sample.
    int chunk, scorers, step, rank;
};

// Where a bin is counted. Scores share a few exponents, and so a few hundred
// bins; fours of them lie 512 bytes apart, for more than one L2 slice to add
// up.
__device__ __forceinline__ int hy_board_at(int bin) {
    const int four = bin >> 2;
    return (((four & 31) << 5 | four >> 5) << 2) | (bin & 3);
}

// The scores of a row's places a chunk a warp, for the `at`-th of the row's
// scoring blocks. The queries are turned once a block, by way of `stage`,
// 4 KiB of it, while the keys are on their way.
__device__ __forceinline__ void hy_score_row(
    const HyChoice& a, const float2* turns, const int4* rows, const unsigned long long* slots,
    int row, int at, unsigned short* stage
) {
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
    // Eight elements of a head a thread; the last 64 of the 128 are turned.
    const int e = (tid & 15) * 8;
    const float4* q = (const float4*)(a.index_q + ((long long)row * 16 + (tid >> 4)) * 128 + e);
    const float4* turn = (const float4*)(turns + (long long)row * 32 + (e & 63) / 2);
    const float4 q0 = q[0], q1 = q[1], turn0 = turn[0], turn1 = turn[1];
    const float* weight = a.index_w + (long long)row * HY_IX_HEADS;
    const float wx = weight[g], wy = weight[8 + g];
    const int4 v = rows[row];
    const int visible = v.x >> 2;
    if (visible <= HY_PICKS) return;
    const int seen = visible / a.step, from = (at * 8 + (tid >> 5)) * a.chunk;
    const int to = min(from + a.chunk, seen);
    const unsigned char* pools = (const unsigned char*)slots[v.y * 3 + 1];
    // Thirty-two places' keys are on their way at a time.
    HyKeys keys[2];
    const auto ask = [&](int j) {
        keys[0].load(pools, j, to, a.step, g, t);
        keys[1].load(pools, j + 8 * HY_OCTETS, to, a.step, g, t);
    };
    if (from < to) ask(from);
    const bool turned = e >= 64;
    const float2 none = make_float2(1.0f, 0.0f);
    const float2 a0 = hy_turn(q0.x, q0.y, turned ? make_float2(turn0.x, turn0.y) : none);
    const float2 a1 = hy_turn(q0.z, q0.w, turned ? make_float2(turn0.z, turn0.w) : none);
    const float2 a2 = hy_turn(q1.x, q1.y, turned ? make_float2(turn1.x, turn1.y) : none);
    const float2 a3 = hy_turn(q1.z, q1.w, turned ? make_float2(turn1.z, turn1.w) : none);
    ((uint4*)stage)[tid] = make_uint4(hy_pack(a0.x, a0.y), hy_pack(a1.x, a1.y),
                                      hy_pack(a2.x, a2.y), hy_pack(a3.x, a3.y));
    __syncthreads();
    unsigned* board = a.board + row * HY_BOARD_WORDS;
    if (from < to) {
        HyQueries<1> held;
        held.staged(0, (const uint4*)stage, wx, wy);
        float* out = a.scores + row * a.stride;
        for (int j = from; j < to; j += 2 * 8 * HY_OCTETS) {
            if (j > from) ask(j);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float2 s[1][HY_OCTETS];
                held.score(keys[half], s);
                if (g >= HY_OCTETS) continue;
                const int place = j + 8 * (half * HY_OCTETS + g) + 2 * t;
                const float2 two = g ? s[0][1] : s[0][0];
                if (place < to) {
                    out[place] = two.x;
                    atomicAdd(board + hy_board_at(hy_order(two.x) >> 20), 1u);
                }
                if (place + 1 < to) {
                    out[place + 1] = two.y;
                    atomicAdd(board + hy_board_at(hy_order(two.y) >> 20), 1u);
                }
            }
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(board + HY_BOARD_BINS, 1u);
}

// The sum of `v` over the threads before this one.
__device__ __forceinline__ unsigned hy_before(unsigned v, unsigned* warps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned upto = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned u = __shfl_up_sync(0xffffffff, upto, off);
        if (lane >= off) upto += u;
    }
    if (lane == 31) warps[warp] = upto;
    __syncthreads();
    unsigned before = upto - v;
#pragma unroll
    for (int w = 0; w < 7; ++w)
        if (w < warp) before += warps[w];
    return before;
}

// Of counts that lie from the best bin down, K a thread: which one the
// `keep`-th is in, how many are in better ones, and how many in it.
template <int K>
__device__ __forceinline__ int3 hy_bin_of(
    const unsigned (&count)[K], int keep, unsigned* warps, int3* found
) {
    unsigned mine = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) mine += count[i];
    int before = (int)hy_before(mine, warps);
    if (before < keep && keep <= before + (int)mine) {
        int bin = -1, in = 0;
#pragma unroll
        for (int i = 0; i < K; ++i) {
            if (bin >= 0) continue;
            in = count[i];
            if (before + in >= keep) bin = i;
            else before += in;
        }
        *found = make_int3(threadIdx.x * K + bin, before, in);
    }
    __syncthreads();
    return *found;
}

// The threshold so far: the `keep`-th largest key has `level` for its bits
// from `shift` up, `above` keys have more and `in` the same.
struct HyLevel {
    unsigned level;
    int shift, above, in;

    __device__ __forceinline__ bool within(unsigned key) const { return key >> shift == level; }
};

// Ten bits more of it, from the keys that may be within it.
template <int K>
__device__ __forceinline__ void hy_refine(
    HyLevel& l, const unsigned (&keys)[K], int keep, unsigned* bins, unsigned* warps, int3* found
) {
    const int each = HY_CHOICE_FEW / 256, own = threadIdx.x * each;
#pragma unroll
    for (int i = 0; i < each; ++i) bins[own + i] = 0u;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < K; ++i)
        if (l.within(keys[i]))
            atomicAdd(&bins[~(keys[i] >> (l.shift - 10)) & (HY_CHOICE_FEW - 1)], 1u);
    __syncthreads();
    unsigned count[each];
#pragma unroll
    for (int i = 0; i < each; ++i) count[i] = bins[own + i];
    const int3 bin = hy_bin_of(count, keep - l.above, warps, found);
    l.level = (l.level << 10) | (unsigned)(HY_CHOICE_FEW - 1 - bin.x);
    l.shift -= 10;
    l.above += bin.y;
    l.in = bin.z;
}

// Shared memory of a choice.
struct HyChoiceRoom {
    unsigned bins[HY_CHOICE_FEW];
    unsigned few[HY_CHOICE_FEW];
    unsigned warps[8];
    int3 found;
};

// The choice for a row, from its scores and its board.
__device__ __forceinline__ void hy_choose_row(
    HyChoiceRoom& room, const HyChoice& a, const int4* rows, int row
) {
    unsigned *bins = room.bins, *few = room.few, *warps = room.warps;
    int3& found = room.found;
    const int tid = threadIdx.x, n = rows[row].x >> 2, places = n / a.step;
    if (n <= HY_PICKS) return;
    unsigned* board = a.board + row * HY_BOARD_WORDS;
    if (tid == 0)
        while (*(volatile unsigned*)(board + HY_BOARD_BINS) < (unsigned)a.scorers) {}
    __syncthreads();
    __threadfence();

    // A run of the places a thread, in fours. A place that is not there is 0.
    const int share = (places + 1023) / 1024 * 4, lo = tid * share;
    float* scores = a.scores + row * a.stride;
    uint4 counts[4];
    float4 four[HY_CHOICE_HELD / 4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        counts[i] = *(const uint4*)(board + hy_board_at((255 - tid) * 16 + 12 - 4 * i));
#pragma unroll
    for (int i = 0; i < HY_CHOICE_HELD / 4; ++i)
        if (4 * i < share && lo + 4 * i < places) four[i] = *(const float4*)(scores + lo + 4 * i);
    const int live = max(min(share, places - lo), 0);
    unsigned held[HY_CHOICE_HELD];
#pragma unroll
    for (int i = 0; i < HY_CHOICE_HELD; ++i) {
        const float4& f = four[i >> 2];
        const float s = (i & 3) == 0 ? f.x : (i & 3) == 1 ? f.y : (i & 3) == 2 ? f.z : f.w;
        held[i] = i < live ? hy_order(s) : 0u;
    }
    unsigned count[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        count[4 * i] = counts[i].w;
        count[4 * i + 1] = counts[i].z;
        count[4 * i + 2] = counts[i].y;
        count[4 * i + 3] = counts[i].x;
        *(uint4*)(board + hy_board_at((255 - tid) * 16 + 12 - 4 * i)) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid == 0) board[HY_BOARD_BINS] = 0u;

    const int keep = min(a.rank, places);
    const int3 bin = hy_bin_of(count, keep, warps, &found);
    HyLevel l = {(unsigned)(HY_BOARD_BINS - 1 - bin.x), 20, bin.y, bin.z};
    // More than fit are looked through where they are: equal scores, or
    // nearly.
    while (l.in > HY_CHOICE_FEW && l.shift > 0) hy_refine(l, held, keep, bins, warps, &found);
    if (l.shift > 0) {
        unsigned within = 0u;
#pragma unroll
        for (int i = 0; i < HY_CHOICE_HELD; ++i) within += l.within(held[i]);
        unsigned to = hy_before(within, warps);
#pragma unroll
        for (int i = 0; i < HY_CHOICE_HELD; ++i)
            if (l.within(held[i])) few[to++] = held[i];
        __syncthreads();
        unsigned some[HY_CHOICE_FEW / 256];
#pragma unroll
        for (int i = 0; i < HY_CHOICE_FEW / 256; ++i)
            some[i] = tid + i * 256 < l.in ? few[tid + i * 256] : 0u;
        while (l.shift > 0) hy_refine(l, some, keep, bins, warps, &found);
    }

    // A bit a place: over the threshold, and at it. Of those the row's first
    // are kept.
    unsigned over = 0u, ties = 0u;
#pragma unroll
    for (int i = 0; i < HY_CHOICE_HELD; ++i) {
        over |= (unsigned)(held[i] > l.level) << i;
        ties |= (unsigned)(held[i] == l.level) << i;
    }
    if (live < HY_CHOICE_HELD) ties &= (1u << live) - 1u;
    const unsigned before = hy_before(__popc(over) | (__popc(ties) << 16), warps);
    const int spare = keep - l.above, tied = before >> 16;
    if (a.step > 1) {
        // The floor: a row whose sample is no larger than its rank has none.
        const bool all = places <= a.rank;
        unsigned* head = (unsigned*)scores;
        if (tid == 0) {
            head[0] = 0u;
            head[1] = all ? 0u : l.level;
            if (all) head[2] = 0x7fffffffu;
        }
        if (all || tied >= spare || tied + (int)__popc(ties) < spare) return;
        for (int left = spare - tied; left > 1; --left) ties &= ties - 1u;
        head[2] = (unsigned)hy_place_pool(lo + __ffs(ties) - 1, a.step);
        return;
    }
    while ((int)__popc(ties) > max(spare - tied, 0)) ties &= ~(0x80000000u >> __clz(ties));
    int* out = a.picks + row * HY_PICKS + (before & 0xffffu) + min(tied, spare);
    for (unsigned left = over | ties; left; left &= left - 1u) *out++ = lo + __ffs(left) - 1;
}
