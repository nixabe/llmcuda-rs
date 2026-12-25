// The indexer's scores: of a row and a pool, `sum_h w_h relu(q_h . pool)`
// over the sixteen indexer heads, in fp32 from binary16 operands.
//
// A warp holds R rows for a whole walk down the pools. A row's sixteen heads
// are an A operand, in registers; lane quarter t owns elements
// [32t, 32t + 32) of a head, so a pool's share is one 64-byte run and the
// rotated pairs stay in a lane. Two octets of pools are scored at a time and
// the next two are asked for before: 2R chains of products that do not wait
// for one another, over a load that has had their time to arrive. One chain
// and no load ahead ran at 12 T products/s.
//
// The products of a row and an octet are summed in the same order whatever R
// is, so a score has the same bits in every kernel here.
#define HY_OCTETS 2
// 1 / sqrt(128 * 16)
#define HY_IX_SCALE 0.022097086912079608f
#ifndef HY_SCORE_BOUNDS
#define HY_SCORE_BOUNDS __launch_bounds__(128, 3)
#endif

// The pool at a place of a walk: one of every `step`, not at one beat, which
// a text that repeats itself could keep.
__device__ __forceinline__ int hy_place_pool(int place, int step) {
    if (step == 1) return place;
    return place * step + (int)(((((unsigned)place * 0x9E3779B1u) >> 16) * (unsigned)step) >> 16);
}

// Sixteen pools' keys, as a lane loads them: pool `g` of each octet of
// places. Past the last place it is the last again, for a caller that drops
// what it scores there.
struct HyKeys {
    uint4 k[HY_OCTETS][4];

    __device__ __forceinline__ void load(
        const unsigned char* pools, int place, int to, int step, int g, int t
    ) {
#pragma unroll
        for (int o = 0; o < HY_OCTETS; ++o) {
            const int pool = hy_place_pool(min(place + 8 * o + g, to - 1), step);
            const uint4* p = (const uint4*)(pools + hy_pool_at(pool, 0, t));
#pragma unroll
            for (int i = 0; i < 4; ++i) k[o][i] = p[i * 32];
        }
    }
};

// R rows' queries and head weights, as a warp holds them.
template <int R>
struct HyQueries {
    unsigned a[R][16], b[R][16];
    float wa[R], wb[R];

    // The loads go out together: a row that is not there is another's, with
    // weights of zero.
    __device__ __forceinline__ void load(
        int r, const float* index_q, const float* index_w, const float2* turns, long long row,
        bool live
    ) {
        const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
        const float4* q = (const float4*)(index_q + (row * HY_IX_HEADS + g) * HY_IX_DIM + 32 * t);
        const float4* turn = (const float4*)(turns + row * 32 + (t & 1) * 16);
        float4 x[8], y[8], cs[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if ((s & 3) == 0) {
                // Four at a time: all eight would take registers the walk
                // does not need.
                asm volatile("" ::: "memory");
#pragma unroll
                for (int l = s; l < s + 4; ++l) {
                    x[l] = q[l];
                    y[l] = q[l + 8 * HY_IX_DIM / 4];
                    cs[l] = turn[l];
                }
            }
            // Quarters 0 and 1 are not turned.
            const float2 c0 = t >= 2 ? make_float2(cs[s].x, cs[s].y) : make_float2(1.0f, 0.0f);
            const float2 c1 = t >= 2 ? make_float2(cs[s].z, cs[s].w) : make_float2(1.0f, 0.0f);
            const float2 x0 = hy_turn(x[s].x, x[s].y, c0), x1 = hy_turn(x[s].z, x[s].w, c1);
            const float2 y0 = hy_turn(y[s].x, y[s].y, c0), y1 = hy_turn(y[s].z, y[s].w, c1);
            a[r][2 * s] = hy_pack(x0.x, x0.y);
            a[r][2 * s + 1] = hy_pack(x1.x, x1.y);
            b[r][2 * s] = hy_pack(y0.x, y0.y);
            b[r][2 * s + 1] = hy_pack(y1.x, y1.y);
        }
        const float* w = index_w + row * HY_IX_HEADS;
        const float wx = w[g], wy = w[8 + g];
        wa[r] = live ? wx * HY_IX_SCALE : 0.0f;
        wb[r] = live ? wy * HY_IX_SCALE : 0.0f;
    }

    // From a block's queries as `hy_score_row` stages them, turned.
    __device__ __forceinline__ void staged(int r, const uint4* stage, float wx, float wy) {
        const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint4 x = stage[g * 16 + 4 * t + l], y = stage[(8 + g) * 16 + 4 * t + l];
            a[r][4 * l] = x.x;
            a[r][4 * l + 1] = x.y;
            a[r][4 * l + 2] = x.z;
            a[r][4 * l + 3] = x.w;
            b[r][4 * l] = y.x;
            b[r][4 * l + 1] = y.y;
            b[r][4 * l + 2] = y.z;
            b[r][4 * l + 3] = y.w;
        }
        wa[r] = wx * HY_IX_SCALE;
        wb[r] = wy * HY_IX_SCALE;
    }

    // Every lane of quarter t gets the scores of pools 2t and 2t + 1 of each
    // octet.
    __device__ __forceinline__ void score(
        const HyKeys& keys, float2 (&out)[R][HY_OCTETS]
    ) const {
        float d[R][HY_OCTETS][4];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int o = 0; o < HY_OCTETS; ++o)
#pragma unroll
                for (int i = 0; i < 4; ++i) d[r][o][i] = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int o = 0; o < HY_OCTETS; ++o) {
                    const uint4 k = keys.k[o][i];
                    const unsigned v = j == 0 ? k.x : j == 1 ? k.y : j == 2 ? k.z : k.w;
#pragma unroll
                    for (int r = 0; r < R; ++r) hy_mma(d[r][o], a[r][4 * i + j], b[r][4 * i + j], v);
                }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int o = 0; o < HY_OCTETS; ++o) {
                const float* e = d[r][o];
                float x = fmaxf(e[0], 0.0f) * wa[r] + fmaxf(e[2], 0.0f) * wb[r];
                float y = fmaxf(e[1], 0.0f) * wa[r] + fmaxf(e[3], 0.0f) * wb[r];
#pragma unroll
                for (int off = 16; off > 2; off >>= 1) {
                    x += __shfl_xor_sync(0xffffffff, x, off);
                    y += __shfl_xor_sync(0xffffffff, y, off);
                }
                // Never a negative zero: scores are ordered by their bits.
                out[r][o] = make_float2(x + 0.0f, y + 0.0f);
            }
    }
};

// A warp's walk of places `[from, to)`: `each(place, scores)` a step.
template <int R, class Each>
__device__ __forceinline__ void hy_score_walk(
    const HyQueries<R>& q, const unsigned char* pools, int from, int to, int step, Each each
) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    HyKeys now, next;
    next.load(pools, from, to, step, g, t);
    for (int j = from; j < to; j += 8 * HY_OCTETS) {
        now = next;
        next.load(pools, j + 8 * HY_OCTETS, to, step, g, t);
        float2 s[R][HY_OCTETS];
        q.score(now, s);
        each(j, s);
    }
}

// The rows of a launch: `row0` to `end` of the pass; or, of those that `named`
// names, as many as its first word says and one behind the other from its
// second on, the `row0`-th to the `end`-th. Which it is is known when it is
// compiled: with both in one kernel the walk spilled more, and was a fifth
// slower.
template <bool NAMED>
struct HyRows {
    const unsigned* named;
    int row0, end;

    // Past the last there is.
    __device__ __forceinline__ int beyond() const {
        return NAMED ? min((int)named[0], end) : end;
    }
    __device__ __forceinline__ bool has(int at) const { return row0 + at < beyond(); }
    __device__ __forceinline__ int operator[](int at) const {
        return NAMED ? (int)named[1 + row0 + at] : row0 + at;
    }
};

// A block's rows, R a warp from `row0`, down the chunk of places `piece`
// names: `each(r, at, place, seen, scores)` has the scores at `place` and
// `place + 1` for the slice's row `at`, the warp's `r`-th; the caller drops
// places from `seen` on. A row that sees no more than HY_PICKS is not walked.
//
// Two rows a warp, where they are one sequence's; where a pair is not, it is
// walked once a row.
template <int R, class Rows, class Each>
__device__ __forceinline__ void hy_rows_walk(
    const float* index_q, const float* index_w, const float2* turns, const int4* rows,
    const unsigned long long* slots, const Rows& which, int piece, int chunk, int step,
    Each each
) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int at = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * R;
    const int beyond = which.beyond();
    if (which.row0 + at >= beyond) return;
    const int from = piece * chunk;
    int sequence[R], seen[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(which.row0 + at + r, beyond - 1);
        const int4 v = rows[which[row - which.row0]];
        sequence[r] = v.y;
        seen[r] = which.row0 + at + r < beyond && (v.x >> 2) > HY_PICKS ? (v.x >> 2) / step : 0;
    }
    const bool together = R == 1 || sequence[R - 1] == sequence[0];
    for (int turn = 0; turn < (together ? 1 : R); ++turn) {
        HyQueries<R> q;
        int sees[R], most = 0;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const bool live = seen[r] > from && (together || r == turn);
            sees[r] = live ? seen[r] : 0;
            most = max(most, sees[r]);
            q.load(r, index_q, index_w, turns, which[at + (live ? r : 0)], live);
        }
        if (most <= from) continue;
        const unsigned char* pools =
            (const unsigned char*)slots[(turn == 0 ? sequence[0] : sequence[R - 1]) * 3 + 1];
        hy_score_walk(q, pools, from, min(from + chunk, most), step,
                      [&](int j, const float2 (&s)[R][HY_OCTETS]) {
            if (g >= HY_OCTETS) return;
            const int place = j + 8 * g + 2 * t;
#pragma unroll
            for (int r = 0; r < R; ++r) each(r, at + r, place, sees[r], g ? s[r][1] : s[r][0]);
        });
    }
}

// The scores of a run of rows at every place, `[rows][stride]`. A row's
// entries from its own pool on are not written, nor any of a row that sees no
// more than HY_PICKS pools, which reads them all.
//
// grid: (ceil(rows / (R warps)), chunks), so that the blocks beside each
// other read the same pools.
#define HY_SCORE_ENTRY(name, R, NAMED)                                                      \
    extern "C" __global__ void HY_SCORE_BOUNDS name(                                        \
        const float* index_q, const float* index_w, const float2* turns, const int4* rows,  \
        const unsigned long long* slots, float* scores, const unsigned* named, int row0,    \
        int end, int chunk, int step, long long stride                                      \
    ) {                                                                                     \
        const HyRows<NAMED> which = {named, row0, end};                                     \
        hy_rows_walk<R>(index_q, index_w, turns, rows, slots, which, blockIdx.y, chunk,     \
                        step, [&](int, int at, int place, int seen, float2 s) {                   \
            float* out = scores + at * stride + place;                                      \
            if (place + 1 < seen) *(float2*)out = s;                                        \
            else if (place < seen) *out = s.x;                                              \
        });                                                                                 \
    }
HY_SCORE_ENTRY(hy4_score_r1, 1, false)
HY_SCORE_ENTRY(hy4_score_r2, 2, false)
HY_SCORE_ENTRY(hy4_score_named, 2, true)
