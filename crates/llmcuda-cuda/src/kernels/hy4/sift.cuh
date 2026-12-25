// The picks of a wide pass's rows that see many pools, by way of int8.
//
// The tensor cores take int8 at twice the rate of binary16, and its operands
// are half the registers and half the bytes. So the scan of `deep.cuh` is
// done over codes of eight bits, which says of a score where it lies to
// within a bound, and `hy4_score`'s arithmetic is done for the few pools that
// the bound leaves in question. The picks are those of the scores in fp32, to
// the last one:
//
//   hy4_sift_frame  what a sequence's pool keys have in common;
//   hy4_thin_pools  the keys less that, in int8, and what the codes lose;
//   hy4_thin_rows   a row's queries the same, and its share of the bound;
//   hy4_sift_sample writes the scores of the sample a floor is taken from;
//   hy4_sift_floor  that floor, a guess for `hy4_floor`'s reasons;
//   hy4_sift_list   lists the pools that may score it or over;
//   hy4_settle      scores what is listed and may be picked, and picks.
//
// A row may not be done so: its list or its candidates have no room, or its
// floor was a wrong guess. Such rows are left, by name, for `deep.cuh`, which
// takes all of a run's together. One whose sample says that its list will not
// fit is left before it is listed: over keys that are all alike that is every
// row, and what is lost is the sample.
//
// The frame. A model's pool keys share a mean longer than their spread, and
// some elements spread more than others. With p = m + D z and a head's query
// q, q.p = q.m + (D q).z: the first is one number a head, and codes are made
// of z and of D q. Any m and D do; the better they fit, the tighter the bound.
//
// The bound. z is its codes' value c and a rest e, D q is b and a rest f, so
// (D q).z - b.c = (D q).e + f.c. The score is the sum of w max(q.p, 0) over
// the heads, and the difference of two positive parts is some part, from none
// to all, of the difference of what they are of. So the score is off by at
// most |sum_S w D q| |e| + |sum_S w f| |c| for the worst set S of the heads.
// The square of such a sum is the sum over pairs of S of w w' Dq.Dq', and no
// more than the sum of those of all pairs that are positive. Queries that
// point apart make that a fraction of the sum of their lengths.
#define HY_SIFT_ROWS 4
#define HY_SIFT_WARPS 8
// Pools a frame is taken from, and the most one element may be scaled up by
// over another.
#define HY_FRAMED 512
#define HY_FRAME_SPAN 4.0f
// A row's list, of `HySift::words`: a head, then a word a pool.
#define HY_SIFT_HEAD 16
#define HY_SIFT_POOL_BITS 18
// 3 * 2^22: the bits of this and an integer under 2^22 are its bits plus that
// integer. A sum of int8 products over 128 elements is under 2^21, and so is
// the common part in its units (`HyFrame::least`).
#define HY_SIFT_ZERO 12582912.0f
// The floor of a row that is left before it is listed.
#define HY_SIFT_LEFT 1.0e38f

struct HyFrame {
    float mean[HY_IX_DIM], by[HY_IX_DIM];
    // The least a code may be worth, for a head's common part to keep under
    // 2^21 of its units; and the inverse of the least of `by`.
    float least, narrowest;
};

struct HySift {
    const float* index_q;
    const float* index_w;
    const float2* turns;
    const int4* rows;
    const unsigned long long* slots;
    HyFrame* frame;
    // `[octets + 1][2][8 pools][4]` of sixteen codes: lane quarter t has
    // elements [32t, 32t + 32) of a pool, as `hy_pool_at`'s stretches together.
    uint4* codes;
    // `[octets + 1][8]`: a code's worth, the same for an octet's pools, and
    // its inverse; |e|; |c| + |e|.
    float4* measures;
    // `[rows][4][32 lanes]` of sixteen codes: 0 and 1 of head g, 2 and 3 of
    // head 8 + g.
    uint4* queries;
    // `[rows][16]`: a head's weight and its common part, in units of its
    // codes.
    float2* weights;
    // `[rows]`: the two sums of the bound.
    float2* bounds;
    unsigned* lists;
    int* picks;
    // Rows that are left: how many, and then which.
    unsigned* left;
    // The run's first row in the pass, and its rows.
    int row0, count;
    // Places a warp walks, and pools a place.
    int chunk, step;
    // Words of a list, and of a sample's scores before it.
    long long words;

    __device__ __forceinline__ unsigned* list(int at) const { return lists + at * words; }
};

__device__ __forceinline__ void hy_imma(int* d, unsigned a, unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a), "r"(b));
}

__device__ __forceinline__ unsigned hy_word_of(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// The i-th of a lane's 32 elements of a pool's key, from its four loads.
__device__ __forceinline__ float hy_element(const uint4 (&k)[4], int i) {
    const unsigned pair = hy_word_of(k[i >> 3], (i >> 1) & 3);
    return hy_h2f(i & 1 ? pair >> 16 : pair & 0xffffu);
}

// Thirty-two numbers to codes, `by` codes to one. What is lost, in units of a
// code, is left in `v`; the sums of its squares and of the codes', over the
// four lanes of a quarter, are `lost` and `whole`.
__device__ __forceinline__ void hy_thin(
    float (&v)[32], float by, uint4 (&code)[2], float& lost, float& whole
) {
    lost = whole = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        unsigned word = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float& x = v[4 * s + i];
            const float at = x * by, r = at + HY_SIFT_ZERO, c = r - HY_SIFT_ZERO;
            x = at - c;
            lost += x * x;
            whole += c * c;
            word |= (__float_as_uint(r) & 0xffu) << (8 * i);
        }
        uint4& to = code[s >> 2];
        ((s & 3) == 0 ? to.x : (s & 3) == 1 ? to.y : (s & 3) == 2 ? to.z : to.w) = word;
    }
#pragma unroll
    for (int off = 1; off < 4; off <<= 1) {
        lost += __shfl_xor_sync(0xffffffff, lost, off);
        whole += __shfl_xor_sync(0xffffffff, whole, off);
    }
}

// The frame from HY_FRAMED pools: their mean, and the root of the deviation.
//
// grid: (1,). block: 256 threads.
extern "C" __global__ void __launch_bounds__(256) hy4_sift_frame(HySift a) {
    __shared__ float2 parts[8][HY_IX_DIM];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int4 last = a.rows[a.row0 + a.count - 1];
    const int pools = last.x >> 2, step = max(pools / HY_FRAMED, 1);
    const unsigned char* keys = (const unsigned char*)a.slots[last.y * 3 + 1];
    float sum[32], square[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) sum[i] = square[i] = 0.0f;
    for (int n = 0; n < HY_FRAMED / 64; ++n) {
        const int pool = min(hy_place_pool(n * 64 + warp * 8 + g, step), pools - 1);
        const uint4* p = (const uint4*)(keys + hy_pool_at(pool, 0, t));
        uint4 k[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) k[i] = p[i * 32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float x = hy_element(k, i);
            sum[i] += x;
            square[i] += x * x;
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
#pragma unroll
        for (int off = 4; off < 32; off <<= 1) {
            sum[i] += __shfl_xor_sync(0xffffffff, sum[i], off);
            square[i] += __shfl_xor_sync(0xffffffff, square[i], off);
        }
        if (g == 0) parts[warp][32 * t + i] = make_float2(sum[i], square[i]);
    }
    __syncthreads();
    if (warp) return;
    // Four elements a lane of the first warp.
    float mean[4], width[4], widest = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 all = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            all.x += parts[w][4 * lane + i].x;
            all.y += parts[w][4 * lane + i].y;
        }
        mean[i] = all.x * (1.0f / HY_FRAMED);
        width[i] = sqrtf(sqrtf(fmaxf(all.y * (1.0f / HY_FRAMED) - mean[i] * mean[i], 0.0f)));
        widest = fmaxf(widest, width[i]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        widest = fmaxf(widest, __shfl_xor_sync(0xffffffff, widest, off));
    if (widest == 0.0f) widest = 1.0f;
    float length = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float by = fmaxf(width[i], widest * (1.0f / HY_FRAME_SPAN)), m = mean[i] / by;
        a.frame->mean[4 * lane + i] = mean[i];
        a.frame->by[4 * lane + i] = by;
        length += m * m;
    }
    length = hy_warp_sum(length);
    if (lane) return;
    // A query's codes are 127 at most, and as long as 127 sqrt(128) of them.
    a.frame->least = sqrtf(length) * (1.01f * 127.0f * 11.3137085f / 2097152.0f);
    a.frame->narrowest = HY_FRAME_SPAN / widest;
    a.left[0] = 0u;
}

// grid: (ceil(octets / 32),). block: 256 threads, an octet a warp at a time.
extern "C" __global__ void __launch_bounds__(256) hy4_thin_pools(HySift a) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int4 last = a.rows[a.row0 + a.count - 1];
    const int pools = last.x >> 2;
    const unsigned char* keys = (const unsigned char*)a.slots[last.y * 3 + 1];
    const int first = blockIdx.x * 32 + warp;
    if (first * 8 >= pools) return;
    uint4 next[4];
    const auto ask = [&](int octet) {
        const uint4* p = (const uint4*)(keys + hy_pool_at(min(octet * 8 + g, pools - 1), 0, t));
#pragma unroll
        for (int i = 0; i < 4; ++i) next[i] = p[i * 32];
    };
    ask(first);
    float mean[32], over[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        mean[i] = a.frame->mean[32 * t + i];
        over[i] = 1.0f / a.frame->by[32 * t + i];
    }
    const float least = fmaxf(a.frame->least, 1.0e-30f), narrowest = a.frame->narrowest;
    for (int octet = first; octet < first + 32 && octet * 8 < pools; octet += 8) {
        float v[32], length = 0.0f, most = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float x = hy_element(next, i);
            length += x * x;
            v[i] = (x - mean[i]) * over[i];
            most = fmaxf(most, fabsf(v[i]));
        }
        if (octet + 8 < first + 32) ask(octet + 8);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, off));
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) length += __shfl_xor_sync(0xffffffff, length, off);
        const float worth = fmaxf(most * (1.0f / 127.0f), least), by = 1.0f / worth;
        float lost, whole;
        uint4 code[2];
        hy_thin(v, by, code, lost, whole);
        uint4* to = a.codes + octet * 64 + lane;
        to[0] = code[0];
        to[32] = code[1];
        // With it the rounding of the fp32 sums, here and in
        // `HyQueries::score`: some ulps of a query's length times a key's,
        // for heads whose lengths are together four times the first of the
        // bound's sums at most.
        const float e = sqrtf(lost) * worth + sqrtf(length) * narrowest * (1.0f / 32768.0f);
        if (t == 0)
            a.measures[octet * 8 + g] = make_float4(worth, by, e, sqrtf(whole) * worth + e);
    }
}

// The sum over the pairs of sixteen heads of w w' x.x', where it is positive.
// `a` and `b` are heads g and 8 + g as `HyQueries` holds them.
__device__ __forceinline__ float hy_pairs(
    const unsigned (&a)[16], const unsigned (&b)[16], float wa, float wb
) {
    const int t = threadIdx.x & 3;
    float d[2][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i >> 2][i & 3] = 0.0f;
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        hy_mma(d[0], a[s], b[s], a[s]);
        hy_mma(d[1], a[s], b[s], b[s]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        // Heads 2t + e and 8 + 2t + e, which lane 4(2t + e) has.
        const int from = 4 * (2 * t + e);
        const float x = __shfl_sync(0xffffffff, wa, from), y = __shfl_sync(0xffffffff, wb, from);
        sum += fmaxf(d[0][e] * wa * x, 0.0f) + fmaxf(d[0][2 + e] * wb * x, 0.0f) +
               fmaxf(d[1][e] * wa * y, 0.0f) + fmaxf(d[1][2 + e] * wb * y, 0.0f);
    }
    return hy_warp_sum(sum);
}

// grid: (rows,). block: 32 threads.
extern "C" __global__ void __launch_bounds__(32) hy4_thin_rows(HySift a) {
    const int at = blockIdx.x, lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    HyQueries<1> q;
    q.load(0, a.index_q, a.index_w, a.turns, a.row0 + at, true);
    float mean[32], by[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        mean[i] = a.frame->mean[32 * t + i];
        by[i] = a.frame->by[32 * t + i];
    }
    unsigned wide[2][16], rests[2][16];
    float worth[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned(&x)[16] = half ? q.b[0] : q.a[0];
        float v[32], most = 0.0f, common = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float e = hy_h2f(i & 1 ? x[i >> 1] >> 16 : x[i >> 1] & 0xffffu);
            common += e * mean[i];
            v[i] = e * by[i];
            most = fmaxf(most, fabsf(v[i]));
        }
#pragma unroll
        for (int off = 1; off < 4; off <<= 1) {
            most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, off));
            common += __shfl_xor_sync(0xffffffff, common, off);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) wide[half][i] = hy_pack(v[2 * i], v[2 * i + 1]);
        const float to_codes = most > 0.0f ? 127.0f / most : 0.0f;
        worth[half] = most * (1.0f / 127.0f);
        float lost, whole;
        uint4 code[2];
        hy_thin(v, to_codes, code, lost, whole);
#pragma unroll
        for (int i = 0; i < 16; ++i) rests[half][i] = hy_pack(v[2 * i], v[2 * i + 1]);
        uint4* to = a.queries + at * 128 + half * 64 + lane;
        to[0] = code[0];
        to[32] = code[1];
        if (t == 0)
            a.weights[at * 16 + 8 * half + g] = make_float2(
                (half ? q.wb[0] : q.wa[0]) * worth[half] * 4194304.0f, common * to_codes);
    }
    const float wa = q.wa[0], wb = q.wb[0];
    const float pool = sqrtf(hy_pairs(wide[0], wide[1], wa, wb)) * 1.01f;
    const float own = sqrtf(hy_pairs(rests[0], rests[1], wa * worth[0], wb * worth[1])) * 1.01f;
    if (lane == 0) a.bounds[at] = make_float2(pool, own);
}

// max(d, 0) of an accumulator, over 2^22.
__device__ __forceinline__ float hy_positive(int d) {
    float y;
    asm("fma.rn.ftz.sat.f32 %0, %1, %2, %3;"
        : "=f"(y)
        : "f"(__int_as_float(d)), "f"(1.0f / 4194304.0f), "f"(-3.0f));
    return y;
}

// An entry of a list: a pool, and over it how far over the floor it may score
// (not under zero), as the top bits of a float, rounded up.
__device__ __forceinline__ unsigned hy_listed(float over, int pool) {
    const unsigned bits = __float_as_uint(over) + (1u << HY_SIFT_POOL_BITS) - 1u;
    return (bits & ~((1u << HY_SIFT_POOL_BITS) - 1u)) | (unsigned)pool;
}
__device__ __forceinline__ float hy_listed_over(unsigned entry) {
    return __uint_as_float(entry & ~((1u << HY_SIFT_POOL_BITS) - 1u));
}
__device__ __forceinline__ int hy_listed_pool(unsigned entry) {
    return (int)(entry & ((1u << HY_SIFT_POOL_BITS) - 1u));
}

// A warp has HY_SIFT_ROWS rows, all their codes in registers, and goes down
// the pools eight at a time. A head's accumulators start from its common part
// in codes, so that what they end with is of the whole product; and the sums
// over the heads are made between lanes that keep half each of what they add,
// so that a lane ends with one score of every 32, and so with few to look at.
//
// grid: (ceil(rows / (8 HY_SIFT_ROWS)), chunks), so that the blocks beside
// each other read the same pools. block: 256 threads.
template <bool SAMPLE>
__device__ __forceinline__ void hy4_sift(const HySift& a) {
    const int R = HY_SIFT_ROWS, OWN = R / 4;
    // Read once: ptxas would take it from the special register in the loop.
    int lane;
    asm volatile("mov.u32 %0, %1;" : "=r"(lane) : "r"(threadIdx.x & 31));
    const int warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int at = (blockIdx.x * HY_SIFT_WARPS + warp) * R;
    if (at >= a.count) return;
    // The lane's rows of the warp's, and its pool of the eight.
    const bool hi = g & 4, mid = g & 2, low = g & 1;
    const int mine = 2 * t + low, first = at + (2 * hi + mid) * OWN;
    const int most = (a.rows[a.row0 + min(at + R, a.count) - 1].x >> 2) / a.step;
    const int from = blockIdx.y * a.chunk, to = min(from + a.chunk, most);
    if (from >= to) return;
    int seen[OWN];
    float2 bound[OWN];
    float floor[OWN];
#pragma unroll
    for (int r = 0; r < OWN; ++r) {
        const int row = min(first + r, a.count - 1);
        seen[r] = first + r < a.count ? (a.rows[a.row0 + row].x >> 2) / a.step : 0;
        bound[r] = a.bounds[row];
        floor[r] = SAMPLE ? 0.0f : *(const float*)&a.list(row)[1];
    }
    if (!SAMPLE) {
        bool any = false;
#pragma unroll
        for (int r = 0; r < OWN; ++r) any |= seen[r] > from && floor[r] < HY_SIFT_LEFT;
        if (!__any_sync(0xffffffff, any)) return;
    }
    uint4 q[R][4];
    float2 w[R][2];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(at + r, a.count - 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) q[r][i] = a.queries[row * 128 + i * 32 + lane];
        w[r][0] = a.weights[row * 16 + g];
        w[r][1] = a.weights[row * 16 + 8 + g];
    }
    unsigned* const lists = a.list(first);
    const unsigned words = (unsigned)a.words;
    // Of the octet that comes next: for a sample's, eight pools of anywhere.
    // One past the last is there, and dropped.
    const uint4* codes = a.codes + (long long)(from >> 3) * 64 + lane;
    const float4* measures = a.measures + from + mine;
    uint4 next[2];
    float4 of[SAMPLE ? 2 : 1];
    const auto ask = [&](int j) {
        if (SAMPLE) {
            const int pool = hy_place_pool(min(j + g, to - 1), a.step);
            const uint4* p = a.codes + (long long)(pool >> 3) * 64 + (pool & 7) * 4 + t;
            next[0] = p[0];
            next[1] = p[32];
#pragma unroll
            for (int e = 0; e < 2; ++e)
                of[SAMPLE ? e : 0] = a.measures[hy_place_pool(min(j + 2 * t + e, to - 1), a.step)];
        } else {
            next[0] = codes[0];
            next[1] = codes[32];
            of[0] = *measures;
            codes += 64;
            measures += 8;
        }
    };
    ask(from);
    int place = from + mine;
    const int beyond = to + mine;
    do {
        const uint4 k0 = next[0], k1 = next[1];
        const float4 m = of[SAMPLE && low ? 1 : 0];
        const float by[2] = {of[0].y, of[SAMPLE ? 1 : 0].y};
        ask(place - mine + 8);
        int d[R][2][2];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    d[r][half][e] =
                        __float_as_int(__fmaf_rn(w[r][half].y, by[e], HY_SIFT_ZERO));
#pragma unroll
        for (int s = 0; s < 8; ++s)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int half = 0; half < 2; ++half)
                    hy_imma(d[r][half], hy_word_of(q[r][2 * half + (s >> 2)], s & 3),
                            hy_word_of(s < 4 ? k0 : k1, s & 3));
        float v[R][2];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                v[r][e] = hy_positive(d[r][0][e]) * w[r][0].x + hy_positive(d[r][1][e]) * w[r][1].x;
        // By halves of the rows, then by quarters, then by pools.
        float u[R / 2][2], x[OWN][2], score[OWN];
#pragma unroll
        for (int r = 0; r < R / 2; ++r)
#pragma unroll
            for (int e = 0; e < 2; ++e)
                u[r][e] = (hi ? v[R / 2 + r][e] : v[r][e]) +
                          __shfl_xor_sync(0xffffffff, hi ? v[r][e] : v[R / 2 + r][e], 16);
#pragma unroll
        for (int r = 0; r < OWN; ++r) {
#pragma unroll
            for (int e = 0; e < 2; ++e)
                x[r][e] = (mid ? u[OWN + r][e] : u[r][e]) +
                          __shfl_xor_sync(0xffffffff, mid ? u[r][e] : u[OWN + r][e], 8);
            score[r] = (low ? x[r][1] : x[r][0]) +
                       __shfl_xor_sync(0xffffffff, low ? x[r][0] : x[r][1], 4);
        }
#pragma unroll
        for (int r = 0; r < OWN; ++r) {
            unsigned* list = lists + (unsigned long long)r * words;
            if (SAMPLE) {
                if (place < seen[r]) ((float*)list)[place] = score[r] * m.x;
                continue;
            }
            // As far over the floor as its score may be, in the top bits: up
            // to the next that they can say.
            const float over =
                score[r] * m.x + (bound[r].x * m.z + (bound[r].y * m.w - floor[r]));
            if (over >= 0.0f && place < seen[r]) {
                const unsigned to = atomicAdd(list, 1u);
                if (to < words - HY_SIFT_HEAD) list[HY_SIFT_HEAD + to] = hy_listed(over, place);
            }
        }
        place += 8;
    } while (place < beyond);
}

extern "C" __global__ void __launch_bounds__(256, 2) hy4_sift_sample(HySift a) {
    hy4_sift<true>(a);
}
extern "C" __global__ void __launch_bounds__(256, 2) hy4_sift_list(HySift a) {
    hy4_sift<false>(a);
}
