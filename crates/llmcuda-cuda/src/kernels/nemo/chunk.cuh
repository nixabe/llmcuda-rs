// The recurrent layer over a wide pass, NC_T tokens at a time: what is of a
// chunk alone here, every chunk of a pass at once, and what leads from one to
// the next in `chain.cuh`. CPU references:
// `llmcuda_kernels::conv::causal_depthwise_conv1d` and
// `llmcuda_kernels::nemochonk::delta_product`.
//
// A token has ND_R steps, and its query's read is a fourth: one at the rate 1
// toward a value of 0, which the state never gets. So a token has NC_TURNS
// turns that all do the same. With `S` the state before a chunk, `k_i` a
// turn's key or query, `v_i` its value, `b_i` its rate, `F_i` the state's
// decay from the chunk's start to its token and `E_ij` that from an earlier
// step `j`'s token to its own, its correction is
//
//   d_i = b_i (v_i - F_i S k_i - sum over steps j < i of E_ij (k_i . k_j) d_j)
//
// and a read's output is `-d_i`. All but `S k_i` is the chunk's own: `d` is a
// triangular system's, whose inverse is taken here. No entry of it is above
// one, for a step only ever takes something of the state away; nor above two
// without the power of two in a step's rate (`nc_size`). Every decay is a
// product of tokens' own, never a quotient or a difference of their logarithms:
// one of e^-50000 is among them.
//
// A chunk is two halves of eight tokens. Each half has an inverse, and between
// them is a product: two of 24 steps are a third of the work of one of 48.
//
// What is multiplied is binary16, which ends at 65,504, and the values and the
// state need not. So both are multiplied by powers of two before they are
// rounded: here a token's values of a step by one of their own, and in the
// chain what a warp reads and makes by some of the chunk's.
//
// That is with decays that are not above one. The model has no other: its
// weights are refused if they could make one. A chunk that has one, or whose
// tokens are too far from each other in size for one power of two (`NC_APART`),
// the chain takes a token at a time in fp32; for that it has the tokens' own
// decays and rates.
//
// What it takes then are still these keys and values, in binary16. That is
// enough where no decay is above one: what is rounded of a step is never more
// of the state than when it was. A state that grows grows that too, and where a
// later step takes back most of what has grown there may be more left of it
// than of the state. A walk only keeps such a state from passing what binary16
// holds; to have it as fp32 does is for `nemo_turn`, whose keys are.
#define NC_T 16
#define NC_TURNS (ND_R + 1)
#define NC_HALF (NC_T / 2)
// The words of a head's chunk. Mirrors `CHUNK_WORDS` of `delta.rs`.
#define NC_UNIT 0       // [4 turns' kinds][2 halves][4][32 x 4]: rows of 128 halves
#define NC_TRI 4096     // [first half, between, second][turn's kind][step's][32]
#define NC_FROM 5248    // the state's decay from the start to a token,
#define NC_TO 5264      // and from the token to the end
#define NC_LEFT (NC_FROM + NC_T - 1)  // and over all of it
#define NC_TOP 5280     // the most that its steps can add to the state's norm,
#define NC_AFTER 5281   // and what is left of that at its end
#define NC_MOST 5282    // up to what bound of the state before it is taken at once
#define NC_OWN 5284     // each token's own,
#define NC_RATE 5300    // its rates, [ND_R][NC_T],
#define NC_BACK 5348    // and what takes its values back, the same, or 0
#define NC_STAGED 5396  // what every column of the state wants
#define NC_VALUE 5396   // [ND_R][8 pairs of tokens][ND_V]: halves, a pair a word
#define NC_WORDS (NC_VALUE + ND_R * NC_T / 2 * ND_V)
static_assert(NC_WORDS == 6932, "delta.rs has the number too");

// A row of 128 halves is sixteen fours of words, four to a run of 32 keys.
// Where the `i`th four of a run is among those of a half's eight tokens: each
// pair of tokens is a place further round than the one before, so that neither
// lanes that have a token a row nor lanes that have pairs of them down a
// column want one bank of the shared memory twice.
#define NC_SLOT(token, i) ((token) * 4 + (((i) + ((token) >> 1)) & 3))
#define NC_WORD(four, i) (((const unsigned*)&(four))[i])

__device__ __forceinline__ unsigned nc_pack(float a, float b) {
    return (unsigned)muse_f2h(a) | ((unsigned)muse_f2h(b) << 16);
}

// The power of two, by its exponent, that takes what is at most `x` to under
// 2^15. That is half of what binary16 holds; the other half is for what
// rounding adds. It is one of -114 to 114, for nothing too, so that the power
// and its inverse are floats. The quotient of two may not be: what is to be
// multiplied by one is multiplied by both.
__device__ __forceinline__ int nc_under(float x) {
    return 14 + 127 - (__float_as_int(fmaxf(x, 7.9e-31f)) >> 23);
}
__device__ __forceinline__ float nc_power(int e) { return __int_as_float((127 + e) << 23); }

// The power of two in a rate. A step's column of an inverse has its rate for a
// factor, which may be far under what binary16 has: 2.8e-8 is nothing there, and
// what is rounded of such a one is the same way off in every chunk. So the
// column has the rest of it, which is one to two, and in the chain the step's
// difference has this. It is 0 for a rate under what is a normal float.
__device__ __forceinline__ float nc_size(float rate) {
    return __int_as_float(__float_as_int(rate) & 0x7f800000);
}

// How many times what the state can be at a token a chunk may work with at
// most, for it to be taken at once. An inverse has its entries in binary16,
// whose smallest is 2^-24 and which is as exact as it gets from 2^-14 on: what
// is rounded of them is then no more than it is of everything else.
#define NC_APART 1024.0f
// The most that may be of a state or of eight times what a step can add to it,
// for the same.
#define NC_LARGE 1e36f
// What is not above a chunk's differences and corrections, nor above the state
// that it leaves, from a bound of a column's norm and one of a value: the norm
// and sqrt(NC_T ND_R) + 1 values. `chain.cuh` says why.
#define NC_BOUND(norm, value) ((norm) + 8.0f * (value))

// A half's triangle: what the turns of a token and of those after it have of
// each step, the row of step `s` of token `t` from `nc_row(t, s)` on. The rows
// of the second four tokens lie in what those of the first four leave.
//
// Every row is read as if it had NC_HALF entries. Those past its end are
// another row's, and past the last rows' there are NC_PAST zeros.
#define NC_ROWS (NC_HALF / 2 * ND_R * (NC_HALF + 1))
#define NC_PAST (NC_HALF / 2)
__device__ __forceinline__ int nc_row(int t, int s) {
    return t < NC_HALF / 2 ? (t * ND_R + s) * (NC_HALF + 1)
                           : ((NC_HALF - 1 - t) * ND_R + s) * (NC_HALF + 1) + t + 1;
}

// grid: (heads, chunks); block: six warps that convolve (`NdLane`), one that
// has the rates. `chunks` is `[heads][chunks][NC_WORDS]`; the rest is as
// `nemo_turn` has it. Rows past the pass's are zeros, at the rate 0.
//
// It is compiled for two blocks a processor: three fit with fewer registers
// each, and are 7% slower.
#define NC_AHEAD 4  // rows a lane asks for at a time, while it works on as many
extern "C" __global__ void __launch_bounds__(256, 2) nemo_chunk(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ weight, const float* __restrict__ hist,
    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ dt,
    const float* __restrict__ a, unsigned* __restrict__ chunks, int heads, int rows, float floor) {
    __shared__ __align__(16) uint4 unit[NC_TURNS * 2][4][32];
    __shared__ float4 triangle[2][NC_ROWS + NC_PAST];
    __shared__ float since[NC_T][NC_T], rate[ND_R][NC_T], tops[ND_R][NC_T], start[NC_T], peak;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x, first = blockIdx.y * NC_T;
    unsigned* mine = chunks + ((long long)head * gridDim.y + blockIdx.y) * NC_WORDS;
    NdLane my;
    if (my.of(q, k, v, heads, head, warp, lane)) {
        // No branch about a load, so that they go out together.
        const auto row_of = [&](int r) {
            const bool before = r < 0;
            const float* from = before ? hist : my.src;
            const long long at = before ? (long long)(r + 3) * heads * ND_REC + my.ch
                                        : (long long)min(r, rows - 1) * my.width + my.c;
            return *(const float4*)(from + at);
        };
        const float4* taps = (const float4*)(weight + (long long)my.ch * 4);
        float4 x[3 + NC_AHEAD], next[NC_AHEAD];
#pragma unroll
        for (int i = 0; i < 3; ++i) x[i] = row_of(first + i - 3);
#pragma unroll
        for (int i = 0; i < NC_AHEAD; ++i) next[i] = row_of(first + i);
        const float4 w0 = taps[0], w1 = taps[1], w2 = taps[2], w3 = taps[3];
        // The queries are the last kind of turn.
        const int kind = warp ? warp - 1 : ND_R;
        const int s = (warp - ND_R - 1) * 2 + (lane >> 4);  // of a value
        const unsigned sixteen = 0xffffu << (lane & 16);    // the lanes of `s`
        for (int t = 0; t < NC_T; t += NC_AHEAD) {
#pragma unroll
            for (int i = 0; i < NC_AHEAD; ++i) x[3 + i] = next[i];
            if (t + NC_AHEAD < NC_T)
#pragma unroll
                for (int i = 0; i < NC_AHEAD; ++i) next[i] = row_of(first + t + NC_AHEAD + i);
            float4 y[NC_AHEAD];
#pragma unroll
            for (int i = 0; i < NC_AHEAD; ++i) {
                y[i] = make_float4(nd_tap(x[i].x, x[i + 1].x, x[i + 2].x, x[i + 3].x, w0),
                                   nd_tap(x[i].y, x[i + 1].y, x[i + 2].y, x[i + 3].y, w1),
                                   nd_tap(x[i].z, x[i + 1].z, x[i + 2].z, x[i + 3].z, w2),
                                   nd_tap(x[i].w, x[i + 1].w, x[i + 2].w, x[i + 3].w, w3));
                if (first + t + i >= rows) y[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            if (warp <= ND_R) {
#pragma unroll
                for (int i = 0; i < NC_AHEAD; ++i) {
                    const float4 u = nd_unit(y[i]);
                    const uint2 h = make_uint2(nc_pack(u.x, u.y), nc_pack(u.z, u.w));
                    const int token = t + i, half = token / NC_HALF;
                    const int four = ((kind * 2 + half) * 4 + (lane >> 3)) * 32 +
                                     NC_SLOT(token % NC_HALF, (lane >> 1) & 3);
                    const int word = 4 * four + 2 * (lane & 1);
                    *(uint2*)((unsigned*)unit + word) = h;
                    *(uint2*)(mine + NC_UNIT + word) = h;
                }
            } else {
                float most[NC_AHEAD];
#pragma unroll
                for (int i = 0; i < NC_AHEAD; ++i)
                    most[i] = fmaxf(fmaxf(fabsf(y[i].x), fabsf(y[i].y)),
                                    fmaxf(fabsf(y[i].z), fabsf(y[i].w)));
                // The largest of the lanes', by their exponents, of four rows in
                // a word: four times the shuffles take 15 us more of 235.
                unsigned at[NC_AHEAD];
#pragma unroll
                for (int i = 0; i < NC_AHEAD; ++i) at[i] = __float_as_uint(most[i]) >> 23;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    const unsigned all = __shfl_xor_sync(
                        sixteen, at[0] | at[1] << 8 | at[2] << 16 | at[3] << 24, o);
#pragma unroll
                    for (int i = 0; i < NC_AHEAD; ++i) at[i] = max(at[i], (all >> (8 * i)) & 255);
                }
#pragma unroll
                for (int i = 0; i < NC_AHEAD; ++i)
                    most[i] = __uint_as_float(at[i] << 23 | 0x7fffff);
#pragma unroll
                for (int i = 0; i < NC_AHEAD; ++i) {
                    const int e = nc_under(most[i]);
                    if ((lane & 15) == 0) {
                        tops[s][t + i] = most[i];
                        ((float*)mine)[NC_BACK + s * NC_T + t + i] = nc_power(-e);
                    }
                    const float by = nc_power(e);
                    y[i] = make_float4(y[i].x * by, y[i].y * by, y[i].z * by, y[i].w * by);
                }
#pragma unroll
                for (int i = 0; i < NC_AHEAD; i += 2) {
                    const float4 a = y[i], b = y[i + 1];
                    *(uint4*)(mine + NC_VALUE + (s * NC_HALF + ((t + i) >> 1)) * ND_V +
                              4 * (lane & 15)) =
                        make_uint4(nc_pack(a.x, b.x), nc_pack(a.y, b.y), nc_pack(a.z, b.z),
                                   nc_pack(a.w, b.w));
                }
            }
#pragma unroll
            for (int i = 0; i < 3; ++i) x[i] = x[NC_AHEAD + i];
        }
    } else if (warp == ND_R * 2) {
        // A lane a token.
        const int r = first + lane;
        float4 own = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
        if (lane < NC_T && r < rows) own = nd_gate(alpha, beta, dt, a, heads, head, r, floor);
        float from = 1.0f, to = 1.0f, most = 0.0f;
        for (int t = 0; t < NC_T; ++t) {
            const float decay = __shfl_sync(0xffffffff, own.x, t);
            if (t <= lane) from *= decay;
            if (t > lane) to *= decay;
            if (lane < NC_T) since[lane][t] = to;
            most = fmaxf(most, decay);
        }
        float* at = (float*)mine;
        if (lane < NC_T) {
            rate[0][lane] = own.y;
            rate[1][lane] = own.z;
            rate[2][lane] = own.w;
            at[NC_FROM + lane] = start[lane] = from;
            at[NC_TO + lane] = to;
            at[NC_OWN + lane] = own.x;
            at[NC_RATE + lane] = own.y;
            at[NC_RATE + NC_T + lane] = own.z;
            at[NC_RATE + 2 * NC_T + lane] = own.w;
        }
        if (lane == 0) peak = most;
        if (lane < 2 * NC_PAST)
            triangle[lane / NC_PAST][NC_ROWS + lane % NC_PAST] =
                make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    __syncthreads();
    const int g = lane >> 2, j = lane & 3;
    {
        // The products of the keys: two warps a kind of turn, half of the
        // steps each, by eights.
        const int kind = warp >> 1, tile = 3 * (warp & 1);
        float c[3][4] = {};
        for (int run = 0; run < 4; ++run) {
            const uint4 a0 = unit[2 * kind][run][NC_SLOT(g, j)];
            const uint4 a1 = unit[2 * kind + 1][run][NC_SLOT(g, j)];
            uint4 b[3];
#pragma unroll
            for (int n = 0; n < 3; ++n) b[n] = unit[tile + n][run][NC_SLOT(g, j)];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < 3; ++n)
                    na_mma(c[n], NC_WORD(a0, i), NC_WORD(a1, i), NC_WORD(b[n], i));
        }
#pragma unroll
        for (int n = 0; n < 3; ++n) {
            const int s = (tile + n) >> 1, half = (tile + n) & 1;
            // Within a half they are to be solved, at the turn's own rate. What
            // a step has of itself is no part of that, and stays its key's
            // square.
            const int u = NC_HALF * half + 2 * j, t = NC_HALF * half + g;
            const float own = kind < ND_R ? rate[kind][t] : 1.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float y = half ? c[n][2 + i] : c[n][i];
                const bool itself = kind == s && u + i == t;
                if (u + i <= t)
                    ((float*)&triangle[half][nc_row(2 * j + i, s) + t - u - i])[kind] =
                        itself ? y : y * since[u + i][t] * own;
            }
            // From one to the other the chain takes them, with the sign of
            // what it adds them to.
            const float sign = kind < ND_R ? -1.0f : 1.0f;
            if (half == 0)
                mine[NC_TRI + ((NC_TURNS + kind) * ND_R + s) * 32 + lane] =
                    nc_pack(c[n][2] * since[u][NC_HALF + g] * sign,
                            c[n][3] * since[u + 1][NC_HALF + g] * sign);
        }
    }
    __syncthreads();
    if (warp == 2) {
        // A lane a token again. What a step goes to at a rate of 0, or along a
        // key that is nothing, is not there, and may be anything: what takes it
        // back is 0 too. Of the others there is what the step gives the state,
        // and what it can add to the state's norm at most. The first is as much
        // less as its key is shorter than one, and the key's square is no more
        // than that. The second is not: a correction is as large for a short key
        // as for any.
        //
        // No loop is unrolled: the two warps that go on are at it for longer,
        // and wait for their instructions when there are more of others.
        const int t = lane % NC_T;
        float top = 0.0f, given = 0.0f;
#pragma unroll 1
        for (int s = 0; s < ND_R; ++s) {
            const float value = tops[s][t], of = rate[s][t];
            const float4& own = triangle[t / NC_HALF][nc_row(t % NC_HALF, s)];
            const float square = ((const float*)&own)[s];
            if (of > 0.0f && square > 0.0f) {
                top = fmaxf(top, value * sqrtf(of));
                given = fmaxf(given, value * of * square);
            } else if (lane < NC_T) {
                ((float*)mine)[NC_BACK + s * NC_T + t] = 0.0f;
            }
        }
        float after = top * since[t][NC_T - 1];
        // What is left at a token of all that was given up to it: of twice as
        // many tokens a time.
        float stands = given;
#pragma unroll 1
        for (int o = 1; o < NC_T; o <<= 1) {
            const float before = __shfl_up_sync(0xffffffff, stands, o);
            if (t >= o) stands = fmaxf(stands, before * since[t - o][t]);
            top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, o));
            after = fmaxf(after, __shfl_xor_sync(0xffffffff, after, o));
        }
        // With `held` the bound of the state before the chunk, that works with
        // `NC_BOUND(start[0] held, top)` at most, and at the token the state
        // can be `NC_BOUND(start[t] held, stands)`. The one is to be no more
        // than NC_APART times the other: of what the steps add by itself, for
        // `held` may be far above the state and is no reason to take a chunk;
        // and then of both, which is a bound of `held` from above or none.
        const float room = start[0] - NC_APART * start[t];
        const float spare = NC_BOUND(0.0f, NC_APART * stands - top);
        float most = room > 0.0f ? fminf(spare / room, NC_LARGE) : NC_LARGE;
        // No `held` at all, where there are no bounds.
        if (!(spare >= 0.0f) || peak > 1.0f || NC_BOUND(0.0f, top) > NC_LARGE) most = -1.0f;
#pragma unroll 1
        for (int o = 1; o < NC_T; o <<= 1)
            most = fminf(most, __shfl_xor_sync(0xffffffff, most, o));
        if (lane == 0) {
            ((float*)mine)[NC_TOP] = top;
            ((float*)mine)[NC_AFTER] = after;
            ((float*)mine)[NC_MOST] = most;
        }
    }
    if (warp >= 2) return;
    // The inverses, a column a lane: a step's, at its rate but for `nc_size`.
    // Of the 64 lanes the last sixteen have none, and go through it with zeros.
    // `y` holds the turns from the one at hand on.
    const int column = threadIdx.x % NC_HALF, half = (threadIdx.x / NC_HALF) & 1;
    const int s = threadIdx.x / NC_T;
    const float of = s < ND_R ? rate[s][NC_HALF * half + column] : 0.0f;
    const float own = nc_size(of) > 0.0f ? of / nc_size(of) : 0.0f;
    float y[NC_TURNS * NC_HALF];
#pragma unroll
    for (int i = 0; i < NC_TURNS * NC_HALF; ++i) y[i] = 0.0f;
    for (int t = 0; t < NC_HALF; ++t) {
#pragma unroll
        for (int i = 0; i < ND_R; ++i)
            if (t == column && s == i) y[i] = own;
#pragma unroll
        for (int i = 0; i < ND_R; ++i) {
            const int row = nc_row(t, i);
            const float z = -y[i];
#pragma unroll
            for (int d = 0; d < NC_HALF; ++d) {
                // What comes of an entry past the last token goes to the part
                // of `y` that is never read.
                const float4 of = triangle[half][row + d];
#pragma unroll
                for (int n = 0; n < NC_TURNS; ++n)
                    if (d || n > i)
                        y[NC_TURNS * d + n] =
                            __fmaf_rn(((const float*)&of)[n], z, y[NC_TURNS * d + n]);
            }
        }
        // A word has two columns: one lane of the pair packs two kinds of
        // turns, the other the other two. A read's have the output's sign.
        const bool odd = lane & 1;
        const float y0 = __shfl_xor_sync(0xffffffff, odd ? y[0] : y[2], 1);
        const float y1 = __shfl_xor_sync(0xffffffff, odd ? y[1] : y[3], 1);
        if (s < ND_R) {
            unsigned* to = mine + NC_TRI + half * 2 * NC_TURNS * ND_R * 32 + s * 32 + t * 4 +
                           (column >> 1);
            to[odd ? 2 * ND_R * 32 : 0] = odd ? nc_pack(y0, y[2]) : nc_pack(y[0], y0);
            to[odd ? 3 * ND_R * 32 : ND_R * 32] = odd ? nc_pack(-y1, -y[3]) : nc_pack(y[1], y1);
        }
#pragma unroll
        for (int i = 0; i < NC_TURNS * (NC_HALF - 1); ++i) y[i] = y[i + NC_TURNS];
    }
}
