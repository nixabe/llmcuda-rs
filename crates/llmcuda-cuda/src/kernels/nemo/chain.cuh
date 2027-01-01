// The rest of a wide pass's recurrence: the state from one chunk to the next,
// and what the queries read of it, from what `nemo_chunk` leaves. It says what
// the parts are.
//
// A warp has sixteen columns of values, and the state's 128 keys of each in
// its registers, in fp32, from the first chunk to the last. With `X` the state
// or what is in its place, sixteen rows by eight columns, a product `X B` on
// the tensor cores has its sums where the next has its first operand: no warp
// tells another anything, and none stands but for the chunk to come. A chunk
// is
//
//   P = S K^T              what the state holds for every turn's key, 128 mma
//   X = B (V - F P)        what the values are off by, times their steps' rates
//                          but for what of those is in T (`nc_size`)
//   D = X T                each half's corrections, and the first's in the
//                          second's X between them, 36
//   S = left S + (D to) K  96
//
// with binary16 operands. The state is added to in fp32, so that what is
// rounded is what is read of it and what is added, once each, and never what
// it holds.
//
// The rule is linear in a column's state and values together, so each may be
// times a power of two that keeps it within binary16. A chunk has three: of
// the state as it is read, of the differences and corrections, and of the
// state as it is left, which is the next one's first. They come from bounds,
// for there is nothing to look at yet. A step of the rate `b` takes a column's
// part `p` along a key to `(1 - b) p + b v`, whose square is no more than
// `(1 - b) p^2 + b v^2`: it adds no more than `b v^2` to the square of the
// column's norm. It may well add more than `b v` to the norm of a state that
// other steps have left, as many small ones along one key do. Let `held` be
// the most that a column's norm can be before a chunk, `top` the largest
// `sqrt(b) v` of its steps and `first` the decay up to its first token. With no
// decay above one, no difference, for it has its rate, and no correction is above
//
//   first held + sqrt(steps) top + top.
//
// With the chunk's own decay `left`, and `after` the largest `sqrt(b) v` as it has
// decayed at the end, nothing that is added to the state is above
//
//   left held + sqrt(steps) after + after,
//
// and no norm above the root of the squares of the first two. So a state that
// is forgotten takes its power of two with it. What is 2^-28 of a bound still
// has all of its bits.
//
// Within a chunk a great decay, a value far larger than others, or a large one
// that next to nothing is taken of may be between two tokens. They share the
// products by `T`, where what is rounded of the one may be more than there is
// of the other. So where the first bound is over NC_APART times what the state
// can be at any of the chunk's tokens, the chunk is walked: a token at a time,
// in fp32. So is one with a decay above one, where neither bound holds. What a
// state can be at a token is, of `held` and of what each step has given it, `b
// v` times its key's square, the most that is left there.
//
// `held` is only ever a bound, and grows by more than the state does: a step to
// 1,000 at the rate 1/1,000 gives a state of 1, and a bound of 227. To measure
// the state instead is 12 us of 270. So it is no reason to take a chunk at once:
// the steps alone have to be near enough to each other at every token, and then
// `nemo_chunk` says up to which `held` the decays are too. What such a chunk adds
// to the bound is at most NC_GROWS NC_APART times what a step of it gives the
// state, and for that binary16 has the room.
//
// What is read at a token is then within 2^-10 of that, and so is the state
// that is left. If steps undo each other there may be less of a state than it
// can be. A walk does no better then: a key's square is one to within 2^-11,
// and with it what a step takes back.
#define NC_GROWS 7.0f  // sqrt(NC_T ND_R) = 6.93
static_assert(NC_T * ND_R <= 49, "NC_GROWS and NC_BOUND");

// What a lane has of a warp's sixteen columns of the state: two, `g` and
// `g + 8`, and of tile `n`'s eight keys, which are `32 (n / 4) + 8 i + 2 (n % 4)`
// and the next for `i` of 0 to 3, those of `i = j`. A word of a turn's row has
// two such keys.
struct NcColumns {
    float s[16][4];
    float held;  // no column's norm is above it
    int under;   // `s` is the state times two to it

    __device__ __forceinline__ void times(float by) {
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[n][i] *= by;
    }
    // From `s` that is the state itself.
    __device__ __forceinline__ void measure() {
        float most = 0.0f;
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) most = fmaxf(most, fabsf(s[n][i]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, o));
        held = 11.32f * most;  // sqrt(ND_K) times
        under = nc_under(held);
        times(nc_power(under));
    }
    // A chunk's tokens one after another, by the keys that are the chunk's.
    // `v` are the lane's values, `out` where the first token's output of its
    // first column goes, and `apart` how far on the next token's.
    __device__ __forceinline__ void walk(const uint4* in, const unsigned (&v)[2 * ND_R][2],
                                         float* out, long long apart, int tokens) {
        const float* own = (const float*)in;
        const int lane = threadIdx.x & 31, j = lane & 3;
        times(nc_power(-under));
        for (int t = 0; t < NC_T; ++t) {
            const int half = t / NC_HALF, at = t % NC_HALF;
            times(own[NC_OWN + t]);
#pragma unroll
            for (int k = 0; k < NC_TURNS; ++k) {
                const uint4* row = in + ((2 * k + half) * 4) * 32 + NC_SLOT(at, j);
                float key[16][2], z[2] = {0.0f, 0.0f};
#pragma unroll
                for (int n = 0; n < 16; ++n) {
                    const unsigned two = ((const unsigned*)(row + (n >> 2) * 32))[n & 3];
                    key[n][0] = muse_h2f((unsigned short)two);
                    key[n][1] = muse_h2f((unsigned short)(two >> 16));
                    z[0] += s[n][0] * key[n][0] + s[n][1] * key[n][1];
                    z[1] += s[n][2] * key[n][0] + s[n][3] * key[n][1];
                }
#pragma unroll
                for (int o = 2; o > 0; o >>= 1) {
                    z[0] += __shfl_xor_sync(0xffffffff, z[0], o);
                    z[1] += __shfl_xor_sync(0xffffffff, z[1], o);
                }
                if (k == ND_R) {
                    if (j == 0 && t < tokens) {
                        out[t * apart] = z[0] * (1.0f / sqrtf((float)ND_K));
                        out[t * apart + 8] = z[1] * (1.0f / sqrtf((float)ND_K));
                    }
                    break;
                }
                // The lane of the four that has the token's values.
                const int has = (lane & ~3) + (at >> 1);
                const float back = own[NC_BACK + k * NC_T + t], rate = own[NC_RATE + k * NC_T + t];
                float d[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    // No index into `v` that is not known here: it would be
                    // put in memory, for the other chunks too.
                    const unsigned two = half ? v[2 * k + 1][h] : v[2 * k][h];
                    const float value = muse_h2f((unsigned short)(two >> (16 * (at & 1))));
                    d[h] = (__shfl_sync(0xffffffff, value, has) * back - z[h]) * rate;
                }
#pragma unroll
                for (int n = 0; n < 16; ++n)
#pragma unroll
                    for (int i = 0; i < 4; ++i) s[n][i] += d[i >> 1] * key[n][i & 1];
            }
        }
        measure();
    }
};

// Four more warps bring the next chunk to shared memory while one is worked
// on, for there is none that would otherwise wait for it. All eight go through
// one loop, and meet at its end. `state` is `[heads][ND_V][ND_K]`, `out`
// `[rows][heads][ND_V]`. grid: heads. A head is a block, and most of the card
// is free for another stream's kernel.
extern "C" __global__ void __launch_bounds__(256) nemo_chain(
    const unsigned* __restrict__ chunks, float* __restrict__ state, float* __restrict__ out,
    int heads, int rows) {
    __shared__ uint4 staged[2][NC_STAGED / 4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, head = blockIdx.x;
    const int count = (rows + NC_T - 1) / NC_T;
    const unsigned* mine = chunks + (long long)head * count * NC_WORDS;
    const bool brings = warp >= 4;
    const auto bring = [&](int c) {
        const int i = threadIdx.x - 128;
        constexpr int loads = (NC_STAGED / 4 + 127) / 128;
        const uint4* from = (const uint4*)(mine + (long long)c * NC_WORDS);
        // No condition on a load: what may keep its old value is kept through
        // all of the loop, for the other warps too, 44 registers of it.
        uint4 x[loads];
#pragma unroll
        for (int n = 0; n < loads; ++n) x[n] = from[min(n * 128 + i, NC_STAGED / 4 - 1)];
#pragma unroll
        for (int n = 0; n < loads; ++n)
            if (n * 128 + i < NC_STAGED / 4) staged[c & 1][n * 128 + i] = x[n];
    };
    const int g = lane >> 2, j = lane & 3, column = (warp & 3) * 16 + g;
    float4* st = (float4*)(state + ((long long)head * ND_V + column) * ND_K + 8 * j);
    const unsigned* values = mine + NC_VALUE + j * ND_V + column;
    unsigned next[2 * ND_R][2];
    const auto ask = [&] {
#pragma unroll
        for (int p = 0; p < 2 * ND_R; ++p) {
            next[p][0] = values[p * 4 * ND_V];
            next[p][1] = values[p * 4 * ND_V + 8];
        }
    };
    // The values of the chunk after `c`, or the last one's again: a branch is
    // something to wait at. While the state is added to there is time for it,
    // and behind that there is none: it is 30 us of 300.
    const auto advance = [&](int c) {
        values += c + 1 < count ? NC_WORDS : 0;
        ask();
    };
    NcColumns my;
    float(&s)[16][4] = my.s;
    if (brings) {
        bring(0);
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int run = i >> 2, m = (i >> 1) & 1, h = i & 1;
            const float4 x = st[8 * run + m + h * 2 * ND_K];
            s[4 * run + 2 * m][2 * h] = x.x;
            s[4 * run + 2 * m][2 * h + 1] = x.y;
            s[4 * run + 2 * m + 1][2 * h] = x.z;
            s[4 * run + 2 * m + 1][2 * h + 1] = x.w;
        }
        my.measure();
        ask();
    }
    // The unit matrix, by which a product is its operand in fp32.
    const unsigned one = nc_pack(g == 2 * j ? 1.0f : 0.0f, g == 2 * j + 1 ? 1.0f : 0.0f);
    __syncthreads();
    for (int c = 0; c < count; ++c) {
        const uint4* in = staged[c & 1];
        const float* own = (const float*)in;
        float* to = out + ((long long)c * NC_T * heads + head) * ND_V + column;
        const long long apart = (long long)heads * ND_V;
        const int tokens = rows - c * NC_T;
        if (brings) {
            if (c + 1 < count) bring(c + 1);
        } else {
            // Not a number is not under it either.
            if (my.held <= own[NC_MOST]) {
                const float left = own[NC_LEFT];
                const float first = NC_BOUND(own[NC_FROM] * my.held, own[NC_TOP]);
                const float then = NC_BOUND(left * my.held, own[NC_AFTER]);
                float x[2 * NC_TURNS][4] = {};
                {
                    unsigned h[16][2];
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        h[n][0] = nc_pack(s[n][0], s[n][1]);
                        h[n][1] = nc_pack(s[n][2], s[n][3]);
                    }
#pragma unroll
                    for (int run = 0; run < 4; ++run) {
                        uint4 b[2 * NC_TURNS];
#pragma unroll
                        for (int p = 0; p < 2 * NC_TURNS; ++p)
                            b[p] = in[(p * 4 + run) * 32 + NC_SLOT(g, j)];
#pragma unroll
                        for (int m = 0; m < 4; ++m)
#pragma unroll
                            for (int p = 0; p < 2 * NC_TURNS; ++p)
                                na_mma(x[p], h[4 * run + m][0], h[4 * run + m][1],
                                       NC_WORD(b[p], m));
                    }
                }
                // From the state's power to the corrections', from that to the
                // next state's: always out of the one and then into the other.
                const int works = nc_under(first), leaves = nc_under(then);
                const float in0 = nc_power(-my.under), in1 = nc_power(works);
                const float out0 = nc_power(-works), out1 = nc_power(leaves);
                const unsigned* tri = (const unsigned*)in + NC_TRI + lane;
                unsigned d[2 * ND_R][2];
                float o[2][4], y[ND_R][4];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int t = NC_HALF * half + 2 * j;
                    const float f0 = own[NC_FROM + t] * in0 * in1;
                    const float f1 = own[NC_FROM + t + 1] * in0 * in1;
#pragma unroll
                    for (int k = 0; k < ND_R; ++k) {
                        const int p = 2 * k + half;
                        const float* back = own + NC_BACK + k * NC_T + t;
                        const float b0 = back[0] * in1, b1 = back[1] * in1;
                        float z[4] = {};
                        na_mma(z, next[p][0], next[p][1], one);
                        x[p][0] = z[0] * b0 - x[p][0] * f0;
                        x[p][1] = z[1] * b1 - x[p][1] * f1;
                        x[p][2] = z[2] * b0 - x[p][2] * f0;
                        x[p][3] = z[3] * b1 - x[p][3] * f1;
                    }
                    const float(&read)[4] = x[2 * ND_R + half];
                    o[half][0] = read[0] * f0;
                    o[half][1] = read[1] * f1;
                    o[half][2] = read[2] * f0;
                    o[half][3] = read[3] * f1;
                    // Three turns' sums and the read's, of eight steps of a kind.
                    // Each token's are taken times one of `by`.
                    const auto solve = [&](const float(&z)[4], const float(&by)[2],
                                           const unsigned* of, float(&r0)[4], float(&r1)[4],
                                           float(&r2)[4]) {
                        const unsigned a0 = nc_pack(z[0] * by[0], z[1] * by[1]);
                        const unsigned a1 = nc_pack(z[2] * by[0], z[3] * by[1]);
                        na_mma(r0, a0, a1, of[0]);
                        na_mma(r1, a0, a1, of[ND_R * 32]);
                        na_mma(r2, a0, a1, of[2 * ND_R * 32]);
                        na_mma(o[half], a0, a1, of[3 * ND_R * 32]);
                    };
                    if (half)
#pragma unroll
                        for (int k = 0; k < ND_R; ++k)
                            solve(y[k], {1.0f, 1.0f}, tri + (NC_TURNS * ND_R + k) * 32, x[1],
                                  x[3], x[5]);
#pragma unroll
                    for (int n = 0; n < ND_R; ++n) y[n][0] = y[n][1] = y[n][2] = y[n][3] = 0.0f;
#pragma unroll
                    for (int k = 0; k < ND_R; ++k) {
                        const float* rate = own + NC_RATE + k * NC_T + t;
                        solve(x[2 * k + half], {nc_size(rate[0]), nc_size(rate[1])},
                              tri + (half * 2 * NC_TURNS * ND_R + k) * 32, y[0], y[1], y[2]);
                    }
                    const float t0 = own[NC_TO + t] * out0 * out1;
                    const float t1 = own[NC_TO + t + 1] * out0 * out1;
#pragma unroll
                    for (int k = 0; k < ND_R; ++k) {
                        d[2 * k + half][0] = nc_pack(y[k][0] * t0, y[k][1] * t1);
                        d[2 * k + half][1] = nc_pack(y[k][2] * t0, y[k][3] * t1);
                    }
                }
                advance(c);
                my.times(left * in0 * out1);
                // Of two steps' words of two keys, both steps' halves of a lane's
                // key.
                const unsigned halves = g & 1 ? 0x7632 : 0x5410;
#pragma unroll
                for (int p = 0; p < 2 * ND_R; ++p)
#pragma unroll
                    for (int run = 0; run < 4; ++run) {
                        const uint4* row = in + (p * 4 + run) * 32;
                        const uint4 b0 = row[NC_SLOT(2 * j, g >> 1)],
                                    b1 = row[NC_SLOT(2 * j + 1, g >> 1)];
#pragma unroll
                        for (int m = 0; m < 4; ++m)
                            na_mma(s[4 * run + m], d[p][0], d[p][1],
                                   __byte_perm(NC_WORD(b0, m), NC_WORD(b1, m), halves));
                    }
                const float stays = left * my.held * out1, grows = NC_GROWS * own[NC_AFTER] * out1;
                my.held = sqrtf(stays * stays + grows * grows) * nc_power(-leaves);
                my.under = leaves;
                const float scale = out0 * (1.0f / sqrtf((float)ND_K));
#pragma unroll
                for (int half = 0; half < 2; ++half)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int t = NC_HALF * half + 2 * j + (i & 1);
                        if (t < tokens) to[t * apart + 8 * (i >> 1)] = o[half][i] * scale;
                    }
            } else {
                my.walk(in, next, to, apart, tokens);
                advance(c);
            }
        }
        // The chunk that was brought is there, and the one before is read.
        __syncthreads();
    }
    if (brings) return;
    my.times(nc_power(-my.under));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int run = i >> 2, m = (i >> 1) & 1, h = i & 1;
        st[8 * run + m + h * 2 * ND_K] =
            make_float4(s[4 * run + 2 * m][2 * h], s[4 * run + 2 * m][2 * h + 1],
                        s[4 * run + 2 * m + 1][2 * h], s[4 * run + 2 * m + 1][2 * h + 1]);
    }
}
