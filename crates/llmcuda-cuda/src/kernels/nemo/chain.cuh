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
//   X = V - F P            what the values are off by
//   D = X T                each half's corrections, and the first's in the
//                          second's X between them, 36
//   S = left S + (D to) K  96
//
// with binary16 operands. The state is added to in fp32, so that what is
// rounded is what is read of it and what is added, once each, and never what
// it holds.
//
// The rule is linear in a column's state and values together. So a warp takes
// both times one power of two, `by`, and what it leaves times the inverse, and
// no operand leaves binary16. It is known before the first chunk. A step takes
// a column's part along a key some of the way to a value and leaves the rest,
// so it adds no more than that value's square to the square of the column's
// norm; no decay is above one. Then with the most that a column can be at the
// start and the largest value of the pass, `top`, none is ever longer than
//
//   start + sqrt(steps) top,
//
// and no value, product, difference or correction is above that and `top`.
// The bound may be far off: what is 2^-28 of it still has all of its bits.
//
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
    // Eight keys of the state are a tile: of tile `4 r + m`, keys
    // `32 r + 8 i + 2 m` and the next, which a word of a turn's row has.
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
    float s[16][4], most = 0.0f, top = 0.0f;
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
            most = fmaxf(most, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
        }
        for (int c = lane; c < count; c += 32)
            top = fmaxf(top, *(const float*)(mine + (long long)c * NC_WORDS + NC_TOP));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, o));
            top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, o));
        }
    }
    // A column's norm is at most sqrt(ND_K) times its largest.
    const float steps = (float)(NC_T * ND_R) * count;
    const int under = nc_under(11.32f * most + (sqrtf(steps) + 1.0f) * top);
    const float by = nc_power(under), back = nc_power(-under);
    if (!brings) {
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) s[n][i] *= by;
        ask();
    }
    // Where a lane has the one entry of a diagonal that is its own to fill. By
    // that matrix a product is its operand in fp32.
    const unsigned diagonal = g >> 1 == j ? 1u << (16 * (g & 1)) : 0;
    const float scale = back * (1.0f / sqrtf((float)ND_K));
    __syncthreads();
    for (int c = 0; c < count; ++c) {
        if (brings) {
            if (c + 1 < count) bring(c + 1);
        } else {
            const uint4* in = staged[c & 1];
            const float* own = (const float*)in;
            unsigned one[2 * ND_R];
#pragma unroll
            for (int p = 0; p < 2 * ND_R; ++p)
                one[p] = muse_f2h(own[NC_BACK + p * 2 + (j >> 1)] * by) * diagonal;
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
                            na_mma(x[p], h[4 * run + m][0], h[4 * run + m][1], NC_WORD(b[p], m));
                }
            }
            const unsigned* tri = (const unsigned*)in + NC_TRI + lane;
            unsigned d[2 * ND_R][2];
            float o[2][4], y[ND_R][4];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int t = NC_HALF * half + 2 * j;
                const float f0 = own[NC_FROM + t], f1 = own[NC_FROM + t + 1];
#pragma unroll
                for (int k = 0; k < ND_R; ++k) {
                    const int p = 2 * k + half;
                    x[p][0] *= -f0;
                    x[p][1] *= -f1;
                    x[p][2] *= -f0;
                    x[p][3] *= -f1;
                    na_mma(x[p], next[p][0], next[p][1], one[p]);
                }
                const float(&read)[4] = x[2 * ND_R + half];
                o[half][0] = read[0] * f0;
                o[half][1] = read[1] * f1;
                o[half][2] = read[2] * f0;
                o[half][3] = read[3] * f1;
                // Three turns' sums and the read's, of eight steps of a kind.
                const auto solve = [&](const float(&z)[4], const unsigned* of, float(&r0)[4],
                                       float(&r1)[4], float(&r2)[4]) {
                    const unsigned a0 = nc_pack(z[0], z[1]), a1 = nc_pack(z[2], z[3]);
                    na_mma(r0, a0, a1, of[0]);
                    na_mma(r1, a0, a1, of[ND_R * 32]);
                    na_mma(r2, a0, a1, of[2 * ND_R * 32]);
                    na_mma(o[half], a0, a1, of[3 * ND_R * 32]);
                };
                if (half)
#pragma unroll
                    for (int k = 0; k < ND_R; ++k)
                        solve(y[k], tri + (NC_TURNS * ND_R + k) * 32, x[1], x[3], x[5]);
#pragma unroll
                for (int n = 0; n < ND_R; ++n) y[n][0] = y[n][1] = y[n][2] = y[n][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < ND_R; ++k)
                    solve(x[2 * k + half], tri + (half * 2 * NC_TURNS * ND_R + k) * 32, y[0], y[1],
                          y[2]);
                const float t0 = own[NC_TO + t], t1 = own[NC_TO + t + 1];
#pragma unroll
                for (int k = 0; k < ND_R; ++k) {
                    d[2 * k + half][0] = nc_pack(y[k][0] * t0, y[k][1] * t1);
                    d[2 * k + half][1] = nc_pack(y[k][2] * t0, y[k][3] * t1);
                }
            }
            // The next chunk's, or the last one's again: a branch here is
            // something to wait at.
            values += c + 1 < count ? NC_WORDS : 0;
            ask();
            const float left = own[NC_LEFT];
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int i = 0; i < 4; ++i) s[n][i] *= left;
            // Of two steps' words of two keys, both steps' halves of a lane's key.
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
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = c * NC_T + NC_HALF * half + 2 * j + (i & 1);
                    if (r < rows)
                        out[((long long)r * heads + head) * ND_V + column + 8 * (i >> 1)] =
                            o[half][i] * scale;
                }
        }
        // The chunk that was brought is there, and the one before is read.
        __syncthreads();
    }
    if (brings) return;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int run = i >> 2, m = (i >> 1) & 1, h = i & 1;
        st[8 * run + m + h * 2 * ND_K] = make_float4(
            s[4 * run + 2 * m][2 * h] * back, s[4 * run + 2 * m][2 * h + 1] * back,
            s[4 * run + 2 * m + 1][2 * h] * back, s[4 * run + 2 * m + 1][2 * h + 1] * back);
    }
}
