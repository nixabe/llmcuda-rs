// A window layer over many consecutive rows of one sequence.
//
// Absorbed into the latent, a row's products with a key are 576 a head and
// with its value 512, and every row pays `k_b` and `v_b` besides. Neighbours
// read almost the same 512 keys: N rows no more than N + 511. So those are
// taken out of the latent instead, once a head, and a product is 256 long:
//
//   hy4_unfold  every key's 192 unturned elements and its value, a head;
//   hy4_band    the read, 128 rows of a head a block, and the output gate.
//
// Keys are counted from HY_BAND_KEYS before the first row and lie in tiles of
// eight. A tile's 32-element stretches are 512 bytes each, 16 a lane, in the
// order the products take them:
//
//   keys    `[head][tile][6][8 keys][4][8]`: stretch 2c + b, lane quarter t
//           has elements 64c + 16t + 8b to + 8;
//   ropes   `[tile][2][8][4][8]`, the same of the turned part, every head's;
//   values  `[head][tile][8][8][4][4][2]`: element 4g + m of keys 2t, 2t + 1.
#define HY_BAND_ROWS 128
#define HY_BAND_KEYS 512
#define HY_BAND_WARPS 8
// Trips of sixteen keys a block takes: 128 rows see 640 between them.
#define HY_BAND_TRIPS 40
#define HY_UNFOLD_KEYS 128
// Sixteen outputs a band: twelve of the keys' 192 elements, then the values'.
#define HY_UNFOLD_BANDS 28
// Pairs a staged row takes, four of them padding: eight rows' lanes then load
// from different banks.
#define HY_UNFOLD_ROW (HY_LATENT / 2 + 4)

struct HyUnfold {
    const signed char* k_quants;
    const unsigned short* k_scales;
    const signed char* v_quants;
    const unsigned short* v_scales;
    const int4* rows;
    const unsigned long long* slots;
    unsigned short* keys;
    unsigned short* values;
    unsigned short* ropes;
    // The sequence's first row in the pass and how many it brings; the key
    // tiles, and the positions its cache wraps at.
    int row0, count, tiles, ring;
};

__device__ __forceinline__ unsigned hy_word(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Sixteen elements, from `e` on, of the cache row at a key's place; zeros
// where the sequence has no such position.
template <bool Q8>
__device__ __forceinline__ void hy_unfold_row(
    const HyUnfold& a, const unsigned char* cache, int start, int key, int e, uint4& x, uint4& y
) {
    x = y = make_uint4(0u, 0u, 0u, 0u);
    const int p = start - HY_BAND_KEYS + key;
    if (p < 0 || p >= start + a.count) return;
    const int at = a.ring > 0 ? p % a.ring : p;
    if (Q8) {
        const unsigned char* base = cache + (long long)(at >> 2) * HY_Q8_POOL;
        const int member = at & 3;
        const uint4 q = *(const uint4*)(base + member * HY_KEY + e);
        const unsigned s = ((const unsigned short*)(base + HY_Q8_SCALES))[(e >> 5) * 4 + member];
        const unsigned u = s | (s << 16);
        hy_q8x4(q.x, u, x.x, x.y);
        hy_q8x4(q.y, u, x.z, x.w);
        hy_q8x4(q.z, u, y.x, y.y);
        hy_q8x4(q.w, u, y.z, y.w);
    } else {
        const uint4* row = (const uint4*)(cache + (long long)at * (HY_KEY * 2) + e * 2);
        x = row[0];
        y = row[1];
    }
}

// Thirty-two codes of a band and their scales, a thread's share of its 8,192.
// A band of the keys is sixteen columns of `k_b`, of which a thread has two
// rows; one of the values sixteen rows of `v_b`, half a one two threads'.
struct HyUnfoldBand {
    uint4 a, b;
    unsigned sa, sb;

    __device__ __forceinline__ void load(const HyUnfold& u, int h, int band) {
        const int tid = threadIdx.x;
        if (band < HY_NOPE / 16) {
            const signed char* q = u.k_quants + (long long)h * HY_LATENT * HY_NOPE + band * 16;
            const unsigned short* s =
                u.k_scales + (long long)h * HY_LATENT * (HY_NOPE / 32) + (band >> 1);
            a = *(const uint4*)(q + 2 * tid * HY_NOPE);
            b = *(const uint4*)(q + (2 * tid + 1) * HY_NOPE);
            sa = s[2 * tid * (HY_NOPE / 32)];
            sb = s[(2 * tid + 1) * (HY_NOPE / 32)];
        } else {
            const int row = (band - HY_NOPE / 16) * 16 + (tid >> 4), block = tid & 15;
            const uint4* q = (const uint4*)(u.v_quants + ((long long)h * HY_VALUE + row) * HY_LATENT +
                                            block * 32);
            a = q[0];
            b = q[1];
            sa = sb = u.v_scales[((long long)h * HY_VALUE + row) * (HY_LATENT / 32) + block];
        }
    }
    // In binary16, as the products take them, a quarter at a time: `to` is
    // `[16][256]` pairs of inputs and padding. Rows r and r + 8 of a band of the keys are
    // its elements 2r and 2r + 1, which the read has side by side.
    __device__ __forceinline__ void stage(
        unsigned (&to)[16][HY_UNFOLD_ROW], int band, int quarter
    ) const {
        const int tid = threadIdx.x, q = quarter;
        const unsigned u = sa | (sa << 16), v = sb | (sb << 16);
        unsigned x[2], y[2];
        if (band < HY_NOPE / 16) {
            hy_q8x4(hy_word(a, q), u, x[0], x[1]);
            hy_q8x4(hy_word(b, q), v, y[0], y[1]);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                to[2 * q + r][tid] = __byte_perm(x[r], y[r], 0x5410);
                to[2 * q + r + 8][tid] = __byte_perm(x[r], y[r], 0x7632);
            }
        } else {
            const uint4& c = q < 2 ? a : b;
            hy_q8x4(hy_word(c, 2 * (q & 1)), u, x[0], x[1]);
            hy_q8x4(hy_word(c, 2 * (q & 1) + 1), u, y[0], y[1]);
            ((uint4*)&to[tid >> 4][(tid & 15) * 16])[q] = make_uint4(x[0], x[1], y[0], y[1]);
        }
    }
};

// A warp holds sixteen keys' latents in registers. The matrices come by in
// bands of sixteen outputs, decoded once for the block's 128 keys: a band is
// multiplied while the next is decoded beside it and the one after that is
// on its way.
//
// grid: (ceil(tiles / 16), heads). block: 256 threads.
template <bool Q8>
__device__ __forceinline__ void hy4_unfold(const HyUnfold& a) {
    __shared__ __align__(16) unsigned stage[2][16][HY_UNFOLD_ROW];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, h = blockIdx.y;
    const int tile0 = blockIdx.x * (HY_UNFOLD_KEYS / 8) + 2 * warp;
    HyUnfoldBand next;
    next.load(a, h, 0);
    const int4 r = a.rows[a.row0];
    const unsigned char* cache = (const unsigned char*)a.slots[r.y * 3];
    // Elements 64c + 16t to + 16 of keys g of two tiles.
    uint4 keys[2][HY_LATENT / 64][2];
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int c = 0; c < HY_LATENT / 64; ++c)
            hy_unfold_row<Q8>(a, cache, r.x, (tile0 + n) * 8 + g, 64 * c + 16 * t, keys[n][c][0],
                              keys[n][c][1]);
    if (h == 0)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            if (tile0 + n >= a.tiles) continue;
            uint4 x, y;
            hy_unfold_row<Q8>(a, cache, r.x, (tile0 + n) * 8 + g, HY_LATENT + 16 * t, x, y);
            uint4* to = (uint4*)a.ropes + (tile0 + n) * 64 + lane;
            to[0] = x;
            to[32] = y;
        }
#pragma unroll
    for (int q = 0; q < 4; ++q) next.stage(stage[0], 0, q);
    next.load(a, h, 1);
    __syncthreads();
    for (int band = 0; band < HY_UNFOLD_BANDS; ++band) {
        const HyUnfoldBand now = next;
        if (band + 2 < HY_UNFOLD_BANDS) next.load(a, h, band + 2);
        // Two sums a tile, of half the inputs each, for more products that
        // wait for nothing; the next band is decoded between them.
        float part[2][2][4];
#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) part[n >> 1][n & 1][e] = 0.0f;
        const uint4* p = (const uint4*)&stage[band & 1][g][8 * t];
#pragma unroll
        for (int c = 0; c < HY_LATENT / 128; ++c) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                uint4 x[2], y[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    x[i] = p[8 * (c + 4 * i) + b];
                    y[i] = p[2 * HY_UNFOLD_ROW + 8 * (c + 4 * i) + b];
                }
#pragma unroll
                for (int s = 0; s < 4; ++s)
#pragma unroll
                    for (int i = 0; i < 2; ++i)
#pragma unroll
                        for (int n = 0; n < 2; ++n)
                            hy_mma(part[i][n], hy_word(x[i], s), hy_word(y[i], s),
                                   hy_word(keys[n][c + 4 * i][b], s));
            }
            if (band + 1 < HY_UNFOLD_BANDS) now.stage(stage[(band + 1) & 1], band + 1, c);
        }
        float d[2][4];
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) d[n][e] = part[0][n][e] + part[1][n][e];
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const long long tile = (long long)h * a.tiles + tile0 + n;
            if (tile0 + n >= a.tiles) continue;
            if (band < HY_NOPE / 16) {
                unsigned* o = (unsigned*)a.keys +
                              ((tile * 6 + 2 * (band >> 2) + (g >> 2)) * 32 + 8 * t + (band & 3)) * 4 +
                              (g & 3);
                o[0] = hy_pack(d[n][0], d[n][2]);
                o[16] = hy_pack(d[n][1], d[n][3]);
            } else {
                const int v = band - HY_NOPE / 16, e = 16 * (v & 1) + g;
                unsigned* o = (unsigned*)a.values + (tile * 8 + (v >> 1)) * 128 + 4 * t;
                o[(e >> 2) * 16 + (e & 3)] = hy_pack(d[n][0], d[n][1]);
                o[((e + 8) >> 2) * 16 + (e & 3)] = hy_pack(d[n][2], d[n][3]);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) hy4_unfold_half(HyUnfold a) {
    hy4_unfold<false>(a);
}
extern "C" __global__ void __launch_bounds__(256, 1) hy4_unfold_q8(HyUnfold a) {
    hy4_unfold<true>(a);
}

__device__ __forceinline__ float hy_exp2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

struct HyBandRead {
    const float* q;
    const float2* turns;
    const int4* rows;
    const unsigned short* keys;
    const unsigned short* values;
    const unsigned short* ropes;
    const float* sinks;
    const float* gate;
    float* out32;
    unsigned short* out16;
    int heads, row0, count, tiles;
};

// A trip's keys and values of two tiles, a warp's stretch of each, on their
// way to shared memory.
struct HyBandTrip {
    uint4 k[2], v[2];

    __device__ __forceinline__ void load(
        const uint4* keys, int key_step, const uint4* values, const int (&tile)[2]
    ) {
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            k[x] = keys[(long long)tile[x] * key_step];
            v[x] = values[(long long)tile[x] * 256];
        }
    }
};

// The two tiles of a trip, counted from a block's first. Of the first sixteen
// and those 64 tiles on a warp needs one or the other: they go by together,
// so that every warp has work on every trip.
//
// The order is by a tile's place in its head modulo 64, `turn` being half of
// the first one's: the blocks of a head, which run together, then have the
// same tiles at about the same time, and L2 has them once.
__device__ __forceinline__ void hy_band_tiles(int trip, int turn, int (&tile)[2]) {
    if (trip >= turn && trip < turn + 16) {
        tile[0] = trip - turn;
        tile[1] = tile[0] + 64;
    } else {
        tile[0] = 2 * (trip - turn) + (trip < turn ? 64 : -16);
        tile[1] = tile[0] + 1;
    }
}

// A block is 128 rows of a head, sixteen a warp, which holds their queries
// and their sums over all 256 elements in registers. The rows see 640 keys
// between them and each warp's 528; these go by once for all the warps,
// sixteen a trip, by way of shared memory: a trip is multiplied while the
// next lands beside it. Of the two warps a scheduler has, one is half a trip
// behind: it does the values of the last trip while the other scores, and so
// one has products while the other has a softmax.
//
// The weights are to a power of two of their score less a reference, which
// starts as the sink. It follows a row's largest score only when that is ten
// powers ahead: binary16 has room for that, and the sums are seldom scaled.
//
// grid: (ceil(count / 128), heads). block: 256 threads.
extern "C" __global__ void __launch_bounds__(HY_BAND_WARPS * 32, 1) hy4_band(HyBandRead a) {
    // By trip, tile and stretch: two trips' keys, and three trips' values.
    __shared__ uint4 k_stage[2][2][8][32], v_stage[3][2][8][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3, h = blockIdx.y;
    const int first = blockIdx.x * HY_BAND_ROWS;
    const long long tiles = (long long)h * a.tiles + first / 8;
    const uint4* keys = warp < 6
                            ? (const uint4*)a.keys + (tiles * 6 + warp) * 32 + lane
                            : (const uint4*)a.ropes + (first / 8 * 2 + warp - 6) * 32 + lane;
    const uint4* values = (const uint4*)a.values + (tiles * 8 + warp) * 32 + lane;
    const int key_step = warp < 6 ? 192 : 64;
    // The last tile there is: past it are none that a row sees.
    const int most = a.tiles - 1 - first / 8;
    const int turn = first / 16 & 31;
    const auto ask = [&](HyBandTrip& to, int trip) {
        int tile[2];
        hy_band_tiles(trip, turn, tile);
        tile[0] = min(tile[0], most);
        tile[1] = min(tile[1], most);
        to.load(keys, key_step, values, tile);
    };
    const auto land = [&](const HyBandTrip& from, int trip) {
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            k_stage[trip & 1][x][warp][lane] = from.k[x];
            v_stage[trip % 3][x][warp][lane] = from.v[x];
        }
    };
    HyBandTrip next;
    ask(next, 0);

    // Rows 8i + g of the warp's, in the operand's order.
    const float sink = a.sinks[h] * (1.0f / HY_SCALE);
    uint4 q[8][2];
    {
        float4 raw[2][8][2], turn[2][2][2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = a.row0 + min(first + 16 * warp + 8 * i + g, a.count - 1);
            const float* x = a.q + ((long long)r * a.heads + h) * HY_QUERY + 16 * t;
            const float* by = (const float*)(a.turns + (long long)r * 32) + 16 * t;
#pragma unroll
            for (int c = 0; c < 8; ++c)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    raw[i][c][j] = *(const float4*)(x + 64 * (c >> 1) + 8 * (c & 1) + 4 * j);
#pragma unroll
            for (int c = 0; c < 2; ++c)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    turn[i][c][j] = *(const float4*)(by + 8 * c + 4 * j);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                float4 x = raw[i][c][0], y = raw[i][c][1];
                if (c >= 6) {
                    const float4 u = turn[i][c - 6][0], v = turn[i][c - 6][1];
                    const float2 x0 = hy_turn(x.x, x.y, make_float2(u.x, u.y));
                    const float2 x1 = hy_turn(x.z, x.w, make_float2(u.z, u.w));
                    const float2 y0 = hy_turn(y.x, y.y, make_float2(v.x, v.y));
                    const float2 y1 = hy_turn(y.z, y.w, make_float2(v.z, v.w));
                    x = make_float4(x0.x, x0.y, x1.x, x1.y);
                    y = make_float4(y0.x, y0.y, y1.x, y1.y);
                }
                q[c][i] = make_uint4(hy_pack(x.x, x.y), hy_pack(x.z, x.w), hy_pack(y.x, y.y),
                                     hy_pack(y.z, y.w));
            }
    }
    land(next, 0);
    ask(next, 1);

    // Elements 32c + 8t + m and + 4 of rows g, and of 8 + g.
    float acc[8][4][4];
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[c][m][e] = 0.0f;
    // The reference and the sum of a row's weights, the sink's in it.
    float top[2] = {sink, sink}, total[2] = {1.0f, 1.0f};
    const float power = HY_SCALE * 1.4426950408889634f;
    const int none = HY_BAND_KEYS - a.rows[a.row0].x - first;
    __syncthreads();

    // The weights of a trip's tiles, and which the warp sees.
    unsigned p[2][2];
    bool one = false, other = false;
    const auto values_of = [&](int trip) {
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            if (!(x ? other : one)) continue;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint4 v = v_stage[trip % 3][x][c][lane];
#pragma unroll
                for (int m = 0; m < 4; ++m) hy_mma(acc[c][m], p[x][0], p[x][1], hy_word(v, m));
            }
        }
    };
    const bool behind = warp >= HY_BAND_WARPS / 2;
    for (int trip = 0; trip < HY_BAND_TRIPS; ++trip) {
        if (trip + 1 < HY_BAND_TRIPS) land(next, trip + 1);
        if (trip + 2 < HY_BAND_TRIPS) ask(next, trip + 2);
        if (behind && trip > 0) values_of(trip - 1);
        const uint4(*here)[8][32] = k_stage[trip & 1];
        int tile[2];
        hy_band_tiles(trip, turn, tile);
        // A warp sees tiles 2 warp to 2 warp + 65, and all but the first and
        // the last two whole.
        const auto sees = [&](int n) { return (unsigned)(n - 2 * warp) < 66u; };
        one = sees(tile[0]);
        other = sees(tile[1]);

        // Two sums a tile: the products of one would wait for each other.
        float part[2][2][4];
#pragma unroll
        for (int x = 0; x < 4; ++x)
#pragma unroll
            for (int e = 0; e < 4; ++e) part[x >> 1][x & 1][e] = 0.0f;
        const auto score = [&](bool here0, bool here1) {
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                uint4 k[2];
                if (here0) k[0] = here[0][c][lane];
                if (here1) k[1] = here[1][c][lane];
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    if (here0)
                        hy_mma(part[0][s & 1], hy_word(q[c][0], s), hy_word(q[c][1], s),
                               hy_word(k[0], s));
                    if (here1)
                        hy_mma(part[1][s & 1], hy_word(q[c][0], s), hy_word(q[c][1], s),
                               hy_word(k[1], s));
                }
            }
        };
        if (one && other) score(true, true);
        else if (one) score(true, false);
        else score(false, true);

        // Row r of the block sees keys r + 1 to r + 512, of those there are.
        float now[2] = {HY_LOWEST, HY_LOWEST}, d[2][4];
#pragma unroll
        for (int x = 0; x < 2; ++x) {
#pragma unroll
            for (int e = 0; e < 4; ++e) d[x][e] = part[x][0][e] + part[x][1][e];
            const int n = tile[x] - 2 * warp;
            if (n < 2 || n > 63 || 8 * tile[x] < none)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int c = 8 * tile[x] + 2 * t + (e & 1), r = 16 * warp + 8 * (e >> 1) + g;
                    if ((unsigned)(c - r - 1) >= HY_BAND_KEYS || c < none) d[x][e] = HY_LOWEST;
                }
#pragma unroll
            for (int e = 0; e < 4; ++e) now[e >> 1] = fmaxf(now[e >> 1], d[x][e]);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            now[i] = fmaxf(now[i], __shfl_xor_sync(0xffffffff, now[i], 1));
            now[i] = fmaxf(now[i], __shfl_xor_sync(0xffffffff, now[i], 2));
        }
        const float ahead = fmaxf(now[0] - top[0], now[1] - top[1]) * power;
        if (__any_sync(0xffffffff, ahead > 10.0f)) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float to = fmaxf(top[i], now[i]), by = hy_exp2((top[i] - to) * power);
                top[i] = to;
                total[i] *= by;
#pragma unroll
                for (int c = 0; c < 8; ++c)
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        acc[c][m][2 * i] *= by;
                        acc[c][m][2 * i + 1] *= by;
                    }
            }
        }
        // Added up as they are rounded: a row of few keys then keeps its mean.
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float less = -top[i] * power;
            float sum = 0.0f;
#pragma unroll
            for (int x = 0; x < 2; ++x) {
                p[x][i] = hy_pack(hy_exp2(__fmaf_rn(d[x][2 * i], power, less)),
                                  hy_exp2(__fmaf_rn(d[x][2 * i + 1], power, less)));
                sum += hy_h2f(p[x][i] & 0xffffu) + hy_h2f(p[x][i] >> 16);
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            total[i] += sum;
        }
        if (!behind) values_of(trip);
        __syncthreads();
    }
    if (behind) values_of(HY_BAND_TRIPS - 1);

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = first + 16 * warp + 8 * i + g;
        if (r >= a.count) continue;
        const float inv = 1.0f / total[i];
        const long long at = ((long long)(a.row0 + r) * a.heads + h) * HY_VALUE + 8 * t;
        float4 y[8][2];
#pragma unroll
        for (int c = 0; c < 8; ++c)
#pragma unroll
            for (int j = 0; j < 2; ++j)
                y[c][j] = make_float4(acc[c][0][2 * i + j] * inv, acc[c][1][2 * i + j] * inv,
                                      acc[c][2][2 * i + j] * inv, acc[c][3][2 * i + j] * inv);
        if (a.gate) {
            float4 gates[8][2];
#pragma unroll
            for (int c = 0; c < 8; ++c)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    gates[c][j] = *(const float4*)(a.gate + at + 32 * c + 4 * j);
#pragma unroll
            for (int c = 0; c < 8; ++c)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    y[c][j].x *= 1.0f / (1.0f + __expf(-gates[c][j].x));
                    y[c][j].y *= 1.0f / (1.0f + __expf(-gates[c][j].y));
                    y[c][j].z *= 1.0f / (1.0f + __expf(-gates[c][j].z));
                    y[c][j].w *= 1.0f / (1.0f + __expf(-gates[c][j].w));
                }
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float4 u = y[c][0], v = y[c][1];
            if (a.out32) {
                float4* o = (float4*)(a.out32 + at + 32 * c);
                o[0] = u;
                o[1] = v;
            }
            if (a.out16)
                *(uint4*)(a.out16 + at + 32 * c) = make_uint4(
                    hy_pack(u.x, u.y), hy_pack(u.z, u.w), hy_pack(v.x, v.y), hy_pack(v.z, v.w));
        }
    }
}
