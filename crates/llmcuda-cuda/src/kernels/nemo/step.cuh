// The streams' step of a narrow pass (`nemo_step`), a row over several blocks
// and not on one shader module of the card's many; and between two cards that
// work on the pass, what of a step is the other's.
//
// A row's scale is a sum over all of it. Each of its NEMO_WARPS warps reduces
// its own values, as in one block, and leaves its sum where the row's other
// blocks take it: a tagged word (`comm/words.cuh`), so there is no barrier
// between blocks to build and none to reset. The order is one block's, and so
// are the bits.
#define NX_WARPS 4  // of a block
#define NX_THREADS (NX_WARPS * 32)
#define NX_SPINS (1u << 24)  // some seconds: a block of the row never ran

// The word that a warp of this launch left at `at`.
__device__ __forceinline__ float nemo_met(const volatile u64* at, u32 turn) {
    for (u32 i = 0; i < NX_SPINS; ++i) {
        const u64 word = *at;
        if ((u32)(word >> 32) == turn) return __uint_as_float((u32)word);
    }
    return __int_as_float(0x7fc00000);
}

// The sums over a row of `v[0]` and, of `N`, `v[1]`, by way of `meet`
// `[2][NEMO_WARPS]`.
__device__ __forceinline__ void nemo_row_sums(float (&v)[2], int N, int piece, volatile u64* meet,
                                              u32 turn, float (*scratch)[32]) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v[0] += __shfl_xor_sync(0xffffffff, v[0], o);
        v[1] += __shfl_xor_sync(0xffffffff, v[1], o);
    }
    if (lane < N)
        meet[lane * NEMO_WARPS + piece * NX_WARPS + warp] =
            (u64)turn << 32 | __float_as_uint(lane ? v[1] : v[0]);
    if (warp < N) scratch[warp][lane] = nemo_met(meet + warp * NEMO_WARPS + lane, turn);
    __syncthreads();
    v[0] = v[1] = 0.0f;
#pragma unroll
    for (int w = 0; w < NEMO_WARPS; ++w) v[0] += scratch[0][w];
    if (N < 2) return;
#pragma unroll
    for (int w = 0; w < NEMO_WARPS; ++w) v[1] += scratch[1][w];
}

// What of a step is between two cards.
struct NemoBetween {
    WireIn take;    // `u`, or what there is to add to it
    WireOut part;   // `u`, for the other to add
    WireOut leave;  // the first reader's rows
};

// A block's output `[rows][n]`: at `at`, or, with a `turn`, the words that the
// product which makes it leaves there meanwhile.
struct NemoMade {
    const void* at;
    u32 turn;
    // Values `e`, `e + NEMO_THREADS` and so on of the row at `base`.
    __device__ __forceinline__ void read(long long base, int e, int n, float (&o)[NEMO_PER]) const {
        if (!turn) {
#pragma unroll
            for (int i = 0; i < NEMO_PER; ++i)
                o[i] = at && e + i * NEMO_THREADS < n
                           ? ((const float*)at)[base + e + i * NEMO_THREADS]
                           : 0.0f;
            return;
        }
        const volatile u64* words = (const volatile u64*)at + base + e;
        u64 got[NEMO_PER];
#pragma unroll
        for (int i = 0; i < NEMO_PER; ++i)
            got[i] = e + i * NEMO_THREADS < n ? words[i * NEMO_THREADS] : (u64)turn << 32;
#pragma unroll
        for (int i = 0; i < NEMO_PER; ++i)
            o[i] = (u32)(got[i] >> 32) == turn ? __uint_as_float((u32)got[i])
                                               : nemo_met(words + i * NEMO_THREADS, turn);
    }
};

// Values `e`, `e + NEMO_THREADS` and so on of the block's output: `u`'s, the
// other card's, or the sum of both, which either card takes in its own order
// and to the same bits.
__device__ __forceinline__ bool nemo_block_output(const NemoMade& u, long long base, int e, int n,
                                                  const NemoBetween& of, float (&o)[NEMO_PER]) {
    u.read(base, e, n, o);
    if (of.part.turn) {
#pragma unroll
        for (int i = 0; i < NEMO_PER; ++i)
            if (e + i * NEMO_THREADS < n)
                wire_put(of.part, base + e + i * NEMO_THREADS, __float_as_uint(o[i]));
    }
    if (!of.take.turn) return true;
    u32 sent[NEMO_PER];
    if (!wire_get(of.take, base + e, NEMO_THREADS, base + n, sent)) return false;
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        if (e + i * NEMO_THREADS >= n) break;
        const float v = __uint_as_float(sent[i]);
        o[i] = u.at ? o[i] + v : v;
    }
    return true;
}

// A block's `piece` of `row` of `nemo_step`. `meet` is `[rows][2][NEMO_WARPS]`,
// and `turn` the launch's alone.
__device__ __forceinline__ void nemo_step_piece(
    int piece, long long row, float* __restrict__ h, const NemoMade& u, const NemoMade& u2,
    const NemoWrite& wr, const NemoRead& r0, const NemoRead& r1, int n, float eps,
    volatile u64* meet, u32 turn, const NemoBetween& between, float (*scratch)[32]) {
    const long long base = row * n;
    const int first = piece * NX_THREADS + threadIdx.x;
    const bool writes = u.at || between.take.turn;
    float* hr = h + 3 * base;
    float a[NEMO_PER], b[NEMO_PER], o[NEMO_PER], o2[NEMO_PER], sum[2] = {0.0f, 0.0f};
    // All that is there already is asked for before the output is waited for:
    // the product that makes it, the other card's part, or both.
    float was[NEMO_PER][3], w0[NEMO_PER], w1[NEMO_PER];
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        const int e = first + i * NEMO_THREADS;
#pragma unroll
        for (int k = 0; k < 3; ++k) was[i][k] = e < n ? hr[k * n + e] : 0.0f;
        w0[i] = r0.norm && e < n ? r0.norm[e] : 0.0f;
        w1[i] = r1.norm && e < n ? r1.norm[e] : 0.0f;
    }
    if (!u2.turn) u2.read(base, first, n, o2);
    if (writes && !nemo_block_output(u, base, first, n, between, o)) return;
    if (u2.turn) u2.read(base, first, n, o2);
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        const int e = first + i * NEMO_THREADS;
        a[i] = b[i] = 0.0f;
        if (e >= n) continue;
        float s[3] = {was[i][0], was[i][1], was[i][2]};
        if (writes) {
            float v = o[i];
            if (u2.at) v += o2[i];
            const float t0 = s[0], t1 = s[1], t2 = s[2];
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                s[k] = wr.mix[3 * k] * t0 + wr.mix[3 * k + 1] * t1 + wr.mix[3 * k + 2] * t2 +
                       wr.w[k] * v;
                hr[k * n + e] = s[k];
            }
        }
        a[i] = r0.w[0] * s[0] + r0.w[1] * s[1] + r0.w[2] * s[2];
        b[i] = r1.w[0] * s[0] + r1.w[1] * s[1] + r1.w[2] * s[2];
        sum[0] += a[i] * a[i];
        sum[1] += b[i] * b[i];
    }
    const int reads = r1.norm ? 2 : r0.norm ? 1 : 0;
    if (!reads) return;
    nemo_row_sums(sum, reads, piece, meet + row * 2 * NEMO_WARPS, turn, scratch);
    if (r0.norm) {
        const float scale = rsqrtf(sum[0] / (float)n + eps);
#pragma unroll
        for (int i = 0; i < NEMO_PER; ++i) {
            const int e = first + i * NEMO_THREADS;
            if (e >= n) continue;
            const float y = (a[i] * scale) * w0[i];
            if (between.leave.turn) wire_put(between.leave, base + e, __float_as_uint(y));
            r0.put(base + e, y);
        }
    }
    if (r1.norm) {
        const float scale = rsqrtf(sum[1] / (float)n + eps);
#pragma unroll
        for (int i = 0; i < NEMO_PER; ++i) {
            const int e = first + i * NEMO_THREADS;
            if (e < n) r1.put(base + e, (b[i] * scale) * w1[i]);
        }
    }
}

// `nemo_step` of a few rows. grid: (NEMO_WARPS / NX_WARPS, rows).
extern "C" __global__ void __launch_bounds__(NX_THREADS) nemo_step_narrow(
    float* __restrict__ h, const float* __restrict__ u, const float* __restrict__ u2,
    const NemoWrite wr, const NemoRead r0, const NemoRead r1, int n, float eps,
    volatile u64* meet, u32 turn, const NemoBetween between) {
    __shared__ float scratch[2][32];
    nemo_step_piece(blockIdx.x, blockIdx.y, h, {u, 0}, {u2, 0}, wr, r0, r1, n, eps, meet, turn,
                    between, scratch);
}

// `nemo_norm` of the sum of `x` and what the other card has. A block a row.
extern "C" __global__ void __launch_bounds__(NEMO_THREADS) nemo_norm_sum(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ o32,
    MUSE_Q22_PARAMS, int n, float eps, const NemoBetween between) {
    __shared__ float scratch[NEMO_WARPS];
    const long long base = (long long)blockIdx.x * n;
    float v[NEMO_PER], weight[NEMO_PER], sq = 0.0f;
    // Asked for before the other card's part is waited for.
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        const int e = threadIdx.x + i * NEMO_THREADS;
        weight[i] = e < n ? w[e] : 0.0f;
    }
    if (!nemo_block_output({x, 0}, base, threadIdx.x, n, between, v)) return;
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) sq += v[i] * v[i];
    const float scale = rsqrtf(nemo_block_sum(sq, scratch) / (float)n + eps);
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        const int e = threadIdx.x + i * NEMO_THREADS;
        if (e >= n) continue;
        const float y = (v[i] * scale) * weight[i];
        o32[base + e] = y;
        MUSE_Q22_PUT(base + e, y);
    }
}
