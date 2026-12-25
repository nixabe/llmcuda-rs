// -------------------------------------------------------------------------
// A few tokens: an expert once for the rows that share it.
// -------------------------------------------------------------------------
//
// The tokens of a pass are a sequence's neighbours, and neighbours pick the
// same experts. A block here takes an expert for up to ML_SHARE of its
// pairs: it unpacks a record once and contracts it with a row after another.
// No launch finds the pairs and no table holds them: a block reads the ids
// of the whole pass, 256 at the most, along with its own, and if its pair is
// not the first of its group it is done. So the grid is one of pairs.
//
// What a row more costs is its activations, not its products: a warp each
// loading them cost more than all else of the row. So a block loads a
// row's once, a superblock ahead, into shared memory. A lane's sums are
// there too, which makes the rows one short loop however many they are.

// A superblock of the activations of ML_SHARE rows: the planes, the scales
// and the sums, as `MlActs` has them.
#define ML_ACT_BYTES (3 * 256 + (ML_SUMS ? 64 : 32))
struct MlStage { __align__(16) unsigned char x[2][ML_SHARE][ML_ACT_BYTES]; };

// Rows of an expert's matrix against the first `n` rows `row` of
// activations, a warp's from `r0` on: sixteen of `wa` and of `wb`, two
// matrices of one shape; or of 32 of `wa`, the last sixteen for `wb`'s.
// `sums[j]` is this warp's for row `j`, a lane's four as `ml_contract`
// returns them but for `ml_quarters`. `ready` is called once the first loads
// are out.
template<int FA, int FB, bool PAIR, int OUT, int KD, int THREADS, class Ready>
__device__ __forceinline__ void ml_contract_rows(
    const unsigned char* __restrict__ wa, const unsigned char* __restrict__ wb,
    int e, int r0, const MlActs& acts, const int row[ML_SHARE], int n,
    const unsigned char* book_a, const unsigned char* book_b, MlStage& stage,
    float4 (*sums)[32], Ready ready
) {
    constexpr int SBS = KD / 256;
    const int lane = threadIdx.x & 31, q = lane >> 3, r = r0 + (lane & 7);
    const unsigned char* ta = ml_tile<FA, OUT, KD>(wa, e, r);
    const unsigned char* tb = PAIR ? ml_tile<FB, OUT, KD>(wb, e, r) : ta;
    struct Weights { MlRec a[2], b[2]; } next;
    auto load = [&](Weights& w, int sb) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            ml_rec<FA>(ta, sb, q, (r & 31) + 8 * g, w.a[g]);
            ml_rec<FB>(tb, sb, q, (r & 31) + 8 * g + (PAIR ? 0 : 16), w.b[g]);
        }
    };
    // The activations sixteen bytes at a time, of which a thread has ROUNDS.
    constexpr int PIECES = ML_ACT_BYTES / 16, ROUNDS = (ML_SHARE * PIECES + THREADS - 1) / THREADS;
    const unsigned char* from[ROUNDS];
    int stride[ROUNDS], at[ROUNDS];
    #pragma unroll
    for (int i = 0; i < ROUNDS; ++i) {
        const int piece = threadIdx.x + i * THREADS, j = piece / PIECES, p = piece % PIECES;
        at[i] = piece < n * PIECES ? j * ML_ACT_BYTES + 16 * p : -1;
        int of = row[0];
        #pragma unroll
        for (int k = 1; k < ML_SHARE; ++k) if (j == k) of = row[k];
        stride[i] = p < 48 ? 256 : 32;
        from[i] = p < 48
            ? acts.q + ((long long)(p >> 4) * acts.rows + of) * KD + 16 * (p & 15)
            : (const unsigned char*)acts.d + ((long long)(p >= 50 ? acts.rows : 0) + of) * (KD / 8) + 16 * (p & 1);
    }
    struct Pieces { uint4 v[ROUNDS]; };
    auto fetch = [&](Pieces& x, int sb) {
        #pragma unroll
        for (int i = 0; i < ROUNDS; ++i)
            if (at[i] >= 0) x.v[i] = *(const uint4*)(from[i] + sb * stride[i]);
    };
    auto put = [&](const Pieces& x, int buffer) {
        #pragma unroll
        for (int i = 0; i < ROUNDS; ++i)
            if (at[i] >= 0) *(uint4*)(&stage.x[buffer][0][0] + at[i]) = x.v[i];
    };
    Pieces first;
    load(next, 0);
    fetch(first, 0);
    put(first, 0);
    for (int j = 0; j < n; ++j) sums[j][lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    ready();
    // For the activations, whether or not there was a codebook.
    __syncthreads();
    for (int sb = 0; sb < SBS; ++sb) {
        const bool last = sb + 1 == SBS;
        // The warp synchronizes behind its loads: left to itself ptxas puts
        // one right before what waits for it.
        Weights now = next;
        Pieces coming;
        if (!last) fetch(coming, sb + 1);
        __syncwarp();
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            ml_settle<FA>(now.a[g]);
            ml_settle<FB>(now.b[g]);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = 2 * q + i;
            MlUnit a[2], b[2];
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                ml_unpack<FA>(now.a[g], i, u, book_a, a[g]);
                ml_unpack<FB>(now.b[g], i, u, book_b, b[g]);
            }
            // Unpacked, a record's registers are free for the next.
            if (i == 1) {
                Weights then;
                if (!last) load(then, sb + 1);
                next = then;
                __syncwarp();
            }
            #pragma unroll 1
            for (int j = 0; j < n; ++j) {
                const unsigned char* const at = &stage.x[sb & 1][j][0];
                MlAct x;
                ml_load8(at + 32 * u, x.h);
                ml_load8(at + 256 + 32 * u, x.m);
                ml_load8(at + 512 + 32 * u, x.l);
                x.d = ((const float*)(at + 768))[u];
                x.sum = ML_SUMS ? ((const float*)(at + 800))[u] : 0.0f;
                float4 v = sums[j][lane];
                v.x = ml_add<FA>(a[0], x, v.x);
                v.y = ml_add<FA>(a[1], x, v.y);
                v.z = ml_add<FB>(b[0], x, v.z);
                v.w = ml_add<FB>(b[1], x, v.w);
                sums[j][lane] = v;
            }
        }
        if (!last) {
            put(coming, ~sb & 1);
            __syncthreads();
        }
    }
}

// The pairs that pair `pair`'s block takes, those of its expert among the
// first `pairs`, `G` a block in their order: `member[0 .. n]`. Its own is
// the first of them, or `n` is 0 and another's block has it. A pair without
// an expert is alone. A warp reads the ids for itself.
__device__ __forceinline__ int ml_members(const int* __restrict__ ids, int pairs, int pair, int& e, int member[ML_SHARE]) {
    // The pass's ids and the pair's own are one wait.
    constexpr int CHUNKS = (ML_NARROW * ML_TOPK + 31) / 32;
    const int lane = threadIdx.x & 31;
    int others[CHUNKS];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        others[c] = -1;
        if (32 * c + lane < pairs) others[c] = ids[32 * c + lane];
    }
    e = ids[pair];
    member[0] = pair;
    if (e < 0) return 1;
    int before = 0;
    #pragma unroll
    for (int i = 1; i < ML_SHARE; ++i) member[i] = -1;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        if (32 * c >= pairs) break;
        const unsigned found = __ballot_sync(0xffffffff, others[c] == e);
        // Those of the chunk up to this pair, itself with them.
        const int up_to = pair - 32 * c;
        const unsigned low = up_to < 0 ? 0u : up_to > 30 ? ~0u : (2u << up_to) - 1u;
        before += __popc(found & low);
        unsigned after = found & ~low;
        #pragma unroll
        for (int i = 1; i < ML_SHARE; ++i)
            if (member[i] < 0 && after != 0u) {
                member[i] = 32 * c + __ffs(after) - 1;
                after &= after - 1u;
            }
    }
    if ((before - 1) % ML_SHARE != 0) return 0;
    int n = 1;
    #pragma unroll
    for (int i = 1; i < ML_SHARE; ++i) n += member[i] >= 0;
    return n;
}

// Gate, up and the activation of the pairs of one group, as
// `ml_ffn_narrow_impl` of one.
//
// grid: (ML_FF / ML_SF_ROWS, pairs), a warp sixteen rows, or 32 without a
// gate.
template<int FG, int FU>
__device__ __forceinline__ void ml_ffn_shared_impl(
    const unsigned char* __restrict__ gate, const unsigned char* __restrict__ up,
    const int* __restrict__ ids, int pairs, const unsigned char* __restrict__ xq,
    const float* __restrict__ xd, int xrows, const unsigned char* __restrict__ cb,
    unsigned char* __restrict__ iq, float* __restrict__ id, int irows
) {
    constexpr int ROWS = ML_GATED ? 16 : 32, WARPS = ML_SF_ROWS / ROWS, BLOCKS = ML_SF_ROWS / 32;
    __shared__ MlStage stage;
    __shared__ float4 sums[WARPS][ML_SHARE][32];
    __shared__ float y[ML_SHARE][ML_SF_ROWS];
    __shared__ __align__(16) unsigned char book[ml_shared_book(FU, FG, true)];
    MlBooks<FU, FG, 32 * WARPS> books;
    books.load(cb);
    int e, pair[ML_SHARE], row[ML_SHARE];
    const int n = ml_members(ids, pairs, blockIdx.y, e, pair);
    if (n == 0 || e < 0) return;
    #pragma unroll
    for (int j = 0; j < ML_SHARE; ++j) row[j] = pair[j] / ML_TOPK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r0 = blockIdx.x * ML_SF_ROWS;
    ml_contract_rows<FU, FG, ML_GATED, ML_FF, ML_K, 32 * WARPS>(
        up, gate, e, r0 + warp * ROWS, {xq, xd, xrows}, row, n, book, books.second(book), stage,
        sums[warp], [&] { books.store(book); });
    #pragma unroll 1
    for (int j = 0; j < n; ++j) {
        const float4 v = ml_quarters(sums[warp][j][lane]);
        if (lane >= 8) continue;
        float* const to = &y[j][warp * ROWS + lane];
#if ML_GATED
        to[0] = ml_activate(v.z, v.x);
        to[8] = ml_activate(v.w, v.y);
#else
        to[0] = ml_activate(0.0f, v.x);
        to[8] = ml_activate(0.0f, v.y);
        to[16] = ml_activate(0.0f, v.z);
        to[24] = ml_activate(0.0f, v.w);
#endif
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < ML_SHARE; ++j) {
        // A pair's blocks of 32 to as many warps, and the next pair's to those
        // after them.
        const int b = warp - (j * BLOCKS) % WARPS;
        if (j < n && b >= 0 && b < BLOCKS)
            ml_store32<ML_FF>(y[j][b * 32 + lane], iq, id, irows, pair[j], r0 / 32 + b);
    }
}

// The down projection of the pairs of one group, weighted, a row of
// `partial` a pair, which `ml_sum` adds up: a block would wait for its count
// with everything it holds.
//
// grid: (ML_OUT / ML_SD_ROWS, pairs), a warp 32 rows.
template<int F>
__device__ __forceinline__ void ml_down_shared_impl(
    const unsigned char* __restrict__ down, const int* __restrict__ ids, int pairs,
    const float* __restrict__ weights, const unsigned char* __restrict__ iq,
    const float* __restrict__ id, int irows, const unsigned char* __restrict__ cb,
    float* __restrict__ partial
) {
    __shared__ MlStage stage;
    __shared__ float4 sums[ML_SD_ROWS / 32][ML_SHARE][32];
    __shared__ __align__(16) unsigned char book[ml_shared_book(F, F, true)];
    MlBooks<F, F, ML_SD_ROWS> books;
    books.load(cb);
    int e, pair[ML_SHARE];
    const int n = ml_members(ids, pairs, blockIdx.y, e, pair);
    if (n == 0 || e < 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * ML_SD_ROWS + 32 * warp;
    ml_contract_rows<F, F, false, ML_OUT, ML_FF, ML_SD_ROWS>(
        down, down, e, r0, {iq, id, irows}, pair, n, book, book, stage, sums[warp], [&] { books.store(book); });
    #pragma unroll 1
    for (int j = 0; j < n; ++j) {
        const float4 v = ml_quarters(sums[warp][j][lane]);
        if (lane >= 8) continue;
        const float wt = weights[pair[j]];
        float* const to = partial + ((long long)pair[j] * ML_OUT + r0 + lane);
        to[0] = wt * v.x; to[8] = wt * v.y; to[16] = wt * v.z; to[24] = wt * v.w;
    }
}

#define ML_FFN_SHARED(NAME, FG, FU) \
    extern "C" __global__ void __launch_bounds__(ML_SF_ROWS * (ML_GATED ? 2 : 1), ML_SF_FIT) NAME( \
        const unsigned char* __restrict__ gate, const unsigned char* __restrict__ up, \
        const int* __restrict__ ids, int pairs, const unsigned char* __restrict__ xq, \
        const float* __restrict__ xd, int xrows, const unsigned char* __restrict__ cb, \
        unsigned char* __restrict__ iq, float* __restrict__ id, int irows \
    ) { ml_ffn_shared_impl<FG, FU>(gate, up, ids, pairs, xq, xd, xrows, cb, iq, id, irows); }

#define ML_DOWN_SHARED(NAME, F) \
    extern "C" __global__ void __launch_bounds__(ML_SD_ROWS, ML_SD_FIT) NAME( \
        const unsigned char* __restrict__ down, const int* __restrict__ ids, int pairs, \
        const float* __restrict__ weights, const unsigned char* __restrict__ iq, \
        const float* __restrict__ id, int irows, const unsigned char* __restrict__ cb, \
        float* __restrict__ partial \
    ) { ml_down_shared_impl<F>(down, ids, pairs, weights, iq, id, irows, cb, partial); }
