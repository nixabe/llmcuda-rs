// ---------------------------------------------------------------------------
// `qwen4exp`'s sparse read for a wide pass, a warp a query row.
//
// grid: (ceil(n_query / 16), q_heads / 8). block: 16 warps.
//
// ## Why
//
// `attn_flash_causal_mma` under `ATTN_QMASK` gives a warp one head of sixteen
// query rows, so the sixteen share each `mma`'s keys and a step is worked
// whole for a block one row of them chose. Past the indexer's budget a row
// reads 512 blocks and a tile of sixteen adjacent rows between them 1,800 to
// 2,100 (counted at 26,624 positions on the bench's prompt), so three of
// every four products were of a row with a key it does not read.
//
// `mma.m16n8k8` does not care what its eight columns are. Here they are the
// eight query heads of **one row** that share a KV head, and the sixteen rows
// of its A operand are sixteen keys: `S[key][head] = K[key] . Q[head]`. A
// warp is then one query row, and a warp whose row reads none of the staged
// keys does nothing for them. The block still stages each key once for all
// sixteen rows — a row loading its own 2,052 keys is 2 MB a row and the
// card's whole bandwidth — so what a tile's rows share is the traffic and
// what they no longer share is the arithmetic.
//
// A tile's list (`q4_block_list_rows`) orders its blocks by the first and
// last row that read them, so a window's four blocks are mostly the same
// rows' and the others skip it.
//
// ## Who stages
//
// The warps that skip a window. A warp that worked its window's sums and
// then staged its share of the next was 2 us at each, one after the other,
// while two warps in three waited at the barrier for it: with the
// arithmetic taken out a launch was 3.6 ms, with the loads taken out 3.6,
// and with both 6.9. So the stage is double: while the rows that read
// window `w` work it from one buffer, the rows that do not load window
// `w + 1` into the other, its keys dealt between them. Only where nearly
// every row reads a window — the open blocks at the end, or blocks the
// whole tile chose — do the working warps stage after their sums.
//
// ## Fragments
//
// `Q K^T`, D = A B with A = K (16 keys x 8 dims), B = Q^T (8 dims x 8 heads):
//
//   a0 = {K[g][2tig], K[g][2tig+1]}, a1 = the same of key g+8: one word each
//        of the staged key rows, as the cache packs them
//   b0 = {Q[head g][2tig], Q[head g][2tig+1]}: held in registers
//   c0,c1 = S[key g][head 2tig], S[key g][head 2tig+1]; c2,c3 = key g+8
//
// `P V`, transposed so the keys are contracted: O^T = V^T P^T with
// A = V^T (16 dims x 8 keys), B = P^T (8 keys x 8 heads):
//
//   a0 = {V[2tig][dim g], V[2tig+1][dim g]}, a1 = the same of dim g+8
//   b0 = {P[key 2tig][head g], P[key 2tig+1][head g]}
//   c0,c1 = O[dim g][head 2tig], O[dim g][head 2tig+1]; c2,c3 = dim g+8
//
// The scores leave `Q K^T` with a lane holding two heads of two keys and
// `P V` wants two keys of one head, so a warp's probabilities cross through
// 192 bytes of shared memory of its own. The softmax is per head over the
// sixteen keys: a lane's two registers and the seven other lanes with its
// `tig`.
//
// head_dim 256 and blocks of four keys only; the launcher checks.
#define Q4R_ROWS 16
#define Q4R_KEYS 16
#define Q4R_BLOCKS 4
#define Q4R_DIM 256
#define Q4R_QSTEPS (Q4R_DIM / 8)
#define Q4R_OTILES (Q4R_DIM / 16)
// A staged key row: its 128 words and four of padding, so a fragment read
// `g * stride + 4s + tig` covers the 32 banks (`causal_mma_body.cuh`).
#define Q4R_KSTRIDE (Q4R_DIM / 2 + 4)
// The staged values, `[key octet][tig][g]` rows of `[dim / 8]` words: the
// word of key pair `4j + tig` at dimension `d` is in row `32j + 8tig + d % 8`
// at `d / 8`. A warp stages one key as eight dimensions a lane, so a store
// is 32 consecutive words; a fragment read is a lane's own row, and the
// rows of a warp's 32 lanes are 32 consecutive. A word of padding a row
// keeps both off each other's banks.
#define Q4R_VSTRIDE 33
#define Q4R_VROWS 64
// A head's probabilities: eight key pairs in twelve words, a bank bijection
// for the lanes of a warp (`MMA_VSTRIDE`).
#define Q4R_PSTRIDE 12
// One of the two staged windows: its keys, its values, a word of its
// blocks' bits a row, its four blocks, and the rows that read any of them;
// to sixteen bytes, as a staged key is stored.
#define Q4R_STAGE_WORDS \
    (Q4R_KEYS * Q4R_KSTRIDE + Q4R_VROWS * Q4R_VSTRIDE + Q4R_ROWS + Q4R_BLOCKS + 4)
#define Q4R_NO_BLOCK 0x7fffffff
// Most keys of the next window a warp that skips this one stages.
#ifndef Q4R_SHARE
#define Q4R_SHARE 4
#endif

extern "C" {

// Block `b` of window `i`: the tile's listed blocks four at a time, then the
// blocks from its first row's open one on.
__device__ __forceinline__ int q4r_window_block(
    long long i, int b, const int* __restrict__ list, int listed, long long list_steps,
    int tail_block
) {
    if (i < list_steps) {
        long long at = Q4R_BLOCKS * i + b;
        return at < (long long)listed ? list[1 + at] : Q4R_NO_BLOCK;
    }
    return tail_block + (int)(Q4R_BLOCKS * (i - list_steps)) + b;
}

// One head's sixteen scores of a window into probabilities against the
// running maximum, in place; the rescale of what the head has summed.
__device__ __forceinline__ float q4r_softmax(
    float& a, float& b, bool live_a, bool live_b, float& maximum, float& normalizer
) {
    a = live_a ? a : neg_inf();
    b = live_b ? b : neg_inf();
    float window_max = fmaxf(a, b);
    window_max = fmaxf(window_max, __shfl_xor_sync(0xffffffff, window_max, 4));
    window_max = fmaxf(window_max, __shfl_xor_sync(0xffffffff, window_max, 8));
    window_max = fmaxf(window_max, __shfl_xor_sync(0xffffffff, window_max, 16));
    float next_max = fmaxf(maximum, window_max);
    float correction = maximum == neg_inf() ? 0.0f : exp2f(maximum - next_max);
    a = live_a ? exp2f(a - next_max) : 0.0f;
    b = live_b ? exp2f(b - next_max) : 0.0f;
    float sum = a + b;
    sum += __shfl_xor_sync(0xffffffff, sum, 4);
    sum += __shfl_xor_sync(0xffffffff, sum, 8);
    sum += __shfl_xor_sync(0xffffffff, sum, 16);
    normalizer = __fmaf_rn(normalizer, correction, sum);
    maximum = next_max;
    return correction;
}

__global__ void __launch_bounds__(32 * Q4R_ROWS, 1) q4_attn_rows(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    float* __restrict__ out,
    int q_heads,
    int kv_heads,
    const int* __restrict__ key_offset,
    float scale,
    int n_query,
    const unsigned* __restrict__ qmask,
    int mask_words,
    int list_stride
) {
    extern __shared__ float smem_f[];
    unsigned* stage_sh = (unsigned*)smem_f;                     // [2][STAGE_WORDS]
    unsigned* p_sh = stage_sh + 2 * Q4R_STAGE_WORDS;            // [ROWS][8][PSTRIDE]

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int g = lane >> 2;
    int tg = lane & 3;

    long long qi0 = (long long)blockIdx.x * Q4R_ROWS;
    long long row = qi0 + warp;
    bool row_live = row < (long long)n_query;
    int h0 = blockIdx.y * 8;
    int kvh = h0 / (q_heads / kv_heads);
    long long krow = (long long)kv_heads * Q4R_DIM;

    int qt_live = (int)((long long)n_query - qi0);
    if (qt_live > Q4R_ROWS) qt_live = Q4R_ROWS;
    long long first = (long long)(*key_offset) + qi0;
    long long n_visible = first + qt_live;
    // This row reads the blocks its bitmap names and, whole, the open block
    // it sits in.
    long long limit = first + warp;
    long long tail0 = ((limit + 1) >> 2) << 2;
    int tail_block = (int)((first + 1) >> 2);

    const int* list = (const int*)(qmask
        + ((long long)n_query + gridDim.x) * (long long)mask_words
        + (long long)blockIdx.x * (long long)list_stride);
    int listed = list[0];
    long long list_steps = (listed + Q4R_BLOCKS - 1) / Q4R_BLOCKS;
    long long tail_keys = n_visible - ((long long)tail_block << 2);
    long long windows = list_steps + (tail_keys + Q4R_KEYS - 1) / Q4R_KEYS;

    // This row's eight heads, the B operand of `Q K^T`, for the whole read.
    unsigned qb[Q4R_QSTEPS];
    {
        const float* qp = row_live
            ? q + (row * (long long)q_heads + h0 + g) * (long long)Q4R_DIM : 0;
        #pragma unroll
        for (int s = 0; s < Q4R_QSTEPS; ++s)
            qb[s] = qp ? pack_h2(qp[8 * s + 2 * tg], qp[8 * s + 2 * tg + 1]) : 0u;
    }
    float o[Q4R_OTILES][4];
    #pragma unroll
    for (int t = 0; t < Q4R_OTILES; ++t) {
        o[t][0] = 0.0f; o[t][1] = 0.0f; o[t][2] = 0.0f; o[t][3] = 0.0f;
    }
    float maximum0 = neg_inf(), maximum1 = neg_inf();
    float normalizer0 = 0.0f, normalizer1 = 0.0f;

    unsigned rows_mask = qt_live >= Q4R_ROWS ? 0xffffu : ((1u << qt_live) - 1u);
#define Q4R_BLOCK_OF(win, b) \
    q4r_window_block((win), (b), list, listed, list_steps, tail_block)
    // Key `slot` of window `win` into stage `to`, by one warp: sixteen bytes
    // of the key a lane, and of the value, whose eight dimensions go a
    // binary16 each to their rows. The warp that stages slot zero also
    // reads the window's blocks and each row's bits for them.
#define Q4R_STAGE(win, slot, to)                                               \
    do {                                                                       \
        long long pw = (win);                                                  \
        int ps = (slot);                                                       \
        unsigned* pk = stage_sh + (to) * Q4R_STAGE_WORDS;                      \
        unsigned* pv = pk + Q4R_KEYS * Q4R_KSTRIDE;                            \
        unsigned* pm = pv + Q4R_VROWS * Q4R_VSTRIDE;                           \
        int sb = Q4R_BLOCK_OF(pw, ps >> 2);                                    \
        long long skey = ((long long)sb << 2) + (ps & 3);                      \
        uint4 kq = make_uint4(0u, 0u, 0u, 0u), vq = make_uint4(0u, 0u, 0u, 0u); \
        if (sb != Q4R_NO_BLOCK && skey < n_visible) {                          \
            long long at = skey * krow + (long long)kvh * Q4R_DIM;             \
            kq = ((const uint4*)(k + at))[lane];                               \
            vq = ((const uint4*)(v + at))[lane];                               \
        }                                                                      \
        *(uint4*)(pk + ps * Q4R_KSTRIDE + 4 * lane) = kq;                      \
        unsigned short* vh = (unsigned short*)(pv                              \
            + ((ps >> 3) * 32 + ((ps >> 1) & 3) * 8) * Q4R_VSTRIDE + lane)     \
            + (ps & 1);                                                        \
        vh[0 * 2 * Q4R_VSTRIDE] = (unsigned short)vq.x;                        \
        vh[1 * 2 * Q4R_VSTRIDE] = (unsigned short)(vq.x >> 16);                \
        vh[2 * 2 * Q4R_VSTRIDE] = (unsigned short)vq.y;                        \
        vh[3 * 2 * Q4R_VSTRIDE] = (unsigned short)(vq.y >> 16);                \
        vh[4 * 2 * Q4R_VSTRIDE] = (unsigned short)vq.z;                        \
        vh[5 * 2 * Q4R_VSTRIDE] = (unsigned short)(vq.z >> 16);                \
        vh[6 * 2 * Q4R_VSTRIDE] = (unsigned short)vq.w;                        \
        vh[7 * 2 * Q4R_VSTRIDE] = (unsigned short)(vq.w >> 16);                \
        if (ps == 0) {                                                         \
            unsigned mreg = 0u;                                                \
            long long mr = qi0 + lane;                                         \
            const unsigned* mrow = qmask + mr * (long long)mask_words;         \
            _Pragma("unroll")                                                  \
            for (int b = 0; b < Q4R_BLOCKS; ++b) {                             \
                int mb = Q4R_BLOCK_OF(pw, b);                                  \
                if (lane < Q4R_ROWS && mr < (long long)n_query                 \
                    && mb != Q4R_NO_BLOCK && (mb >> 5) < mask_words)           \
                    mreg |= ((mrow[mb >> 5] >> (mb & 31)) & 1u) << b;          \
            }                                                                  \
            unsigned any = __ballot_sync(0xffffffff, mreg != 0u);              \
            if (lane < Q4R_ROWS) pm[lane] = mreg;                              \
            if (lane < Q4R_BLOCKS) ((int*)pm)[Q4R_ROWS + lane] = Q4R_BLOCK_OF(pw, lane); \
            if (lane == 0) pm[Q4R_ROWS + Q4R_BLOCKS] = any;                    \
        }                                                                      \
    } while (0)

    Q4R_STAGE(0LL, warp, 0);
    float scale2 = scale * ATTN_LOG2E;
    for (long long w = 0; w < windows; ++w) {
        __syncthreads();
        int cur = (int)(w & 1);
        const unsigned* k_sh = stage_sh + cur * Q4R_STAGE_WORDS;
        const unsigned* v_sh = k_sh + Q4R_KEYS * Q4R_KSTRIDE;
        const unsigned* m_sh = v_sh + Q4R_VROWS * Q4R_VSTRIDE;
        const int* w_sh = (const int*)(m_sh + Q4R_ROWS);
        // The rows that read this window: from the first open block on,
        // every row is asked.
        unsigned reading = (w < list_steps ? m_sh[Q4R_ROWS + Q4R_BLOCKS] : 0xffffu) & rows_mask;
        unsigned idle = ~reading & 0xffffu;
        bool reads = (reading >> warp) & 1u;
        bool more = w + 1 < windows;
        // The next window's keys are dealt between the warps that skip
        // this one, at most `Q4R_SHARE` each — a warp waits for each key it
        // loads before the next, and sixteen in a row are longer than the
        // sums beside them. What that leaves, the working warps take one
        // each after their sums.
        int skipping = __popc(idle);
        int dealt = Q4R_SHARE * skipping < Q4R_KEYS ? Q4R_SHARE * skipping : Q4R_KEYS;
        if (more && !reads) {
            for (int slot = __popc(idle & ((1u << warp) - 1u)); slot < dealt; slot += skipping)
                Q4R_STAGE(w + 1, slot, cur ^ 1);
        }
        if (reads) {
            // A row that reads none of the window's blocks leaves its sums
            // as they are: its probabilities would be zero and its rescale
            // one.
            unsigned mw = m_sh[warp];
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int s = 0; s < Q4R_QSTEPS; ++s) {
                unsigned a0 = k_sh[g * Q4R_KSTRIDE + 4 * s + tg];
                unsigned a1 = k_sh[(g + 8) * Q4R_KSTRIDE + 4 * s + tg];
                mma_m16n8k8(s0, s1, s2, s3, a0, a1, qb[s]);
            }
            s0 = __fmul_rn(s0, scale2); s1 = __fmul_rn(s1, scale2);
            s2 = __fmul_rn(s2, scale2); s3 = __fmul_rn(s3, scale2);

            int slot0 = g >> 2, slot8 = 2 + (g >> 2);
            int b0 = w_sh[slot0], b8 = w_sh[slot8];
            long long key0 = ((long long)b0 << 2) + (g & 3);
            long long key8 = ((long long)b8 << 2) + (g & 3);
            bool live0 = b0 != Q4R_NO_BLOCK && key0 <= limit
                && (((mw >> slot0) & 1u) || key0 >= tail0);
            bool live8 = b8 != Q4R_NO_BLOCK && key8 <= limit
                && (((mw >> slot8) & 1u) || key8 >= tail0);
            float c0 = q4r_softmax(s0, s2, live0, live8, maximum0, normalizer0);
            float c1 = q4r_softmax(s1, s3, live0, live8, maximum1, normalizer1);

            // A lane holds heads 2tig and 2tig+1 of keys g and g+8; `P V`
            // wants head g of keys 2tig and 2tig+1, twice. Through this
            // warp's own rows of shared memory, a binary16 a probability.
            unsigned* pw = p_sh + warp * 8 * Q4R_PSTRIDE;
            unsigned short* ph = (unsigned short*)pw;
            ph[(2 * tg) * 2 * Q4R_PSTRIDE + g] = f2h(s0);
            ph[(2 * tg) * 2 * Q4R_PSTRIDE + g + 8] = f2h(s2);
            ph[(2 * tg + 1) * 2 * Q4R_PSTRIDE + g] = f2h(s1);
            ph[(2 * tg + 1) * 2 * Q4R_PSTRIDE + g + 8] = f2h(s3);
            __syncwarp();
            unsigned pb0 = pw[g * Q4R_PSTRIDE + tg];
            unsigned pb1 = pw[g * Q4R_PSTRIDE + 4 + tg];
            __syncwarp();

            #pragma unroll
            for (int t = 0; t < Q4R_OTILES; ++t) {
                o[t][0] *= c0; o[t][1] *= c1; o[t][2] *= c0; o[t][3] *= c1;
            }
            const unsigned* v0 = v_sh + (tg * 8 + g) * Q4R_VSTRIDE;
            const unsigned* v1 = v0 + 32 * Q4R_VSTRIDE;
            #pragma unroll
            for (int t = 0; t < Q4R_OTILES; ++t) {
                mma_m16n8k8(o[t][0], o[t][1], o[t][2], o[t][3], v0[2 * t], v0[2 * t + 1], pb0);
                mma_m16n8k8(o[t][0], o[t][1], o[t][2], o[t][3], v1[2 * t], v1[2 * t + 1], pb1);
            }
        }
        if (more && reads) {
            int slot = dealt + __popc(reading & ((1u << warp) - 1u));
            if (slot < Q4R_KEYS) {
                Q4R_STAGE(w + 1, slot, cur ^ 1);
            }
        }
    }

    if (row_live) {
        float inv0 = 1.0f / normalizer0, inv1 = 1.0f / normalizer1;
        float* op0 = out + (row * (long long)q_heads + h0 + 2 * tg) * (long long)Q4R_DIM;
        float* op1 = op0 + Q4R_DIM;
        #pragma unroll
        for (int t = 0; t < Q4R_OTILES; ++t) {
            op0[16 * t + g] = o[t][0] * inv0;
            op1[16 * t + g] = o[t][1] * inv1;
            op0[16 * t + g + 8] = o[t][2] * inv0;
            op1[16 * t + g + 8] = o[t][3] * inv1;
        }
    }
}

}  // extern "C"
