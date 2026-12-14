// ---------------------------------------------------------------------------
// The same attention on the tensor cores.
//
// grid: (n_query / MMA_QT, q_heads). block: 8 warps.
//
// ## Why
//
// Attention is two GEMMs, `Q K^T` and `P V`, and this part does fp32 GEMM at
// 16.3 TFLOP/s and fp16-in/fp32-out GEMM at about 65. llama.cpp reaches ~25
// TFLOP/s on the same prompt, which no fp32 kernel can; `fattn.cu:461`
// confirms it takes `fattn-mma-f16.cuh` here.
//
// `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` takes fp16 operands and
// accumulates in **fp32**, so the rounding is confined to the inputs. Packed
// `half2` arithmetic would accumulate a 256-term dot product in fp16 and
// breach the tolerance the differential tests are gated at.
//
// ## Fragment layouts
//
// For `m16n8k8` with `groupID = lane >> 2` and `tig = lane & 3`:
//
//   A (16x8, row major, 2 regs): a0 = {A[g][2tig], A[g][2tig+1]},
//                                a1 = {A[g+8][2tig], A[g+8][2tig+1]}
//   B (8x8, col major, 1 reg):   b0 = {B[2tig][g], B[2tig+1][g]}
//   C/D (16x8, f32, 4 regs):     c0,c1 = D[g][2tig], D[g][2tig+1]
//                                c2,c3 = D[g+8][2tig], D[g+8][2tig+1]
//
// D's layout is exactly A's, so the scores fall out of `Q K^T` and into `P V`
// as the A operand with no transpose: the n index of the first becomes the k
// index of the second.
//
// ## Shape
//
// One block carries 16 query rows for eight query heads sharing a KV head.
// One warp owns each head's entire output dimension and both rows of each
// lane's MMA fragment. At head_dim 256 its Q fragments use 64 registers and
// its output accumulator 128. The K/V tile covers eight keys; widening it
// grows the prefetch registers beside those accumulators. Fragment-local
// softmax requires one warp per head and one key octet, asserted below.
//
// ## Shared strides
//
// Every fragment read is one 32-bit word, padded so the 32 lanes of a warp hit
// 32 distinct banks. `k_sh` is indexed `row * STRIDE + 4*step + tig` with
// `row` carrying `g`: stride `hd2 + 4` makes the bank `(4g + tig) mod 32`, a
// bijection on `g<8, tig<4`. `v_sh` is indexed `dim * VSTRIDE + 4*oct + tig`
// with `dim` carrying `g`: bank `(VSTRIDE*g + tig) mod 32`, a bijection
// whenever `gcd(VSTRIDE, 32)` is 4; see `MMA_VSTRIDE`.
#define MMA_QT 16
#define MMA_HPB 8
#define MMA_WPH (8 / MMA_HPB)
// Key octets each `Q K^T` warp sweeps per staged tile. One is the measured
// optimum: the cross-tile prefetch arrays (`kreg`, `vlo`, `vhi`) scale with
// the tile, stay live across the whole compute phase, and at head_dim 256 sit
// against `o` and `qa` at the register ceiling. Widening spills them to local
// memory -- 4 octets measured −30% (32K prefill 2,109 vs 2,799), 2 octets
// −13% (2,424), both rejected.
#define MMA_KOCT 1
#define MMA_KT (8 * MMA_WPH * MMA_KOCT)
#define MMA_MAXT (256 / (8 * MMA_WPH))
// `Q K^T` steps at the largest head dimension the dispatch admits. The Q
// fragments stay in registers across the whole key loop, so every index into
// them must fold at compile time -- a runtime index puts the array in local
// memory.
#define MMA_QSTEPS 32
// Padding for `v_sh`, whose fragment read is `dim * VSTRIDE + 4*oct + tig`
// with `dim` carrying `g`: a bank bijection exactly when
// `gcd(VSTRIDE, 32) == 4`. This is the smallest such stride that holds
// `MMA_KT/2` words: 4, 12, 20 for key tiles of 8, 16, 32. The obvious
// `MMA_KT/2 + 4` gives 8 at a key tile of 8 -- four banks over eight groups,
// a two-way conflict on every value fragment.
#define MMA_VSTRIDE (4 + 8 * (((MMA_KT / 2) - 4 + 7) / 8))
// Value-staging loads issued before the first store. See the staging loop.
#define MMA_VB 2
// Value prefetch batches per thread and column. The key prefetch count and
// the columns a thread stages depend on the block's width, so the kernel body
// derives them from its template arguments. All are compile-time bounds or
// the arrays spill to local memory.
#define MMA_VREG ((MMA_KT / 2) / MMA_VB)

// Fragment ownership below requires one warp per head and one key octet.
// Widening either changes which lanes own a complete softmax row.
static_assert(MMA_WPH == 1 && MMA_KOCT == 1, "fragment softmax ownership");

__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    unsigned r;
    asm("{ .reg .f16 a, b;\n"
        "  cvt.rn.f16.f32 a, %1;\n"
        "  cvt.rn.f16.f32 b, %2;\n"
        "  mov.b32 %0, {a, b}; }\n"
        : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void mma_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

// Each lane holds the even/odd key pair of one row in an MMA fragment.
// Preserve the former eight-lane XOR(4,2,1) sum at its writer (lane zero):
// first reduce the even and odd subsequences, then add them, and broadcast
// the quad leader's result. Other lanes' butterflies have different rounding.
__device__ __forceinline__ float mma_softmax_pair(
    float& even, float& odd, bool live_even, bool live_odd,
    float& maximum, float& normalizer
) {
    even = live_even ? even : neg_inf();
    odd = live_odd ? odd : neg_inf();
    float tile_max = fmaxf(even, odd);
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 2));
    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 1));
    float next_max = fmaxf(maximum, tile_max);
    float correction = maximum == neg_inf() ? 0.0f : exp2f(maximum - next_max);
    even = live_even ? exp2f(even - next_max) : 0.0f;
    odd = live_odd ? exp2f(odd - next_max) : 0.0f;
    float se = even, so = odd;
    se += __shfl_xor_sync(0xffffffff, se, 2);
    so += __shfl_xor_sync(0xffffffff, so, 2);
    se += __shfl_xor_sync(0xffffffff, se, 1);
    so += __shfl_xor_sync(0xffffffff, so, 1);
    float sum = __shfl_sync(0xffffffff, se + so, 0, 4);
    // Match the old shared-state update even if code motion would separate
    // the multiply and add across the following MMA control flow.
    normalizer = __fmaf_rn(normalizer, correction, sum);
    maximum = next_max;
    return correction;
}

} // extern C
// `ATTN_QMASK`: a second compilation of this source in which the tensor-core
// prefill kernel takes, beside its causal bound, a bitmap of the key blocks
// each query row may read (`qwen4exp`'s sparse attention; see
// `kernels::qwen4_attn`). Undefined, every hunk it guards is absent.
#ifdef ATTN_QMASK
#define ATTN_QMASK_PARAMS , const unsigned* __restrict__ qmask, int mask_words, int mask_shift, int mask_skip, int list_stride
#define ATTN_QMASK_ARGS , qmask, mask_words, mask_shift, mask_skip, list_stride
// A key no row reads: past any cache.
#define MMA_NO_KEY (1LL << 40)
// The first key tile at or after `j` that some row of the query tile reads:
// one whose blocks the tile's union bitmap `u` names, or the tile `tail`
// begins, from which every key is in some row's open block. Past `tail`
// nothing is skipped.
//
// A tile no row reads contributes nothing — its probabilities are zero, its
// rescale is one — so stepping over it leaves every sum as it was.
__device__ __forceinline__ long long mma_next_live(
    long long j, long long tail, const unsigned* __restrict__ u, int shift
) {
    if (j >= tail) return j;
    while (j < tail) {
        long long mb = j >> shift;
        unsigned w = u[mb >> 5] >> (mb & 31);
        if (w) {
            long long hit = (((mb + __ffs((int)w) - 1) << shift) / MMA_KT) * MMA_KT;
            return hit < tail ? hit : tail;
        }
        j = ((mb | 31) + 1) << shift;
    }
    return tail;
}
// Step `i` of a query tile that walks its list (`mask_skip` 2): the first
// keys of the two blocks it reads. A tile's list is the blocks before
// `tail` that some row of it reads, ascending, behind their count; the
// steps take them two at a time, and after them the key tiles from `tail`
// on, as the scan takes those. Half a key tile is a block.
//
// A scan steps over a key tile no row reads, but reads one whole for a
// single block of it. Two blocks a step whichever tiles they lie in is as
// many steps as the tile has blocks to read, halved.
__device__ __forceinline__ void mma_list_step(
    long long i, const int* __restrict__ list, long long tail, int shift,
    long long* a, long long* b
) {
    long long n = list[0];
    long long steps = (n + 1) >> 1;
    if (i < steps) {
        *a = (long long)list[1 + 2 * i] << shift;
        *b = 2 * i + 1 < n ? (long long)list[2 + 2 * i] << shift : MMA_NO_KEY;
    } else {
        *a = tail + (i - steps) * MMA_KT;
        *b = *a + (MMA_KT >> 1);
    }
}
#else
#define ATTN_QMASK_PARAMS
#define ATTN_QMASK_ARGS
#endif
template<bool COMP,int HPB,int MAXT>
__device__ void attn_flash_causal_mma_body(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    float* __restrict__ out,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* __restrict__ key_offset,
    float scale,
    int n_query
    ATTN_QMASK_PARAMS
) {
    // Declared `float` to match every other kernel in this module -- an extern
    // shared array has one type per compilation unit -- and reinterpreted,
    // which is fine because the fp16 tiles are 32-bit-word addressed anyway.
    extern __shared__ float smem_f[];
    unsigned* smem = (unsigned*)smem_f;
    int hd2 = head_dim >> 1;              // 32-bit words per row of a fp16 tile
    int qstride = hd2 + 4;
    int vstride = MMA_VSTRIDE;

    // No `q_sh`. At `MMA_HPB` 8 it would want 67,584 B against a 65,536 B
    // carveout, and it would be read by exactly one warp -- every warp of a
    // block serves a different head. In registers it costs 64 of them and buys
    // the halved block count, which is what the kernel is bound by.
    unsigned* k_sh = smem;                                      // KT*qstride
    unsigned* v_sh = k_sh + MMA_KT * qstride;                   // head_dim*vstride
#ifdef ATTN_QMASK
    // One word a query row of the tile: the bits of the blocks the staged
    // key octet falls in, staged and landed with it.
    unsigned* m_sh = v_sh + head_dim * vstride;                 // MMA_QT
    unsigned mreg = 0u;
#endif

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nthr = blockDim.x;
    int g = lane >> 2;
    int tg = lane & 3;

    // Each warp owns one query head. All eight heads share the K/V tile.
    int hslot = warp / MMA_WPH;
    int sub = warp % MMA_WPH;
    long long qi0 = (long long)blockIdx.x * MMA_QT;
    int h = blockIdx.y * HPB + hslot;
    int kvh = h / (q_heads / kv_heads);

    int dpw = head_dim / MMA_WPH;     // output dims this warp owns
    int dbase = sub * dpw;
    int ntile = dpw >> 3;             // MMA n-tiles of 8 dims, <= MAXT

    float maximum0 = neg_inf(), maximum1 = neg_inf();
    float normalizer0 = 0.0f, normalizer1 = 0.0f;

    // This warp's own Q, in the A fragment layout, held for the whole key loop.
    // Lane `(g, tig)` owns rows `qi0+g` and `qi0+g+8` at the dimension pair
    // `4*s + tig` -- `mma.m16n8k8`'s `a0`, `a1`. Read once per block.
    int steps = head_dim >> 3;
    unsigned qa0[(COMP ? 16 : MMA_QSTEPS)], qa1[(COMP ? 16 : MMA_QSTEPS)];
    unsigned qal0[COMP ? 16 : 1],qal1[COMP ? 16 : 1];
    {
        long long r0 = qi0 + g;
        long long r1 = qi0 + g + 8;
        const float* qp0 = (r0 < (long long)n_query)
            ? q + (r0 * (long long)q_heads + h) * (long long)head_dim : 0;
        const float* qp1 = (r1 < (long long)n_query)
            ? q + (r1 * (long long)q_heads + h) * (long long)head_dim : 0;
        #pragma unroll
        for (int s = 0; s < (COMP ? 16 : MMA_QSTEPS); ++s) {
            qa0[s] = 0u;
            qa1[s] = 0u;
            if (s < steps) {
                int c = 4 * s + tg;
                if (qp0) qa0[s] = pack_h2(qp0[2 * c], qp0[2 * c + 1]);
                if (qp1) qa1[s] = pack_h2(qp1[2 * c], qp1[2 * c + 1]);
                if(COMP){qal0[s]=qp0 ? pack_h2(qp0[2*c]-h2f((unsigned short)qa0[s]),qp0[2*c+1]-h2f((unsigned short)(qa0[s]>>16))) : 0;qal1[s]=qp1 ? pack_h2(qp1[2*c]-h2f((unsigned short)qa1[s]),qp1[2*c+1]-h2f((unsigned short)(qa1[s]>>16))) : 0;}
            }
        }
    }

    float o[MAXT][4];
    #pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        o[t][0] = 0.0f; o[t][1] = 0.0f; o[t][2] = 0.0f; o[t][3] = 0.0f;
    }

    int qt_live = (int)((long long)n_query - qi0);
    if (qt_live > MMA_QT) qt_live = MMA_QT;
    long long n_visible = (long long)(*key_offset) + qi0 + qt_live;

    // Value staging, decomposed once rather than once per tile.
    //
    // A thread owns one output dimension and a slice of the key-pairs. The
    // dimension is the fast axis, so consecutive lanes read consecutive
    // dimensions (coalesced); the key-pair is a loop with a compile-time bound,
    // so the staging body has no integer division. Splitting the key-pairs
    // across `head_dim / nthr` slices keeps every thread busy when `head_dim`
    // is smaller than the block (every geometry but this model's).
    int vcap = (MMA_KT >> 1) / MMA_VB;      // batches of key-pairs to hand out
    int vslices = nthr / head_dim;
    if (vslices < 1) vslices = 1;
    if (vslices > vcap) vslices = vcap;
    // Round down to a divisor of `vcap` so the batches partition exactly; a
    // slice count that does not divide it would leave key-pairs unstaged, and
    // the resulting wrong answer would be finite and plausible.
    while (vcap % vslices != 0) --vslices;
    int vd_col = tid % head_dim;
    int vslice = tid / head_dim;
    bool vactive = vslice < vslices;
    int vk0 = vslice * MMA_VB;
    int vkstep = vslices * MMA_VB;
    const unsigned short* vd =
        v + (long long)kvh * (long long)head_dim + vd_col;
    long long vrow = (long long)kv_heads * (long long)head_dim;

    // The staged tile, in flight.
    //
    // The loop below is software-pipelined: a trip stores the tile loaded
    // during the *previous* trip's arithmetic, issues the loads for the next
    // one, then computes. With one block per SM nothing else covers the staging
    // latency; without this the DRAM round trip sits between two barriers with
    // the tensor cores idle, which held the kernel to a third of peak bandwidth
    // even with 16-byte requests.
    //
    // Both arrays must be indexed by a compile-time constant or they land in
    // local memory, so the loops are `#pragma unroll` over a fixed bound with
    // the real trip count as a predicate.
    int kw4 = hd2 >> 2;                              // uint4s per key row
    // A block is `32 * HPB` threads and stages `MMA_KT` key rows of at most
    // `MAXT` uint4s and at most `8 * MAXT` value columns. At eight heads a
    // block that is one request and one column a thread; at four heads and
    // head_dim 256 it is two of each, which is what these bounds say.
    const int KREGN = (MMA_KT * MAXT + 32 * HPB - 1) / (32 * HPB);
    const int VCOLS = (8 * MAXT + 32 * HPB - 1) / (32 * HPB);
    uint4 kreg[KREGN];
    unsigned short vlo[VCOLS][MMA_VREG][MMA_VB], vhi[VCOLS][MMA_VREG][MMA_VB];

    // K in the B layout of Q K^T, [key][dim/2]: dimensions 2c and 2c+1 of one
    // key are already adjacent binary16 in the cache, which is exactly the B
    // operand's packing -- no conversion, four operands per request.
    //
    // V in the B layout of P V, which contracts over keys: the two halves of a
    // word are two consecutive *keys* at one dimension, so it is the transpose
    // of K's tile and cannot take K's wide-load trick. A `uint4` there is eight
    // consecutive dimensions, and those land eight *rows* apart in `v_sh`; the
    // fragment read needs `gcd(vstride, 32) == 4`, and `8 * vstride` is then a
    // multiple of 32, so all 32 lanes would hit one bank.
#ifdef ATTN_QMASK
    // A key octet starts on a multiple of 8, so the blocks it covers start at
    // an even bit and sit in one word, whatever the block size. A step of a
    // listed tile reads two blocks from anywhere: a bit each, the first
    // block's and then the second's, which is where a scanned octet's two
    // blocks of four have theirs.
#define MMA_PREFETCH_MASK                                                      \
        if (tid < MMA_QT) {                                                    \
            long long mr = qi0 + tid;                                          \
            const unsigned* mrow = qmask + mr * (long long)mask_words;         \
            long long mb = pf_a >> mask_shift;                                 \
            long long mc = pf_b >> mask_shift;                                 \
            if (mr >= (long long)n_query) mreg = 0u;                           \
            else if (mask_skip != 2) mreg = mrow[mb >> 5] >> (mb & 31);        \
            else mreg = ((mrow[mb >> 5] >> (mb & 31)) & 1u)                    \
                | (pf_b < n_visible                                            \
                    ? ((mrow[mc >> 5] >> (mc & 31)) & 1u) << 1 : 0u);          \
        }
    // The first keys of a step's two halves: an octet's are four apart.
#define MMA_KEY_ROW(r) \
    ((((r) < (MMA_KT >> 1)) ? pf_a : pf_b) + ((r) & ((MMA_KT >> 1) - 1)))
#define MMA_KEY_PAIR(p) \
    ((((p) < (MMA_KT >> 2)) ? pf_a : pf_b) + 2 * ((p) & ((MMA_KT >> 2) - 1)))
#else
#define MMA_PREFETCH_MASK
#define MMA_KEY_ROW(r) (pf_a + (r))
#define MMA_KEY_PAIR(p) (pf_a + 2 * (p))
#endif
#define MMA_PREFETCH(jj_a, jj_b)                                               \
    do {                                                                       \
        long long pf_a = (jj_a), pf_b = (jj_b);                                \
        (void)pf_b;                                                            \
        _Pragma("unroll")                                                      \
        for (int i = 0; i < KREGN; ++i) {                                      \
            int t = tid + i * nthr;                                            \
            kreg[i] = make_uint4(0u, 0u, 0u, 0u);                              \
            if (t < MMA_KT * kw4) {                                            \
                int r = t / kw4;                                               \
                long long key = MMA_KEY_ROW(r);                                \
                if (key < n_visible) {                                         \
                    const uint4* kp = (const uint4*)(                          \
                        k + (key * (long long)kv_heads + kvh)                  \
                                * (long long)head_dim);                        \
                    kreg[i] = kp[t - r * kw4];                                 \
                }                                                              \
            }                                                                  \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (int c = 0; c < VCOLS; ++c) {                                      \
            bool col = vd_col + c * nthr < head_dim;                           \
            _Pragma("unroll")                                                  \
            for (int i = 0; i < MMA_VREG; ++i) {                               \
                int kk0 = vk0 + i * vkstep;                                    \
                bool ok = col && vactive && kk0 < (MMA_KT >> 1);               \
                _Pragma("unroll")                                              \
                for (int u = 0; u < MMA_VB; ++u) {                             \
                    long long k0 = MMA_KEY_PAIR(kk0 + u);                      \
                    vlo[c][i][u] = (ok && k0 < n_visible)                      \
                        ? vd[k0 * vrow + c * nthr] : (unsigned short)0;        \
                    vhi[c][i][u] = (ok && k0 + 1 < n_visible)                  \
                        ? vd[(k0 + 1) * vrow + c * nthr] : (unsigned short)0;  \
                }                                                              \
            }                                                                  \
        }                                                                      \
        MMA_PREFETCH_MASK                                                      \
    } while (0)

#ifdef ATTN_QMASK
    // The query tile's union bitmap follows the rows' own, a row of words a
    // tile. The tile's first row has the earliest open block.
    const unsigned* qunion = qmask + ((long long)n_query + blockIdx.x) * (long long)mask_words;
    long long tail_tile =
        (((((long long)(*key_offset) + qi0 + 1) >> mask_shift) << mask_shift) / MMA_KT) * MMA_KT;
#define MMA_NEXT(jv) (mask_skip ? mma_next_live((jv), tail_tile, qunion, mask_shift) : (jv))
    // A listed tile counts its steps; a scanned one finds its next octet.
    // The lists follow the unions, `list_stride` words a tile.
    const int* list = (const int*)(qmask
        + ((long long)n_query + gridDim.x) * (long long)mask_words
        + (long long)blockIdx.x * (long long)list_stride);
    long long step = 0;
    long long j0, j0b;
    if (mask_skip == 2) {
        mma_list_step(0, list, tail_tile, mask_shift, &j0, &j0b);
    } else {
        j0 = MMA_NEXT(0LL);
        j0b = j0 + (MMA_KT >> 1);
    }
    MMA_PREFETCH(j0, j0b);

    while (j0 < n_visible) {
        long long jnext, jnextb;
#else
    MMA_PREFETCH(0, 0);

    for (long long j0 = 0; j0 < n_visible; j0 += MMA_KT) {
#endif
        __syncthreads();
        // Land the tile the previous trip loaded. `qstride` is `hd2 + 4` and
        // `hd2` is a multiple of 16, so both the row base and `4*c4` are
        // 16-byte aligned; a 128-bit shared store is serviced in quarter-warp
        // phases, so the eight lanes of a phase cover all 32 banks.
        #pragma unroll
        for (int i = 0; i < KREGN; ++i) {
            int t = tid + i * nthr;
            if (t < MMA_KT * kw4) {
                int r = t / kw4;
                *(uint4*)(k_sh + r * qstride + 4 * (t - r * kw4)) = kreg[i];
            }
        }
        #pragma unroll
        for (int c = 0; c < VCOLS; ++c) {
            #pragma unroll
            for (int i = 0; i < MMA_VREG; ++i) {
                int kk0 = vk0 + i * vkstep;
                if (vd_col + c * nthr < head_dim && vactive
                    && kk0 < (MMA_KT >> 1)) {
                    #pragma unroll
                    for (int u = 0; u < MMA_VB; ++u) {
                        v_sh[(vd_col + c * nthr) * vstride + kk0 + u] =
                            (unsigned)vlo[c][i][u]
                            | ((unsigned)vhi[c][i][u] << 16);
                    }
                }
            }
        }
#ifdef ATTN_QMASK
        if (tid < MMA_QT) m_sh[tid] = mreg;
#endif
        __syncthreads();

        // Issue the next tile's loads now, so the DRAM round trip overlaps the
        // arithmetic below. Nothing between here and the next barrier reads
        // `kreg`/`vlo`/`vhi`, so they stay in flight through `Q K^T`, the
        // softmax and `P V`.
#ifdef ATTN_QMASK
        if (mask_skip == 2) {
            mma_list_step(++step, list, tail_tile, mask_shift, &jnext, &jnextb);
        } else {
            jnext = MMA_NEXT(j0 + MMA_KT);
            jnextb = jnext + (MMA_KT >> 1);
        }
        if (jnext < n_visible) {
            MMA_PREFETCH(jnext, jnextb);
        }
#else
        if (j0 + MMA_KT < n_visible) {
            MMA_PREFETCH(j0 + MMA_KT, 0);
        }
#endif

        // Q K^T produces the fragment layout P V consumes; the scores stay in
        // it rather than going through shared memory for the softmax.
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int s = 0; s < (COMP ? 16 : MMA_QSTEPS); ++s) {
            if (s < steps) {
                unsigned b0 = k_sh[g * qstride + 4 * s + tg];
                mma_m16n8k8(s0, s1, s2, s3, qa0[s], qa1[s], b0);
                if(COMP)mma_m16n8k8(s0,s1,s2,s3,qal0[s],qal1[s],b0);
            }
        }
        float scale2 = scale * ATTN_LOG2E;
        // Round the product explicitly, as the shared store once did: otherwise
        // the multiply can fuse with exp2's subtraction into an FMA.
        s0 = __fmul_rn(s0, scale2); s1 = __fmul_rn(s1, scale2);
        s2 = __fmul_rn(s2, scale2); s3 = __fmul_rn(s3, scale2);
#ifdef ATTN_QMASK
        long long key = ((tg < (MMA_KT >> 2)) ? j0 : j0b) + 2 * (tg & ((MMA_KT >> 2) - 1));
#else
        long long key = j0 + 2 * tg;
#endif
        long long limit = (long long)(*key_offset) + qi0 + g;
#ifdef ATTN_QMASK
        // A row reads the blocks its bitmap names and, whole, the open block
        // it sits in: every key from that block's first.
        long long tail0 = ((limit + 1) >> mask_shift) << mask_shift;
        long long tail8 = ((limit + 9) >> mask_shift) << mask_shift;
        unsigned mw0 = m_sh[g], mw8 = m_sh[g + 8];
        int be = (2 * tg) >> mask_shift, bo = (2 * tg + 1) >> mask_shift;
        bool pe0 = key >= tail0 || ((mw0 >> be) & 1u);
        bool po0 = key + 1 >= tail0 || ((mw0 >> bo) & 1u);
        bool pe8 = key >= tail8 || ((mw8 >> be) & 1u);
        bool po8 = key + 1 >= tail8 || ((mw8 >> bo) & 1u);
        float cg = mma_softmax_pair(s0, s1,
            pe0 && key <= limit && key < n_visible,
            po0 && key + 1 <= limit && key + 1 < n_visible,
            maximum0, normalizer0);
        float cg8 = mma_softmax_pair(s2, s3,
            pe8 && key <= limit + 8 && key < n_visible,
            po8 && key + 1 <= limit + 8 && key + 1 < n_visible,
            maximum1, normalizer1);
#else
        float cg = mma_softmax_pair(s0, s1,
            key <= limit && key < n_visible,
            key + 1 <= limit && key + 1 < n_visible,
            maximum0, normalizer0);
        float cg8 = mma_softmax_pair(s2, s3,
            key <= limit + 8 && key < n_visible,
            key + 1 <= limit + 8 && key + 1 < n_visible,
            maximum1, normalizer1);
#endif
        unsigned a0 = pack_h2(s0, s1);
        unsigned a1 = pack_h2(s2, s3);
        unsigned al0=0,al1=0;if(COMP){al0=pack_h2(s0-h2f((unsigned short)a0),s1-h2f((unsigned short)(a0>>16)));al1=pack_h2(s2-h2f((unsigned short)a1),s3-h2f((unsigned short)(a1>>16)));}

        // Rescale stays unconditional: a vote to skip an identity correction
        // cost more than these multiplies (see BENCHMARKS.md).
        #pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            o[t][0] *= cg; o[t][1] *= cg; o[t][2] *= cg8; o[t][3] *= cg8;
        }
        #pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t < ntile) {
                unsigned b0 = v_sh[(dbase + 8 * t + g) * vstride + tg];
                mma_m16n8k8(o[t][0], o[t][1], o[t][2], o[t][3], a0, a1, b0);
                if(COMP)mma_m16n8k8(o[t][0],o[t][1],o[t][2],o[t][3],al0,al1,b0);
            }
        }
#ifdef ATTN_QMASK
        j0 = jnext;
        j0b = jnextb;
#endif
    }

    #pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t < ntile) {
            int d = dbase + 8 * t + 2 * tg;
            long long r0 = qi0 + g;
            long long r1 = qi0 + g + 8;
            if (r0 < (long long)n_query) {
                float inv = 1.0f / normalizer0;
                float* op = out + (r0 * (long long)q_heads + h) * (long long)head_dim;
                op[d]     = o[t][0] * inv;
                op[d + 1] = o[t][1] * inv;
            }
            if (r1 < (long long)n_query) {
                float inv = 1.0f / normalizer1;
                float* op = out + (r1 * (long long)q_heads + h) * (long long)head_dim;
                op[d]     = o[t][2] * inv;
                op[d + 1] = o[t][3] * inv;
            }
        }
    }
}


