// -------------------------------------------------------------------------
// Many tokens: an expert at a time, on the fp16 tensor cores.
// -------------------------------------------------------------------------
//
// A dispatch block holds up to 64 of one expert's (token, expert) pairs. A
// warp contracts 16 or 32 weight rows with them by `mma.m16n8k8`, the weights
// its first operand. No weight passes through shared memory: `mma` wants two
// columns of one row from a thread, so a thread decodes a quarter of its
// rows' superblocks (`stage.cuh`) and hands over a pair of columns a step
// from the register it decoded them to. The codebook is in shared memory,
// and so are the activations of all but the emptiest blocks.
//
// 32 rows where weights come from a codebook: reading activations is then
// what holds `mma` up, and a read serves every row a warp has. They take the
// registers of an SM for eight warps: two blocks of four, so that one can
// multiply while the other waits at its barrier. A four-bit weight costs
// instructions instead, and does better with sixteen warps of 16 rows.
//
// Without a codebook a record is 32 bytes of codes and more, and two for each
// of a thread's rows, one in use and one on its way, do not fit the registers
// of sixteen warps. So a thread has half records of those. With the room it
// loads activations two steps at a time: most blocks are a third full, and a
// step of theirs is over before what it asked for is there.
//
// Binary16 loses a weight under 6e-5 to subnormals, and squared activations
// can pass its top, so weights are taken times 64 and `relu(up)^2` is kept
// over 256; the sums, which are fp32, are scaled back.

#define ML_M 64
#if ML_GATED
#define ML_ISCALE 1.0f
#else
#define ML_ISCALE 256.0f
#endif

// Eights of pairs from which a block stages its activations.
#define ML_STAGE_NT 3

// Sixteens of rows a warp has, eight of each of two matrices; a block has
// 256 threads over it. `wide_threads`, `source.rs`.
__host__ __device__ constexpr int ml_sets(int fa, int fb) { return ml_coded(fa) && ml_coded(fb) ? 2 : 1; }

// Whether a block goes through its weights by half records, and the steps
// whose activations it loads at once.
__host__ __device__ constexpr bool ml_by_halves(int fa, int fb) { return !ml_coded(fa) && !ml_coded(fb); }
__host__ __device__ constexpr int ml_span(int fa, int fb) { return ml_by_halves(fa, fb) ? 2 : 1; }

// A block's activations for `SPAN` steps, each 256 sixteen-byte pieces, a
// thread as many as its warp has sets of rows; in two buffers it takes in
// turns.
template<int SPAN> using MlStaged = uint4[2][SPAN * 256];

// The products of a warp's rows with the first `NT` eights of a dispatch
// block's pairs. `ta[w]` and `tb[w]` are the tiles of this lane's rows
// `ra[w]` and `rb[w]`; `at[nt]` is the byte its activations start at in
// `act`, and `own` where the ones it stages do. To `acc[w][nt]`, as `mma`
// leaves them.
//
// Every warp of a block wants the same activations, and L1 does not keep
// them for one another: from ML_STAGE_NT on a block loads them once. Under
// that the traffic is small and the barriers are not, and a warp loads its
// own. Either way a load is a step ahead of its use.
template<int FA, int FB, int KD, int NT, int SETS>
__device__ __forceinline__ void ml_products(
    const unsigned char* const ta[SETS], const unsigned char* const tb[SETS],
    const int ra[SETS], const int rb[SETS], const char* __restrict__ act,
    const unsigned at[8], const unsigned own[SETS * ml_span(FA, FB)], MlStaged<ml_span(FA, FB)>& staged,
    const unsigned char* book_a, const unsigned char* book_b, unsigned k, float acc[SETS][8][4]
) {
    constexpr bool STAGED = NT >= ML_STAGE_NT, HALVES = ml_by_halves(FA, FB);
    constexpr int SBS = KD / 256, SPAN = STAGED ? ml_span(FA, FB) : 1;
    constexpr int EACH = STAGED ? SETS : NT, LOADS = EACH * SPAN;
    const int tid = threadIdx.x, lane = tid & 31, q = tid & 3;
    uint4 ahead[LOADS];
    // Whether piece `i` of this thread's is of a pair there is. It is one of
    // 256, which the compiler learns from the remainder: a full block then
    // has no condition on a load.
    auto wanted = [&](int i) { return (tid + i * (256 / SETS)) % 256 < NT * 32; };
    auto load = [&](const char* step) {
        #pragma unroll
        for (int i = 0; i < LOADS; ++i)
            if (!STAGED || wanted(i % EACH))
                ahead[i] = kq_ldg16(step + (unsigned long long)(STAGED ? own[STAGED ? i : 0] : at[STAGED ? 0 : i]));
    };
    auto hand_over = [&](int buffer) {
        #pragma unroll
        for (int i = 0; i < SETS * SPAN; ++i)
            if (wanted(i % SETS))
                staged[buffer][i / SETS * 256 + tid + i % SETS * (256 / SETS)] = ahead[STAGED ? i : 0];
        __syncthreads();
    };

    MlSide a[SETS], b[SETS];
    MlRec next_a[SETS], next_b[SETS];
    // The records of superblock `sb`, or half `i` of them.
    auto load_weights = [&](int sb, int i) {
        #pragma unroll
        for (int w = 0; w < SETS; ++w) {
            if constexpr (HALVES) {
                ml_half_rec<FA>(ta[w], sb, q, ra[w] & 31, i, next_a[w]);
                ml_half_rec<FB>(tb[w], sb, q, rb[w] & 31, i, next_b[w]);
            } else {
                ml_rec<FA>(ta[w], sb, q, ra[w] & 31, next_a[w]);
                ml_rec<FB>(tb[w], sb, q, rb[w] & 31, next_b[w]);
            }
        }
    };
    load_weights(0, 0);
    load(act);
    if (STAGED) hand_over(0);
    for (int sb = 0; sb < SBS; ++sb) {
        const bool last = sb + 1 == SBS;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c % (HALVES ? 4 : 8) == 0) {
                #pragma unroll
                for (int w = 0; w < SETS; ++w) {
                    ml_enter<FA>(a[w], next_a[w]);
                    ml_enter<FB>(b[w], next_b[w]);
                }
                if (HALVES && c == 0) load_weights(sb, 1);
                else if (!last) load_weights(sb + 1, 0);
            }
            uint4 x[LOADS];
            if (!STAGED) {
                #pragma unroll
                for (int i = 0; i < LOADS; ++i) x[i] = ahead[i];
            }
            if (c % SPAN == 0 && (c < 8 - SPAN || !last)) load(act + sb * 512 + (c + SPAN) * 64);
            unsigned ha[SETS][4], hb[SETS][4];
            #pragma unroll
            for (int w = 0; w < SETS; ++w) {
                ml_stage<FA, HALVES>(a[w], q, c, book_a, k, ha[w]);
                ml_stage<FB, HALVES>(b[w], q, c, book_b, k, hb[w]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint4 v = STAGED ? staged[c / SPAN & 1][c % SPAN * 256 + nt * 32 + lane] : x[STAGED ? 0 : nt];
                #pragma unroll
                for (int w = 0; w < SETS; ++w) {
                    kq_mma_f16(acc[w][nt], ha[w][0], hb[w][0], v.x);
                    kq_mma_f16(acc[w][nt], ha[w][1], hb[w][1], v.y);
                    kq_mma_f16(acc[w][nt], ha[w][2], hb[w][2], v.z);
                    kq_mma_f16(acc[w][nt], ha[w][3], hb[w][3], v.w);
                }
            }
            if (STAGED && c % SPAN == SPAN - 1) hand_over(~(c / SPAN) & 1);
        }
    }
}

// A warp's products: rows `ra` of expert `e` of `wa` and `rb` of `wb`, a
// lane its own, with the pairs `slots`, `TOPK` of them a row of activations.
// `acc[w][nt][0..2]` are row `ra[w]`'s with pairs `8 nt + 2 (lane & 3)` and
// the next, `acc[w][nt][2..4]` row `rb[w]`'s.
template<int FA, int FB, int OUT, int KD, int TOPK, int SETS>
__device__ __forceinline__ void ml_contract_wide(
    const unsigned char* __restrict__ wa, const unsigned char* __restrict__ wb,
    int e, const int ra[SETS], const int rb[SETS], const unsigned short* __restrict__ act,
    const int* __restrict__ slots, const unsigned char* __restrict__ cb, unsigned char* book,
    MlStaged<ml_span(FA, FB)>& staged, float acc[SETS][8][4]
) {
    const int tid = threadIdx.x, lane = tid & 31;
    // A block has one row of threads, which ptxas cannot know: a constant
    // times it stays in its register, and an instruction has room for one
    // immediate.
    const unsigned k = ML_K1024 * blockDim.y;
    unsigned char* const book_b = ml_fill_books<FA, FB, false>(cb, book);

    // Pairs fill a dispatch block from its first slot. An empty slot in an
    // eight that is not takes the first one's activations, and nothing reads
    // its products.
    auto start = [&](int slot) {
        const int p = slots[slot] < 0 ? slots[0] : slots[slot];
        return (unsigned)(p / TOPK * KD + (lane & 3) * 8) * 2u;
    };
    unsigned at[8];
    int full = 0;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        full += slots[nt * 8] >= 0;
        at[nt] = start(nt * 8 + (lane >> 2));
    }
    unsigned own[SETS * ml_span(FA, FB)];
    #pragma unroll
    for (int i = 0; i < SETS * ml_span(FA, FB); ++i)
        own[i] = start((tid + i % SETS * (256 / SETS)) >> 2) + i / SETS * 64;
    const unsigned char *ta[SETS], *tb[SETS];
    #pragma unroll
    for (int w = 0; w < SETS; ++w) {
        ta[w] = ml_tile<FA, OUT, KD>(wa, e, ra[w]);
        tb[w] = ml_tile<FB, OUT, KD>(wb, e, rb[w]);
        #pragma unroll
        for (int i = 0; i < 32; ++i) acc[w][i >> 2][i & 3] = 0.0f;
    }
#define ML_PRODUCTS(NT) \
    ml_products<FA, FB, KD, NT, SETS>(ta, tb, ra, rb, (const char*)act, at, own, staged, book, book_b, k, acc)
    // MXFP4 costs the least besides its products, so none is of an empty eight.
    constexpr bool EVERY = FA == ML_MXFP4 && FB == ML_MXFP4;
    if (full <= 1) ML_PRODUCTS(1);
    else if (full == 2) ML_PRODUCTS(2);
    else if (full == 3) ML_PRODUCTS(3);
    else if (full <= 4) ML_PRODUCTS(4);
    else if (EVERY && full == 5) ML_PRODUCTS(5);
    else if (full <= 6) ML_PRODUCTS(6);
    else if (EVERY && full == 7) ML_PRODUCTS(7);
    else ML_PRODUCTS(8);
#undef ML_PRODUCTS
}

// An activation as it is kept between the projections.
__device__ __forceinline__ unsigned short ml_kept(float v) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(fminf(v * (1.0f / ML_ISCALE), 65504.0f)));
    return h;
}

// Gate, up and the activation of one dispatch block's pairs, a binary16 row
// of `ih` a pair in `ml_position`'s order.
//
// grid: (ML_FF / (ML_GATED ? 64 : 128), dispatch blocks), 256 / SETS threads.
template<int FG, int FU>
__device__ __forceinline__ void ml_ffn_wide_impl(
    const unsigned char* __restrict__ gate, const unsigned char* __restrict__ up,
    const unsigned short* __restrict__ xh, const int* __restrict__ sorted,
    const int* __restrict__ expert_of, const unsigned char* __restrict__ cb,
    unsigned short* __restrict__ ih
) {
    __shared__ MlStaged<ml_span(FG, FU)> staged;
    __shared__ __align__(16) unsigned char book[ml_shared_book(FG, FU, false)];
    const int e = expert_of[blockIdx.y];
    if (e < 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int* slots = sorted + (long long)blockIdx.y * ML_M;
    // A set is a warp's eight rows of gate and of up, or sixteen of up.
    constexpr int ROWS = ML_GATED ? 8 : 16, SETS = ml_sets(FG, FU);
    const int p0 = (blockIdx.x * 8 + warp * SETS) * ROWS, g = lane >> 2;
    float acc[SETS][8][4];
    int ra[SETS], rb[SETS];
    #pragma unroll
    for (int w = 0; w < SETS; ++w) {
        ra[w] = ml_element(p0 + w * ROWS + g);
        rb[w] = ml_element(p0 + w * ROWS + g + ROWS - 8);
    }
    ml_contract_wide<FG, FU, ML_FF, ML_K, ML_TOPK, SETS>(gate, up, e, ra, rb, xh, slots, cb, book, staged, acc);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt)
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = slots[nt * 8 + (lane & 3) * 2 + i];
            if (p < 0) continue;
            #pragma unroll
            for (int w = 0; w < SETS; ++w) {
                unsigned short* to = ih + (long long)p * ML_FF + p0 + w * ROWS + g;
                const float a = acc[w][nt][i] * (1.0f / ML_WSCALE), b = acc[w][nt][2 + i] * (1.0f / ML_WSCALE);
#if ML_GATED
                to[0] = ml_kept(ml_activate(a, b));
#else
                to[0] = ml_kept(ml_activate(a, a));
                to[8] = ml_kept(ml_activate(b, b));
#endif
            }
        }
}

// The down projection of one dispatch block's pairs, each weighted into its
// row of `partial`.
//
// grid: (ML_OUT / 128, dispatch blocks), 256 / SETS threads.
template<int F>
__device__ __forceinline__ void ml_down_wide_impl(
    const unsigned char* __restrict__ down, const unsigned short* __restrict__ ih,
    const float* __restrict__ weights, int pair0, const int* __restrict__ sorted,
    const int* __restrict__ expert_of, const unsigned char* __restrict__ cb,
    float* __restrict__ partial
) {
    __shared__ MlStaged<ml_span(F, F)> staged;
    __shared__ __align__(16) unsigned char book[ml_shared_book(F, F, false)];
    const int e = expert_of[blockIdx.y];
    if (e < 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int* slots = sorted + (long long)blockIdx.y * ML_M;
    constexpr int SETS = ml_sets(F, F);
    const int r0 = (blockIdx.x * 8 + warp * SETS) * 16, g = lane >> 2;
    float acc[SETS][8][4];
    int ra[SETS], rb[SETS];
    #pragma unroll
    for (int w = 0; w < SETS; ++w) {
        ra[w] = r0 + w * 16 + g;
        rb[w] = ra[w] + 8;
    }
    ml_contract_wide<F, F, ML_OUT, ML_FF, 1, SETS>(down, down, e, ra, rb, ih, slots, cb, book, staged, acc);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt)
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = slots[nt * 8 + (lane & 3) * 2 + i];
            if (p < 0) continue;
            const float wt = weights[pair0 + p] * (ML_ISCALE / ML_WSCALE);
            #pragma unroll
            for (int w = 0; w < SETS; ++w) {
                float* to = partial + (long long)p * ML_OUT + r0 + w * 16 + g;
                to[0] = wt * acc[w][nt][i];
                to[8] = wt * acc[w][nt][2 + i];
            }
        }
}

#define ML_FFN_WIDE(NAME, FG, FU) \
    extern "C" __global__ void __launch_bounds__(256 / ml_sets(FG, FU), 2) NAME( \
        const unsigned char* __restrict__ gate, const unsigned char* __restrict__ up, \
        const unsigned short* __restrict__ xh, const int* __restrict__ sorted, \
        const int* __restrict__ expert_of, const unsigned char* __restrict__ cb, \
        unsigned short* __restrict__ ih \
    ) { ml_ffn_wide_impl<FG, FU>(gate, up, xh, sorted, expert_of, cb, ih); }

#define ML_DOWN_WIDE(NAME, F) \
    extern "C" __global__ void __launch_bounds__(256 / ml_sets(F, F), 2) NAME( \
        const unsigned char* __restrict__ down, const unsigned short* __restrict__ ih, \
        const float* __restrict__ weights, int pair0, const int* __restrict__ sorted, \
        const int* __restrict__ expert_of, const unsigned char* __restrict__ cb, \
        float* __restrict__ partial \
    ) { ml_down_wide_impl<F>(down, ih, weights, pair0, sorted, expert_of, cb, partial); }
