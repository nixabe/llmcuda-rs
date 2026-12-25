// What a decode step's layer does before its read, in one launch: `k_b` over
// its queries, its cache rows, and in a sparse layer what comes of the
// indexer's outputs. `k_b` alone does not fill the card, and of the rest only
// the choice waits for anything.
//
// The rows of a pass may score pools that others of it complete. Then they
// are chosen in a launch after this one, which has the pools. Where every row
// is a sequence's own none does: this launch has the choice (`choice.cuh`),
// and the pools can wait for the read's (`once.cuh`).
//
// grid: (blocks of `k_b`, `parts` a head; one a cache row; then one a row's
// pool, or `choice.scorers` a row for its scores and one a row's choice).
// block: 256 threads. A choice waits for the blocks before it, which all must
// be resident.
struct HyFront {
    const signed char* quants;
    const unsigned short* scales;
    const float* q;
    unsigned short* absorbed;
    const float* kv;
    const float* norm;
    const float2* turns;
    const int4* rows;
    const unsigned long long* slots;
    // `indexer_k`'s output, and the indexer's five tensors.
    const float* raw;
    const float* indexer;
    HyChoice choice;
    float eps, indexer_eps;
    int heads, row_count, parts, ring;
};

// What a launch has besides `k_b` and the cache rows. A kernel each: with the
// others' code in it, `k_b` and the read are some 2 us slower where none of
// it runs.
enum { HY_FRONT_PLAIN, HY_FRONT_POOLS, HY_FRONT_CHOICE };

template <bool Q8, int WITH>
__device__ __forceinline__ void hy4_front(const HyFront& a) {
    // A block is one of these, and so is its shared memory.
    __shared__ union {
        // `k_b`'s inputs, or a scoring block's queries.
        uint4 stage[HY_IX_HEADS * HY_IX_DIM / 8];
        HyPoolRoom pool;
        HyChoiceRoom choice;
    } room;
    unsigned short* stage = (unsigned short*)room.stage;
    int b = blockIdx.x;
    if (b < a.heads * a.parts) {
        hy4_absorb<8>(a.quants, a.scales, a.q, a.absorbed, a.heads, a.row_count, 0, b % a.heads,
                      b / a.heads, a.parts, stage);
        return;
    }
    b -= a.heads * a.parts;
    const int row = b % a.row_count, turn = b / a.row_count - 1;
    if (turn < 0)
        hy4_append_row<Q8>(row, a.kv, a.norm, a.turns, a.rows, a.slots, a.eps, a.ring);
    else if (WITH == HY_FRONT_POOLS)
        hy4_pool_row<3>(room.pool, row, a.raw, a.indexer, a.turns, a.rows, a.slots,
                        a.indexer_eps);
    else if (WITH == HY_FRONT_CHOICE && turn < a.choice.scorers)
        hy_score_row(a.choice, a.turns, a.rows, a.slots, row, turn, stage);
    else if (WITH == HY_FRONT_CHOICE)
        hy_choose_row(room.choice, a.choice, a.rows, row);
}

#define HY_FRONT_ENTRY(name, Q8, WITH)                                                      \
    extern "C" __global__ void __launch_bounds__(256, 2) name(HyFront a) {                  \
        hy4_front<Q8, WITH>(a);                                                             \
    }
HY_FRONT_ENTRY(hy4_front_plain_half, false, HY_FRONT_PLAIN)
HY_FRONT_ENTRY(hy4_front_plain_q8, true, HY_FRONT_PLAIN)
HY_FRONT_ENTRY(hy4_front_pools_half, false, HY_FRONT_POOLS)
HY_FRONT_ENTRY(hy4_front_pools_q8, true, HY_FRONT_POOLS)
HY_FRONT_ENTRY(hy4_front_choice_half, false, HY_FRONT_CHOICE)
HY_FRONT_ENTRY(hy4_front_choice_q8, true, HY_FRONT_CHOICE)
