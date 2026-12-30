// Several matrices times the same few rows, in one launch: a layer's
// projections, which one a launch are too small to fill the card and cost
// each the time between two.
//
// A block has rows of one matrix, and does for them what that matrix's own
// launch does (`gemv.cuh`, `muse/gemv.cuh`), so the sums are its bits.
//
// Two cards may share a stack, each with some rows of every matrix: a card
// leaves its products where the other takes them, a word at a time as they
// are made (`comm/words.cuh`), and the blocks behind its own are for those
// it takes. They wait and hold no other up: a card has given all of its own
// blocks their place by then.
#define NK_RUNS 10
#define NK_Q4K 6
#define NK_IQ4XS 7
#define NK_BF16 8
#define NK_F32 9
#define NK_TAKE 10
#define NK_WORDS 4  // that a thread takes
// Rows of a matrix of floats a warp takes, one after another: few, for they
// are read as they are and the time is the reads'.
#define NK_FLOAT_ROWS 1
struct NemoStack {
    // The matrix; or the words of the other card's rows, `[R][rows]`.
    const unsigned char* w[NK_RUNS];
    // A codebook format's codebooks, or Q8_0's scales.
    const unsigned char* aux[NK_RUNS];
    float* out[NK_RUNS];    // `[R][apart]`, or null
    u64 to[NK_RUNS];        // for the other card, `[R][sent]`, or null
    int format[NK_RUNS];    // `nemo_codes`' F, or one of the above
    int rows[NK_RUNS];      // of the matrix
    int apart[NK_RUNS];
    int sent[NK_RUNS];
    int end[NK_RUNS];       // the first block past the run
    WireIn from;                     // of the words taken
    unsigned turn, pad;              // of those left
};

// Where a run's products go: here, on their way to the other card, or both.
struct NemoTo {
    float* here;
    u64 there;
    unsigned turn;
    int apart, sent;
};
__device__ __forceinline__ void muse_out(const NemoTo& y, int r, int, int n, float v) {
    if (y.there) wire_put({y.there, y.turn, 0}, r * y.sent + n, __float_as_uint(v));
    if (y.here) y.here[(long long)r * y.apart + n] = v;
}

// A block's rows of a matrix of codes, and of one of floats.
template <int F, int R>
__device__ __forceinline__ void nemo_stack_codes(
    unsigned char (*sx)[MUSE_XROW], const unsigned char* w, const unsigned char* aux,
    const signed char* xh, const unsigned char* xm, const unsigned char* xl, const float* xd,
    const NemoTo& y, int n, int k, int block) {
    if (R == 1)
        nemo_gemv_staged<F, 4, const NemoTo&>((unsigned char (*)[NEMO_XTRIP])sx, w, aux, xh, xm, xl,
                                              xd, y, n, k, block);
    else
        nemo_gemv<F, R, 4, const NemoTo&>(w, aux, xh, xm, xl, xd, y, n, k, block);
}
template <bool BF, int R>
__device__ __forceinline__ void nemo_stack_floats(const void* w, const float* x, const NemoTo& y,
                                                  int n, int k, int block) {
    const int n0 = (block * NEMO_GWARPS + (threadIdx.x >> 5)) * NK_FLOAT_ROWS;
    for (int j = n0; j < min(n0 + NK_FLOAT_ROWS, n); ++j)
        nemo_float_row<BF, R, const NemoTo&>(w, x, y, n, k, 0, j);
}
// A block's words of the other card's rows.
template <int R>
__device__ __forceinline__ void nemo_stack_take(const WireIn& from, const unsigned char* words,
                                                const NemoTo& y, int n, int block) {
    const WireIn of = {(unsigned long long)words, from.turn, from.from, from.halt, from.late,
                       from.patience};
    const int apart = NEMO_GWARPS * 32, first = block * NK_WORDS * apart + threadIdx.x;
    u32 word[NK_WORDS];
    if (!wire_get(of, first, apart, R * n, word)) return;
#pragma unroll
    for (int j = 0; j < NK_WORDS; ++j)
        if (const int i = first + j * apart; i < R * n)
            muse_out(y, i / n, n, i % n, __uint_as_float(word[j]));
}

// `x` is in the planes for the block formats and in fp32 for the rest, `R`
// rows of `k`, a multiple of 512. A run in a block format has a multiple of
// four rows.
// grid: (blocks of all runs, a block NEMO_GWARPS warps of four rows, or of a
// matrix of floats of NK_FLOAT_ROWS); block: NEMO_GWARPS warps.
// Q6: runs in Q6_K are among them and none in the codebook formats, or the
// other way round. With both in one kernel a row takes 128 registers, and 96
// with either.
template <int R, bool Q6>
__device__ __forceinline__ void nemo_stack(const NemoStack& of, const signed char* xh,
                                           const unsigned char* xm, const unsigned char* xl,
                                           const float* xd, const float* xs, const float* x,
                                           int k, unsigned char (*sx)[MUSE_XROW]) {
    // A run is named by a constant: indexed by a variable, `of` would be a
    // copy of every parameter in each thread's local memory (`hy4_trunk`).
    const unsigned char *w = of.w[0], *aux = of.aux[0];
    NemoTo y = {of.out[0], of.to[0], of.turn, of.apart[0], of.sent[0]};
    int format = of.format[0], n = of.rows[0], block = blockIdx.x;
#pragma unroll
    for (int i = 1; i < NK_RUNS; ++i) {
        if ((int)blockIdx.x < of.end[i - 1]) continue;
        w = of.w[i];
        aux = of.aux[i];
        y.here = of.out[i];
        y.there = of.to[i];
        n = of.rows[i];
        y.apart = of.apart[i];
        y.sent = of.sent[i];
        format = of.format[i];
        block = (int)blockIdx.x - of.end[i - 1];
    }
#define NK_CODES(F) nemo_stack_codes<F, R>(sx, w, aux, xh, xm, xl, xd, y, n, k, block)
#define NK_CASE(F, HERE)                 \
    case F:                              \
        if constexpr (HERE) NK_CODES(F); \
        break;
#define NK_MUSE(NAME, ARGS...)                                                     \
    if (R == 1) muse_gemv_##NAME##_staged_impl<1, 4, const NemoTo&>(sx, w, xh, xm, \
                                                                    xl, xd, xs, y, n, k, block); \
    else muse_gemv_##NAME##_impl<R, 4, const NemoTo&>(w, xh, xm, xl, ARGS, y, n, k, block)
    switch (format) {
        NK_CASE(LB_IQ2XXS, !Q6)
        NK_CASE(LB_IQ2S, !Q6)
        NK_CASE(LB_IQ3XXS, !Q6)
        NK_CASE(LB_IQ3S, !Q6)
        NK_CASE(LB_Q6K, Q6)
        case NEMO_Q8: NK_CODES(NEMO_Q8); break;
        case NK_Q4K: NK_MUSE(q4k, xd, xs); break;
        case NK_IQ4XS: NK_MUSE(iq4, xd); break;
        case NK_BF16: nemo_stack_floats<true, R>(w, x, y, n, k, block); break;
        case NK_F32: nemo_stack_floats<false, R>(w, x, y, n, k, block); break;
        case NK_TAKE: nemo_stack_take<R>(of.from, w, y, n, block); break;
    }
#undef NK_MUSE
#undef NK_CASE
#undef NK_CODES
}
#define NEMO_STACK(NAME, R, Q6)                                                               \
    extern "C" __global__ void __launch_bounds__(NEMO_GWARPS * 32) NAME(                      \
        const NemoStack of, const signed char* xh, const unsigned char* xm,                   \
        const unsigned char* xl, const float* xd, const float* xs, const float* x, int k) {   \
        __shared__ __align__(16) unsigned char sx[2][MUSE_XROW];                              \
        nemo_stack<R, Q6>(of, xh, xm, xl, xd, xs, x, k, sx);                                  \
    }
NEMO_STACK(nemo_stack_r1, 1, false)
NEMO_STACK(nemo_stack_r2, 2, false)
NEMO_STACK(nemo_stack_r3, 3, false)
NEMO_STACK(nemo_stack_r4, 4, false)
NEMO_STACK(nemo_stack_r5, 5, false)
NEMO_STACK(nemo_stack_r6, 6, false)
NEMO_STACK(nemo_stack_q6k_r1, 1, true)
NEMO_STACK(nemo_stack_q6k_r2, 2, true)
NEMO_STACK(nemo_stack_q6k_r3, 3, true)
NEMO_STACK(nemo_stack_q6k_r4, 4, true)
NEMO_STACK(nemo_stack_q6k_r5, 5, true)
NEMO_STACK(nemo_stack_q6k_r6, 6, true)
