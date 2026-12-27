// Several matrices times the same few rows, in one launch: a layer's
// projections, which one a launch are too small to fill the card and cost
// each the time between two.
//
// A block has rows of one matrix, and does for them what that matrix's own
// launch does (`gemv.cuh`, `muse/gemv.cuh`), so the sums are its bits.
#define NK_RUNS 6
#define NK_Q4K 6
#define NK_IQ4XS 7
#define NK_BF16 8
#define NK_F32 9
struct NemoStack {
    const unsigned char* w[NK_RUNS];
    // A codebook format's codebooks, or Q8_0's scales.
    const unsigned char* aux[NK_RUNS];
    float* out[NK_RUNS];  // [R][rows]
    int format[NK_RUNS];  // `nemo_codes`' F, or one of the above
    int rows[NK_RUNS];
    int end[NK_RUNS];     // the first block past the run
};

// A block's rows of a matrix of codes, and of one of floats.
template <int F, int R>
__device__ __forceinline__ void nemo_stack_codes(
    unsigned char (*sx)[MUSE_XROW], const unsigned char* w, const unsigned char* aux,
    const signed char* xh, const unsigned char* xm, const unsigned char* xl, const float* xd,
    float* y, int n, int k, int block) {
    if (R == 1)
        nemo_gemv_staged<F, 4>((unsigned char (*)[NEMO_XTRIP])sx, w, aux, xh, xm, xl, xd, y, n, k,
                               block);
    else
        nemo_gemv<F, R, 8>(w, aux, xh, xm, xl, xd, y, n, k, block);
}
template <bool BF, int R>
__device__ __forceinline__ void nemo_stack_floats(const void* w, const float* x, float* y, int n,
                                                  int k, int block) {
    const int per = R == 1 ? 4 : 8, n0 = (block * NEMO_GWARPS + (threadIdx.x >> 5)) * per;
    for (int j = n0; j < min(n0 + per, n); ++j)
        for (int r = 0; r < R; ++r) nemo_float_row<BF>(w, x, y, n, k, r, j);
}

// `x` is in the planes for the block formats and in fp32 for the rest, `R`
// rows of `k`, a multiple of 512. A run in a block format has a multiple of
// eight rows.
// grid: (blocks of all runs, a block NEMO_GWARPS warps of four rows, or of
// eight past one row of activations); block: NEMO_GWARPS warps.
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
    float* y = of.out[0];
    int format = of.format[0], n = of.rows[0], block = blockIdx.x;
#pragma unroll
    for (int i = 1; i < NK_RUNS; ++i) {
        if ((int)blockIdx.x < of.end[i - 1]) continue;
        w = of.w[i];
        aux = of.aux[i];
        y = of.out[i];
        format = of.format[i];
        n = of.rows[i];
        block = (int)blockIdx.x - of.end[i - 1];
    }
#define NK_CODES(F) nemo_stack_codes<F, R>(sx, w, aux, xh, xm, xl, xd, y, n, k, block)
#define NK_CASE(F, HERE)                 \
    case F:                              \
        if constexpr (HERE) NK_CODES(F); \
        break;
    switch (format) {
        NK_CASE(LB_IQ2XXS, !Q6)
        NK_CASE(LB_IQ2S, !Q6)
        NK_CASE(LB_IQ3XXS, !Q6)
        NK_CASE(LB_IQ3S, !Q6)
        NK_CASE(LB_Q6K, Q6)
        case NEMO_Q8: NK_CODES(NEMO_Q8); break;
        case NK_Q4K:
            if (R == 1) muse_gemv_q4k_staged_impl<1, 4>(sx, w, xh, xm, xl, xd, xs, y, n, k, block);
            else muse_gemv_q4k_impl<R, 8>(w, xh, xm, xl, xd, xs, y, n, k, block);
            break;
        case NK_IQ4XS:
            if (R == 1) muse_gemv_iq4_staged_impl<1, 4>(sx, w, xh, xm, xl, xd, xs, y, n, k, block);
            else muse_gemv_iq4_impl<R, 8>(w, xh, xm, xl, xd, y, n, k, block);
            break;
        case NK_BF16: nemo_stack_floats<true, R>(w, x, y, n, k, block); break;
        case NK_F32: nemo_stack_floats<false, R>(w, x, y, n, k, block); break;
    }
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
NEMO_STACK(nemo_stack_q6k_r1, 1, true)
NEMO_STACK(nemo_stack_q6k_r2, 2, true)
NEMO_STACK(nemo_stack_q6k_r3, 3, true)
NEMO_STACK(nemo_stack_q6k_r4, 4, true)
