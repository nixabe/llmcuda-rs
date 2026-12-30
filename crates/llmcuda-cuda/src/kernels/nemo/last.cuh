// The product that makes a block's output and the streams' step that takes it
// (`step.cuh`), in one launch. By itself the step is over in less time than it
// takes to begin once the product has ended. Here its blocks are the last of
// the launch, so they are on the card when the product's last values come, and
// wait for each as its word. They hold no block of the product up: all of
// those have their place by then.
//
// Matrices in Q8_0. A block of the product does what its own launch does
// (`gemv.cuh`, `plain.cuh`), and the step what `nemo_step_narrow` does, so all
// of it is their bits.
struct NemoLast {
    const unsigned char *w, *aux;  // `[n][k]`, and its scales
    const signed char* xh;
    const unsigned char *xm, *xl;
    const float* xd;
    u64 made;       // where the product goes, `[R][n]` words
    const void* u2;  // `NemoMade`'s
    u32 turn, turn2;
    int k, pad;
};
// grid: (blocks of NEMO_GWARPS warps of four rows of the matrix, then
// NEMO_WARPS / NX_WARPS for each of the R rows).
template <int R>
__device__ __forceinline__ void nemo_last(const NemoLast& of, float* __restrict__ h,
                                          const NemoWrite& wr, const NemoRead& r0,
                                          const NemoRead& r1, int n, float eps, volatile u64* meet,
                                          u32 turn, const NemoBetween& between,
                                          unsigned char (*sx)[NEMO_XTRIP]) {
    const int product = (n + 4 * NEMO_GWARPS - 1) / (4 * NEMO_GWARPS);
    const int at = (int)blockIdx.x - product;
    if (at >= 0) {
        const int pieces = NEMO_WARPS / NX_WARPS;
        nemo_step_piece(at % pieces, at / pieces, h, {(const void*)of.made, of.turn},
                        {of.u2, of.turn2}, wr, r0, r1, n, eps, meet, turn, between,
                        (float (*)[32])sx);
        return;
    }
    const NemoTo y = {nullptr, of.made, of.turn, 0, n};
    if constexpr (R == 1)
        nemo_gemv_staged<NEMO_Q8, 4, const NemoTo&>(sx, of.w, of.aux, of.xh, of.xm, of.xl, of.xd,
                                                    y, n, of.k, blockIdx.x);
    else if constexpr (R < 4)
        nemo_gemv<NEMO_Q8, R, 4, const NemoTo&>(of.w, of.aux, of.xh, of.xm, of.xl, of.xd, y, n,
                                                of.k, blockIdx.x);
    else
        npl_many<R, 4, const NemoTo&>(of.w, of.aux, of.xh, of.xm, of.xl, of.xd, y, n, of.k,
                                      blockIdx.x);
}
#define NEMO_LAST(R, BLOCKS)                                                               \
    extern "C" __global__ void __launch_bounds__(NX_THREADS, BLOCKS) nemo_last_r##R(       \
        const NemoLast of, float* __restrict__ h, const NemoWrite wr, const NemoRead r0,   \
        const NemoRead r1, int n, float eps, volatile u64* meet, u32 turn,                 \
        const NemoBetween between) {                                                       \
        __shared__ __align__(16) unsigned char sx[2][NEMO_XTRIP];                          \
        nemo_last<R>(of, h, wr, r0, r1, n, eps, meet, turn, between, sx);                  \
    }
NEMO_LAST(1, 5)
NEMO_LAST(2, 5)
NEMO_LAST(3, 5)
NEMO_LAST(4, 3)
NEMO_LAST(5, 3)
NEMO_LAST(6, 3)
