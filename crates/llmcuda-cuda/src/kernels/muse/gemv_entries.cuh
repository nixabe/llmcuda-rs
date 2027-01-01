// The entries of `gemv.cuh`'s products: one matrix a launch.
// grid: (n_rows / (MUSE_IWARPS * RPW)); block: MUSE_IWARPS warps.

// `R` rows of activations, `RPW` output rows a warp; the launcher's
// `GEMV_TILES` names the pairs. A wider tile shares a trip's activation
// loads among more rows and holds more weights in flight: at one row four
// is fastest (30.1 ms a step, against 33.5 at two and 32.6 at eight), past
// it eight (37.3 ms a step at three rows, against 51.0 at four).
//
// An entry may be told how many blocks a processor is to hold
// (`MUSE_RESIDENT`), which bounds its registers. The operations and their
// order stay, so the bits do; which widths gain, and by how many blocks, was
// measured in the model (docs/BENCHMARKS.md, WHY), and the rest have no bound.
#define MUSE_RESIDENT(N) MUSE_IWARPS * 32, N
#define MUSE_GEMV_I22(R, RPW, ...)                                                               \
    extern "C" __global__ void __launch_bounds__(__VA_ARGS__)                                    \
        muse_gemv_q4k_r##R##_w##RPW(const unsigned char* w, const signed char* xh,               \
                                    const unsigned char* xm, const unsigned char* xl,            \
                                    const float* xd, const float* xs, float* y, int n_rows,      \
                                    int k) {                                                     \
        muse_gemv_q4k_impl<R, RPW>(w, xh, xm, xl, xd, xs, y, n_rows, k, blockIdx.x);             \
    }
#define MUSE_GEMV_STAGED(R, RPW)                                                                 \
    extern "C" __global__ void __launch_bounds__(MUSE_IWARPS * 32)                               \
        muse_gemv_q4k_r##R##_w##RPW##_staged(const unsigned char* w, const signed char* xh,      \
                                             const unsigned char* xm, const unsigned char* xl,   \
                                             const float* xd, const float* xs, float* y,         \
                                             int n_rows, int k) {                                \
        __shared__ __align__(16) unsigned char sx[2][R * MUSE_XROW];                             \
        muse_gemv_q4k_staged_impl<R, RPW>(sx, w, xh, xm, xl, xd, xs, y, n_rows, k, blockIdx.x);  \
    }
MUSE_GEMV_STAGED(1, 4)
// For an odd count of superblocks, which has no whole last trip to stage.
MUSE_GEMV_I22(1, 4, MUSE_IWARPS * 32)
MUSE_GEMV_I22(2, 8, MUSE_RESIDENT(3))
MUSE_GEMV_I22(3, 8, MUSE_RESIDENT(3))
MUSE_GEMV_I22(4, 8, MUSE_IWARPS * 32)
MUSE_GEMV_I22(5, 8, MUSE_IWARPS * 32)
MUSE_GEMV_I22(6, 8, MUSE_IWARPS * 32)
MUSE_GEMV_I22(7, 8, MUSE_IWARPS * 32)
MUSE_GEMV_I22(8, 8, MUSE_IWARPS * 32)

// The Q4_K entries' arguments, the sums unread.
#define MUSE_GEMV_IQ4(R, RPW, ...)                                                               \
    extern "C" __global__ void __launch_bounds__(__VA_ARGS__)                                    \
        muse_gemv_iq4_r##R##_w##RPW(const unsigned char* w, const signed char* xh,               \
                                    const unsigned char* xm, const unsigned char* xl,            \
                                    const float* xd, const float* xs, float* y, int n_rows,      \
                                    int k) {                                                     \
        muse_gemv_iq4_impl<R, RPW>(w, xh, xm, xl, xd, y, n_rows, k, blockIdx.x);                 \
    }
#define MUSE_GEMV_IQ4_STAGED(NAME, R, RPW, ...)                                                  \
    extern "C" __global__ void __launch_bounds__(__VA_ARGS__)                                    \
        muse_gemv_iq4_##NAME(const unsigned char* w, const signed char* xh,                      \
                             const unsigned char* xm, const unsigned char* xl, const float* xd,  \
                             const float* xs, float* y, int n_rows, int k) {                     \
        __shared__ __align__(16) unsigned char sx[2][R * MUSE_XROW];                             \
        muse_gemv_iq4_staged_impl<R, RPW>(sx, w, xh, xm, xl, xd, xs, y, n_rows, k, blockIdx.x);  \
    }
MUSE_GEMV_IQ4_STAGED(r1_w4_staged, 1, 4, MUSE_IWARPS * 32)
// 79 registers let six blocks on a processor, and 63 eight: for a matrix whose
// blocks are all on the card at once then, and were not (`GEMV_ONE_IQ4`).
MUSE_GEMV_IQ4_STAGED(r1_w4_staged_whole, 1, 4, MUSE_RESIDENT(8))
MUSE_GEMV_IQ4(1, 4, MUSE_IWARPS * 32)
MUSE_GEMV_IQ4(2, 8, MUSE_RESIDENT(4))
MUSE_GEMV_IQ4(3, 8, MUSE_IWARPS * 32)
MUSE_GEMV_IQ4(4, 8, MUSE_RESIDENT(4))
MUSE_GEMV_IQ4(5, 8, MUSE_IWARPS * 32)
MUSE_GEMV_IQ4(6, 8, MUSE_IWARPS * 32)
MUSE_GEMV_IQ4(7, 8, MUSE_RESIDENT(3))
MUSE_GEMV_IQ4(8, 8, MUSE_RESIDENT(3))
