// Matrices in Q8_0, bf16 and fp32 alone times a few rows, in one launch: what
// `nemo_stack` does of any format, to the same bits, for the numbers of rows
// that a pass is faster at with it.
//
// Q8_0 needs no unpacking, so its products are reads, and what a launch takes
// beyond them is waiting. Two things are against that here, for which the
// kernels of every format have no registers left. Of one row the weights of a
// trip are asked for a trip ahead. Of several, whose activations would push
// such weights out of the first cache again (docs/BENCHMARKS.md, WHY NOT),
// every read of a trip is under way before the first is waited for.
template <int RPW, class Y>
__device__ __forceinline__ void npl_one(
    unsigned char (*sx)[NEMO_XTRIP], const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ aux, const signed char* __restrict__ xh,
    const unsigned char* __restrict__ xm, const unsigned char* __restrict__ xl,
    const float* __restrict__ xd, Y y, int n_rows, int k, int block) {
    const int tid = threadIdx.x, lane = tid & 31;
    const int n0 = (block * NEMO_GWARPS + (tid >> 5)) * RPW;
    const bool active = n0 < n_rows;
    // Of whole superblocks, and no sum that passes an int.
    const int trips = ((k >> 8) + 1) >> 1, off = 16 * lane;
    float acc[RPW][1];
#pragma unroll
    for (int a = 0; a < RPW; ++a) acc[a][0] = 0.0f;
    // Past an odd last superblock both the weights and the activations are
    // zeros.
    uint4 c[RPW], cn[RPW];
    float ds[RPW], dn[RPW];
    auto read = [&](int trip, uint4 (&to)[RPW], float (&d)[RPW]) {
        const int e = trip * 512 + off;
#pragma unroll
        for (int a = 0; a < RPW; ++a) {
            to[a] = make_uint4(0, 0, 0, 0);
            d[a] = 0.0f;
            if (!active || e >= k) continue;
            const long long at = (long long)(n0 + a) * k + e;
            to[a] = *(const uint4*)(w + at);
            d[a] = muse_h2f(((const unsigned short*)aux)[at >> 5]);
        }
    };
    uint4 st;
    auto load = [&](int trip) {
        if (tid >= NEMO_XLOADS) return;
        const int plane = tid >> 5, e = trip * 512 + off, g = trip * 16 + 4 * lane;
        st = make_uint4(0, 0, 0, 0);
        if (plane == 3) {
            if (32 * g < k) st = *(const uint4*)(xd + g);
        } else if (e < k) {
            st = *(const uint4*)((plane == 0 ? (const unsigned char*)xh : plane == 1 ? xm : xl) + e);
        }
    };
    load(0);
    read(0, c, ds);
    if (tid < NEMO_XLOADS) ((uint4*)sx[0])[tid] = st;
    __syncthreads();
    for (int trip = 0; trip < trips; ++trip) {
        const bool more = trip + 1 < trips;
        if (more) {
            load(trip + 1);
            read(trip + 1, cn, dn);
        }
        const unsigned char* xr = sx[trip & 1] + off;
        const uint4 uh = *(const uint4*)xr;
        const uint4 um = *(const uint4*)(xr + 512);
        const uint4 ul = *(const uint4*)(xr + 1024);
        const float d8 = ((const float*)(sx[trip & 1] + 1536))[lane >> 1];
#pragma unroll
        for (int a = 0; a < RPW; ++a) {
            const unsigned q[4] = {c[a].x, c[a].y, c[a].z, c[a].w};
            acc[a][0] = __fmaf_rn(nemo_dot16(q, uh, um, ul), ds[a] * d8, acc[a][0]);
        }
        if (!more) break;
        if (tid < NEMO_XLOADS) ((uint4*)sx[(trip + 1) & 1])[tid] = st;
        __syncthreads();
#pragma unroll
        for (int a = 0; a < RPW; ++a) {
            c[a] = cn[a];
            ds[a] = dn[a];
        }
    }
    if (active) nemo_gemv_store(acc, y, n_rows, n0);
}

// One matrix times one row, by itself. Room for five blocks, as below.
extern "C" __global__ void __launch_bounds__(NEMO_GWARPS * 32, 5) nemo_gemv_q8_r1(NEMO_GEMV_ARGS) {
    __shared__ __align__(16) unsigned char sx[2][NEMO_XTRIP];
    npl_one<4>(sx, w, aux, xh, xm, xl, xd, y, n_rows, k, blockIdx.x);
}

// The same of several rows of activations, which are read where they are, and
// the weights with them.
template <int R, int RPW, class Y>
__device__ __forceinline__ void npl_many(
    const unsigned char* __restrict__ w, const unsigned char* __restrict__ aux,
    const signed char* __restrict__ xh, const unsigned char* __restrict__ xm,
    const unsigned char* __restrict__ xl, const float* __restrict__ xd, Y y, int n_rows, int k,
    int block) {
    const int lane = threadIdx.x & 31;
    const int n0 = (block * NEMO_GWARPS + (threadIdx.x >> 5)) * RPW;
    if (n0 >= n_rows) return;
    const int nb = k >> 5;
    float acc[RPW][R];
#pragma unroll
    for (int a = 0; a < RPW; ++a)
#pragma unroll
        for (int r = 0; r < R; ++r) acc[a][r] = 0.0f;
    // As many trips for every lane: they meet in each.
    for (int from = 0; from < k; from += 512) {
        const int e = from + 16 * lane;
        const bool in = e < k;
        uint4 c[RPW], uh[R], um[R], ul[R];
        float ds[RPW], d8[R];
        if (in) {
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                const long long at = (long long)(n0 + a) * k + e;
                c[a] = *(const uint4*)(w + at);
                ds[a] = muse_h2f(((const unsigned short*)aux)[at >> 5]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const long long xo = (long long)r * k + e;
                uh[r] = *(const uint4*)(xh + xo);
                um[r] = *(const uint4*)(xm + xo);
                ul[r] = *(const uint4*)(xl + xo);
                d8[r] = xd[r * nb + (e >> 5)];
            }
        }
        // Every read of the trip is under way before the first is waited for:
        // the compiler moves none past this.
        __syncwarp();
        if (!in) continue;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int a = 0; a < RPW; ++a) {
                const unsigned q[4] = {c[a].x, c[a].y, c[a].z, c[a].w};
                acc[a][r] = __fmaf_rn(nemo_dot16(q, uh[r], um[r], ul[r]), ds[a] * d8[r], acc[a][r]);
            }
    }
    nemo_gemv_store(acc, y, n_rows, n0);
}

template <int R>
__device__ __forceinline__ void npl_block(const NemoStack& of, const signed char* xh,
                                         const unsigned char* xm, const unsigned char* xl,
                                         const float* xd, const float* x, int k,
                                         unsigned char (*sx)[NEMO_XTRIP]) {
    // A run is named by a constant, as in `nemo_stack`.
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
    switch (format) {
        case NEMO_Q8:
            if constexpr (R == 1)
                npl_one<4, const NemoTo&>(sx, w, aux, xh, xm, xl, xd, y, n, k, block);
            else
                npl_many<R, 4, const NemoTo&>(w, aux, xh, xm, xl, xd, y, n, k, block);
            break;
        case NK_BF16: nemo_stack_floats<true, R>(w, x, y, n, k, block); break;
        case NK_F32: nemo_stack_floats<false, R>(w, x, y, n, k, block); break;
        case NK_TAKE: nemo_stack_take<R>(of.from, w, y, n, block); break;
    }
}
// BLOCKS: how many a processor is to have room for, which is how many
// registers a thread may have. More of either is slower: with room for the
// reads of a whole trip the compiler issues them together, and what blocks
// beyond these ask for crowds the first cache.
#define NEMO_PLAIN(R, BLOCKS)                                                               \
    extern "C" __global__ void __launch_bounds__(NEMO_GWARPS * 32, BLOCKS) nemo_plain_r##R( \
        const NemoStack of, const signed char* xh, const unsigned char* xm,                 \
        const unsigned char* xl, const float* xd, const float* x, int k) {                  \
        __shared__ __align__(16) unsigned char sx[2][NEMO_XTRIP];                           \
        npl_block<R>(of, xh, xm, xl, xd, x, k, sx);                                         \
    }
NEMO_PLAIN(1, 5)
NEMO_PLAIN(4, 3)
NEMO_PLAIN(5, 3)
NEMO_PLAIN(6, 3)
