// -------------------------------------------------------------------------
// A few tokens: a (token, expert) pair at a time, on integer dot products.
// -------------------------------------------------------------------------
//
// `moe_kq`'s narrow form (`narrow_int.cuh`, which has why 22 bits): the
// activations are integers of 22 bits a block of 32 in three byte planes,
// three `dp4a` contract four weights, and the integer sums are exact. A
// thread owns whole records, 64 weights of a row, so a warp's loads are
// eight rows of four quarters, whole cache lines; and it owns the record
// eight rows on, for the same activations.
//
// At one token every warp of a launch is resident at once, and what it waits
// for it waits for alone: so its loads go out a superblock ahead, and the
// codebook, one to four kilobytes read at random, is in shared memory.
//
// Three launches a layer: the input quantized; gate, up and the activation,
// written as the down projection's own quantized input; and the down
// projection, a block sixteen rows of one pair. A token's sum over its
// experts is taken by whichever of its blocks is last, of what all of them
// wrote, so the grid is as fine as the pairs and there is no fourth launch.
//
// No sum here crosses a row of the batch, and each is taken in one order at
// every width, so a token's output is the same bits alone or in a batch.

// Rows of activations in planes: `x = d (65536 hi + 256 mid + lo)`.
// `[rows][k]` bytes each of `hi` (signed), `mid` and `lo`, and a scale and,
// for Q4_K's minimum, a sum a block of 32.
struct MlActs {
    const unsigned* hi;
    const unsigned* mid;
    const unsigned* lo;
    const float* d;
    const float* sum;
};

// Row `row` of the `[3][rows][k]` planes at `x`, with `rows` rows a plane.
template<int KD>
__device__ __forceinline__ MlActs ml_acts(
    const unsigned char* __restrict__ x, const float* __restrict__ d, int rows, int row
) {
    const long long plane = (long long)rows * KD;
    const unsigned char* p = x + (long long)row * KD;
    const long long blocks = (long long)rows * (KD / 32);
    const float* s = d + (long long)row * (KD / 32);
    return {(const unsigned*)p, (const unsigned*)(p + plane), (const unsigned*)(p + 2 * plane),
            s, s + blocks};
}

// A thread's 32 activations.
struct MlAct { unsigned h[8], m[8], l[8]; float d, sum; };

__device__ __forceinline__ void ml_load8(const unsigned* __restrict__ p, unsigned v[8]) {
    const uint4 a = ((const uint4*)p)[0], b = ((const uint4*)p)[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ MlAct ml_act(const MlActs& x, int u) {
    MlAct a;
    ml_load8(x.hi + 8 * u, a.h);
    ml_load8(x.mid + 8 * u, a.m);
    ml_load8(x.lo + 8 * u, a.l);
    a.d = x.d[u];
    a.sum = ML_SUMS ? x.sum[u] : 0.0f;
    return a;
}

// Sub-block `i` of a record, the `j`-th of its row's eight, against its
// activations.
template<int F>
__device__ __forceinline__ float ml_dot(
    const MlRec& w, int i, int j, const MlAct& a, const unsigned char* __restrict__ book
) {
    // Words of four weights whose sum stays inside an int: the largest
    // weight is 43 in IQ2, 62 in IQ3_XXS, 15 in IQ3_S and Q4_K, 127 in
    // IQ4_XS, against 2^21. IQ2_S has a scale a half.
    constexpr int SPAN = F == ML_IQ4XS ? 2 : F == ML_IQ3S || F == ML_Q4K ? 8 : 4;
    unsigned g[8];
    if constexpr (ml_iq2(F)) {
        // A code and its sign over it select among six signed magnitudes.
        const unsigned signs = ml_signs<F>(w, i);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned codes = *(const unsigned*)(book + ml_code<F, 2>(w, 4 * i + m));
            const unsigned over = m < 2 ? signs << (2 - m) : signs >> (m - 2);
            const unsigned at = codes | (over & 0x44444444u);
            g[2 * m] = __byte_perm(0x002B1908u, 0x00D5E7F8u, at);
            g[2 * m + 1] = __byte_perm(0x002B1908u, 0x00D5E7F8u, at >> 16);
        }
    } else {
        #pragma unroll
        for (int m = 0; m < 4; ++m) ml_values<F>(w, i, m, book, g + 2 * m);
    }
    if constexpr (ml_coded(F) && !ml_iq2(F)) {
        const unsigned signs = ml_signs<F>(w, i);
        #pragma unroll
        for (int n = 0; n < 8; ++n) g[n] = ml_signed4(g[n], signs, n);
    }
    float step[2], low;
    ml_steps<F>(w, i, j, 1.0f, step, low);
    float part[2] = {0.0f, 0.0f};
    #pragma unroll
    for (int n = 0; n < 8; n += SPAN) {
        KqSum s = {0, 0, 0};
        #pragma unroll
        for (int m = n; m < n + SPAN; ++m) s = kq_dot4(g[m], a.h[m], a.m[m], a.l[m], s);
        part[F == ML_IQ2S ? n >> 2 : 0] += kq_value(s);
    }
    float v = part[0] * step[0];
    if constexpr (F == ML_IQ2S) v += part[1] * step[1];
    v *= a.d;
    if constexpr (F == ML_Q4K) v -= low * a.sum;
    return v;
}

// Rows `r0 .. r0 + 16` of an expert's matrix, or of two of one shape,
// against superblocks `from .. to` of a row of activations: a lane a record
// of two rows eight apart, both in one tile. A row's part of the sums to
// `a[g]` and `b[g]`, for row `r0 + 8 g + lane` on lanes 0 to 7.
template<int FA, int FB, bool PAIR, int OUT, int KD>
__device__ __forceinline__ void ml_contract(
    const unsigned char* __restrict__ wa, const unsigned char* __restrict__ wb,
    int e, int r0, int from, int to, const MlActs& x, const unsigned char* book_a,
    const unsigned char* book_b, float a[2], float b[2]
) {
    const int lane = threadIdx.x & 31, q = lane >> 3, r = r0 + (lane & 7);
    const unsigned char* ta = ml_tile<FA, OUT, KD>(wa, e, r);
    const unsigned char* tb = PAIR ? ml_tile<FB, OUT, KD>(wb, e, r) : ta;
    // The next superblock's loads are out while this one's are used.
    struct Step { MlRec a[2], b[PAIR ? 2 : 1]; MlAct x[2]; } now, next;
    auto load = [&](int sb) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            ml_rec<FA>(ta, sb, q, (r & 31) + 8 * g, next.a[g]);
            if (PAIR) ml_rec<FB>(tb, sb, q, (r & 31) + 8 * g, next.b[PAIR ? g : 0]);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) next.x[i] = ml_act(x, 8 * sb + 2 * q + i);
    };
    a[0] = a[1] = b[0] = b[1] = 0.0f;
    load(from);
    for (int sb = from; sb < to; ++sb) {
        now = next;
        if (sb + 1 < to) load(sb + 1);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                a[g] += ml_dot<FA>(now.a[g], i, 2 * q + i, now.x[i], book_a);
                if (PAIR) b[g] += ml_dot<FB>(now.b[PAIR ? g : 0], i, 2 * q + i, now.x[i], book_b);
            }
    }
    #pragma unroll
    for (int g = 0; g < 2; ++g)
        #pragma unroll
        for (int off = 16; off > 4; off >>= 1) {
            a[g] += __shfl_xor_sync(0xffffffff, a[g], off);
            if (PAIR) b[g] += __shfl_xor_sync(0xffffffff, b[g], off);
        }
}

// The largest magnitude of a block of 32, a lane an element, as the scale
// that takes it to 2^21 - 1; and the element quantized by it.
__device__ __forceinline__ int ml_quant32(float v, float* d) {
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    const float dd = mx * (1.0f / 2097151.0f);
    const float id = dd > 0.0f ? 1.0f / dd : 0.0f;
    // The largest may round a step past the range.
    int xi = (int)rintf(v * id);
    *d = dd;
    return xi > 2097151 ? 2097151 : xi < -2097151 ? -2097151 : xi;
}

// Block `b` of row `row` of `[3][rows][KD]` planes, a lane an element.
template<int KD>
__device__ __forceinline__ void ml_store32(
    float v, unsigned char* __restrict__ x, float* __restrict__ d, int rows, int row, int b
) {
    const int lane = threadIdx.x & 31;
    float dd;
    const int xi = ml_quant32(v, &dd);
    const long long plane = (long long)rows * KD;
    unsigned char* p = x + (long long)row * KD + b * 32 + lane;
    p[0] = (unsigned char)(xi >> 16);
    p[plane] = (unsigned char)(xi >> 8);
    p[2 * plane] = (unsigned char)xi;
    const long long at = (long long)row * (KD / 32) + b;
#if ML_SUMS
    int s = xi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        s += __shfl_xor_sync(0xffffffff, s, off);
    if (lane == 0) d[(long long)rows * (KD / 32) + at] = dd * (float)s;
#endif
    if (lane == 0) d[at] = dd;
}

// Gate, up and the activation of one pair, ML_FN_ROWS rows a block, into the
// down projection's planes: a warp sixteen rows, and then a warp a block of
// 32 activations.
//
// grid: (ML_FF / ML_FN_ROWS, tokens * ML_TOPK), a warp sixteen rows.
template<int FG, int FU>
__device__ __forceinline__ void ml_ffn_narrow_impl(
    const unsigned char* __restrict__ gate, const unsigned char* __restrict__ up,
    const int* __restrict__ ids, const unsigned char* __restrict__ xq,
    const float* __restrict__ xd, int xrows, const unsigned char* __restrict__ cb,
    unsigned char* __restrict__ iq, float* __restrict__ id, int irows
) {
    __shared__ float y[ML_FN_ROWS];
    __shared__ __align__(16) unsigned char book[ml_shared_book(FU, FG, true)];
    const int pair = blockIdx.y;
    const int e = ids[pair];
    if (e < 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * ML_FN_ROWS;
    unsigned char* const book_g = ml_fill_books<FU, FG, true>(cb, book);
    const MlActs x = ml_acts<ML_K>(xq, xd, xrows, pair / ML_TOPK);
    float u[2], g[2];
    ml_contract<FU, FG, ML_GATED, ML_FF, ML_K>(
        up, gate, e, r0 + warp * 16, 0, ML_K / 256, x, book, book_g, u, g);
    if (lane < 8) {
        y[warp * 16 + lane] = ml_activate(g[0], u[0]);
        y[warp * 16 + 8 + lane] = ml_activate(g[1], u[1]);
    }
    __syncthreads();
    if (warp < ML_FN_ROWS / 32)
        ml_store32<ML_FF>(y[threadIdx.x], iq, id, irows, pair, r0 / 32 + warp);
}

// Sixteen output rows of one pair's down projection, weighted; its warps
// share the superblocks. The block that is a token's last to finish with
// those rows sums them over its experts, in the router's order.
//
// grid: (ML_OUT / 16, tokens * ML_TOPK), ML_DN_WARPS warps.
template<int F>
__device__ __forceinline__ void ml_down_narrow_impl(
    const unsigned char* __restrict__ down, const int* __restrict__ ids,
    const float* __restrict__ weights, const unsigned char* __restrict__ iq,
    const float* __restrict__ id, int irows, const unsigned char* __restrict__ cb,
    volatile float* __restrict__ partial, int* __restrict__ done, float* __restrict__ out
) {
    __shared__ float part[ML_DN_WARPS][16];
    __shared__ __align__(16) unsigned char book[ml_shared_book(F, F, true)];
    const int pair = blockIdx.y, t = pair / ML_TOPK, e = ids[pair];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int SBS = ML_FF / 256;
    float v[2] = {0.0f, 0.0f}, none[2];
    if (e >= 0) {
        ml_fill_books<F, F, true>(cb, book);
        const MlActs x = ml_acts<ML_FF>(iq, id, irows, pair);
        ml_contract<F, F, false, ML_OUT, ML_FF>(
            down, down, e, blockIdx.x * 16, SBS * warp / ML_DN_WARPS,
            SBS * (warp + 1) / ML_DN_WARPS, x, book, book, v, none);
    }
    if (lane < 8) {
        part[warp][lane] = v[0];
        part[warp][8 + lane] = v[1];
    }
    __syncthreads();
    if (warp > 0) return;
    const int n = blockIdx.x * 16 + (lane & 15);
    if (lane < 16) {
        float sum = part[0][lane];
        #pragma unroll
        for (int w = 1; w < ML_DN_WARPS; ++w) sum += part[w][lane];
        partial[(long long)pair * ML_OUT + n] = e >= 0 ? weights[pair] * sum : 0.0f;
    }
    // Every lane's sums are out before the one count that says so.
    __threadfence();
    __syncwarp();
    int seen = 0;
    if (lane == 0) seen = atomicAdd(&done[t * (ML_OUT / 16) + blockIdx.x], 1);
    seen = __shfl_sync(0xffffffff, seen, 0);
    if (seen != ML_TOPK - 1) return;
    __threadfence();
    if (lane == 0) done[t * (ML_OUT / 16) + blockIdx.x] = 0;
    if (lane < 16) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < ML_TOPK; ++k) sum += partial[((long long)t * ML_TOPK + k) * ML_OUT + n];
        out[(long long)t * ML_OUT + n] = sum;
    }
}

extern "C" {

// The layer's input, quantized. grid: (tokens, ML_K / 256), 256 threads.
__global__ void ml_quant(
    const float* __restrict__ x, unsigned char* __restrict__ xq, float* __restrict__ xd, int xrows
) {
    const int b = blockIdx.y * 8 + (threadIdx.x >> 5);
    const float v = x[(long long)blockIdx.x * ML_K + b * 32 + (threadIdx.x & 31)];
    ml_store32<ML_K>(v, xq, xd, xrows, blockIdx.x, b);
}

}  // extern "C"

#define ML_FFN_NARROW(NAME, FG, FU) \
    extern "C" __global__ void NAME( \
        const unsigned char* __restrict__ gate, const unsigned char* __restrict__ up, \
        const int* __restrict__ ids, const unsigned char* __restrict__ xq, \
        const float* __restrict__ xd, int xrows, const unsigned char* __restrict__ cb, \
        unsigned char* __restrict__ iq, float* __restrict__ id, int irows \
    ) { ml_ffn_narrow_impl<FG, FU>(gate, up, ids, xq, xd, xrows, cb, iq, id, irows); }

#define ML_DOWN_NARROW(NAME, F) \
    extern "C" __global__ void NAME( \
        const unsigned char* __restrict__ down, const int* __restrict__ ids, \
        const float* __restrict__ weights, const unsigned char* __restrict__ iq, \
        const float* __restrict__ id, int irows, const unsigned char* __restrict__ cb, \
        volatile float* __restrict__ partial, int* __restrict__ done, float* __restrict__ out \
    ) { ml_down_narrow_impl<F>(down, ids, weights, iq, id, irows, cb, partial, done, out); }
