// -------------------------------------------------------------------------
// A few tokens: a (token, expert) pair at a time, on integer dot products.
// -------------------------------------------------------------------------
//
// `moe_kq`'s narrow form (`narrow_int.cuh`, which has why 22 bits): the
// activations are integers of 22 bits a block of 32 in three byte planes,
// three `dp4a` contract four weights, and the integer sums are exact. A
// thread owns whole sub-blocks of 32 weights.
//
// Three launches a layer: the input quantized; gate, up and the activation,
// written as the down projection's own quantized input; and the down
// projection, whose blocks sum a token's experts, so nothing is kept per
// pair and nothing reduces it.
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

// Sub-block `u` of a row against its activations.
template<int F>
__device__ __forceinline__ float ml_dot(
    const MlRow& row, int u, const MlAct& a, const unsigned* __restrict__ cb
) {
    // Words of four weights whose sum stays inside an int: the largest
    // weight is 43 in IQ2, 62 in IQ3_XXS, 15 in IQ3_S and Q4_K, 127 in
    // IQ4_XS, against 2^21.
    constexpr int SPAN = F == ML_IQ4XS ? 2 : 4;
    const MlUnit w = ml_load<F>(row, u);
    float v = 0.0f;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        unsigned b[4];
        ml_half_unit<F>(w, h, cb, b);
        float part = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i += SPAN) {
            KqSum s = {0, 0, 0};
            #pragma unroll
            for (int n = i; n < i + SPAN; ++n)
                s = kq_dot4(b[n], a.h[4 * h + n], a.m[4 * h + n], a.l[4 * h + n], s);
            part += kq_value(s);
        }
        v += part * w.step[h];
    }
    v *= a.d;
    if constexpr (F == ML_Q4K) v -= w.low * a.sum;
    return v;
}

// Output rows a warp contracts together so that their sub-blocks fill its
// lanes: a row of `KD` has `KD / 32`, a multiple of eight.
__host__ __device__ constexpr int ml_join(int kd) {
    return kd % 1024 == 0 ? 1 : kd % 512 == 0 ? 2 : 4;
}

// `ROWS` output rows from `r0` of an expert's matrix, or of two of one
// shape, against one row of activations: this lane's part of each sum,
// weighted by `wt`, onto `sa` and `sb`.
template<int FA, int FB, bool PAIR, int OUT, int KD, int ROWS>
__device__ __forceinline__ void ml_contract(
    const unsigned char* __restrict__ wa, const unsigned char* __restrict__ wb,
    int e, int r0, const MlActs& x, const unsigned* __restrict__ cb, float wt,
    float sa[ROWS], float sb[ROWS]
) {
    constexpr int UNITS = KD / 32, JOIN = ml_join(KD), TRIPS = JOIN * UNITS / 32;
    static_assert(ROWS % JOIN == 0, "a warp's rows fill its lanes");
    const int lane = threadIdx.x & 31;
    float a[ROWS], b[ROWS];
    #pragma unroll
    for (int i = 0; i < ROWS; ++i) { a[i] = 0.0f; b[i] = 0.0f; }
    for (int trip = 0; trip < TRIPS; ++trip) {
        const int at = trip * 32 + lane;
        const int q = JOIN == 1 ? 0 : at / UNITS;
        const int u = JOIN == 1 ? at : at % UNITS;
        const MlAct act = ml_act(x, u);
        #pragma unroll
        for (int i = 0; i < ROWS; i += JOIN) {
            const float va = ml_dot<FA>(ml_row<FA, OUT, KD>(wa, e, r0 + i + q), u, act, cb);
            const float vb = PAIR ? ml_dot<FB>(ml_row<FB, OUT, KD>(wb, e, r0 + i + q), u, act, cb) : 0.0f;
            #pragma unroll
            for (int n = 0; n < JOIN; ++n)
                if (n == q) { a[i + n] += va; if (PAIR) b[i + n] += vb; }
        }
    }
    #pragma unroll
    for (int i = 0; i < ROWS; ++i) { sa[i] += wt * a[i]; if (PAIR) sb[i] += wt * b[i]; }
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

// Gate, up and the activation of one pair, 32 rows a block, into the down
// projection's planes.
//
// grid: (ML_FF / 32, tokens * ML_TOPK), eight warps of four rows.
template<int FG, int FU>
__device__ __forceinline__ void ml_ffn_narrow_impl(
    const unsigned char* __restrict__ gate, const unsigned char* __restrict__ up,
    const int* __restrict__ ids, const unsigned char* __restrict__ xq,
    const float* __restrict__ xd, int xrows, const unsigned* __restrict__ cb,
    unsigned char* __restrict__ iq, float* __restrict__ id, int irows
) {
    __shared__ float y[32];
    const int pair = blockIdx.y;
    const int e = ids[pair];
    if (e < 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * 32 + warp * 4;
    const MlActs x = ml_acts<ML_K>(xq, xd, xrows, pair / ML_TOPK);
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f}, g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ml_contract<FU, FG, ML_GATED, ML_FF, ML_K, 4>(up, gate, e, r0, x, cb, 1.0f, u, g);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float us = ml_warp_sum(u[i]);
        const float gs = ML_GATED ? ml_warp_sum(g[i]) : 0.0f;
        if (lane == 0) y[warp * 4 + i] = ml_activate(gs, us);
    }
    __syncthreads();
    if (warp == 0) ml_store32<ML_FF>(y[lane], iq, id, irows, pair, blockIdx.x);
}

// The down projections of a token's experts, weighted and summed.
//
// grid: (ML_OUT / (ML_DN_WARPS * ML_DN_ROWS), tokens).
template<int F>
__device__ __forceinline__ void ml_down_narrow_impl(
    const unsigned char* __restrict__ down, const int* __restrict__ ids,
    const float* __restrict__ weights, const unsigned char* __restrict__ iq,
    const float* __restrict__ id, int irows, const unsigned* __restrict__ cb,
    float* __restrict__ out
) {
    const int t = blockIdx.y, lane = threadIdx.x & 31;
    const int r0 = (blockIdx.x * ML_DN_WARPS + (threadIdx.x >> 5)) * ML_DN_ROWS;
    float s[ML_DN_ROWS], none[ML_DN_ROWS];
    #pragma unroll
    for (int i = 0; i < ML_DN_ROWS; ++i) s[i] = 0.0f;
    for (int k = 0; k < ML_TOPK; ++k) {
        const int pair = t * ML_TOPK + k;
        const int e = ids[pair];
        if (e < 0) continue;
        const MlActs x = ml_acts<ML_FF>(iq, id, irows, pair);
        ml_contract<F, F, false, ML_OUT, ML_FF, ML_DN_ROWS>(down, down, e, r0, x, cb, weights[pair],
                                                            s, none);
    }
    #pragma unroll
    for (int i = 0; i < ML_DN_ROWS; ++i) {
        const float v = ml_warp_sum(s[i]);
        if (lane == 0) out[(long long)t * ML_OUT + r0 + i] = v;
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
        const float* __restrict__ xd, int xrows, const unsigned* __restrict__ cb, \
        unsigned char* __restrict__ iq, float* __restrict__ id, int irows \
    ) { ml_ffn_narrow_impl<FG, FU>(gate, up, ids, xq, xd, xrows, cb, iq, id, irows); }

#define ML_DOWN_NARROW(NAME, F) \
    extern "C" __global__ void NAME( \
        const unsigned char* __restrict__ down, const int* __restrict__ ids, \
        const float* __restrict__ weights, const unsigned char* __restrict__ iq, \
        const float* __restrict__ id, int irows, const unsigned* __restrict__ cb, \
        float* __restrict__ out \
    ) { ml_down_narrow_impl<F>(down, ids, weights, iq, id, irows, cb, out); }
