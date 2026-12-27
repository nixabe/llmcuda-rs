// -------------------------------------------------------------------------
// Activations as integers of 22 bits, and a sub-block of weights against 32.
// -------------------------------------------------------------------------
//
// `moe_kq`'s narrow form (`narrow_int.cuh`, which has why 22 bits): the
// activations are integers of 22 bits a block of 32 in three byte planes,
// three `dp4a` contract four weights, and the integer sums are exact.

// Rows of activations in planes: `x = d (65536 hi + 256 mid + lo)`. `q` is
// `[3][rows][k]` bytes, `hi` (signed), `mid` and `lo`; `d` a scale a block of
// 32 and, for Q4_K's minimum, a sum: `[2][rows][k / 32]`.
struct MlActs {
    const unsigned char* q;
    const float* d;
    int rows;
};

// A thread's 32 activations.
struct MlAct { unsigned h[8], m[8], l[8]; float d, sum; };

__device__ __forceinline__ void ml_load8(const unsigned char* __restrict__ p, unsigned v[8]) {
    const uint4 a = ((const uint4*)p)[0], b = ((const uint4*)p)[1];
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

// Block `u` of row `row`.
template<int KD>
__device__ __forceinline__ MlAct ml_act(const MlActs& x, int row, int u) {
    MlAct a;
    const long long plane = (long long)x.rows * KD;
    const unsigned char* const p = x.q + (long long)row * KD + 32 * u;
    ml_load8(p, a.h);
    ml_load8(p + plane, a.m);
    ml_load8(p + 2 * plane, a.l);
    const float* const d = x.d + ((long long)row * (KD / 32) + u);
    a.d = d[0];
    a.sum = ML_SUMS ? d[(long long)x.rows * (KD / 32)] : 0.0f;
    return a;
}

// A sub-block's weights as signed bytes, or Q4_K's codes; what its halves
// multiply them by; and Q4_K's `dmin * m`.
struct MlUnit { unsigned g[8]; float step[2], low; };

// Sub-block `i` of a record, the `j`-th of its row's eight.
template<int F>
__device__ __forceinline__ void ml_unpack(
    const MlRec& w, int i, int j, const unsigned char* __restrict__ book, MlUnit& u
) {
    if constexpr (ml_iq2(F)) {
        // A code and its sign over it select among six signed magnitudes.
        const unsigned signs = ml_signs<F>(w, i);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const unsigned codes = *(const unsigned*)(book + ml_code<F, 2>(w, 4 * i + m));
            const unsigned over = m < 2 ? signs << (2 - m) : signs >> (m - 2);
            const unsigned at = codes | (over & 0x44444444u);
            u.g[2 * m] = __byte_perm(0x002B1908u, 0x00D5E7F8u, at);
            u.g[2 * m + 1] = __byte_perm(0x002B1908u, 0x00D5E7F8u, at >> 16);
        }
    } else {
        #pragma unroll
        for (int m = 0; m < 4; ++m) ml_values<F>(w, i, m, book, u.g + 2 * m);
    }
    if constexpr (ml_coded(F) && !ml_iq2(F)) {
        const unsigned signs = ml_signs<F>(w, i);
        #pragma unroll
        for (int n = 0; n < 8; ++n) u.g[n] = ml_signed4(u.g[n], signs, n);
    }
    ml_steps<F>(w, i, j, 1.0f, u.step, u.low);
}

// `sum` and a sub-block against its activations. Every rounding is spelled
// out: the kernels of one row and of several must agree to the bit, and the
// compiler may fuse a product and a sum in one and not in the other.
template<int F>
__device__ __forceinline__ float ml_add(const MlUnit& w, const MlAct& a, float sum) {
    // Words of four weights whose sum stays inside an int: the largest
    // weight is 43 in IQ2, 62 in IQ3_XXS, 15 in IQ3_S and Q4_K, 12 in MXFP4
    // and 127 in IQ4_XS, and 128 in Q6_K, against 2^21. IQ2_S and Q6_K have
    // a scale a half.
    constexpr int SPAN = F == ML_IQ4XS || F == ML_Q6K ? 2 : F == ML_IQ3S || F == ML_Q4K || F == ML_MXFP4 ? 8 : 4;
    float part[2] = {0.0f, 0.0f};
    #pragma unroll
    for (int n = 0; n < 8; n += SPAN) {
        KqSum s = {0, 0, 0};
        #pragma unroll
        for (int m = n; m < n + SPAN; ++m) s = kq_dot4(w.g[m], a.h[m], a.m[m], a.l[m], s);
        part[ml_halved(F) ? n >> 2 : 0] += kq_value(s);
    }
    float v = __fmul_rn(part[0], w.step[0]);
    if constexpr (ml_halved(F)) v = __fmaf_rn(part[1], w.step[1], v);
    if constexpr (F == ML_Q4K) return sum + __fmaf_rn(-w.low, a.sum, __fmul_rn(v, a.d));
    return __fmaf_rn(v, a.d, sum);
}

// A lane's four sums over a row's quarters, on lanes 0 to 7.
__device__ __forceinline__ float4 ml_quarters(float4 v) {
    #pragma unroll
    for (int off = 16; off > 4; off >>= 1) {
        v.x += __shfl_xor_sync(0xffffffff, v.x, off);
        v.y += __shfl_xor_sync(0xffffffff, v.y, off);
        v.z += __shfl_xor_sync(0xffffffff, v.z, off);
        v.w += __shfl_xor_sync(0xffffffff, v.w, off);
    }
    return v;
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

