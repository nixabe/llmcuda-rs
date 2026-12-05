
#define GEMM_GELU    1
#define GEMM_ACC     2
#define GEMM_PARTIAL 4

// NVRTC compiles without the toolkit headers, so no <math.h> INFINITY.
#define DEC_INF __int_as_float(0x7f800000)

// PyTorch's default GELU, the exact erf form (`ggml_gelu_erf`).
__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}

// Y[m][n] = epilogue(sum_k xin(m, k) * W[n][k]), with xin(m, k) = X[m][k] or,
// with `ln_stats`, the LayerNorm (X[m][k] - mean_m) * rstd_m * g[k] + b[k].
// Epilogue: + bias[n], then exact GELU (GEMM_GELU), then + Y[m][n]
// (GEMM_ACC). With GEMM_PARTIAL the raw sum of this split's K range is
// written to Y + z*M*N (ld N) for `dec_splitk_reduce`.
//
// Requires ldx, ldw, K and the split K length to be multiples of 4 and X, W
// 16-byte aligned: tiles load as float4 along K.
//
// Double-buffered through registers: the next tile's global loads are in
// flight while the current one is multiplied out of shared memory.
template <int BM, int BN, int BK, int TM, int TN>
__device__ __forceinline__ void gemm_nt(
    const float* __restrict__ X, long long ldx,
    const float* __restrict__ W, long long ldw,
    const float* __restrict__ bias,
    float* __restrict__ Y, long long ldy,
    int M, int N, int K, int kchunk,
    const float2* __restrict__ ln_stats, const float* __restrict__ ln_g, const float* __restrict__ ln_b,
    int flags)
{
    constexpr int NT = (BM / TM) * (BN / TN);
    constexpr int KQ = BK / 4;
    constexpr int A_IT = BM * KQ / NT;
    constexpr int B_IT = BN * KQ / NT;
    constexpr int AP = BM + 4;
    constexpr int BP = BN + 4;
    __shared__ __align__(16) float As[2][BK][AP];
    __shared__ __align__(16) float Bs[2][BK][BP];

    const int tid = threadIdx.x;
    const int tx = tid % (BN / TN), ty = tid / (BN / TN);
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int k_begin = blockIdx.z * kchunk;
    const int k_end = min(K, k_begin + kchunk);
    const int ktiles = (k_end - k_begin + BK - 1) / BK;

    float2 stat[A_IT];
    #pragma unroll
    for (int it = 0; it < A_IT; ++it) {
        int row = (tid + it * NT) / KQ;
        stat[it] = make_float2(0.0f, 1.0f);
        if (ln_stats && m0 + row < M) stat[it] = ln_stats[m0 + row];
    }

    float4 ra[A_IT], rb[B_IT];
    auto load = [&](int k0) {
        #pragma unroll
        for (int it = 0; it < A_IT; ++it) {
            int idx = tid + it * NT, row = idx / KQ, kq = (idx % KQ) * 4;
            int gm = m0 + row, gk = k0 + kq;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gm < M && gk < k_end) {
                v = *(const float4*)(X + (long long)gm * ldx + gk);
                if (ln_stats) {
                    float mu = stat[it].x, rs = stat[it].y;
                    v.x = (v.x - mu) * rs * ln_g[gk + 0] + ln_b[gk + 0];
                    v.y = (v.y - mu) * rs * ln_g[gk + 1] + ln_b[gk + 1];
                    v.z = (v.z - mu) * rs * ln_g[gk + 2] + ln_b[gk + 2];
                    v.w = (v.w - mu) * rs * ln_g[gk + 3] + ln_b[gk + 3];
                }
            }
            ra[it] = v;
        }
        #pragma unroll
        for (int it = 0; it < B_IT; ++it) {
            int idx = tid + it * NT, row = idx / KQ, kq = (idx % KQ) * 4;
            int gn = n0 + row, gk = k0 + kq;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (gn < N && gk < k_end) v = *(const float4*)(W + (long long)gn * ldw + gk);
            rb[it] = v;
        }
    };
    auto store = [&](int buf) {
        #pragma unroll
        for (int it = 0; it < A_IT; ++it) {
            int idx = tid + it * NT, row = idx / KQ, kq = (idx % KQ) * 4;
            As[buf][kq + 0][row] = ra[it].x;
            As[buf][kq + 1][row] = ra[it].y;
            As[buf][kq + 2][row] = ra[it].z;
            As[buf][kq + 3][row] = ra[it].w;
        }
        #pragma unroll
        for (int it = 0; it < B_IT; ++it) {
            int idx = tid + it * NT, row = idx / KQ, kq = (idx % KQ) * 4;
            Bs[buf][kq + 0][row] = rb[it].x;
            Bs[buf][kq + 1][row] = rb[it].y;
            Bs[buf][kq + 2][row] = rb[it].z;
            Bs[buf][kq + 3][row] = rb[it].w;
        }
    };

    float acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    if (ktiles > 0) {
        load(k_begin);
        store(0);
    }
    __syncthreads();
    for (int t = 0; t < ktiles; ++t) {
        const int cur = t & 1;
        if (t + 1 < ktiles) load(k_begin + (t + 1) * BK);
        #pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            float a[TM], b[TN];
            #pragma unroll
            for (int g = 0; g < TM / 4; ++g) {
                float4 v = *(const float4*)&As[cur][kk][g * (BM / (TM / 4)) + ty * 4];
                a[g * 4 + 0] = v.x; a[g * 4 + 1] = v.y; a[g * 4 + 2] = v.z; a[g * 4 + 3] = v.w;
            }
            #pragma unroll
            for (int g = 0; g < TN / 4; ++g) {
                float4 v = *(const float4*)&Bs[cur][kk][g * (BN / (TN / 4)) + tx * 4];
                b[g * 4 + 0] = v.x; b[g * 4 + 1] = v.y; b[g * 4 + 2] = v.z; b[g * 4 + 3] = v.w;
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        if (t + 1 < ktiles) store(cur ^ 1);
        __syncthreads();
    }

    float* Yp = (flags & GEMM_PARTIAL) ? Y + (long long)blockIdx.z * M * N : Y;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int m = m0 + (i / 4) * (BM / (TM / 4)) + ty * 4 + (i % 4);
        if (m >= M) continue;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int n = n0 + (j / 4) * (BN / (TN / 4)) + tx * 4 + (j % 4);
            if (n >= N) continue;
            float v = acc[i][j];
            if (flags & GEMM_PARTIAL) {
                Yp[(long long)m * N + n] = v;
            } else {
                if (bias) v += bias[n];
                if (flags & GEMM_GELU) v = gelu_erf(v);
                long long at = (long long)m * ldy + n;
                if (flags & GEMM_ACC) v += Y[at];
                Y[at] = v;
            }
        }
    }
}

// One query tile (16 rows) of one head against a contiguous key range, with
// an online softmax: no [queries][keys] buffer exists at any width. Eight
// lanes own a query; each scores keys `kl + 8j` of a 32-key tile and then
// accumulates dims `32g + 4kl ..+4` of that query's output.
//
// With `part == 0` the block owns every key and writes the normalized output.
// Otherwise it writes its unnormalized accumulator and (max, sum) to `part`
// for `dec_attention_combine`.
template <int DH>
__device__ __forceinline__ void attention_tile(
    const float* __restrict__ Q, long long ldq,
    const float* __restrict__ Kp, long long ldk,
    const float* __restrict__ Vp, long long ldv,
    float* __restrict__ O, long long ldo,
    float* __restrict__ part,
    int nq, int nk, int heads, int chunk, float scale)
{
    constexpr int QT = 16, KT = 32, NT = 128, DQ = DH / 4, DP = DH + 4, KJ = KT / 8, DG = DH / 32;
    __shared__ __align__(16) float Qs[QT][DP];
    __shared__ __align__(16) float Ks[KT][DP];
    __shared__ __align__(16) float Vs[KT][DH];
    __shared__ float Ps[QT][KT];

    const int tid = threadIdx.x, qi = tid >> 3, kl = tid & 7;
    const int q0 = blockIdx.x * QT, h = blockIdx.y, z = blockIdx.z;
    const int kbeg = z * chunk, kend = min(nk, kbeg + chunk);

    for (int idx = tid; idx < QT * DQ; idx += NT) {
        int r = idx / DQ, c = (idx % DQ) * 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (q0 + r < nq) v = *(const float4*)(Q + (long long)(q0 + r) * ldq + h * DH + c);
        Qs[r][c + 0] = v.x * scale; Qs[r][c + 1] = v.y * scale;
        Qs[r][c + 2] = v.z * scale; Qs[r][c + 3] = v.w * scale;
    }

    float m = -DEC_INF, l = 0.0f;
    float o[DG * 4];
    #pragma unroll
    for (int t = 0; t < DG * 4; ++t) o[t] = 0.0f;

    for (int k0 = kbeg; k0 < kend; k0 += KT) {
        __syncthreads();
        for (int idx = tid; idx < KT * DQ; idx += NT) {
            int r = idx / DQ, c = (idx % DQ) * 4;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f), vv = kv;
            if (k0 + r < kend) {
                kv = *(const float4*)(Kp + (long long)(k0 + r) * ldk + h * DH + c);
                vv = *(const float4*)(Vp + (long long)(k0 + r) * ldv + h * DH + c);
            }
            *(float4*)&Ks[r][c] = kv;
            *(float4*)&Vs[r][c] = vv;
        }
        __syncthreads();

        float s[KJ];
        #pragma unroll
        for (int j = 0; j < KJ; ++j) s[j] = 0.0f;
        #pragma unroll 4
        for (int d = 0; d < DH; d += 4) {
            float4 qv = *(const float4*)&Qs[qi][d];
            #pragma unroll
            for (int j = 0; j < KJ; ++j) {
                float4 kv = *(const float4*)&Ks[kl + 8 * j][d];
                s[j] += qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
            }
        }
        float mx = -DEC_INF;
        #pragma unroll
        for (int j = 0; j < KJ; ++j) {
            if (k0 + kl + 8 * j >= kend) s[j] = -DEC_INF;
            mx = fmaxf(mx, s[j]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        const float mnew = fmaxf(m, mx);
        const float alpha = expf(m - mnew);
        float ps = 0.0f;
        #pragma unroll
        for (int j = 0; j < KJ; ++j) {
            float p = expf(s[j] - mnew);
            Ps[qi][kl + 8 * j] = p;
            ps += p;
        }
        ps += __shfl_xor_sync(0xffffffffu, ps, 1);
        ps += __shfl_xor_sync(0xffffffffu, ps, 2);
        ps += __shfl_xor_sync(0xffffffffu, ps, 4);
        l = l * alpha + ps;
        m = mnew;
        #pragma unroll
        for (int t = 0; t < DG * 4; ++t) o[t] *= alpha;
        // Row `qi` of Ps is written and read by the same eight lanes.
        __syncwarp();
        #pragma unroll 4
        for (int j = 0; j < KT; ++j) {
            float p = Ps[qi][j];
            #pragma unroll
            for (int g = 0; g < DG; ++g) {
                float4 v = *(const float4*)&Vs[j][g * 32 + kl * 4];
                o[g * 4 + 0] += p * v.x; o[g * 4 + 1] += p * v.y;
                o[g * 4 + 2] += p * v.z; o[g * 4 + 3] += p * v.w;
            }
        }
    }

    const int q = q0 + qi;
    if (q >= nq) return;
    if (part == 0) {
        float inv = 1.0f / l;
        float* out = O + (long long)q * ldo + h * DH;
        #pragma unroll
        for (int g = 0; g < DG; ++g)
            #pragma unroll
            for (int t = 0; t < 4; ++t) out[g * 32 + kl * 4 + t] = o[g * 4 + t] * inv;
    } else {
        long long slot = ((long long)z * nq + q) * heads + h;
        float* acc = part + slot * DH;
        #pragma unroll
        for (int g = 0; g < DG; ++g)
            #pragma unroll
            for (int t = 0; t < 4; ++t) acc[g * 32 + kl * 4 + t] = o[g * 4 + t];
        if (kl == 0) {
            float* ml = part + (long long)gridDim.z * nq * heads * DH + slot * 2;
            ml[0] = m;
            ml[1] = l;
        }
    }
}

extern "C" {

__global__ void __launch_bounds__(256, 2) dec_gemm_128(
    const float* X, long long ldx, const float* W, long long ldw, const float* bias,
    float* Y, long long ldy, int M, int N, int K, int kchunk,
    const float2* ln_stats, const float* ln_g, const float* ln_b, int flags)
{
    gemm_nt<128, 128, 8, 8, 8>(X, ldx, W, ldw, bias, Y, ldy, M, N, K, kchunk, ln_stats, ln_g, ln_b, flags);
}

__global__ void __launch_bounds__(256) dec_gemm_64(
    const float* X, long long ldx, const float* W, long long ldw, const float* bias,
    float* Y, long long ldy, int M, int N, int K, int kchunk,
    const float2* ln_stats, const float* ln_g, const float* ln_b, int flags)
{
    gemm_nt<64, 64, 16, 4, 4>(X, ldx, W, ldw, bias, Y, ldy, M, N, K, kchunk, ln_stats, ln_g, ln_b, flags);
}

// Sum the split-K partials in split order, then the GEMM epilogue.
__global__ void dec_splitk_reduce(
    const float* __restrict__ part, int splits, int M, int N,
    const float* __restrict__ bias, float* __restrict__ Y, long long ldy, int flags)
{
    long long total = (long long)M * N;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        float v = 0.0f;
        for (int z = 0; z < splits; ++z) v += part[z * total + i];
        int m = (int)(i / N), n = (int)(i % N);
        if (bias) v += bias[n];
        if (flags & GEMM_GELU) v = gelu_erf(v);
        long long at = (long long)m * ldy + n;
        if (flags & GEMM_ACC) v += Y[at];
        Y[at] = v;
    }
}

__global__ void __launch_bounds__(128) dec_attention_32(
    const float* Q, long long ldq, const float* K, long long ldk, const float* V, long long ldv,
    float* O, long long ldo, float* part, int nq, int nk, int heads, int chunk, float scale)
{
    attention_tile<32>(Q, ldq, K, ldk, V, ldv, O, ldo, part, nq, nk, heads, chunk, scale);
}

__global__ void __launch_bounds__(128) dec_attention_64(
    const float* Q, long long ldq, const float* K, long long ldk, const float* V, long long ldv,
    float* O, long long ldo, float* part, int nq, int nk, int heads, int chunk, float scale)
{
    attention_tile<64>(Q, ldq, K, ldk, V, ldv, O, ldo, part, nq, nk, heads, chunk, scale);
}

__global__ void __launch_bounds__(128) dec_attention_128(
    const float* Q, long long ldq, const float* K, long long ldk, const float* V, long long ldv,
    float* O, long long ldo, float* part, int nq, int nk, int heads, int chunk, float scale)
{
    attention_tile<128>(Q, ldq, K, ldk, V, ldv, O, ldo, part, nq, nk, heads, chunk, scale);
}

}
