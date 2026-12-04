// The vision tower's binary16 GEMMs, on the wave matrix multiply.
//
// The CUDA backend hands the tower's three contractions to its vendor
// library. This backend has no library, so they are one kernel here:
//
//   c[z][m][n] = half(alpha * sum_k a[z][m][k] * b[z][n][k]
//                     + beta * c[z][m][n] + bias[n])
//
// with every operand binary16, the sum accumulated in fp32 and the result
// rounded once on store. Element (z, m, k) of `a` is at
// `a + z * a_batch + m * a_row + k`, (z, n, k) of `b` at
// `b + z * b_batch + n * b_row + k * b_col`, and (z, m, n) of `c` at
// `c + z * c_batch + m * c_row + n`: a projection, the per-head scores and
// the per-head output are each one choice of strides (vision_gemm.rs).
//
// `vis_gemm_rows` needs `b_col == 1`: a lane's operand is then eight
// consecutive `k` of one row as stored (wmma.h). `vis_gemm_cols` takes any
// `b_col` and gathers them one at a time, which is what `P V` needs: its
// contraction runs down the value rows, across the stored axis.
//
// grid: (ceil(N / 32), ceil(M / 32), batch). block: one wave, which owns a
// 32 x 32 tile of the output and walks the whole contraction for it.

template <bool COLS>
__device__ __forceinline__ void vis_gemm(
    const unsigned short* __restrict__ a, const unsigned short* __restrict__ b,
    unsigned short* __restrict__ c, const unsigned short* __restrict__ bias, int M, int N, int K,
    long long a_row, long long a_batch, long long b_row, long long b_col, long long b_batch,
    long long c_row, long long c_batch, float alpha, float beta) {
  constexpr int T = 2;  // 16-wide tiles a wave owns, each way
  const int lane = threadIdx.x & 31;
  const int line = wm_line(lane), half = wm_half(lane);
  const int m0 = blockIdx.y * (16 * T), n0 = blockIdx.x * (16 * T);
  const long long z = blockIdx.z;
  a += z * a_batch;
  b += z * b_batch;
  c += z * c_batch;

  wm_v8f acc[T][T];
  for (int i = 0; i < T; ++i)
    for (int j = 0; j < T; ++j)
      for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

  for (int k16 = 0; k16 < K; k16 += 16) {
    const int k = k16 + half * 8;
    const bool whole = k + 8 <= K;
    wm_v8h av[T], bv[T];
    for (int i = 0; i < T; ++i) {
      const int m = m0 + i * 16 + line;
      av[i] = wm_zero_h8();
      if (m < M) {
        const unsigned short* p = a + (long long)m * a_row + k;
        if (whole) {
          av[i] = wm_load_h8(p);
        } else {
          for (int e = 0; e < 8; ++e)
            if (k + e < K) av[i][e] = __builtin_bit_cast(_Float16, p[e]);
        }
      }
    }
    for (int j = 0; j < T; ++j) {
      const int n = n0 + j * 16 + line;
      bv[j] = wm_zero_h8();
      if (n < N) {
        const unsigned short* p = b + (long long)n * b_row + (long long)k * b_col;
        if (!COLS && whole) {
          bv[j] = wm_load_h8(p);
        } else {
          for (int e = 0; e < 8; ++e)
            if (k + e < K) bv[j][e] = __builtin_bit_cast(_Float16, p[(long long)e * b_col]);
        }
      }
    }
    for (int i = 0; i < T; ++i)
      for (int j = 0; j < T; ++j) acc[i][j] = wm_mma(av[i], bv[j], acc[i][j]);
  }

  // A lane holds eight rows of one output column.
  for (int j = 0; j < T; ++j) {
    const int n = n0 + j * 16 + line;
    if (n >= N) continue;
    const float add = bias ? __llmcuda_h2f(bias[n]) : 0.0f;
    for (int i = 0; i < T; ++i) {
      for (int e = 0; e < 8; ++e) {
        const int m = m0 + i * 16 + half * 8 + e;
        if (m >= M) continue;
        unsigned short* at = c + (long long)m * c_row + n;
        float v = acc[i][j][e] * alpha;
        if (beta != 0.0f) v += beta * __llmcuda_h2f(*at);
        *at = __llmcuda_f2h(v + add);
      }
    }
  }
}

#define VIS_GEMM_ENTRY(NAME, COLS)                                                            \
  extern "C" __global__ void NAME(                                                            \
      const unsigned short* __restrict__ a, const unsigned short* __restrict__ b,             \
      unsigned short* __restrict__ c, const unsigned short* __restrict__ bias, int M, int N,  \
      int K, long long a_row, long long a_batch, long long b_row, long long b_col,            \
      long long b_batch, long long c_row, long long c_batch, float alpha, float beta) {       \
    vis_gemm<COLS>(a, b, c, bias, M, N, K, a_row, a_batch, b_row, b_col, b_batch, c_row,      \
                   c_batch, alpha, beta);                                                     \
  }

VIS_GEMM_ENTRY(vis_gemm_rows, false)
VIS_GEMM_ENTRY(vis_gemm_cols, true)
