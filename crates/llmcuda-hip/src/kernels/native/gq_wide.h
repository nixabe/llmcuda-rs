// The vector-dot product for a pass of a few columns, for the formats that
// have a `gq_wide`: every one but Q6_K and the older 32-value blocks.
//
// gq_mv's lane contracts eight or sixteen values of one row a step: an IQ3
// block's scale, sign and high-bit bytes are read by four lanes each,
// sixteen bits at a time, and a row reads the whole of its columns'
// activations, two and a half times its own bytes. Here a lane takes
// thirty-two values, a q8_1 block, at a time, reads the codes of `NR` rows
// for it in whole words (`gq_codes32`, gq_codes.h), and contracts them all
// with the one load of the activations. The codebooks are looked up in
// shared memory, where llama.cpp's Vulkan shaders keep them.
//
// The products are gq_mv's, the same integer sums times the same scales; a
// row's floats are added in another order. That order is the wave's lanes'
// and the same at every `NC` and `NR`: a row's product with a column has
// the same bits however many columns or rows are beside it. (Rows of under
// sixteen superblocks of a K format are `gq_mv_rows`' at one column, whose
// order is its own, so `matmul_q8` keeps them from here at every width.)

// Four values of a grid, `g` their magnitudes, negated where bit `j` of `s`
// is set. A byte's negation is its complement and one, and the one is an
// addition of the four at once: no magnitude is zero, so none carries.
__device__ __forceinline__ int gq_grid_signed4(unsigned g, unsigned s) {
  const unsigned ones = ((s & 0xFu) * 0x00204081u) & 0x01010101u;
  // Left to itself the compiler makes one multiply by 255 of the next two,
  // of the full width and four times the price.
  unsigned high = ones << 8;
  __asm__("" : "+v"(high));
  return (int)((g ^ (high - ones)) + ones);
}

// `a b` for factors of 24 bits, said so that the compiler takes the 24-bit
// multiply, a quarter of the full one's price. A run's sum of 32 products
// is below 2^19, its scale below 2^6.
__device__ __forceinline__ int gq_mul24(int a, int b) {
  return ((a << 8) >> 8) * ((b << 8) >> 8);
}

template <int T> struct gq_wide;

template <>
struct gq_wide<21> {  // IQ3_S
  static constexpr int words = 512, qk = 256, sums = 0;
  static __device__ __forceinline__ unsigned entry(int i) { return hg_iq3s_grid[i]; }
  gq_codes32<21> c;
  template <int NC>
  __device__ __forceinline__ void add(const unsigned* grid, const int (*y)[8], const float* yd,
                                       const float* ys, const int (*)[4], float* acc) const {
    int sum[NC];
    for (int j = 0; j < NC; ++j) sum[j] = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const unsigned q = c.qs[l / 2] >> (16 * (l & 1));
      const unsigned g0 = grid[(q & 0xFF) | ((c.h << (8 - 2 * l)) & 256)];
      const unsigned g1 = grid[((q >> 8) & 0xFF) | ((c.h << (7 - 2 * l)) & 256)];
      const unsigned sg = c.signs >> (8 * l);
      const int v0 = gq_grid_signed4(g0, sg), v1 = gq_grid_signed4(g1, sg >> 4);
      for (int j = 0; j < NC; ++j)
        sum[j] = ggml_cuda_dp4a(v1, y[j][2 * l + 1], ggml_cuda_dp4a(v0, y[j][2 * l], sum[j]));
    }
    const int ls = 1 + 2 * ((c.sc >> (4 * (c.ib32 % 2))) & 0xF);
    for (int j = 0; j < NC; ++j) acc[j] += ((float)c.d * yd[j]) * (float)gq_mul24(sum[j], ls);
  }
};

template <>
struct gq_wide<18> {  // IQ3_XXS
  static constexpr int words = 256, qk = 256, sums = 0;
  static __device__ __forceinline__ unsigned entry(int i) { return hg_iq3xxs_grid[i]; }
  gq_codes32<18> c;
  template <int NC>
  __device__ __forceinline__ void add(const unsigned* grid, const int (*y)[8], const float* yd,
                                       const float* ys, const int (*)[4], float* acc) const {
    int sum[NC];
    for (int j = 0; j < NC; ++j) sum[j] = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const unsigned q = c.qs[l / 2] >> (16 * (l & 1));
      const unsigned s7 = (c.aux >> (7 * l)) & 127;
      const unsigned signs = s7 | ((__builtin_popcount(s7) & 1) << 7);
      const unsigned g0 = grid[q & 0xFF], g1 = grid[(q >> 8) & 0xFF];
      const unsigned sg = signs;
      const int v0 = gq_grid_signed4(g0, sg), v1 = gq_grid_signed4(g1, sg >> 4);
      for (int j = 0; j < NC; ++j)
        sum[j] = ggml_cuda_dp4a(v1, y[j][2 * l + 1], ggml_cuda_dp4a(v0, y[j][2 * l], sum[j]));
    }
    const int ls = 1 + 2 * (int)(c.aux >> 28);
    for (int j = 0; j < NC; ++j)
      acc[j] += ((float)c.d * yd[j]) * (float)gq_mul24(sum[j], ls) * 0.25f;
  }
};

template <int T>
struct gq_wide_k {  // Q4_K, Q5_K
  static constexpr int words = 0, qk = 256, sums = 1;
  gq_codes32<T> c;
  template <int NC>
  __device__ __forceinline__ void add(const unsigned*, const int (*y)[8], const float* yd,
                                       const float* ys, const int (*)[4], float* acc) const {
    int sum[NC];
    for (int j = 0; j < NC; ++j) sum[j] = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = (int)c.codes(i);
      for (int j = 0; j < NC; ++j) sum[j] = ggml_cuda_dp4a(q, y[j][i], sum[j]);
    }
    unsigned s6, m6;
    c.scale_min(s6, m6);
    const float d = (float)c.dm.x, m = (float)c.dm.y * (float)m6;
    for (int j = 0; j < NC; ++j)
      acc[j] += (d * yd[j]) * (float)gq_mul24(sum[j], (int)s6) - m * ys[j];
  }
};

// The IQ2 grids: an entry is eight magnitudes, two words, none zero.
template <int T, int ENTRIES>
struct gq_wide_iq2 {
  static constexpr int words = 2 * ENTRIES, qk = 256, sums = 0;
  gq_codes32<T> c;
  template <int NC>
  __device__ __forceinline__ void add(const unsigned* grid, const int (*y)[8], const float* yd,
                                       const float*, const int (*)[4], float* acc) const {
    int total[NC];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int sum[NC];
      for (int j = 0; j < NC; ++j) sum[j] = 0;
#pragma unroll
      for (int l = 2 * h; l < 2 * h + 2; ++l) {
        const unsigned* g = grid + 2 * c.index(l);
        const unsigned sg = c.signs(l);
        const int v0 = gq_grid_signed4(g[0], sg), v1 = gq_grid_signed4(g[1], sg >> 4);
        for (int j = 0; j < NC; ++j)
          sum[j] = ggml_cuda_dp4a(v1, y[j][2 * l + 1], ggml_cuda_dp4a(v0, y[j][2 * l], sum[j]));
      }
      const int ls = c.scale(h);
      for (int j = 0; j < NC; ++j)
        total[j] = h == 0 ? gq_mul24(sum[j], ls) : total[j] + gq_mul24(sum[j], ls);
    }
    for (int j = 0; j < NC; ++j)
      acc[j] += ((float)c.d * yd[j]) * (float)total[j] * 0.125f;
  }
};
__device__ __forceinline__ unsigned gq_word(unsigned long long g, int i) {
  return (unsigned)(g >> (32 * (i & 1)));
}
template <> struct gq_wide<16> : gq_wide_iq2<16, 256> {
  static __device__ __forceinline__ unsigned entry(int i) { return gq_word(hg_iq2xxs_grid[i / 2], i); }
};
template <> struct gq_wide<17> : gq_wide_iq2<17, 512> {
  static __device__ __forceinline__ unsigned entry(int i) { return gq_word(hg_iq2xs_grid[i / 2], i); }
};
template <> struct gq_wide<22> : gq_wide_iq2<22, 1024> {
  static __device__ __forceinline__ unsigned entry(int i) { return gq_word(hg_iq2s_grid[i / 2], i); }
};

// IQ1: the sum with `g + delta` in eighths, the delta's part from the
// activations' own sums of eight.
template <int T>
struct gq_wide_iq1 {
  static constexpr int words = 4096, qk = 256, sums = 2;
  static __device__ __forceinline__ unsigned entry(int i) { return gq_word(hg_iq1s_grid[i / 2], i); }
  gq_codes32<T> c;
  template <int NC>
  __device__ __forceinline__ void add(const unsigned* grid, const int (*y)[8], const float* yd,
                                       const float*, const int (*s8)[4], float* acc) const {
    int total[NC];
    for (int j = 0; j < NC; ++j) total[j] = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const unsigned* g = grid + 2 * c.index(l);
      const int g0 = (int)g[0], g1 = (int)g[1], ls = c.scale(l / 2), e = c.delta(l);
      for (int j = 0; j < NC; ++j) {
        const int dot = ggml_cuda_dp4a(g1, y[j][2 * l + 1], ggml_cuda_dp4a(g0, y[j][2 * l], 0));
        total[j] += gq_mul24(8 * dot + (e < 0 ? -s8[j][l] : s8[j][l]), ls);
      }
    }
    for (int j = 0; j < NC; ++j)
      acc[j] += ((float)c.d * yd[j]) * (float)total[j] * 0.125f;
  }
};
template <> struct gq_wide<19> : gq_wide_iq1<19> {};
template <> struct gq_wide<29> : gq_wide_iq1<29> {};

template <>
struct gq_wide<10> {  // Q2_K
  static constexpr int words = 0, qk = 256, sums = 2;
  gq_codes32<10> c;
  template <int NC>
  __device__ __forceinline__ void add(const unsigned*, const int (*y)[8], const float* yd,
                                       const float*, const int (*s8)[4], float* acc) const {
    int total[NC], mins[NC];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int sum[NC];
      for (int j = 0; j < NC; ++j) sum[j] = 0;
#pragma unroll
      for (int i = 4 * h; i < 4 * h + 4; ++i) {
        const int q = (int)c.codes(i);
        for (int j = 0; j < NC; ++j) sum[j] = ggml_cuda_dp4a(q, y[j][i], sum[j]);
      }
      const int s = c.scale(h), m = c.min_(h);
      for (int j = 0; j < NC; ++j) {
        const int a = gq_mul24(sum[j], s), b = gq_mul24(s8[j][2 * h] + s8[j][2 * h + 1], m);
        total[j] = h == 0 ? a : total[j] + a;
        mins[j] = h == 0 ? b : mins[j] + b;
      }
    }
    for (int j = 0; j < NC; ++j)
      acc[j] += ((float)c.dm.x * yd[j]) * (float)total[j] - ((float)c.dm.y * yd[j]) * (float)mins[j];
  }
};

template <>
struct gq_wide<11> {  // Q3_K
  static constexpr int words = 0, qk = 256, sums = 2;
  gq_codes32<11> c;
  template <int NC>
  __device__ __forceinline__ void add(const unsigned*, const int (*y)[8], const float* yd,
                                       const float*, const int (*s8)[4], float* acc) const {
    int total[NC];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int sum[NC];
      for (int j = 0; j < NC; ++j) sum[j] = -4 * (s8[j][2 * h] + s8[j][2 * h + 1]);
#pragma unroll
      for (int i = 4 * h; i < 4 * h + 4; ++i) {
        const int q = (int)c.codes(i);
        for (int j = 0; j < NC; ++j) sum[j] = ggml_cuda_dp4a(q, y[j][i], sum[j]);
      }
      const int s = c.scale(h);
      for (int j = 0; j < NC; ++j)
        total[j] = h == 0 ? gq_mul24(sum[j], s) : total[j] + gq_mul24(sum[j], s);
    }
    for (int j = 0; j < NC; ++j) acc[j] += ((float)c.d * yd[j]) * (float)total[j];
  }
};

// One scale a run and codes that are, less `bias`, the values' multiples.
template <int T, int QK, int BIAS>
struct gq_wide_run {
  static constexpr int words = 0, qk = QK, sums = BIAS ? 2 : 0;
  gq_codes32<T> c;
  __device__ __forceinline__ int scale() const {
    if constexpr (T == 23) return c.ls;
    return 1;
  }
  template <int NC>
  __device__ __forceinline__ void add(const unsigned*, const int (*y)[8], const float* yd,
                                       const float*, const int (*s8)[4], float* acc) const {
    int sum[NC];
    for (int j = 0; j < NC; ++j)
      sum[j] = BIAS ? -BIAS * (s8[j][0] + s8[j][1] + s8[j][2] + s8[j][3]) : 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = (int)c.codes(i);
      for (int j = 0; j < NC; ++j) sum[j] = ggml_cuda_dp4a(q, y[j][i], sum[j]);
    }
    for (int j = 0; j < NC; ++j)
      acc[j] += ((float)c.d * yd[j]) * (float)gq_mul24(sum[j], scale());
  }
};
template <> struct gq_wide<23> : gq_wide_run<23, 256, 0> {};
template <> struct gq_wide<42> : gq_wide_run<42, 64, 1> {};
template <> struct gq_wide<8> : gq_wide_run<8, 32, 0> {};

template <> struct gq_wide<12> : gq_wide_k<12> {};
template <> struct gq_wide<13> : gq_wide_k<13> {};

// `dst[c][r] (+)= sum_k W[r][k] x[c][k]` as gq_mv, a wave `NR` rows and
// `NC` columns.
template <int T, int NC, int NR>
__device__ __forceinline__ void gq_mvw(const uint8_t* __restrict__ vx, long long row_bytes,
                                       const block_q8_1* __restrict__ vy, long long y_stride,
                                       int ncols, float* __restrict__ dst, long long dst_stride,
                                       int nrows, int kblocks, int add) {
  __shared__ unsigned grid[gq_wide<T>::words + 1];
  if constexpr (gq_wide<T>::words > 0) {
    for (int i = threadIdx.x; i < gq_wide<T>::words; i += blockDim.x)
      grid[i] = gq_wide<T>::entry(i);
    __syncthreads();
  }
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int r0 = (blockIdx.x * (blockDim.x >> 5) + wave) * NR;
  if (r0 >= nrows) return;
  const int c0 = blockIdx.y * NC;
  const block_q8_1* yc[NC];
  for (int j = 0; j < NC; ++j) yc[j] = vy + (long long)((c0 + j < ncols) ? c0 + j : 0) * y_stride;
  const uint8_t* wr[NR];
  for (int r = 0; r < NR; ++r) wr[r] = vx + (long long)min(r0 + r, nrows - 1) * row_bytes;
  float acc[NR][NC];
  for (int r = 0; r < NR; ++r)
    for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;
  for (int b = lane; b < kblocks * (gq_wide<T>::qk / 32); b += 32) {
    gq_wide<T> w[NR];
    int y[NC][8];
    half2 ds[NC];
#pragma unroll
    for (int r = 0; r < NR; ++r) w[r].c.load(wr[r], b * 32);
#pragma unroll
    for (int j = 0; j < NC; ++j) {
      __builtin_memcpy(y[j], yc[j][b].qs, 32);
      ds[j] = yc[j][b].ds;
    }
    float yd[NC], ys[NC];
    int s8[NC][4];
    for (int j = 0; j < NC; ++j) {
      yd[j] = (float)ds[j].x;
      // The codes' own sum, for the formats with a minimum.
      int sum = 0;
      if constexpr (gq_wide<T>::sums == 1)
        for (int i = 0; i < 8; ++i) sum = ggml_cuda_dp4a(y[j][i], 0x01010101, sum);
      if constexpr (gq_wide<T>::sums == 2)
        for (int l = 0; l < 4; ++l)
          s8[j][l] = ggml_cuda_dp4a(y[j][2 * l + 1], 0x01010101,
                                    ggml_cuda_dp4a(y[j][2 * l], 0x01010101, 0));
      ys[j] = yd[j] * (float)sum;
    }
#pragma unroll
    for (int r = 0; r < NR; ++r) w[r].template add<NC>(grid, y, yd, ys, s8, acc[r]);
  }
  for (int r = 0; r < NR; ++r)
    for (int j = 0; j < NC; ++j) {
      const float s = gq_wave_sum(acc[r][j]);
      if (lane != 0 || r0 + r >= nrows || c0 + j >= ncols) continue;
      float* o = dst + (long long)(c0 + j) * dst_stride + r0 + r;
      *o = add ? *o + s : s;
    }
}

#define GQ_WIDE(T, NC, NR)                                                                    \
  extern "C" __global__ void gq_mvw_##T##_##NC(                                               \
      const uint8_t* __restrict__ vx, long long row_bytes, const block_q8_1* __restrict__ vy, \
      long long y_stride, int ncols, float* __restrict__ dst, long long dst_stride, int nrows,  \
      int kblocks, int add) {                                                                   \
    gq_mvw<T, NC, NR>(vx, row_bytes, vy, y_stride, ncols, dst, dst_stride, nrows, kblocks,    \
                      add);                                                                     \
  }
