// Matrix-vector products over ggml-format weights, and what a routed MoE
// and a gated attention layer need around them, on this backend.
//
// The weights are read in the file's own block layout (`gq_common.h`): no
// repack, no widening. Activations are quantized to q8_1 first, 32 values
// an int8 block with a binary16 scale and sum, as llama.cpp's
// `quantize_q8_1` does, and contracted with llama.cpp's integer vector dots
// (`gq_vecdot.h`), four products an instruction. The kernel around them is
// llama.cpp's `mul_mat_vec_q` (`ggml-cuda/mmvq.cu`) cut to what this engine
// launches: a block owns `RPB` weight rows for `NC` activation columns, its
// `NW` waves split the row's blocks, and the partial sums are added in wave
// order. Each entry point is one (format, columns) instance; the launcher
// asks for the instances a model's formats need (`gq/mod.rs`).
//
// Products are those of quantized activations, as llama.cpp's are, so a
// projection agrees with an fp32 one to the activations' quantization —
// about one part in a few hundred — not bit for bit.

#define GQ_WAVE 32
#define GQ_INF __builtin_inff()

// A format's shape: elements and bytes a block, ints of quants a block
// (`qi`), ints a vector dot reads (`vdr`), and the dot itself.
template <int T> struct gq_traits;

#define GQ_TRAITS(CODE, BLOCK, QK_, QI_, VDR_, DOT)                                         \
  template <> struct gq_traits<CODE> {                                                       \
    static constexpr int qk = QK_;                                                           \
    static constexpr int qi = QI_;                                                           \
    static constexpr int vdr = VDR_;                                                         \
    static constexpr int bytes = sizeof(BLOCK);                                              \
    static __device__ __forceinline__ float dot(const void* vx, const block_q8_1* y, int kbx, \
                                                int iqs) {                                   \
      return DOT(vx, y, kbx, iqs);                                                           \
    }                                                                                        \
  };

// The codes are ggml's type ids.
GQ_TRAITS(2, block_q4_0, QK4_0, QI4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1)
GQ_TRAITS(3, block_q4_1, QK4_1, QI4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1)
GQ_TRAITS(6, block_q5_0, QK5_0, QI5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1)
GQ_TRAITS(7, block_q5_1, QK5_1, QI5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1)
GQ_TRAITS(8, block_q8_0, QK8_0, QI8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1)
GQ_TRAITS(10, block_q2_K, QK_K, QI2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1)
GQ_TRAITS(11, block_q3_K, QK_K, QI3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1)
GQ_TRAITS(12, block_q4_K, QK_K, QI4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1)
GQ_TRAITS(13, block_q5_K, QK_K, QI5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1)
GQ_TRAITS(14, block_q6_K, QK_K, QI6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1)
GQ_TRAITS(16, block_iq2_xxs, QK_K, QI2_XXS, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1)
GQ_TRAITS(17, block_iq2_xs, QK_K, QI2_XS, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1)
GQ_TRAITS(18, block_iq3_xxs, QK_K, QI3_XXS, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1)
GQ_TRAITS(20, block_iq4_nl, QK4_NL, QI4_NL, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1)
GQ_TRAITS(21, block_iq3_s, QK_K, QI3_S, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1)
GQ_TRAITS(22, block_iq2_s, QK_K, QI2_S, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1)
GQ_TRAITS(23, block_iq4_xs, QK_K, QI4_XS, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1)

// Waves a block, after llama.cpp's RDNA4 table (`calc_nwarps`): eight for
// one column of a format whose dot is cheap, one otherwise — the IQ dots'
// table lookups regress with more waves in flight.
template <int T, int NC> constexpr int gq_waves() {
  if (NC != 1) return 1;
  switch (T) {
    case 2: case 3: case 6: case 7: case 8: case 10: case 12: case 13: case 14: case 20: case 23:
      return 8;
    default:
      return 1;
  }
}

__device__ __forceinline__ float gq_wave_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float gq_wave_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// The sum of `v` over a block of whole waves (at most 1,024 threads), on
// every thread. `red` is 32 floats of shared scratch, free on entry.
__device__ __forceinline__ float gq_block_sum(float v, float* red) {
  const int j = threadIdx.x;
  const float s = gq_wave_sum(v);
  if ((j & 31) == 0) red[j >> 5] = s;
  __syncthreads();
  if (j < 32) {
    float r = j < (int)(blockDim.x >> 5) ? red[j] : 0.0f;
    r = gq_wave_sum(r);
    if (j == 0) red[0] = r;
  }
  __syncthreads();
  const float total = red[0];
  __syncthreads();
  return total;
}

// The exclusive prefix of `v` over a block's threads in order, and its total
// in `*total`. `sh` is 32 words of shared scratch, free on entry and on
// return.
__device__ __forceinline__ unsigned gq_block_scan(unsigned v, unsigned* sh, unsigned* total) {
  const int j = threadIdx.x, lane = j & 31, w = j >> 5, nw = (int)(blockDim.x >> 5);
  unsigned inc = v;
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned n = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += n;
  }
  if (lane == 31) sh[w] = inc;
  __syncthreads();
  unsigned before = 0u, all = 0u;
  for (int c = 0; c < nw; ++c) {
    const unsigned x = sh[c];
    if (c < w) before += x;
    all += x;
  }
  __syncthreads();
  *total = all;
  return before + inc - v;
}

// A wave's lanes each add one to bin `bin` of `hist` (shared memory) where
// `counted`: the lanes of a bin are counted together, a ballot a distinct
// bin, and one lane adds each count. The scores crowd a few bytes (a byte
// of a float is mostly its exponent), and a lane's atomic a score
// serialized 32 deep on a bin.
__device__ __forceinline__ void gq_wave_count(unsigned* hist, unsigned bin, bool counted) {
  unsigned pending = (unsigned)__builtin_amdgcn_ballot_w32(counted);
  while (pending != 0u) {
    const int leader = __builtin_ctz(pending);
    const unsigned leader_bin = __shfl_sync(0xffffffffu, bin, leader);
    const unsigned peers = (unsigned)__builtin_amdgcn_ballot_w32(counted && bin == leader_bin);
    if ((int)(threadIdx.x & 31) == leader)
      __atomic_fetch_add(&hist[leader_bin], (unsigned)__popc(peers), __ATOMIC_RELAXED);
    pending &= ~peers;
  }
}


__device__ __forceinline__ float gq_silu(float x) { return x / (1.0f + expf(-x)); }

// Which of a position's `(t, h, w)` rotary pair `j` reads: `h` for a pair
// one past a multiple of three below `3 * s1`, `w` for one two past below
// `3 * s2`, `t` otherwise — `llmcuda_kernels::mrope::apply_imrope`'s
// choice, the sections being the model's. For text the three are equal.
__device__ __forceinline__ int gq_mrope_position(const int* __restrict__ triple, int j, int s1,
                                                 int s2) {
  if (j % 3 == 1 && j < 3 * s1) return triple[1];
  if (j % 3 == 2 && j < 3 * s2) return triple[2];
  return triple[0];
}
__device__ __forceinline__ float gq_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- activations -----------------------------------------------------------

// A wave's 32 values as the q8_1 block `out`.
__device__ __forceinline__ void gq_store_q8_1(block_q8_1* out, float xi) {
  const int lane = threadIdx.x & 31;
  const float amax = gq_wave_max(fabsf(xi));
  const float sum = gq_wave_sum(xi);
  const float d = amax / 127.0f;
  out->qs[lane] = amax == 0.0f ? (int8_t)0 : (int8_t)roundf(xi / d);
  if (lane == 0) {
    out->ds.x = (half)d;
    out->ds.y = (half)sum;
  }
}

// `x` is `[ncols][ldx]` fp32; `y` is `[ncols][K / 32]` q8_1 blocks. One wave
// a block of 32 values: `d = amax / 127`, `q = round(x / d)`, and the block
// keeps `d` and the sum of the unquantized values, as llama.cpp's does.
extern "C" __global__ void gq_quantize_q8_1(const float* __restrict__ x, block_q8_1* __restrict__ y,
                                            int K, long long ldx, int ncols) {
  const int lane = threadIdx.x & 31;
  const long long blk = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int per_col = K / QK8_1;
  if (blk >= (long long)per_col * ncols) return;
  const long long col = blk / per_col;
  const int b = (int)(blk % per_col);
  const float xi = x[col * ldx + (long long)b * QK8_1 + lane];
  gq_store_q8_1(y + col * per_col + b, xi);
}

// ---- dense ----------------------------------------------------------------

// `dst[c][r] (+)= sum_k W[r][k] x[c][k]` for rows `r < nrows` and columns
// `c < ncols` of the group `blockIdx.y` of `NC`. `W` is `nrows` rows of
// `row_bytes`; `y` is a column of `kblocks * qk / 32` q8_1 blocks every
// `y_stride` blocks. A column past `ncols` reads column 0 and is not
// stored. `add` accumulates into `dst` instead of overwriting it.
template <int T, int NC>
__device__ __forceinline__ void gq_mv(const uint8_t* __restrict__ vx, long long row_bytes,
                                      const block_q8_1* __restrict__ vy, long long y_stride,
                                      int ncols, float* __restrict__ dst, long long dst_stride,
                                      int nrows, int kblocks, int add) {
  typedef gq_traits<T> tr;
  constexpr int NW = gq_waves<T, NC>();
  constexpr int qi = tr::qi, vdr = tr::vdr, qk = tr::qk;
  constexpr int per_iter = vdr * NW * GQ_WAVE / qi;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int tid = threadIdx.x;
  int row = blockIdx.x;
  const bool row_ok = row < nrows;
  if (!row_ok) row = nrows - 1;
  const int c0 = blockIdx.y * NC;
  const block_q8_1* ycol[NC];
  for (int j = 0; j < NC; ++j) ycol[j] = vy + (long long)((c0 + j < ncols) ? c0 + j : 0) * y_stride;
  const uint8_t* wrow = vx + (long long)row * row_bytes;

  float acc[NC];
  for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
  for (int kbx = tid / (qi / vdr); kbx < kblocks; kbx += per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (tid % (qi / vdr));
    for (int j = 0; j < NC; ++j) acc[j] += tr::dot(wrow, ycol[j] + kby, kbx, kqs);
  }

  __shared__ float part[NW > 1 ? NW - 1 : 1][NC][GQ_WAVE];
  if (NW > 1) {
    if (wave > 0)
      for (int j = 0; j < NC; ++j) part[wave - 1][j][lane] = acc[j];
    __syncthreads();
    if (wave > 0) return;
    for (int w = 0; w < NW - 1; ++w)
      for (int j = 0; j < NC; ++j) acc[j] += part[w][j][lane];
  }
  for (int j = 0; j < NC; ++j) acc[j] = gq_wave_sum(acc[j]);
  if (lane == 0 && row_ok) {
    for (int j = 0; j < NC; ++j) {
      if (c0 + j >= ncols) break;
      float* o = dst + (long long)(c0 + j) * dst_stride + row;
      *o = add ? *o + acc[j] : acc[j];
    }
  }
}

// One column against rows too short to keep a block of `gq_waves` busy: a
// group of `G` lanes (16 or 32, at least the format's lanes a block) a row,
// `blockDim.x / G` rows a block. Same dots in the same per-lane order as
// gq_mv, summed across the group by shuffles.
template <int T, int G>
__device__ __forceinline__ void gq_mv_rows(const uint8_t* __restrict__ vx, long long row_bytes,
                                           const block_q8_1* __restrict__ vy,
                                           float* __restrict__ dst, int nrows, int kblocks,
                                           int add) {
  typedef gq_traits<T> tr;
  constexpr int qi = tr::qi, vdr = tr::vdr, qk = tr::qk;
  constexpr int lanes = qi / vdr;
  constexpr int per_iter = G / lanes;
  static_assert(G >= lanes && G <= 32, "a group holds a block's lanes, within a wave");
  const int sub = threadIdx.x % G;
  const int row = blockIdx.x * (blockDim.x / G) + threadIdx.x / G;
  const bool ok = row < nrows;
  const uint8_t* wrow = vx + (long long)(ok ? row : 0) * row_bytes;
  float acc = 0.0f;
  if (ok) {
    for (int kbx = sub / lanes; kbx < kblocks; kbx += per_iter) {
      acc += tr::dot(wrow, vy + kbx * (qk / QK8_1), kbx, vdr * (sub % lanes));
    }
  }
  for (int o = G / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (ok && sub == 0) {
    float* o = dst + row;
    *o = add ? *o + acc : acc;
  }
}

#define GQ_ROWS(T, G)                                                                         \
  extern "C" __global__ void gq_mvr_##T##_##G(const uint8_t* __restrict__ vx,                 \
                                              long long row_bytes,                            \
                                              const block_q8_1* __restrict__ vy,              \
                                              float* __restrict__ dst, int nrows, int kblocks,  \
                                              int add) {                                      \
    gq_mv_rows<T, G>(vx, row_bytes, vy, dst, nrows, kblocks, add);                            \
  }

#define GQ_DENSE(T, NC)                                                                       \
  extern "C" __global__ void gq_mv_##T##_##NC(                                                \
      const uint8_t* __restrict__ vx, long long row_bytes, const block_q8_1* __restrict__ vy, \
      long long y_stride, int ncols, float* __restrict__ dst, long long dst_stride, int nrows,  \
      int kblocks, int add) {                                                                   \
    gq_mv<T, NC>(vx, row_bytes, vy, y_stride, ncols, dst, dst_stride, nrows, kblocks, add);   \
  }

// ---- float weights ----------------------------------------------------------

// `dst[c][r] (+)= sum_k W[r][k] x[c][k]` for an F32 (FT 0), F16 (1) or BF16
// (2) weight of `nrows` rows of `K`, with fp32 activations `[ncols][ldx]`.
// A wave a row, four rows a block, `NC` columns of group `blockIdx.y`.
template <int FT>
__device__ __forceinline__ float gq_wf(const void* w, long long i) {
  if (FT == 0) return ((const float*)w)[i];
  if (FT == 1) return (float)((const half*)w)[i];
  const unsigned int b = ((const uint16_t*)w)[i];
  return __uint_as_float(b << 16);
}

template <int FT, int NC>
__device__ __forceinline__ void gq_fmv(const void* __restrict__ w, const float* __restrict__ x,
                                       long long ldx, int ncols, float* __restrict__ dst,
                                       long long dst_stride, int nrows, int K, int add) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= nrows) return;
  const int c0 = blockIdx.y * NC;
  const float* xc[NC];
  for (int j = 0; j < NC; ++j) xc[j] = x + (long long)((c0 + j < ncols) ? c0 + j : 0) * ldx;
  const long long base = (long long)row * K;
  float acc[NC];
  for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
  for (int k = lane; k < K; k += 32) {
    const float wv = gq_wf<FT>(w, base + k);
    for (int j = 0; j < NC; ++j) acc[j] = fmaf(wv, xc[j][k], acc[j]);
  }
  for (int j = 0; j < NC; ++j) acc[j] = gq_wave_sum(acc[j]);
  if (lane == 0) {
    for (int j = 0; j < NC; ++j) {
      if (c0 + j >= ncols) break;
      float* o = dst + (long long)(c0 + j) * dst_stride + row;
      *o = add ? *o + acc[j] : acc[j];
    }
  }
}

// One column: a block a row, each thread sixteen bytes of the row at a
// time (four f32 or eight f16 / bf16 values), the row's sum a block
// reduction. For rows few enough or short enough that a wave a row leaves
// the device waiting on one wave's loads. `K` a multiple of the sixteen
// bytes' values, the rows sixteen-byte aligned.
typedef unsigned gq_u4 __attribute__((ext_vector_type(4)));

template <int FT>
__device__ __forceinline__ void gq_fmv_row(const void* __restrict__ w,
                                           const float* __restrict__ x,
                                           float* __restrict__ dst, int K, int add) {
  __shared__ float red[32];
  constexpr int ES = FT == 0 ? 4 : 2;
  constexpr int VEC = 16 / ES;
  const long long row = blockIdx.x;
  const char* wr = (const char*)w + row * (long long)K * ES;
  float acc = 0.0f;
  for (int k = threadIdx.x * VEC; k < K; k += blockDim.x * VEC) {
    const gq_u4 raw = *(const gq_u4*)(wr + (long long)k * ES);
    float wv[VEC];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned u = raw[i];
      if (FT == 0) {
        wv[i] = __uint_as_float(u);
      } else if (FT == 1) {
        wv[2 * i] = (float)__builtin_bit_cast(half, (unsigned short)(u & 0xffffu));
        wv[2 * i + 1] = (float)__builtin_bit_cast(half, (unsigned short)(u >> 16));
      } else {
        wv[2 * i] = __uint_as_float(u << 16);
        wv[2 * i + 1] = __uint_as_float(u & 0xffff0000u);
      }
    }
#pragma unroll
    for (int i = 0; i < VEC; ++i) acc = fmaf(wv[i], x[k + i], acc);
  }
  const float total = gq_block_sum(acc, red);
  if (threadIdx.x == 0) dst[row] = add ? dst[row] + total : total;
}

#define GQ_FLOAT_ROW(NAME, FT)                                                             \
  extern "C" __global__ void gq_fmv_row_##NAME(const void* __restrict__ w,                \
                                               const float* __restrict__ x,               \
                                               float* __restrict__ dst, int K, int add) { \
    gq_fmv_row<FT>(w, x, dst, K, add);                                                    \
  }

GQ_FLOAT_ROW(f32, 0)
GQ_FLOAT_ROW(f16, 1)
GQ_FLOAT_ROW(bf16, 2)

#define GQ_FLOAT(NAME, FT, NC)                                                                \
  extern "C" __global__ void gq_fmv_##NAME##_##NC(                                            \
      const void* __restrict__ w, const float* __restrict__ x, long long ldx, int ncols,      \
      float* __restrict__ dst, long long dst_stride, int nrows, int K, int add) {             \
    gq_fmv<FT, NC>(w, x, ldx, ncols, dst, dst_stride, nrows, K, add);                         \
  }

GQ_FLOAT(f32, 0, 1)
GQ_FLOAT(f32, 0, 2)
GQ_FLOAT(f32, 0, 3)
GQ_FLOAT(f32, 0, 4)
GQ_FLOAT(f32, 0, 8)
GQ_FLOAT(f16, 1, 1)
GQ_FLOAT(f16, 1, 2)
GQ_FLOAT(f16, 1, 3)
GQ_FLOAT(f16, 1, 4)
GQ_FLOAT(f16, 1, 8)
GQ_FLOAT(bf16, 2, 1)
GQ_FLOAT(bf16, 2, 2)
GQ_FLOAT(bf16, 2, 3)
GQ_FLOAT(bf16, 2, 4)
GQ_FLOAT(bf16, 2, 8)

// ---- elementwise -------------------------------------------------------------

// `out[i] = silu(gate[i]) * up[i]`, `n` values.
// `gate = silu(gate) * up` in place over `ncols` rows of `K`, a row every
// `stride` floats from `x` with its `up` at `x + K`; with `y`, the q8_1 of
// the result as well, as gq_quantize_q8_1 makes it. A wave a run of 32.
extern "C" __global__ void gq_swiglu_rows(float* __restrict__ x, int K, long long stride,
                                          int ncols, block_q8_1* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const long long blk = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int per_col = K / QK8_1;
  if (blk >= (long long)per_col * ncols) return;
  float* at = x + (blk / per_col) * stride + (blk % per_col) * QK8_1 + lane;
  const float v = gq_silu(at[0]) * at[K];
  at[0] = v;
  if (y != nullptr) gq_store_q8_1(y + blk, v);
}

extern "C" __global__ void gq_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                                     float* __restrict__ out, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = gq_silu(gate[i]) * up[i];
}
