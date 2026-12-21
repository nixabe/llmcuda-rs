// Products over ggml-format weights on the wave matrix multiply.
//
// The prefill counterpart of gq.h's vector dots. gq.h reads a weight row
// once a column it is contracted with, a wave a row: right for a decode
// step's one column, and a pass of 512 columns reads each row 64 times. Here
// each lane decodes eight consecutive values of one weight row to binary16
// (the B operand of `wm_mma`, wmma.h) and one wave contracts them with 64
// tokens' activations in binary16 (the A operand), into fp32. The
// activations are not quantized: these products agree with a float GEMM
// over the dequantized weight to binary16 rounding of each operand, where
// gq.h's agree with llama.cpp's int8 arithmetic.
//
// The activations are rounded to binary16 once a product's input, by
// gq_to_half, and read here as stored: rounded where they were read, every
// wave of every block of weight rows converted the same values again.
//
// `gq_deq8<T>(row, k, v)` writes the eight values `row[k..k + 8]` of a row
// of type T (a ggml type id) as the CPU decoders do
// (`llmcuda_kernels::quant`), operand for operand; `k` is a multiple of 8,
// so the eight never cross a block. Every quantized type gq.h reads but the
// IQ1 pair has one.
//
// Two shapes:
//   gq_mma_dense_T     dst[m][n] (+)= sum_k x[m][k] w[n][k], a block 128
//                      tokens by 128 rows, four waves of 128 by 32;
//   gq_mma_{gate_up,down}_T
//                      the routed experts over the sort's chunks at width
//                      64: a block one chunk by 64 rows of two stacks or
//                      128 of one, each wave the chunk's pairs sixteen at a
//                      time, `silu(gate) * up` or the product, stored by
//                      pair as gq.h's expert kernels store.

#define GQ_MMA_ROWS 128   // weight rows a block
#define GQ_MMA_TOKENS 128  // tokens a dense block, and each of its waves' (gq/mod.rs)
#define GQ_MMA_NT 2        // sixteen-row weight operands a wave of the dense product
#define GQ_MMA_CHUNK 64   // pairs a chunk of the grouped products, at most

__device__ __forceinline__ float gq_h2f(half h) { return (float)h; }

__device__ __forceinline__ unsigned gq_u32(const uint8_t* p) {
  unsigned v;
  __builtin_memcpy(&v, p, 4);
  return v;
}

// One of a Q4_K / Q5_K superblock's eight 6-bit (scale, min) pairs.
__device__ __forceinline__ void gq_scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
  if (j < 4) {
    sc = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// Eight grid magnitudes (bytes of `g`), negated where `signs` has a bit.
__device__ __forceinline__ void gq_signed8(unsigned long long g, unsigned signs, float db,
                                           float* v) {
  for (int j = 0; j < 8; ++j) {
    const float m = db * (float)((g >> (8 * j)) & 0xFF);
    v[j] = (signs >> j) & 1 ? -m : m;
  }
}

template <int T>
__device__ __forceinline__ void gq_deq8(const uint8_t* __restrict__ row, int k, float* v) {
  if constexpr (T == 2) {  // Q4_0
    const block_q4_0* b = (const block_q4_0*)row + k / 32;
    const int e = k % 32;
    const float d = gq_h2f(b->d);
    for (int j = 0; j < 8; ++j) {
      const int q = e < 16 ? b->qs[e + j] & 0xF : b->qs[e - 16 + j] >> 4;
      v[j] = (float)(q - 8) * d;
    }
  } else if constexpr (T == 3) {  // Q4_1
    const block_q4_1* b = (const block_q4_1*)row + k / 32;
    const int e = k % 32;
    const float d = gq_h2f(b->dm.x), m = gq_h2f(b->dm.y);
    for (int j = 0; j < 8; ++j) {
      const int q = e < 16 ? b->qs[e + j] & 0xF : b->qs[e - 16 + j] >> 4;
      v[j] = (float)q * d + m;
    }
  } else if constexpr (T == 6) {  // Q5_0
    const block_q5_0* b = (const block_q5_0*)row + k / 32;
    const int e = k % 32;
    const float d = gq_h2f(b->d);
    const unsigned qh = gq_u32(b->qh);
    for (int j = 0; j < 8; ++j) {
      const int i = e + j;
      const int lo = i < 16 ? b->qs[i] & 0xF : b->qs[i - 16] >> 4;
      v[j] = (float)((lo | (int)(((qh >> i) & 1) << 4)) - 16) * d;
    }
  } else if constexpr (T == 7) {  // Q5_1
    const block_q5_1* b = (const block_q5_1*)row + k / 32;
    const int e = k % 32;
    const float d = gq_h2f(b->dm.x), m = gq_h2f(b->dm.y);
    const unsigned qh = gq_u32(b->qh);
    for (int j = 0; j < 8; ++j) {
      const int i = e + j;
      const int lo = i < 16 ? b->qs[i] & 0xF : b->qs[i - 16] >> 4;
      v[j] = (float)(lo | (int)(((qh >> i) & 1) << 4)) * d + m;
    }
  } else if constexpr (T == 8) {  // Q8_0
    const block_q8_0* b = (const block_q8_0*)row + k / 32;
    const int e = k % 32;
    const float d = gq_h2f(b->d);
    for (int j = 0; j < 8; ++j) v[j] = (float)b->qs[e + j] * d;
  } else if constexpr (T == 10) {  // Q2_K
    const block_q2_K* b = (const block_q2_K*)row + k / QK_K;
    const int e = k % QK_K, n = e / 128, r = e % 128, jj = r / 32, rem = r % 32;
    const int half_ = rem / 16, l0 = rem % 16;
    const int sc = b->scales[n * 8 + jj * 2 + half_];
    const float dl = gq_h2f(b->dm.x) * (float)(sc & 0xF);
    const float ml = gq_h2f(b->dm.y) * (float)(sc >> 4);
    const uint8_t* q = b->qs + n * 32 + 16 * half_;
    for (int j = 0; j < 8; ++j) v[j] = dl * (float)((q[l0 + j] >> (2 * jj)) & 3) - ml;
  } else if constexpr (T == 11) {  // Q3_K
    const block_q3_K* b = (const block_q3_K*)row + k / QK_K;
    const int e = k % QK_K, n = e / 128, r = e % 128, jj = r / 32, rem = r % 32;
    const int half_ = rem / 16, l0 = rem % 16;
    const int is = n * 8 + jj * 2 + half_, w = is / 4, bb = is % 4;
    const int src = (w & 1) ? b->scales[4 + bb] : b->scales[bb];
    const int lo = w >= 2 ? (src >> 4) & 0xF : src & 0xF;
    const int sc = lo | (((b->scales[8 + bb] >> (2 * w)) & 3) << 4);
    const float dl = gq_h2f(b->d) * (float)(sc - 32);
    const int m = 1 << (n * 4 + jj);
    for (int j = 0; j < 8; ++j) {
      const int i = l0 + 16 * half_ + j;
      const int low = (b->qs[n * 32 + i] >> (2 * jj)) & 3;
      v[j] = dl * (float)(low - ((b->hmask[i] & m) ? 0 : 4));
    }
  } else if constexpr (T == 12 || T == 13) {  // Q4_K, Q5_K
    const int e = k % QK_K, g = e / 64, sub = (e % 64) / 32, l0 = e % 32;
    const uint8_t* scales;
    const uint8_t* qs;
    const uint8_t* qh = nullptr;
    half2 dm;
    if constexpr (T == 12) {
      const block_q4_K* b = (const block_q4_K*)row + k / QK_K;
      scales = b->scales;
      qs = b->qs;
      dm = b->dm;
    } else {
      const block_q5_K* b = (const block_q5_K*)row + k / QK_K;
      scales = b->scales;
      qs = b->qs;
      qh = b->qh;
      dm = b->dm;
    }
    int sc, m;
    gq_scale_min_k4(2 * g + sub, scales, sc, m);
    const float d1 = gq_h2f(dm.x) * (float)sc, m1 = gq_h2f(dm.y) * (float)m;
    for (int j = 0; j < 8; ++j) {
      const int l = l0 + j;
      int code = sub ? qs[g * 32 + l] >> 4 : qs[g * 32 + l] & 0xF;
      if constexpr (T == 13) code += ((qh[l] >> (2 * g + sub)) & 1) << 4;
      v[j] = d1 * (float)code - m1;
    }
  } else if constexpr (T == 14) {  // Q6_K
    const block_q6_K* b = (const block_q6_K*)row + k / QK_K;
    const int e = k % QK_K, hf = e / 128, r = e % 128, quarter = r / 32, l0 = r % 32;
    const float d = gq_h2f(b->d) * (float)b->scales[hf * 8 + l0 / 16 + 2 * quarter];
    const uint8_t* ql = b->ql + hf * 64 + (quarter & 1) * 32;
    const uint8_t* qh = b->qh + hf * 32;
    for (int j = 0; j < 8; ++j) {
      const int l = l0 + j;
      const int lo = quarter >= 2 ? ql[l] >> 4 : ql[l] & 0xF;
      const int q = lo | (((qh[l] >> (2 * quarter)) & 3) << 4);
      v[j] = d * (float)(q - 32);
    }
  } else if constexpr (T == 16) {  // IQ2_XXS
    const block_iq2_xxs* b = (const block_iq2_xxs*)row + k / QK_K;
    const int e = k % QK_K, ib32 = e / 32, l = (e % 32) / 8;
    const uint8_t* q = (const uint8_t*)b->qs + 8 * ib32;
    const unsigned aux1 = gq_u32(q + 4);
    const float db = gq_h2f(b->d) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
    gq_signed8(hg_iq2xxs_grid[q[l]], hg_ksigns_iq2xs[(aux1 >> (7 * l)) & 127], db, v);
  } else if constexpr (T == 17) {  // IQ2_XS
    const block_iq2_xs* b = (const block_iq2_xs*)row + k / QK_K;
    const int e = k % QK_K, ib32 = e / 32, l = (e % 32) / 8;
    const unsigned q = b->qs[4 * ib32 + l];
    const float db =
        gq_h2f(b->d) * (0.5f + (float)((b->scales[ib32] >> (4 * (l / 2))) & 0xF)) * 0.25f;
    gq_signed8(hg_iq2xs_grid[q & 511], hg_ksigns_iq2xs[q >> 9], db, v);
  } else if constexpr (T == 22) {  // IQ2_S
    const block_iq2_s* b = (const block_iq2_s*)row + k / QK_K;
    const int e = k % QK_K, ib32 = e / 32, l = (e % 32) / 8, group = ib32 * 4 + l;
    const int index = b->qs[group] | (((b->qh[ib32] >> (2 * l)) & 3) << 8);
    const int ls = (b->scales[ib32] >> (4 * (l / 2))) & 0xF;
    const float db = gq_h2f(b->d) * (float)(2 * ls + 1) * 0.125f;
    gq_signed8(hg_iq2s_grid[index], b->qs[QK_K / 8 + group], db, v);
  } else if constexpr (T == 18) {  // IQ3_XXS
    const block_iq3_xxs* b = (const block_iq3_xxs*)row + k / QK_K;
    const int e = k % QK_K, ib32 = e / 32, l = (e % 32) / 8;
    const unsigned aux = gq_u32(b->qs + QK_K / 4 + 4 * ib32);
    const float db = gq_h2f(b->d) * (0.5f + (float)(aux >> 28)) * 0.5f;
    const uint8_t* qs = b->qs + 8 * ib32;
    const unsigned long long g = (unsigned long long)hg_iq3xxs_grid[qs[2 * l]] |
                                 ((unsigned long long)hg_iq3xxs_grid[qs[2 * l + 1]] << 32);
    gq_signed8(g, hg_ksigns_iq2xs[(aux >> (7 * l)) & 127], db, v);
  } else if constexpr (T == 21) {  // IQ3_S
    const block_iq3_s* b = (const block_iq3_s*)row + k / QK_K;
    const int e = k % QK_K, ib32 = e / 32, l = (e % 32) / 8;
    const int ls = (b->scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0xF;
    const float db = gq_h2f(b->d) * (float)(1 + 2 * ls);
    const unsigned h = b->qh[ib32];
    const uint8_t* qs = b->qs + 8 * ib32;
    const unsigned i1 = qs[2 * l] | ((h << (8 - 2 * l)) & 256);
    const unsigned i2 = qs[2 * l + 1] | ((h << (7 - 2 * l)) & 256);
    const unsigned long long g =
        (unsigned long long)hg_iq3s_grid[i1] | ((unsigned long long)hg_iq3s_grid[i2] << 32);
    gq_signed8(g, b->signs[4 * ib32 + l], db, v);
  } else if constexpr (T == 20) {  // IQ4_NL
    const block_iq4_nl* b = (const block_iq4_nl*)row + k / 32;
    const int e = k % 32;
    const float d = gq_h2f(b->d);
    for (int j = 0; j < 8; ++j) {
      const int i = e + j;
      v[j] = d * (float)kvalues_iq4nl[i < 16 ? b->qs[i] & 0xF : b->qs[i - 16] >> 4];
    }
  } else if constexpr (T == 23) {  // IQ4_XS
    const block_iq4_xs* b = (const block_iq4_xs*)row + k / QK_K;
    const int e = k % QK_K, ib = e / 32, i0 = e % 32;
    const int low = (b->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF;
    const int high = (b->scales_h >> (2 * ib)) & 3;
    const float dl = gq_h2f(b->d) * (float)((low | (high << 4)) - 32);
    const uint8_t* qs = b->qs + ib * 16;
    for (int j = 0; j < 8; ++j) {
      const int i = i0 + j;
      v[j] = dl * (float)kvalues_iq4nl[i < 16 ? qs[i] & 0xF : qs[i - 16] >> 4];
    }
  }
}

template <int T>
__device__ __forceinline__ wm_v8h gq_weights8(const uint8_t* __restrict__ row, int k) {
  float v[8];
  gq_deq8<T>(row, k, v);
  wm_v8h h;
  for (int j = 0; j < 8; ++j) h[j] = (_Float16)v[j];
  return h;
}

// `ncols` columns of `K` fp32 values, one every `ldx`, rounded to binary16
// into `h`, a column every `K`. A thread eight values; `K` a multiple of 8.
extern "C" __global__ void gq_to_half(const float* __restrict__ x, long long ldx, int K,
                                      long long ncols, _Float16* __restrict__ h) {
  typedef float f8 __attribute__((ext_vector_type(8)));
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const int per = K / 8;
  const long long c = i / per;
  if (c >= ncols) return;
  const int k = (int)(i % per) * 8;
  f8 f;
  __builtin_memcpy(&f, x + c * ldx + k, 32);
  const wm_v8h v = __builtin_convertvector(f, wm_v8h);
  __builtin_memcpy(h + c * K + k, &v, 16);
}

// Eight fp32 activations as binary16: gq_to_half's rounding.
__device__ __forceinline__ wm_v8h gq_act8(const float* __restrict__ x) {
  typedef float f8 __attribute__((ext_vector_type(8)));
  f8 f;
  __builtin_memcpy(&f, x, 32);
  return __builtin_convertvector(f, wm_v8h);
}

// dst[m][n] (+)= sum_k x[m][k] w[n][k] for M tokens and N rows of K.
//
// `x` is binary16, or with `f32x` the fp32 values themselves, rounded here
// as gq_to_half rounds them: for a matrix of one block of rows, whose
// input no wave would convert twice, and a pass to convert it first is a
// pass more.
template <int T>
__device__ __forceinline__ void gq_mma_dense(const uint8_t* __restrict__ w, long long row_bytes,
                                             const void* __restrict__ x, long long ldx,
                                             float* __restrict__ dst, long long ldd, int M,
                                             int N, int K, int add, int f32x) {
  constexpr int MT = GQ_MMA_TOKENS / 16, NT = GQ_MMA_NT;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int line = wm_line(lane), half_ = wm_half(lane);
  const int m0 = blockIdx.y * GQ_MMA_TOKENS;
  const int n0 = blockIdx.x * GQ_MMA_ROWS + wave * 16 * NT;
  if (n0 >= N) return;
  const char* xr[MT];
  const uint8_t* wr[NT];
  const int es = f32x ? 4 : 2;
  for (int i = 0; i < MT; ++i)
    xr[i] = static_cast<const char*>(x) + (long long)min(m0 + i * 16 + line, M - 1) * ldx * es;
  for (int j = 0; j < NT; ++j) wr[j] = w + (long long)min(n0 + j * 16 + line, N - 1) * row_bytes;
  wm_v8f acc[MT][NT];
  for (int i = 0; i < MT; ++i)
    for (int j = 0; j < NT; ++j)
      for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;
  for (int k16 = 0; k16 < K; k16 += 16) {
    const int k = k16 + half_ * 8;
    wm_v8h a[MT], b[NT];
    for (int j = 0; j < NT; ++j) b[j] = gq_weights8<T>(wr[j], k);
    for (int i = 0; i < MT; ++i)
      a[i] = f32x ? gq_act8(reinterpret_cast<const float*>(xr[i] + k * 4))
                  : wm_load_h8(xr[i] + k * 2);
    for (int i = 0; i < MT; ++i)
      for (int j = 0; j < NT; ++j) acc[i][j] = wm_mma(a[i], b[j], acc[i][j]);
  }
  for (int j = 0; j < NT; ++j) {
    const int n = n0 + j * 16 + line;
    if (n >= N) continue;
    for (int i = 0; i < MT; ++i)
      for (int e = 0; e < 8; ++e) {
        const int m = m0 + i * 16 + half_ * 8 + e;
        if (m >= M) continue;
        float* at = dst + (long long)m * ldd + n;
        *at = add ? *at + acc[i][j][e] : acc[i][j][e];
      }
  }
}

// One chunk of one expert: up to GQ_MMA_CHUNK pairs, sixteen an operand, by
// a block's rows. Pair p's activations are row `p / per_token` of `x`;
// `dst[p][row]`.
//
// A wave decodes its weight rows once a step of sixteen `k` and contracts
// them with each sixteen of the chunk's pairs in turn, so a chunk of 64
// pairs decodes a row a quarter as often a pair as four chunks of sixteen
// did, and decoding is most of what the low-bit formats cost here. A
// chunk's last sixteen may be short and its later sixteens absent: `mt`
// operands are live. With `GATE_UP` a wave holds 16 rows of each of the
// two stacks and a block 64 rows; without, 32 rows and 128: eight
// accumulators either way.
//
// `x` is binary16, as every activation here. With `GATE_UP` so is `dst`:
// the activations are read by the down product alone, which would round
// them to binary16 itself.
template <int T, int GATE_UP>
__device__ __forceinline__ void gq_mma_moe(const uint8_t* __restrict__ vx,
                                           const uint8_t* __restrict__ vx2, long long expert_bytes,
                                           long long row_bytes, const _Float16* __restrict__ x,
                                           long long ldx, int per_token,
                                           const int* __restrict__ chunks,
                                           const int* __restrict__ nchunks,
                                           const int* __restrict__ sorted,
                                           void* __restrict__ vdst, int N, int K) {
  constexpr int MT = GQ_MMA_CHUNK / 16, NT = GATE_UP ? 1 : 2;
  const int c = blockIdx.y;
  if (c >= nchunks[0]) return;
  const int e = chunks[3 * c], first = chunks[3 * c + 1], n = chunks[3 * c + 2];
  const int mt = (n + 15) >> 4;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int line = wm_line(lane), half_ = wm_half(lane);
  const int n0 = (blockIdx.x * 4 + wave) * 16 * NT;
  if (n0 >= N) return;
  const _Float16* xr[MT];
  for (int i = 0; i < MT; ++i) {
    const int pair = sorted[first + min(i * 16 + line, n - 1)];
    xr[i] = x + (long long)(pair / per_token) * ldx;
  }
  const uint8_t* wr[NT];
  const uint8_t* wr2[NT];
  for (int j = 0; j < NT; ++j) {
    const long long off = (long long)e * expert_bytes + (long long)min(n0 + j * 16 + line, N - 1) * row_bytes;
    wr[j] = vx + off;
    wr2[j] = GATE_UP ? vx2 + off : vx + off;
  }
  wm_v8f acc[MT][NT], acc2[MT][NT];
  for (int i = 0; i < MT; ++i)
    for (int j = 0; j < NT; ++j)
      for (int q = 0; q < 8; ++q) acc[i][j][q] = acc2[i][j][q] = 0.0f;
  for (int k16 = 0; k16 < K; k16 += 16) {
    const int k = k16 + half_ * 8;
    wm_v8h b[NT], b2[NT];
    for (int j = 0; j < NT; ++j) {
      b[j] = gq_weights8<T>(wr[j], k);
      if (GATE_UP) b2[j] = gq_weights8<T>(wr2[j], k);
    }
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if (i >= mt) break;
      const wm_v8h a = wm_load_h8(xr[i] + k);
      for (int j = 0; j < NT; ++j) {
        acc[i][j] = wm_mma(a, b[j], acc[i][j]);
        if (GATE_UP) acc2[i][j] = wm_mma(a, b2[j], acc2[i][j]);
      }
    }
  }
  // A lane holds eight pairs of one row: pairs i * 16 + half * 8 + q of
  // the chunk.
  for (int j = 0; j < NT; ++j) {
    const int row = n0 + j * 16 + line;
    if (row >= N) continue;
    for (int i = 0; i < mt; ++i)
      for (int q = 0; q < 8; ++q) {
        const int at = i * 16 + half_ * 8 + q;
        if (at >= n) continue;
        const long long o = (long long)sorted[first + at] * N + row;
        if (GATE_UP) {
          // Rounded from the fp32 product as stored: cast where it is
          // computed, the compiler rounds some products another way, and
          // the mixture is no longer the one the fp32 buffer gave.
          volatile float act = gq_silu(acc[i][j][q]) * acc2[i][j][q];
          static_cast<_Float16*>(vdst)[o] = (_Float16)act;
        } else {
          static_cast<float*>(vdst)[o] = acc[i][j][q];
        }
      }
  }
}

#define GQ_MMA(T)                                                                               \
  extern "C" __global__ void gq_mma_dense_##T(                                                  \
      const uint8_t* __restrict__ w, long long row_bytes, const void* __restrict__ x,           \
      long long ldx, float* __restrict__ dst, long long ldd, int M, int N, int K, int add,     \
      int f32x) {                                                                               \
    gq_mma_dense<T>(w, row_bytes, x, ldx, dst, ldd, M, N, K, add, f32x);                        \
  }

#define GQ_MMA_MOE(T)                                                                           \
  extern "C" __global__ void gq_mma_gate_up_##T(                                                \
      const uint8_t* __restrict__ vx, const uint8_t* __restrict__ vx2, long long expert_bytes,  \
      long long row_bytes, const _Float16* __restrict__ x, long long ldx, int per_token,           \
      const int* __restrict__ chunks, const int* __restrict__ nchunks,                          \
      const int* __restrict__ sorted, void* __restrict__ dst, int N, int K) {                  \
    gq_mma_moe<T, 1>(vx, vx2, expert_bytes, row_bytes, x, ldx, per_token, chunks, nchunks,      \
                     sorted, dst, N, K);                                                        \
  }                                                                                             \
  extern "C" __global__ void gq_mma_down_##T(                                                   \
      const uint8_t* __restrict__ vx, const uint8_t* __restrict__ vx2, long long expert_bytes,  \
      long long row_bytes, const _Float16* __restrict__ x, long long ldx, int per_token,           \
      const int* __restrict__ chunks, const int* __restrict__ nchunks,                          \
      const int* __restrict__ sorted, void* __restrict__ dst, int N, int K) {                  \
    gq_mma_moe<T, 0>(vx, vx2, expert_bytes, row_bytes, x, ldx, per_token, chunks, nchunks,      \
                     sorted, dst, N, K);                                                        \
  }
