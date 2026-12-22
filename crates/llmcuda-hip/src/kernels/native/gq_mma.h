// Products over ggml-format weights on the wave matrix multiply.
//
// The prefill counterpart of gq.h's vector dots. gq.h reads a weight row
// once a column it is contracted with, a wave a row: right for a decode
// step's one column, and a pass of 512 columns reads each row 64 times. Here
// a block decodes its weight rows to binary16 (the B operand of `wm_mma`,
// wmma.h) once and its waves contract them with up to 512 tokens'
// activations in binary16 (the A operand), into fp32. The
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
//   gq_mma_dense_T     dst[m][n] (+)= sum_k x[m][k] w[n][k], a block 512
//                      tokens by 128 rows, sixteen waves of 64 by 64;
//   gq_mma_{gate_up,down}_T
//                      the routed experts over the sort's chunks at width
//                      64: a block one chunk by 64 rows of two stacks or
//                      128 of one, each wave the chunk's pairs sixteen at a
//                      time, `silu(gate) * up` or the product, stored by
//                      pair as gq.h's expert kernels store.

// The dense block's shape comes before this file (gq/mod.rs):
//   GQ_MMA_TW      token tiles, the waves that share a row's decoding
//   GQ_MMA_RW      row tiles
//   GQ_MMA_TOKENS  tokens a wave
//   GQ_MMA_NT      sixteen-row weight operands a wave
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
  } else {  // read by gq_codes32<T> alone
    static_assert(T < 0, "a format gq_deq8 does not read");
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

// Two binary16 values, and the packed arithmetic on them.
typedef _Float16 gq_h2 __attribute__((ext_vector_type(2)));

// Eight signed grid magnitudes times `mul` times `d`, as binary16. The
// magnitudes are bytes of `g` (at most 62), negated where `signs` has a
// bit; `mag * mul` is an integer below 2,048, so exact in binary16, and
// the product with `d` is the one rounding: what gq_deq8's fp32 product,
// exact there, rounds to.
__device__ __forceinline__ wm_v8h gq_grid8(unsigned lo, unsigned hi, unsigned signs, gq_h2 mul,
                                           gq_h2 d) {
  const gq_h2 bias = {(_Float16)1024.0f, (_Float16)1024.0f};
  unsigned out[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const unsigned g = i < 2 ? lo : hi;
    // A byte `u` under 0x64 is the binary16 1024 + u.
    const unsigned u = __builtin_amdgcn_perm(0x64646464u, g, (i & 1) ? 0x04030402u : 0x04010400u);
    const gq_h2 v = (__builtin_bit_cast(gq_h2, u) - bias) * mul * d;
    const unsigned b = signs >> (2 * i);
    out[i] = __builtin_bit_cast(unsigned, v) ^ (((b & 1u) << 15) | ((b & 2u) << 30));
  }
  return __builtin_bit_cast(wm_v8h, out);
}

// The thirty-two values `row[k..k + 32]`, `k` a multiple of 32, as four
// operands' eights: the same values as four of gq_weights8. In two halves,
// `load` the codes and `unpack` them, so that a kernel can have the next
// codes on their way while it contracts the last. A format without its
// own reads as it unpacks.
template <int T>
struct gq_codes32 {
  const uint8_t* row;
  int k;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ r, int k_) {
    row = r;
    k = k_;
  }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
#pragma unroll
    for (int l = 0; l < 4; ++l) out[l] = gq_weights8<T>(row, k / 32 * 32 + 8 * l);
  }
};

template <>
struct gq_codes32<21> {  // IQ3_S
  unsigned qs[2], signs, h, sc, ib32;
  _Float16 d;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_iq3_s* b = (const block_iq3_s*)row + k / QK_K;
    ib32 = (k % QK_K) / 32;
    __builtin_memcpy(qs, b->qs + 8 * ib32, 8);
    signs = gq_u32(b->signs + 4 * ib32);
    h = b->qh[ib32];
    sc = b->scales[ib32 / 2];
    d = b->d;
  }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
    const _Float16 mul = (_Float16)(int)(1 + 2 * ((sc >> (4 * (ib32 % 2))) & 0xF));
    const gq_h2 mul2 = {mul, mul}, d2 = {d, d};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const unsigned q = qs[l / 2] >> (16 * (l & 1));
      const unsigned i1 = (q & 0xFF) | ((h << (8 - 2 * l)) & 256);
      const unsigned i2 = ((q >> 8) & 0xFF) | ((h << (7 - 2 * l)) & 256);
      out[l] = gq_grid8(hg_iq3s_grid[i1], hg_iq3s_grid[i2], signs >> (8 * l), mul2, d2);
    }
  }
};

template <>
struct gq_codes32<18> {  // IQ3_XXS
  unsigned qs[2], aux;
  _Float16 d;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_iq3_xxs* b = (const block_iq3_xxs*)row + k / QK_K;
    const int ib32 = (k % QK_K) / 32;
    __builtin_memcpy(qs, b->qs + 8 * ib32, 8);
    aux = gq_u32(b->qs + QK_K / 4 + 4 * ib32);
    d = b->d;
  }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
    // (0.5 + s) * 0.5 = (1 + 2 s) / 4, and a magnitude's product with it
    // is a quarter of an integer below 2,048: still exact.
    const _Float16 mul = (_Float16)(int)(1 + 2 * (aux >> 28)) * (_Float16)0.25f;
    const gq_h2 mul2 = {mul, mul}, d2 = {d, d};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const unsigned q = qs[l / 2] >> (16 * (l & 1));
      const unsigned s7 = (aux >> (7 * l)) & 127;
      // hg_ksigns_iq2xs: the seven bits, and their parity as the eighth.
      const unsigned signs = s7 | ((__builtin_popcount(s7) & 1) << 7);
      out[l] = gq_grid8(hg_iq3xxs_grid[q & 0xFF], hg_iq3xxs_grid[(q >> 8) & 0xFF], signs, mul2, d2);
    }
  }
};

// The IQ2 grids are eight magnitudes an entry, IQ3_XXS's signs where the
// format keeps seven. A scale `s` is (1 + 2 s) / 8: a magnitude's product
// with it (43 * 31 at most) is an eighth of an integer below 2,048.
__device__ __forceinline__ unsigned gq_signs7(unsigned s7) {
  return s7 | ((__builtin_popcount(s7) & 1) << 7);
}
__device__ __forceinline__ gq_h2 gq_eighths(int n) {
  const _Float16 v = (_Float16)n * (_Float16)0.125f;
  return (gq_h2){v, v};
}

template <>
struct gq_codes32<16> {  // IQ2_XXS
  unsigned qs, aux;
  _Float16 d;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_iq2_xxs* b = (const block_iq2_xxs*)row + k / QK_K;
    unsigned w[2];
    __builtin_memcpy(w, b->qs + 4 * ((k % QK_K) / 32), 8);
    qs = w[0];
    aux = w[1];
    d = b->d;
  }
  __device__ __forceinline__ int index(int l) const { return (qs >> (8 * l)) & 0xFF; }
  __device__ __forceinline__ unsigned signs(int l) const {
    return gq_signs7((aux >> (7 * l)) & 127);
  }
  __device__ __forceinline__ int scale(int) const { return 1 + 2 * (int)(aux >> 28); }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
    const gq_h2 mul = gq_eighths(scale(0)), d2 = {d, d};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const unsigned long long g = hg_iq2xxs_grid[index(l)];
      out[l] = gq_grid8((unsigned)g, (unsigned)(g >> 32), signs(l), mul, d2);
    }
  }
};

template <>
struct gq_codes32<17> {  // IQ2_XS
  unsigned qs[2], sc;
  _Float16 d;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_iq2_xs* b = (const block_iq2_xs*)row + k / QK_K;
    const int ib32 = (k % QK_K) / 32;
    __builtin_memcpy(qs, b->qs + 4 * ib32, 8);
    sc = b->scales[ib32];
    d = b->d;
  }
  __device__ __forceinline__ int index(int l) const {
    return (qs[l / 2] >> (16 * (l & 1))) & 511;
  }
  __device__ __forceinline__ unsigned signs(int l) const {
    return gq_signs7((qs[l / 2] >> (16 * (l & 1) + 9)) & 127);
  }
  __device__ __forceinline__ int scale(int half_) const {
    return 1 + 2 * (int)((sc >> (4 * half_)) & 0xF);
  }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
    const gq_h2 mul[2] = {gq_eighths(scale(0)), gq_eighths(scale(1))}, d2 = {d, d};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const unsigned long long g = hg_iq2xs_grid[index(l)];
      out[l] = gq_grid8((unsigned)g, (unsigned)(g >> 32), signs(l), mul[l / 2], d2);
    }
  }
};

template <>
struct gq_codes32<22> {  // IQ2_S
  unsigned qs, sg, h, sc;
  _Float16 d;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_iq2_s* b = (const block_iq2_s*)row + k / QK_K;
    const int ib32 = (k % QK_K) / 32;
    qs = gq_u32(b->qs + 4 * ib32);
    sg = gq_u32(b->qs + QK_K / 8 + 4 * ib32);
    h = b->qh[ib32];
    sc = b->scales[ib32];
    d = b->d;
  }
  __device__ __forceinline__ int index(int l) const {
    return ((qs >> (8 * l)) & 0xFF) | ((h << (8 - 2 * l)) & 0x300);
  }
  __device__ __forceinline__ unsigned signs(int l) const { return sg >> (8 * l); }
  __device__ __forceinline__ int scale(int half_) const {
    return 1 + 2 * (int)((sc >> (4 * half_)) & 0xF);
  }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
    const gq_h2 mul[2] = {gq_eighths(scale(0)), gq_eighths(scale(1))}, d2 = {d, d};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const unsigned long long g = hg_iq2s_grid[index(l)];
      out[l] = gq_grid8((unsigned)g, (unsigned)(g >> 32), signs(l), mul[l / 2], d2);
    }
  }
};

// Eight values `scale * code`, the codes signed bytes of `lo` and `hi`.
// `scale` times a code is exact in fp32: the conversion is the one rounding.
__device__ __forceinline__ wm_v8h gq_bytes8(unsigned lo, unsigned hi, float scale) {
  wm_v8h v;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int q = (int)((j < 4 ? lo : hi) << (24 - 8 * (j & 3))) >> 24;
    v[j] = (_Float16)(scale * (float)q);
  }
  return v;
}

// IQ1's grid is eight of -1, 0 and 1 an entry, and a value is
// `d (1 + 2 s) (g + delta)`, `delta` an eighth, either way.
template <>
struct gq_codes32<19> {  // IQ1_S: one scale and delta a run
  unsigned qs, h;
  _Float16 d;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_iq1_s* b = (const block_iq1_s*)row + k / QK_K;
    const int ib = (k % QK_K) / 32;
    qs = gq_u32(b->qs + 4 * ib);
    h = b->qh[ib];
    d = b->d;
  }
  __device__ __forceinline__ int index(int l) const {
    return ((qs >> (8 * l)) & 0xFF) | (((h >> (3 * l)) & 7) << 8);
  }
  __device__ __forceinline__ int scale(int) const { return 2 * (int)((h >> 12) & 7) + 1; }
  __device__ __forceinline__ int delta(int) const { return (h & 0x8000u) ? -1 : 1; }
  __device__ __forceinline__ void unpack(wm_v8h* out) const;
};

template <>
struct gq_codes32<29> {  // IQ1_M: a scale each sixteen values, a delta each eight
  unsigned qs, h, sc;
  _Float16 d;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_iq1_m* b = (const block_iq1_m*)row + k / QK_K;
    const int ib = (k % QK_K) / 32;
    qs = gq_u32(b->qs + 4 * ib);
    h = (unsigned)b->qh[2 * ib] | ((unsigned)b->qh[2 * ib + 1] << 8);
    unsigned s[2];
    __builtin_memcpy(s, b->sc, 8);
    // The superblock's scale is the top nibble of each scale word.
    const unsigned bits = ((s[0] >> 12) & 0xFu) | ((s[0] >> 24) & 0xF0u) |
                          ((s[1] >> 4) & 0xF00u) | ((s[1] >> 16) & 0xF000u);
    d = __builtin_bit_cast(_Float16, (unsigned short)bits);
    sc = ((ib >= 4 ? s[1] : s[0]) >> (16 * ((ib / 2) & 1) + 6 * (ib & 1))) & 63;
  }
  __device__ __forceinline__ int index(int l) const {
    return ((qs >> (8 * l)) & 0xFF) | (((h >> (4 * l)) & 7) << 8);
  }
  __device__ __forceinline__ int scale(int half_) const {
    return 2 * (int)((sc >> (3 * half_)) & 7) + 1;
  }
  __device__ __forceinline__ int delta(int l) const { return ((h >> (4 * l + 3)) & 1) ? -1 : 1; }
  __device__ __forceinline__ void unpack(wm_v8h* out) const;
};

template <class C>
__device__ __forceinline__ void gq_iq1_unpack(const C& c, wm_v8h* out) {
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const unsigned long long g = hg_iq1s_grid[c.index(l)];
    const float dl = gq_h2f(c.d) * (float)c.scale(l / 2), e = 0.125f * (float)c.delta(l);
    wm_v8h v;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = (_Float16)(dl * ((float)(signed char)(g >> (8 * j)) + e));
    out[l] = v;
  }
}
__device__ __forceinline__ void gq_codes32<19>::unpack(wm_v8h* out) const {
  gq_iq1_unpack(*this, out);
}
__device__ __forceinline__ void gq_codes32<29>::unpack(wm_v8h* out) const {
  gq_iq1_unpack(*this, out);
}

template <>
struct gq_codes32<42> {  // Q2_0: codes 0 to 3 for -1 to 2, four a byte
  unsigned qs[2];
  _Float16 d;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_q2_0* b = (const block_q2_0*)row + k / 64;
    __builtin_memcpy(qs, b->qs + 8 * ((k % 64) / 32), 8);
    d = b->d;
  }
  // Codes `4 i` to `4 i + 3`, a byte each.
  __device__ __forceinline__ unsigned codes(int i) const {
    unsigned q = (qs[i / 4] >> (8 * (i & 3))) & 0xFFu;
    q = (q | (q << 12)) & 0x000F000Fu;
    return (q | (q << 6)) & 0x03030303u;
  }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      wm_v8h v;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const unsigned q = codes(2 * l + i);
        for (int e = 0; e < 4; ++e)
          v[4 * i + e] = (_Float16)(gq_h2f(d) * ((float)((q >> (8 * e)) & 0xFF) - 1.0f));
      }
      out[l] = v;
    }
  }
};

// Q2_K and Q3_K: a run is two bits of each of 32 bytes, in Q3_K with a
// third each from 32 more, and has a scale each sixteen values.
template <>
struct gq_codes32<10> {  // Q2_K
  unsigned qs[8], sc;
  int jj;
  half2 dm;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_q2_K* b = (const block_q2_K*)row + k / QK_K;
    const int run = (k % QK_K) / 32;
    jj = run & 3;
    __builtin_memcpy(qs, b->qs + 32 * (run >> 2), 32);
    sc = (unsigned)b->scales[2 * run] | ((unsigned)b->scales[2 * run + 1] << 8);
    dm = b->dm;
  }
  __device__ __forceinline__ unsigned codes(int i) const {
    return (qs[i] >> (2 * jj)) & 0x03030303u;
  }
  __device__ __forceinline__ int scale(int half_) const { return (sc >> (8 * half_)) & 0xF; }
  __device__ __forceinline__ int min_(int half_) const { return (sc >> (8 * half_ + 4)) & 0xF; }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const float dl = gq_h2f(dm.x) * (float)scale(l / 2);
      const float ml = gq_h2f(dm.y) * (float)min_(l / 2);
      wm_v8h v;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const unsigned q = codes(2 * l + i);
        for (int e = 0; e < 4; ++e)
          v[4 * i + e] = (_Float16)(dl * (float)((q >> (8 * e)) & 0xFF) - ml);
      }
      out[l] = v;
    }
  }
};

template <>
struct gq_codes32<11> {  // Q3_K
  unsigned qs[8], hm[8], sc[3];
  int run;
  _Float16 d;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_q3_K* b = (const block_q3_K*)row + k / QK_K;
    run = (k % QK_K) / 32;
    __builtin_memcpy(qs, b->qs + 32 * (run >> 2), 32);
    __builtin_memcpy(hm, b->hmask, 32);
    __builtin_memcpy(sc, b->scales, 12);
    d = b->d;
  }
  // Four more than the values' multiples.
  __device__ __forceinline__ unsigned codes(int i) const {
    return ((qs[i] >> (2 * (run & 3))) & 0x03030303u) | (((hm[i] >> run) & 0x01010101u) << 2);
  }
  // Six bits: sub-block `is`'s low four a nibble of the first eight bytes,
  // its top two in the last four.
  __device__ __forceinline__ int scale(int half_) const {
    const int is = 2 * run + half_, w = is >> 2, b = 8 * (is & 3);
    const unsigned lo = (((w & 1) ? sc[1] : sc[0]) >> (b + 4 * (w >> 1))) & 0xF;
    const unsigned hi = (sc[2] >> (b + 2 * w)) & 3;
    return (int)(lo | (hi << 4)) - 32;
  }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const float dl = gq_h2f(d) * (float)scale(l / 2);
      wm_v8h v;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const unsigned q = codes(2 * l + i);
        for (int e = 0; e < 4; ++e)
          v[4 * i + e] = (_Float16)(dl * ((float)((q >> (8 * e)) & 0xFF) - 4.0f));
      }
      out[l] = v;
    }
  }
};

// Four of IQ4's sixteen values, by the nibbles in the bytes of `n`: a byte
// permute over each half of the table, and the half by the top bit.
__device__ __forceinline__ unsigned gq_nl4(unsigned n) {
  const unsigned at = n & 0x07070707u;
  const unsigned a = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, at);
  const unsigned b = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, at);
  const unsigned top = (n >> 3) & 0x01010101u;
  unsigned high = top << 8;
  __asm__("" : "+v"(high));
  const unsigned m = high - top;
  return (b & m) | (a & ~m);
}

template <>
struct gq_codes32<23> {  // IQ4_XS
  unsigned qs[4];
  int ls;
  _Float16 d;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_iq4_xs* b = (const block_iq4_xs*)row + k / QK_K;
    const int ib = (k % QK_K) / 32;
    __builtin_memcpy(qs, b->qs + 16 * ib, 16);
    ls = (int)(((b->scales_l[ib / 2] >> (4 * (ib & 1))) & 0xF) |
               (((b->scales_h >> (2 * ib)) & 3) << 4)) -
         32;
    d = b->d;
  }
  __device__ __forceinline__ unsigned codes(int i) const {
    return gq_nl4((qs[i & 3] >> (i & 4)) & 0x0F0F0F0Fu);
  }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
    const float dl = gq_h2f(d) * (float)ls;
#pragma unroll
    for (int l = 0; l < 4; ++l) out[l] = gq_bytes8(codes(2 * l), codes(2 * l + 1), dl);
  }
};

template <>
struct gq_codes32<8> {  // Q8_0
  unsigned qs[8];
  _Float16 d;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const block_q8_0* b = (const block_q8_0*)row + k / 32;
    __builtin_memcpy(qs, b->qs, 32);
    d = b->d;
  }
  __device__ __forceinline__ unsigned codes(int i) const { return qs[i]; }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
#pragma unroll
    for (int l = 0; l < 4; ++l) out[l] = gq_bytes8(qs[2 * l], qs[2 * l + 1], gq_h2f(d));
  }
};

// Q4_K and Q5_K: thirty-two codes are one nibble each of 32 bytes, in
// Q5_K with a fifth bit each from 32 more.
template <int T, class Block>
struct gq_codes32_k {
  unsigned qs[8], qh[T == 13 ? 8 : 1], sc[3];
  int g, sub;
  half2 dm;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int k) {
    const Block* b = (const Block*)row + k / QK_K;
    const int e = k % QK_K;
    g = e / 64;
    sub = (e % 64) / 32;
    __builtin_memcpy(qs, b->qs + 32 * g, 32);
    if constexpr (T == 13) __builtin_memcpy(qh, b->qh, 32);
    __builtin_memcpy(sc, b->scales, 12);
    dm = b->dm;
  }
  // Codes `4 i` to `4 i + 3`, a byte each.
  __device__ __forceinline__ unsigned codes(int i) const {
    unsigned q = (qs[i] >> (4 * sub)) & 0x0F0F0F0Fu;
    if constexpr (T == 13) q |= ((qh[i] >> (2 * g + sub)) & 0x01010101u) << 4;
    return q;
  }
  // The run's 6-bit scale and min, of eight pairs by words: four pairs' low
  // six bits a word, the last four pairs' split between nibbles and tops.
  __device__ __forceinline__ void scale_min(unsigned& s6, unsigned& m6) const {
    const int j = 2 * g + sub, sh = 8 * (j & 3);
    if (j < 4) {
      s6 = (sc[0] >> sh) & 63;
      m6 = (sc[1] >> sh) & 63;
    } else {
      s6 = ((sc[2] >> sh) & 0xF) | (((sc[0] >> (sh + 6)) & 3) << 4);
      m6 = ((sc[2] >> (sh + 4)) & 0xF) | (((sc[1] >> (sh + 6)) & 3) << 4);
    }
  }
  __device__ __forceinline__ void unpack(wm_v8h* out) const {
    unsigned s6, m6;
    scale_min(s6, m6);
    const float d1 = gq_h2f(dm.x) * (float)s6, m1 = gq_h2f(dm.y) * (float)m6;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      wm_v8h v;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const unsigned q = codes(2 * l + i);
#pragma unroll
        for (int e = 0; e < 4; ++e)
          v[4 * i + e] = (_Float16)(d1 * (float)((q >> (8 * e)) & 0xFF) - m1);
      }
      out[l] = v;
    }
  }
};

template <> struct gq_codes32<12> : gq_codes32_k<12, block_q4_K> {};
template <> struct gq_codes32<13> : gq_codes32_k<13, block_q5_K> {};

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
// Decoding the weights is what a low-bit product costs, so a block decodes
// each of its rows once for all of its tokens. Its waves are GQ_MMA_TW
// token tiles by GQ_MMA_RW row tiles; of every GQ_MMA_TW steps of sixteen
// `k`, the waves of a row tile decode one each into shared memory, and
// then each contracts all of them with its own tokens. There are two
// buffers, so that a barrier a turn is enough: what a turn writes was last
// read in the turn before the last barrier. A wave with no tokens of its
// own decodes its share and contracts nothing.
//
// Each output's sum runs over `k` in order whatever the block's shape, so
// its bits do not depend on it.
//
// `x` is binary16, or with `F32X` the fp32 values themselves, rounded here
// as gq_to_half rounds them: for a matrix of one block of rows, whose
// input no wave would convert twice, and a pass to convert it first is a
// pass more. An instance each: the conversions and the test, in the loop of
// the binary16 one, are registers it wants for its operands.
template <int T, bool F32X>
__device__ __forceinline__ void gq_mma_dense(const uint8_t* __restrict__ w, long long row_bytes,
                                             const void* __restrict__ x, long long ldx,
                                             float* __restrict__ dst, long long ldd, int M,
                                             int N, int K, int add) {
  constexpr int MT = GQ_MMA_TOKENS / 16, NT = GQ_MMA_NT, TW = GQ_MMA_TW, RW = GQ_MMA_RW;
  __shared__ wm_v8h dec[2][TW][RW][NT][32];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int tw = wave % TW, rw = wave / TW;
  const int line = wm_line(lane), half_ = wm_half(lane);
  const int m0 = (blockIdx.y * TW + tw) * GQ_MMA_TOKENS;
  const int n0 = (blockIdx.x * RW + rw) * 16 * NT;
  const bool live = m0 < M && n0 < N;
  const char* xr[MT];
  const int es = F32X ? 4 : 2;
  for (int i = 0; i < MT; ++i)
    xr[i] = static_cast<const char*>(x) + (long long)min(m0 + i * 16 + line, M - 1) * ldx * es;
  // What this lane decodes: thirty-two `k` of a row, of the row tile's
  // 16 * NT rows by TW / 2 such chunks a turn, one each.
  static_assert(TW * 32 == 16 * NT * (TW / 2), "a lane a chunk of a row");
  const int unit = tw * 32 + lane, chunk = unit / (16 * NT), row_tile = unit / 16 % NT;
  const int row = n0 + unit % (16 * NT);
  const uint8_t* wd = w + (long long)min(row, N - 1) * row_bytes;
  wm_v8f acc[MT][NT];
  for (int i = 0; i < MT; ++i)
    for (int j = 0; j < NT; ++j)
      for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;
  // The codes of the next turn are loaded before this turn's contraction
  // and unpacked after it.
  gq_codes32<T> codes;
  const bool decodes = row < N;
  auto unpack = [&](int to) {
    wm_v8h v[4];
    codes.unpack(v);
#pragma unroll
    for (int l = 0; l < 4; ++l)
      dec[to][2 * chunk + l / 2][rw][row_tile][(l & 1) * 16 + (row & 15)] = v[l];
  };
  if (decodes && chunk * 32 < K) {
    codes.load(wd, chunk * 32);
    unpack(0);
  }
  __syncthreads();
  int turn = 0;
  for (int k0 = 0; k0 < K; k0 += 16 * TW, turn ^= 1) {
    const int kd = k0 + 16 * TW + chunk * 32;
    const bool more = decodes && kd < K;
    if (more) codes.load(wd, kd);
    if (live) {
#pragma unroll
      for (int s = 0; s < TW; ++s) {
        const int k = k0 + s * 16 + half_ * 8;
        if (k0 + s * 16 >= K) break;
        wm_v8h a[MT];
        for (int i = 0; i < MT; ++i)
          a[i] = F32X ? gq_act8(reinterpret_cast<const float*>(xr[i] + k * 4))
                      : wm_load_h8(xr[i] + k * 2);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const wm_v8h b = dec[turn][s][rw][j][lane];
#pragma unroll
          for (int i = 0; i < MT; ++i) acc[i][j] = wm_mma(a[i], b, acc[i][j]);
        }
      }
    }
    if (more) unpack(turn ^ 1);
    __syncthreads();
  }
  if (!live) return;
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
      long long ldx, float* __restrict__ dst, long long ldd, int M, int N, int K, int add) {    \
    gq_mma_dense<T, false>(w, row_bytes, x, ldx, dst, ldd, M, N, K, add);                       \
  }                                                                                             \
  extern "C" __global__ void gq_mma_dense_f32_##T(                                              \
      const uint8_t* __restrict__ w, long long row_bytes, const void* __restrict__ x,           \
      long long ldx, float* __restrict__ dst, long long ldd, int M, int N, int K, int add) {    \
    gq_mma_dense<T, true>(w, row_bytes, x, ldx, dst, ldd, M, N, K, add);                        \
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
