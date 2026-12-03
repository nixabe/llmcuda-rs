// Stored weights as the binary16 operands of the wave matrix multiply.
//
// Every format the fp16 GEMMs contract becomes the correctly rounded
// binary16 of its stored value, eight consecutive contraction elements of
// one row at a time: what one lane of a wave holds (wmma.h).
//
// FMT 0 is the split Q8_0 layout (`w` int8 [N][K], `ws` binary16 [N][K/32]);
// 1 is bf16 [N][K], converted as `w * wscale`; 2 is NVFP4, as ggml stores
// it or tile-major; 3 is IQ2_S and 4 Q2_0, both tile-major. The tile-major
// layouts are the launchers' (`nv4_tile_major`, `iq2s_tile_major`,
// `q2_0_tile_major` beside the shared GEMM launcher).

// One E2M1 nibble (sign in bit 3) to the binary16 bits of its doubled
// value: 0, 1, 2, 3, 4, 6, 8, 12.
__device__ __forceinline__ unsigned hg_fp4(unsigned nib) {
  const unsigned m = nib & 7u;
  const unsigned v = m < 2u ? m * 0x3C00u : (((15u + (m >> 1)) << 10) | ((m & 1u) << 9));
  return v | ((nib & 8u) << 12);
}

// An unsigned E4M3 sub-block scale, halved, as binary16 bits; exact. 0 and
// 0x7F decode to zero and the sign bit is ignored.
__device__ __forceinline__ unsigned hg_ue4m3(unsigned b) {
  const unsigned e = (b >> 3) & 15u, man = b & 7u;
  const unsigned sub = __llmcuda_f2h((float)man * 0.0009765625f);
  const unsigned v = e ? (((e + 7u) << 10) | (man << 7)) : sub;
  return (b == 0u || b == 0x7Fu) ? 0u : v;
}

// Four sign bits to four byte masks, 0xFF where the bit is set.
__device__ __forceinline__ unsigned hg_signs4(unsigned s) {
  return (((s & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
}

// Four magnitudes in 1..127, negated where their mask byte is 0xFF.
__device__ __forceinline__ unsigned hg_neg4(unsigned g, unsigned m) {
  return (g ^ m) + (m & 0x01010101u);
}

// One byte of Q2_0 (four 2-bit codes, low bits first) to four int8: the
// codes a byte apart, less one.
__device__ __forceinline__ unsigned hg_q2x4(unsigned b) {
  unsigned x = b & 0xFFu;
  x = (x | (x << 12)) & 0x000F000Fu;
  x = (x | (x << 6)) & 0x03030303u;
  return ((x | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

// One byte of Q2_0 to the binary16 of its four values, each a code less
// one: -1, 0, 1 or 2.
struct hg_q2_table {
  unsigned long long v[256];
};
constexpr hg_q2_table hg_q2_make() {
  // -1, 0, 1, 2 as binary16.
  const unsigned long long unit[4] = {0xBC00ull, 0x0000ull, 0x3C00ull, 0x4000ull};
  hg_q2_table t{};
  for (int b = 0; b < 256; ++b) {
    unsigned long long e = 0;
    for (int i = 0; i < 4; ++i) e |= unit[(b >> (2 * i)) & 3] << (16 * i);
    t.v[b] = e;
  }
  return t;
}
static const hg_q2_table hg_q2_unit = hg_q2_make();

// Eight consecutive Q2_0 weights, two bytes of codes, times their scale.
__device__ __forceinline__ wm_v8h hg_q2x8(unsigned two_bytes, _Float16 d) {
  unsigned long long u[2];
  u[0] = hg_q2_unit.v[two_bytes & 0xFFu];
  u[1] = hg_q2_unit.v[(two_bytes >> 8) & 0xFFu];
  return __builtin_bit_cast(wm_v8h, u) * d;
}

// Two sign-and-magnitude bytes (magnitude in bits 0..6, sign in bit 7) to
// the binary16 of the two values: what IQ2_S's codebook bytes are once
// their sign bits are merged in. A table for the reason `hg_q2_unit` is
// one: converting eight int8 a lane is some twenty instructions, and a
// codebook has three magnitudes, so the entries a model touches are a few
// dozen of the 65,536.
struct hg_sm_table {
  unsigned v[65536];
};
constexpr unsigned hg_sm_half(unsigned b) {
  const unsigned m = b & 127u;
  if (m == 0u) return 0u;
  unsigned e = 0;
  while ((m >> (e + 1)) != 0u) ++e;
  return ((b & 128u) << 8) | ((15u + e) << 10) | ((m << (10u - e)) & 0x3FFu);
}
constexpr hg_sm_table hg_sm_make() {
  unsigned one[256] = {};
  for (unsigned b = 0; b < 256; ++b) one[b] = hg_sm_half(b);
  hg_sm_table t{};
  for (unsigned i = 0; i < 65536; ++i) t.v[i] = one[i & 255u] | (one[i >> 8] << 16);
  return t;
}
static const hg_sm_table hg_sm_pair = hg_sm_make();

// Four sign bits to bit 7 of four bytes.
__device__ __forceinline__ unsigned hg_signs4_bit7(unsigned s) {
  return (((s & 15u) * 0x00204081u) & 0x01010101u) << 7;
}

// Eight IQ2_S weights: a codebook entry's eight magnitudes (1..127), their
// eight sign bits, and the sub-block's step. Each product is rounded once,
// as `wm_scale_i8` of the negated magnitudes rounds it.
__device__ __forceinline__ wm_v8h hg_iq2s_x8(unsigned long long g, unsigned signs, _Float16 step) {
  const unsigned lo = (unsigned)g | hg_signs4_bit7(signs);
  const unsigned hi = (unsigned)(g >> 32) | hg_signs4_bit7(signs >> 4);
  unsigned u[4];
  u[0] = hg_sm_pair.v[lo & 0xFFFFu];
  u[1] = hg_sm_pair.v[lo >> 16];
  u[2] = hg_sm_pair.v[hi & 0xFFFFu];
  u[3] = hg_sm_pair.v[hi >> 16];
  return __builtin_bit_cast(wm_v8h, u) * step;
}

__device__ __forceinline__ wm_v8i8 hg_i8x8(unsigned lo, unsigned hi) {
  const unsigned long long both = (unsigned long long)lo | ((unsigned long long)hi << 32);
  return __builtin_bit_cast(wm_v8i8, both);
}

// Where a row of a tile-major stack is: its sixteen-row tile, its record
// row within the tile, and which of the two partners it is. `partner` is
// the row distance between partners: 8, or half the rows.
struct hg_tile_row {
  int tile, g, hb;
};
__device__ __forceinline__ hg_tile_row hg_locate(int n, int partner) {
  hg_tile_row at;
  at.hb = partner == 8 ? (n >> 3) & 1 : (n >= partner);
  const int r = partner == 8 ? n : n - at.hb * partner;
  at.tile = partner == 8 ? n >> 4 : r >> 3;
  at.g = r & 7;
  return at;
}

// Eight consecutive weights of row `n`, from element `k` (a multiple of
// eight), as binary16.
template <int FMT>
__device__ __forceinline__ wm_v8h hg_weights(
    const unsigned char* w, const unsigned short* ws, int n, int k, int K, float wscale,
    int partner) {
  if (FMT == 0) {
    wm_v8i8 q;
    __builtin_memcpy(&q, w + (long long)n * K + k, 8);
    return wm_scale_i8(q, ws[(long long)n * (K >> 5) + (k >> 5)]);
  }
  if (FMT == 1) {
    wm_v8u16 b;
    __builtin_memcpy(&b, w + ((long long)n * K + k) * 2, 16);
    const wm_v8u32 bits = __builtin_convertvector(b, wm_v8u32) << 16;
    return __builtin_convertvector(__builtin_bit_cast(wm_v8f, bits) * wscale, wm_v8h);
  }
  // The low-bit formats are sub-blocks of sixteen elements; this lane's
  // eight are one half of one.
  const int sb = (k >> 4) & 3, half = (k >> 3) & 1;
  if (FMT == 2) {
    unsigned long long q;
    unsigned scale;
    if (partner == 0) {
      const unsigned char* blk = w + ((long long)n * (K >> 6) + (k >> 6)) * 36;
      __builtin_memcpy(&q, blk + 4 + sb * 8, 8);
      scale = blk[sb];
    } else {
      const hg_tile_row at = hg_locate(n, partner);
      const int rec = at.g * 4 + sb;
      const unsigned char* tb = w + ((long long)at.tile * (K >> 6) + (k >> 6)) * 576;
      __builtin_memcpy(&q, tb + rec * 16 + at.hb * 8, 8);
      scale = tb[512 + rec * 2 + at.hb];
    }
    // Byte j holds element j in its low nibble and element j + 8 in its
    // high one. An E2M1 value and an E4M3 scale have four significand bits
    // between them, so the product is exact.
    q >>= 4 * half;
    wm_v8h v;
    for (int e = 0; e < 8; ++e) {
      v[e] = __builtin_bit_cast(_Float16, (unsigned short)hg_fp4((unsigned)(q >> (8 * e)) & 15u));
    }
    return v * __builtin_bit_cast(_Float16, (unsigned short)hg_ue4m3(scale));
  }
  const hg_tile_row at = hg_locate(n, partner);
  const int rec = at.g * 4 + sb;
  if (FMT == 3) {
    const unsigned char* sp = w + ((long long)at.tile * (K >> 8) + (k >> 8)) * 1312;
    const int cin = (k >> 6) & 3;
    unsigned v;
    __builtin_memcpy(&v, sp + cin * 256 + rec * 8 + at.hb * 4, 4);
    const unsigned meta = sp[1024 + cin * 64 + rec * 2 + at.hb];
    unsigned short d;
    __builtin_memcpy(&d, sp + 1280 + (at.g * 2 + at.hb) * 2, 2);
    // `ws` is the codebook: 1,024 entries of eight magnitude bytes.
    const unsigned index = half == 0 ? (v & 0xFFu) | ((meta & 0x30u) << 4)
                                     : ((v >> 8) & 0xFFu) | ((meta & 0xC0u) << 2);
    unsigned long long g;
    __builtin_memcpy(&g, (const unsigned char*)ws + (unsigned long long)index * 8, 8);
    const unsigned signs = v >> (16 + 8 * half);
    const wm_v8i8 q = hg_i8x8(hg_neg4((unsigned)g, hg_signs4(signs)),
                              hg_neg4((unsigned)(g >> 32), hg_signs4(signs >> 4)));
    // d * (2 ls + 1) / 8 is exact in fp32; its binary16 is the first of
    // the format's two roundings.
    const float step = __llmcuda_h2f(d) * (float)(2u * (meta & 15u) + 1u) * 0.125f;
    return wm_scale_i8(q, __llmcuda_f2h(step));
  }
  const unsigned char* tb = w + ((long long)at.tile * (K >> 6) + (k >> 6)) * 288;
  unsigned v;
  __builtin_memcpy(&v, tb + rec * 8 + at.hb * 4, 4);
  v >>= 16 * half;
  unsigned short d;
  __builtin_memcpy(&d, tb + 256 + (at.g * 2 + at.hb) * 2, 2);
  return wm_scale_i8(hg_i8x8(hg_q2x4(v), hg_q2x4(v >> 8)), d);
}

// Eight consecutive *byte-order* positions of a tile-major NVFP4 row, from
// position `k` (a multiple of eight). A byte holds elements b and b + 8 of
// its sixteen-element sub-block, so in byte order (position 2b + h is
// element b + 8h) a row is its nibbles in sequence.
__device__ __forceinline__ wm_v8h hg_nv4_positions(
    const unsigned char* w, int n, int k, int K, int partner) {
  const hg_tile_row at = hg_locate(n, partner);
  const int rec = at.g * 4 + ((k >> 4) & 3);
  const unsigned char* tb = w + ((long long)at.tile * (K >> 6) + (k >> 6)) * 576;
  unsigned q;
  __builtin_memcpy(&q, tb + rec * 16 + at.hb * 8 + ((k >> 3) & 1) * 4, 4);
  wm_v8h v;
  for (int e = 0; e < 8; ++e) {
    v[e] = __builtin_bit_cast(_Float16, (unsigned short)hg_fp4((q >> (4 * e)) & 15u));
  }
  return v * __builtin_bit_cast(_Float16, (unsigned short)hg_ue4m3(tb[512 + rec * 2 + at.hb]));
}

// Thirty-two consecutive elements of row `n`, from element `k` (a multiple
// of 32): what a lane of the decode GEMM contracts of one 64-element chunk,
// in three steps so that a caller can take each step for several chunks
// before the next.
//
// A wave waits for a load where it first uses the value, so loads issued
// together overlap their latencies; and what a wave has in flight is what
// it streams. A wave with one chunk of a two-bit format in flight has 288
// bytes of it, and a card full of such waves streams a fraction of what it
// can (bench_inkling_dg: 200 GB/s of Q2_0 where Q8_0, 1,056 bytes a chunk,
// read 560).
//
//   hg_fetch32   issues the loads of the stored bytes, and nothing else.
//                For the low-bit formats the 32 elements are two sub-blocks
//                whose records are adjacent in the tile, so each of the
//                format's fields is one load for both.
//   hg_gather32  issues the loads that depend on those: IQ2_S's codebook
//                entries.
//   hg_unpack32  is the arithmetic: four operands of eight, the same values
//                as four calls of `hg_weights` (of `hg_nv4_positions` for
//                NVFP4, which is walked in byte order).
struct hg_raw32 {
  unsigned long long q[8];  // the codes: 64 bytes of bf16, 32 of Q8_0, 16 otherwise
  unsigned m;               // IQ2_S: four meta bytes. NVFP4: two pairs of scale bytes
  unsigned short d;         // the binary16 scale of Q8_0, IQ2_S and Q2_0
};

template <int FMT>
__device__ __forceinline__ void hg_fetch32(
    const unsigned char* w, const unsigned short* ws, int n, int k, int K, hg_tile_row at,
    hg_raw32& r) {
  if (FMT == 0) {
    __builtin_memcpy(r.q, w + (long long)n * K + k, 32);
    r.d = ws[(long long)n * (K >> 5) + (k >> 5)];
    return;
  }
  if (FMT == 1) {
    __builtin_memcpy(r.q, w + ((long long)n * K + k) * 2, 64);
    return;
  }
  // The first of the two sub-blocks' records.
  const int rec = at.g * 4 + ((k >> 4) & 2);
  if (FMT == 3) {
    const unsigned char* sp = w + ((long long)at.tile * (K >> 8) + (k >> 8)) * 1312;
    const int cin = (k >> 6) & 3;
    // Two records of [row | partner], four bytes each.
    __builtin_memcpy(r.q, sp + cin * 256 + rec * 8, 16);
    __builtin_memcpy(&r.m, sp + 1024 + cin * 64 + rec * 2, 4);
    __builtin_memcpy(&r.d, sp + 1280 + (at.g * 2 + at.hb) * 2, 2);
    return;
  }
  if (FMT == 4) {
    const unsigned char* tb = w + ((long long)at.tile * (K >> 6) + (k >> 6)) * 288;
    __builtin_memcpy(r.q, tb + rec * 8, 16);
    __builtin_memcpy(&r.d, tb + 256 + (at.g * 2 + at.hb) * 2, 2);
    return;
  }
  // NVFP4: a sub-block's record is sixteen bytes, [row | partner], and its
  // scale bytes two, the same way.
  const unsigned char* tb = w + ((long long)at.tile * (K >> 6) + (k >> 6)) * 576;
  __builtin_memcpy(&r.q[0], tb + rec * 16 + at.hb * 8, 8);
  __builtin_memcpy(&r.q[1], tb + (rec + 1) * 16 + at.hb * 8, 8);
  __builtin_memcpy(&r.m, tb + 512 + rec * 2, 4);
}

// This row's half of record `sb` of a fetched pair, for IQ2_S and Q2_0.
__device__ __forceinline__ unsigned hg_record(const hg_raw32& r, int sb, int hb) {
  return (unsigned)(r.q[sb] >> (32 * hb));
}

// IQ2_S: the codebook index of half `half` of a record.
__device__ __forceinline__ unsigned hg_iq2s_index(unsigned vv, unsigned meta, int half) {
  return half == 0 ? (vv & 0xFFu) | ((meta & 0x30u) << 4)
                   : ((vv >> 8) & 0xFFu) | ((meta & 0xC0u) << 2);
}

template <int FMT>
__device__ __forceinline__ void hg_gather32(
    const unsigned short* ws, const hg_raw32& r, hg_tile_row at, unsigned long long g[4]) {
  if (FMT != 3) return;
  for (int sb = 0; sb < 2; ++sb) {
    const unsigned vv = hg_record(r, sb, at.hb);
    const unsigned meta = (r.m >> (8 * (sb * 2 + at.hb))) & 0xFFu;
    for (int half = 0; half < 2; ++half) {
      // `ws` is the codebook: 1,024 entries of eight magnitude bytes.
      __builtin_memcpy(&g[sb * 2 + half],
                       (const unsigned char*)ws +
                           (unsigned long long)hg_iq2s_index(vv, meta, half) * 8,
                       8);
    }
  }
}

template <int FMT>
__device__ __forceinline__ void hg_unpack32(
    const hg_raw32& r, const unsigned long long g[4], float wscale, hg_tile_row at,
    wm_v8h out[4]) {
  if (FMT == 0) {
    // One Q8_0 block: 32 codes and their scale.
    for (int s = 0; s < 4; ++s) out[s] = wm_scale_i8(__builtin_bit_cast(wm_v8i8, r.q[s]), r.d);
    return;
  }
  if (FMT == 1) {
    for (int s = 0; s < 4; ++s) {
      wm_v8u16 b;
      __builtin_memcpy(&b, &r.q[2 * s], 16);
      const wm_v8u32 bits = __builtin_convertvector(b, wm_v8u32) << 16;
      out[s] = __builtin_convertvector(__builtin_bit_cast(wm_v8f, bits) * wscale, wm_v8h);
    }
    return;
  }
  if (FMT == 3) {
    const float scale = __llmcuda_h2f(r.d) * 0.125f;
    for (int sb = 0; sb < 2; ++sb) {
      const unsigned vv = hg_record(r, sb, at.hb);
      const unsigned meta = (r.m >> (8 * (sb * 2 + at.hb))) & 0xFFu;
      // d * (2 ls + 1) / 8 is exact in fp32; its binary16 is the first of
      // the format's two roundings.
      const unsigned short step = __llmcuda_f2h(scale * (float)(2u * (meta & 15u) + 1u));
      for (int half = 0; half < 2; ++half) {
        out[sb * 2 + half] = hg_iq2s_x8(g[sb * 2 + half], vv >> (16 + 8 * half),
                                        __builtin_bit_cast(_Float16, step));
      }
    }
    return;
  }
  if (FMT == 4) {
    for (int sb = 0; sb < 2; ++sb) {
      const unsigned vv = hg_record(r, sb, at.hb);
      const _Float16 d = __builtin_bit_cast(_Float16, r.d);
      out[sb * 2] = hg_q2x8(vv, d);
      out[sb * 2 + 1] = hg_q2x8(vv >> 16, d);
    }
    return;
  }
  // NVFP4, in byte order: a sub-block's eight bytes are its sixteen
  // positions, low nibble first.
  for (int sb = 0; sb < 2; ++sb) {
    const unsigned long long q = r.q[sb];
    const unsigned scale_byte = (r.m >> (8 * (sb * 2 + at.hb))) & 0xFFu;
    const _Float16 scale = __builtin_bit_cast(_Float16, (unsigned short)hg_ue4m3(scale_byte));
    for (int half = 0; half < 2; ++half) {
      wm_v8h o;
      for (int e = 0; e < 8; ++e) {
        o[e] = __builtin_bit_cast(
            _Float16, (unsigned short)hg_fp4((unsigned)(q >> (32 * half + 4 * e)) & 15u));
      }
      out[sb * 2 + half] = o * scale;
    }
  }
}
