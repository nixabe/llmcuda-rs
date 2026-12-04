// The wave matrix multiply, as the kernels written for this backend use it.
//
// RDNA3 and later contract two 16 x 16 binary16 matrices into a 16 x 16
// fp32 accumulator in one instruction a wave: C += A * B. It is this
// backend's counterpart of the tensor-core `mma` the CUDA kernels are built
// on, and the kernels in this directory are those kernels' contracts met
// with it. They are written for the gfx12 form and a 32-lane wave: each
// lane holds eight elements of each operand.
//
// Which eight is not documented anywhere this was written from; it was
// measured on a Radeon RX 9070 with one-hot operands, and tests/dialect.rs
// holds it to that:
//
//   A[i][k]  lane i + 16 * (k / 8), element k % 8   a lane is half a row
//   B[k][j]  lane j + 16 * (k / 8), element k % 8   a lane is half a column
//   C[i][j]  lane j + 16 * (i / 8), element i % 8   a lane is half a column
//
// So for `out[m][n] = sum_k x[m][k] * w[n][k]` with A = x and B = w
// transposed, a lane's A operand is eight consecutive `k` of one token and
// its B operand eight consecutive `k` of one weight row: both are a single
// contiguous load of the operand as it is stored.

typedef _Float16 wm_v8h __attribute__((ext_vector_type(8)));
typedef float wm_v8f __attribute__((ext_vector_type(8)));
typedef signed char wm_v8i8 __attribute__((ext_vector_type(8)));
typedef unsigned short wm_v8u16 __attribute__((ext_vector_type(8)));
typedef unsigned int wm_v8u32 __attribute__((ext_vector_type(8)));

// C + A * B, fp32 accumulate of binary16 products.
__device__ __forceinline__ wm_v8f wm_mma(wm_v8h a, wm_v8h b, wm_v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

// This lane's place in an operand: the row or column it holds, and which
// half of the sixteen contraction elements (or, for C, of the rows).
__device__ __forceinline__ int wm_line(int lane) { return lane & 15; }
__device__ __forceinline__ int wm_half(int lane) { return lane >> 4; }

// Eight binary16 values as stored, from an address of any alignment.
__device__ __forceinline__ wm_v8h wm_load_h8(const void* p) {
  wm_v8h v;
  __builtin_memcpy(&v, p, 16);
  return v;
}

__device__ __forceinline__ wm_v8h wm_zero_h8() {
  wm_v8h v = {0, 0, 0, 0, 0, 0, 0, 0};
  return v;
}

// Eight int8 as binary16 (exact), times one binary16 scale: each product
// rounded once, the correctly rounded binary16 of `q * d`.
//
// Not a conversion an element, which the compiler makes a sign extension,
// a convert and a move to pack each: the sign bit flipped makes a byte
// q + 128 unsigned, a byte permute sets 0x64 above it, and that binary16 is
// 1024 + q + 128 exactly, from which 1152 leaves q exactly. Two elements an
// instruction from the permute on.
__device__ __forceinline__ wm_v8h wm_scale_i8(wm_v8i8 q, unsigned scale_bits) {
  typedef _Float16 h2 __attribute__((ext_vector_type(2)));
  const _Float16 d = __builtin_bit_cast(_Float16, (unsigned short)scale_bits);
  const h2 d2 = {d, d};
  const h2 bias = {(_Float16)1152.0f, (_Float16)1152.0f};
  unsigned w[2];
  __builtin_memcpy(w, &q, 8);
  unsigned out[4];
  for (int i = 0; i < 2; ++i) {
    const unsigned u = w[i] ^ 0x80808080u;
    // Bytes 0-3 are `u`'s, 4-7 the 0x64s.
    const unsigned lo = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);
    const unsigned hi = __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u);
    out[2 * i] = __builtin_bit_cast(unsigned, (__builtin_bit_cast(h2, lo) - bias) * d2);
    out[2 * i + 1] = __builtin_bit_cast(unsigned, (__builtin_bit_cast(h2, hi) - bias) * d2);
  }
  return __builtin_bit_cast(wm_v8h, out);
}

// The same values, a conversion an element: the compiler's sign extension
// and convert. More instructions, but no element waits on another's, where
// `wm_scale_i8` is four dependent steps. Which is faster is the kernel's:
// measured, the prefill GEMM's Q8_0 weights want this one, and the
// attention scans, the decode GEMM and the low-bit weights the other.
__device__ __forceinline__ wm_v8h wm_scale_i8_cvt(wm_v8i8 q, unsigned scale_bits) {
  const _Float16 d = __builtin_bit_cast(_Float16, (unsigned short)scale_bits);
  return __builtin_convertvector(q, wm_v8h) * d;
}
