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
__device__ __forceinline__ wm_v8h wm_scale_i8(wm_v8i8 q, unsigned scale_bits) {
  const _Float16 d = __builtin_bit_cast(_Float16, (unsigned short)scale_bits);
  return __builtin_convertvector(q, wm_v8h) * d;
}
