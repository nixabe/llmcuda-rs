// What the ggml-format kernels (`gq_vecdot.h`, `gq.h`) need of CUDA's
// spellings and of ggml's block layouts, on this backend.
//
// The block structs are llama.cpp's (`ggml/src/ggml-common.h`), field for
// field: a weight is read in the file's own layout, so a tensor uploaded
// byte for byte is a kernel's operand as it stands. Every block is an even
// number of bytes, so a 16-bit read of any field is aligned; the 32-bit
// reads `gq_vecdot.h` makes are at offsets llama.cpp makes them at, aligned
// whenever a row starts on four bytes (every format whose blocks are a
// multiple of four bytes) — the others are read 16 bits at a time.

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef short int16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

typedef _Float16 half;
struct half2 {
  half x, y;
};
struct float2 {
  float x, y;
};
struct int2 {
  int x, y;
};
struct uint2 {
  unsigned int x, y;
};

__device__ __forceinline__ int2 make_int2(int x, int y) {
  int2 r;
  r.x = x;
  r.y = y;
  return r;
}
__device__ __forceinline__ float __half2float(half h) { return (float)h; }
__device__ __forceinline__ float2 __half22float2(half2 h) {
  float2 r;
  r.x = (float)h.x;
  r.y = (float)h.y;
  return r;
}
__device__ __forceinline__ float __low2float(half2 h) { return (float)h.x; }
__device__ __forceinline__ half __low2half(half2 h) { return h.x; }
__device__ __forceinline__ int __popc(unsigned int v) { return __builtin_popcount(v); }

// Signed 8-bit dot product of four lanes, accumulated: `v_dot4_i32_iu8`
// with both operands signed (RDNA3 and later).
__device__ __forceinline__ int ggml_cuda_dp4a(int a, int b, int c) {
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

__device__ __forceinline__ unsigned int ggml_hip_perm(unsigned int a, unsigned int b, unsigned int s) {
  return __builtin_amdgcn_perm(a, b, s);
}

// Per byte: 0xFF where `a` and `b` differ, else 0.
__device__ __forceinline__ int __vcmpne4(unsigned int a, unsigned int b) {
  unsigned int r = 0;
  for (int i = 0; i < 4; ++i) {
    const unsigned int x = (a >> (8 * i)) & 0xFFu, y = (b >> (8 * i)) & 0xFFu;
    r |= (x != y ? 0xFFu : 0u) << (8 * i);
  }
  return (int)r;
}

// Per byte: `a - b`, modulo 256.
__device__ __forceinline__ int __vsub4(int a, int b) {
  typedef signed char c4 __attribute__((ext_vector_type(4)));
  return __builtin_bit_cast(int, __builtin_bit_cast(c4, a) - __builtin_bit_cast(c4, b));
}

#define QK_K 256
#define K_SCALE_SIZE 12

#define QK4_0 32
#define QR4_0 2
#define QI4_0 (QK4_0 / (4 * QR4_0))
#define QK4_1 32
#define QR4_1 2
#define QI4_1 (QK4_1 / (4 * QR4_1))
#define QK5_0 32
#define QR5_0 2
#define QI5_0 (QK5_0 / (4 * QR5_0))
#define QK5_1 32
#define QR5_1 2
#define QI5_1 (QK5_1 / (4 * QR5_1))
#define QK8_0 32
#define QR8_0 1
#define QI8_0 (QK8_0 / (4 * QR8_0))
#define QK8_1 32
#define QR8_1 1
#define QI8_1 (QK8_1 / (4 * QR8_1))
#define QR2_K 4
#define QI2_K (QK_K / (4 * QR2_K))
#define QR3_K 4
#define QI3_K (QK_K / (4 * QR3_K))
#define QR4_K 2
#define QI4_K (QK_K / (4 * QR4_K))
#define QR5_K 2
#define QI5_K (QK_K / (4 * QR5_K))
#define QR6_K 2
#define QI6_K (QK_K / (4 * QR6_K))
#define QR2_XXS 4
#define QI2_XXS (QK_K / (4 * QR2_XXS))
#define QR2_XS 4
#define QI2_XS (QK_K / (4 * QR2_XS))
#define QR2_S 4
#define QI2_S (QK_K / (4 * QR2_S))
#define QR3_XXS 4
#define QI3_XXS (QK_K / (4 * QR3_XXS))
#define QR3_S 4
#define QI3_S (QK_K / (4 * QR3_S))
#define QK4_NL 32
#define QR4_NL 2
#define QI4_NL (QK4_NL / (4 * QR4_NL))
#define QR4_XS 2
#define QI4_XS (QK_K / (4 * QR4_XS))
#define IQ3S_N_SCALE (QK_K / 64)

struct block_q4_0 {
  half d;
  uint8_t qs[QK4_0 / 2];
};
struct block_q4_1 {
  half2 dm;
  uint8_t qs[QK4_1 / 2];
};
struct block_q5_0 {
  half d;
  uint8_t qh[4];
  uint8_t qs[QK5_0 / 2];
};
struct block_q5_1 {
  half2 dm;
  uint8_t qh[4];
  uint8_t qs[QK5_1 / 2];
};
struct block_q8_0 {
  half d;
  int8_t qs[QK8_0];
};
struct block_q8_1 {
  half2 ds;
  int8_t qs[QK8_1];
};
struct block_q2_K {
  uint8_t scales[QK_K / 16];
  uint8_t qs[QK_K / 4];
  half2 dm;
};
struct block_q3_K {
  uint8_t hmask[QK_K / 8];
  uint8_t qs[QK_K / 4];
  uint8_t scales[12];
  half d;
};
struct block_q4_K {
  half2 dm;
  uint8_t scales[K_SCALE_SIZE];
  uint8_t qs[QK_K / 2];
};
struct block_q5_K {
  half2 dm;
  uint8_t scales[K_SCALE_SIZE];
  uint8_t qh[QK_K / 8];
  uint8_t qs[QK_K / 2];
};
struct block_q6_K {
  uint8_t ql[QK_K / 2];
  uint8_t qh[QK_K / 4];
  int8_t scales[QK_K / 16];
  half d;
};
struct block_iq2_xxs {
  half d;
  uint16_t qs[QK_K / 8];
};
struct block_iq2_xs {
  half d;
  uint16_t qs[QK_K / 8];
  uint8_t scales[QK_K / 32];
};
struct block_iq2_s {
  half d;
  uint8_t qs[QK_K / 4];
  uint8_t qh[QK_K / 32];
  uint8_t scales[QK_K / 32];
};
struct block_iq3_xxs {
  half d;
  uint8_t qs[3 * QK_K / 8];
};
struct block_iq3_s {
  half d;
  uint8_t qs[QK_K / 4];
  uint8_t qh[QK_K / 32];
  uint8_t signs[QK_K / 8];
  uint8_t scales[IQ3S_N_SCALE];
};
struct block_iq1_s {
  half d;
  uint8_t qs[QK_K / 8];
  uint16_t qh[QK_K / 32];
};
struct block_iq1_m {
  uint8_t qs[QK_K / 8];
  uint8_t qh[QK_K / 16];
  uint16_t sc[QK_K / 64];
};
struct block_q2_0 {
  half d;
  uint8_t qs[16];
};
struct block_iq4_nl {
  half d;
  uint8_t qs[QK4_NL / 2];
};
struct block_iq4_xs {
  half d;
  uint16_t scales_h;
  uint8_t scales_l[QK_K / 64];
  uint8_t qs[QK_K / 2];
};

static_assert(sizeof(block_q4_0) == 18, "block_q4_0");
static_assert(sizeof(block_q4_1) == 20, "block_q4_1");
static_assert(sizeof(block_q5_0) == 22, "block_q5_0");
static_assert(sizeof(block_q5_1) == 24, "block_q5_1");
static_assert(sizeof(block_q8_0) == 34, "block_q8_0");
static_assert(sizeof(block_q8_1) == 36, "block_q8_1");
static_assert(sizeof(block_q2_K) == 84, "block_q2_K");
static_assert(sizeof(block_q3_K) == 110, "block_q3_K");
static_assert(sizeof(block_q4_K) == 144, "block_q4_K");
static_assert(sizeof(block_q5_K) == 176, "block_q5_K");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K");
static_assert(sizeof(block_iq2_xxs) == 66, "block_iq2_xxs");
static_assert(sizeof(block_iq2_xs) == 74, "block_iq2_xs");
static_assert(sizeof(block_iq2_s) == 82, "block_iq2_s");
static_assert(sizeof(block_iq3_xxs) == 98, "block_iq3_xxs");
static_assert(sizeof(block_iq3_s) == 110, "block_iq3_s");
static_assert(sizeof(block_iq1_s) == 50, "block_iq1_s");
static_assert(sizeof(block_iq1_m) == 56, "block_iq1_m");
static_assert(sizeof(block_q2_0) == 18, "block_q2_0");
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl");
static_assert(sizeof(block_iq4_xs) == 136, "block_iq4_xs");

// The codebooks under the names the vector dots use.
#define iq2xxs_grid hg_iq2xxs_grid
#define iq2xs_grid hg_iq2xs_grid
#define iq2s_grid hg_iq2s_grid
#define iq3xxs_grid hg_iq3xxs_grid
#define iq3s_grid hg_iq3s_grid

static constexpr int8_t kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                             1,    13,   25,  38,  53,  69,  89,  113};
