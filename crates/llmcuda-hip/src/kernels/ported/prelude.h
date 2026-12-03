// The engine's Rust device kernels, in the kernel dialect.
//
// `device-kernels/src` is the source the CUDA backend launches, compiled
// ahead of time to PTX. PTX is NVIDIA's, so this backend compiles a C++
// rendering of the same kernels instead: one file here per file there, each
// function under its Rust name, statement for statement. The Rust is the
// original. A change there is made here too, and the differential tests
// that hold the CUDA kernels to their CPU references are run against these
// (`crates/llmcuda-hip/tests`).
//
// Two rules make "statement for statement" mean "bit for bit":
//
//  - A product fuses into a sum exactly where the Rust says `mul_add`,
//    spelled `fmaf` here. Both are built with implicit fusion off.
//  - Types are the Rust's: every local is declared with the width the Rust
//    infers, and a float literal is `f32` unless the Rust makes it `f64`.
//
// What cannot agree to the bit is the device library: `expf`, `logf` and
// the other transcendentals are each vendor's own.
//
// The kernels reduce across a warp with shuffles and index their scratch a
// warp at a time, and are written for 32 lanes. The loader refuses a device
// with any other wavefront.

typedef signed char i8;
typedef unsigned char u8;
typedef short i16;
typedef unsigned short u16;
typedef int i32;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;
typedef float f32;
typedef double f64;

#define ALL_LANES 0xffffffffu

// Rust's `as i32` on a float: saturating, and zero for a NaN.
__device__ __forceinline__ i32 f32_as_i32(f32 x) {
  if (x != x) return 0;
  if (x >= 2147483648.0f) return 2147483647;
  if (x <= -2147483648.0f) return (i32)0x80000000u;
  return (i32)x;
}

// ---- common.rs --------------------------------------------------------------

// A block-wide sum: a shuffle-down tree per warp, then thread 0 adds the
// warp totals in ascending order. The order is the contract.
//
// Every thread participates in a 1-D block of 32..=1024 threads, a multiple
// of 32. Dynamic shared memory holds one f32 per warp.
__device__ __forceinline__ f32 block_reduce_sum(f32 v) {
  extern __shared__ f32 block_reduce_scratch[];
  for (i32 offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(ALL_LANES, v, (u32)offset);
  }
  u32 tid = threadIdx.x;
  f32* scratch = block_reduce_scratch;
  if ((tid & 31u) == 0u) {
    scratch[tid >> 5] = v;
  }
  __syncthreads();
  if (tid == 0u) {
    u32 warps = (blockDim.x + 31u) >> 5;
    f32 total = 0.0f;
    for (u32 w = 0; w < warps; w += 1) {
      total += scratch[w];
    }
    scratch[0] = total;
  }
  __syncthreads();
  return scratch[0];
}

// Inverse RMS of this block's row, with the reference's exact division.
__device__ __forceinline__ f32 inverse_rms(const f32* x, i32 width, f32 eps) {
  u64 base = (u64)blockIdx.x * (u64)width;
  i32 j = (i32)threadIdx.x;
  f32 partial = 0.0f;
  while (j < width) {
    f32 v = x[base + (u64)j];
    partial = fmaf(v, v, partial);
    j += (i32)blockDim.x;
  }
  return 1.0f / sqrtf(block_reduce_sum(partial) / (f32)width + eps);
}

// One channel's one-token convolution step: output, then the cache shifted
// by one with this token appended.
__device__ __forceinline__ f32 conv_step_channel(f32 xv0, const f32* weight, f32* state, i32 carry) {
  f32 acc = 0.0f;
  for (i32 i = 0; i < carry; i += 1) {
    acc += state[i] * weight[i];
  }
  acc += xv0 * weight[carry];
  for (i32 j = 0; j + 1 < carry; j += 1) {
    state[j] = state[j + 1];
  }
  if (carry > 0) {
    state[carry - 1] = xv0;
  }
  return acc;
}

// fp32 to binary16, round to nearest even; and back, exact.
__device__ __forceinline__ u16 f2h(f32 f) { return __llmcuda_f2h(f); }
__device__ __forceinline__ f32 h2f(u16 h) { return __llmcuda_h2f(h); }

// A binary16 block scale stored as two little-endian bytes.
__device__ __forceinline__ f32 load_half_le(const u8* p) {
  return h2f((u16)((u16)p[0] | ((u16)p[1] << 8)));
}

// `sum a[i] * b[i]` over `i = first, first + 32, ...` below `len`, each
// product fused into the running sum in ascending order. Sixteen steps an
// iteration with every load ahead of the fused chain.
__device__ __forceinline__ f32 strided_dot(const f32* a, const f32* b, i32 first, i32 len) {
  f32 acc = 0.0f;
  i32 i = first;
  const f32* pa = a + first;
  const f32* pb = b + first;
  while (i + 480 < len) {
    f32 va[16];
    f32 vb[16];
    for (i32 s = 0; s < 16; s += 1) va[s] = pa[32 * s];
    for (i32 s = 0; s < 16; s += 1) vb[s] = pb[32 * s];
    for (i32 s = 0; s < 16; s += 1) acc = fmaf(va[s], vb[s], acc);
    pa += 512;
    pb += 512;
    i += 512;
  }
  while (i < len) {
    acc = fmaf(*pa, *pb, acc);
    pa += 32;
    pb += 32;
    i += 32;
  }
  return acc;
}

// The sum of a value over the warp, by an xor shuffle tree.
__device__ __forceinline__ f32 warp_xor_sum(f32 v) {
  for (i32 offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(ALL_LANES, v, offset);
  }
  return v;
}

// Quantize one element of a 32-element q8_0 block: the block's scale is its
// largest magnitude over 127, found across the warp, and the code is the
// element over the scale, rounded half away from zero. `code` is the code's
// low byte and `scale` the scale as binary16 bits. llama.cpp's
// `quantize_row_q8_0_ref`.
//
// All 32 lanes of the warp call this together, each with one element of
// the same block.
__device__ __forceinline__ void kvq8_quantize(f32 x, u32* code, u16* scale) {
  f32 amax = fabsf(x);
  for (i32 off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(ALL_LANES, amax, off));
  }
  f32 d = amax / 127.0f;
  f32 id = d != 0.0f ? 1.0f / d : 0.0f;
  *code = ((u32)f32_as_i32(roundf(x * id))) & 0xffu;
  *scale = f2h(d);
}
