// ---- gemm.rs ----------------------------------------------------------------
//
// Support kernels for the half and int8 GEMMs: conversions to binary16, the
// split-K reduce, activation quantization and Q8_0 repacks.

// Sum the split-K partial products of a GEMM, ascending split, two adjacent
// outputs a thread; optionally add into `out`.
extern "C" __global__ void hg_splitk_reduce(
    const f32* part, f32* out, i32 m_rows, i32 n_cols, i32 ldo, i32 splits, i32 accumulate) {
  i64 i = ((i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x) * 2;
  i64 mn = (i64)m_rows * (i64)n_cols;
  if (i >= mn) {
    return;
  }
  u32 m = (u32)i / (u32)n_cols;
  u32 n = (u32)i - m * (u32)n_cols;
  const f32* p = part + i;
  f32 v0 = p[0], v1 = p[1];
  for (i32 z = 1; z < splits; z += 1) {
    p = p + mn;
    v0 += p[0];
    v1 += p[1];
  }
  f32* o = out + ((i64)m * (i64)ldo + (i64)n);
  if (accumulate != 0) {
    v0 = o[0] + v0;
    v1 = o[1] + v1;
  }
  o[0] = v0;
  o[1] = v1;
}

// fp32 to binary16, round to nearest even, `n` elements.
extern "C" __global__ void hg_to_half(const f32* x, u16* y, i64 n) {
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  if (i < n) {
    y[i] = f2h(x[i]);
  }
}

// Four Q8_0 weights to four binary16 values, each `code * scale` rounded
// once: the code is exact in binary16 and the multiply is the one rounding.
extern "C" __global__ void hg_q8_to_half_w(const i8* wq, const u16* ws, u16* w16, i64 n) {
  i64 i = ((i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x) * 4;
  if (i >= n) {
    return;
  }
  _Float16 sc = __builtin_bit_cast(_Float16, ws[i >> 5]);
  for (i32 e = 0; e < 4; e += 1) {
    _Float16 h = (_Float16)wq[i + e] * sc;
    w16[i + e] = __builtin_bit_cast(u16, h);
  }
}

// Quantize fp32 activations to int8 a 32-element block at a time: scale is
// the block's largest magnitude over 127, a code the element times
// `127 / amax` rounded to nearest even and clamped to +-127. An all-zero
// block gets scale 1 and zero codes. A warp is one block.
extern "C" __global__ void mma_quantize_rows_q8(const f32* x, i8* q, f32* scales, i32 k_dim) {
  i64 row = (i64)blockIdx.x;
  i32 block = (i32)(blockIdx.y * blockDim.y + threadIdx.y);
  u64 lane = (u64)threadIdx.x;
  i32 blocks = k_dim / 32;
  if (block >= blocks) {
    return;
  }
  u64 base = (u64)(row * (i64)k_dim + (i64)(block * 32));
  f32 v = x[base + lane];
  f32 a = fabsf(v);
  for (i32 off = 16; off > 0; off >>= 1) {
    a = fmaxf(a, __shfl_xor_sync(ALL_LANES, a, off));
  }
  f32 d = a > 0.0f ? a / 127.0f : 1.0f;
  f32 inv = a > 0.0f ? 127.0f / a : 0.0f;
  i32 qi = f32_as_i32(rintf(v * inv));
  qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
  q[base + lane] = (i8)qi;
  if (lane == 0) {
    scales[row * (i64)blocks + (i64)block] = d;
  }
}

// Split GGUF Q8_0 blocks (a binary16 scale and 32 int8 codes) into a
// contiguous code array and the scales, kept as binary16 bits.
extern "C" __global__ void mma_repack_q8_0_h(const u8* src, i8* q, u16* scales, i64 n_blocks) {
  i64 b = (i64)blockIdx.x * (i64)blockDim.y + (i64)threadIdx.y;
  if (b >= n_blocks) {
    return;
  }
  u64 lane = (u64)threadIdx.x;
  const u8* blk = src + b * 34;
  q[(u64)(b * 32) + lane] = (i8)blk[2 + lane];
  if (lane == 0) {
    scales[b] = (u16)((u16)blk[0] | ((u16)blk[1] << 8));
  }
}
