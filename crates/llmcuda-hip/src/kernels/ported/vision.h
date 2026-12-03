// ---- vision.rs --------------------------------------------------------------
//
// Vision tower elementwise and row kernels over binary16 activations.

// In-place exact GELU: `x / 2 * (1 + erf(x / sqrt 2))`, erf by Abramowitz
// and Stegun 7.1.26.
//
// grid: (ceil(n / block)), any block.
extern "C" __global__ void vision_gelu_erf(u16* x, i64 n) {
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  if (i >= n) {
    return;
  }
  f32 v = h2f(x[i]);
  f32 z = v * 0.70710677f;
  f32 a = fabsf(z);
  f32 t = 1.0f / (1.0f + 0.3275911f * a);
  f32 poly =
      ((((1.0614054f * t - 1.453152f) * t + 1.4214137f) * t - 0.28449674f) * t + 0.2548296f) * t;
  f32 magnitude = 1.0f - poly * expf(-a * a);
  f32 erf = z < 0.0f ? -magnitude : magnitude;
  x[i] = f2h((0.5f * v) * (1.0f + erf));
}

// GELU in place on fp16 activations: ggml's tanh approximation, computed
// in fp32 and rounded back.
extern "C" __global__ void vision_gelu(u16* x, i64 n) {
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  if (i >= n) {
    return;
  }
  f32 v = h2f(x[i]);
  f32 inner = (0.79788456f * v) * fmaf(0.044715f * v, v, 1.0f);
  x[i] = f2h((0.5f * v) * (1.0f + tanhf(inner)));
}

// `a += b` on fp16 activations, the sum taken in fp32 and rounded once.
extern "C" __global__ void vision_add_f16(u16* a, const u16* b, i64 n) {
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  if (i >= n) {
    return;
  }
  a[i] = f2h(h2f(a[i]) + h2f(b[i]));
}

// fp16 to fp32, `n` elements.
extern "C" __global__ void vision_half_to_float(const u16* src, f32* dst, i64 n) {
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  if (i >= n) {
    return;
  }
  dst[i] = h2f(src[i]);
}

// Softmax in place over each row of fp16 attention scores: subtract the
// row maximum, exponentiate, and scale by the reciprocal of the sum, every
// step taken in fp32 and rounded back to fp16. Both reductions are a
// shuffle-down tree per warp and a second tree over the warp results.
//
// grid: (rows,). block: a multiple of 32, at most 1024.
extern "C" __global__ void vision_softmax_rows(u16* scores, i32 row_len) {
  __shared__ f32 RED[32];
  const f32 LOWEST = -3.4e38f;
  u32 tid = threadIdx.x;
  i32 step = (i32)blockDim.x;
  u32 warps = (blockDim.x + 31u) >> 5;
  u16* row = scores + (u64)blockIdx.x * (u64)row_len;
  f32 local_max = LOWEST;
  for (i32 j = (i32)tid; j < row_len; j += step) {
    local_max = fmaxf(local_max, h2f(row[j]));
  }
  for (i32 off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_down_sync(ALL_LANES, local_max, (u32)off));
  }
  if ((tid & 31u) == 0u) {
    RED[tid >> 5] = local_max;
  }
  __syncthreads();
  if (tid < 32u) {
    f32 v = tid < warps ? RED[tid] : LOWEST;
    for (i32 off = 16; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_down_sync(ALL_LANES, v, (u32)off));
    }
    if (tid == 0u) {
      RED[0] = v;
    }
  }
  __syncthreads();
  f32 row_max = RED[0];
  __syncthreads();

  f32 total = 0.0f;
  for (i32 j = (i32)tid; j < row_len; j += step) {
    f32 e = expf(h2f(row[j]) - row_max);
    row[j] = f2h(e);
    total += e;
  }
  for (i32 off = 16; off > 0; off >>= 1) {
    total += __shfl_down_sync(ALL_LANES, total, (u32)off);
  }
  if ((tid & 31u) == 0u) {
    RED[tid >> 5] = total;
  }
  __syncthreads();
  if (tid < 32u) {
    f32 v = tid < warps ? RED[tid] : 0.0f;
    for (i32 off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(ALL_LANES, v, (u32)off);
    }
    if (tid == 0u) {
      RED[0] = v;
    }
  }
  __syncthreads();
  f32 inv = 1.0f / RED[0];
  for (i32 j = (i32)tid; j < row_len; j += step) {
    row[j] = f2h(h2f(row[j]) * inv);
  }
}

// Rotate the query and key slices of the vision tower's packed fp16
// `[q | k | v]` rows in place by 2-D rotary positions: the first quarter of
// each head's pairs takes the patch's first coordinate, the second quarter
// its second.
//
// grid: (tokens, 2, heads). block: at least head_dim / 2 threads.
extern "C" __global__ void vision_rope_qk(
    u16* qkv, const i32* positions, i32 hidden, i32 head_dim, f32 theta_base) {
  i64 token = (i64)blockIdx.x;
  i32 slice = (i32)blockIdx.y;
  i32 head = (i32)blockIdx.z;
  i32 j = (i32)threadIdx.x;
  i32 half_dim = head_dim >> 1;
  i32 quarter = head_dim >> 2;
  if (j >= half_dim) {
    return;
  }
  u16* base = qkv + (u64)(token * 3 * (i64)hidden) + (u64)(slice * hidden + head * head_dim);
  i32 pos = j < quarter ? positions[2 * (u64)token] : positions[2 * (u64)token + 1];
  i32 k = j < quarter ? j : j - quarter;
  f32 freq = powf(theta_base, -(f32)k / (f32)quarter);
  f32 angle = (f32)pos * freq;
  f32 sin_a = sinf(angle);
  f32 cos_a = cosf(angle);
  f32 x0 = h2f(base[j]);
  f32 x1 = h2f(base[j + half_dim]);
  base[j] = f2h(fmaf(x0, cos_a, -(x1 * sin_a)));
  base[j + half_dim] = f2h(fmaf(x0, sin_a, x1 * cos_a));
}

// The Rust takes `1 / sqrt(x)` by PTX's `rsqrt.approx.f32`, an instruction
// of the other vendor. Here it is the correctly rounded square root and a
// division: the two agree to the approximation's error, a couple of units
// in the last place of an fp32 that is then rounded to binary16.
__device__ __forceinline__ f32 rsqrt_approx(f32 x) { return 1.0f / sqrtf(x); }

// Block total for the vision LayerNorm: a shuffle-down tree in each warp,
// lane 0 parks its warp's total, and warp 0 runs the same tree over the
// parked totals. The result is left in `sums[0]`.
__device__ __forceinline__ void vision_block_total(f32 v, f32* sums) {
  i32 tid = (i32)threadIdx.x;
  for (i32 off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(ALL_LANES, v, (u32)off);
  }
  if ((tid & 31) == 0) {
    sums[tid >> 5] = v;
  }
  __syncthreads();
  if (tid < 32) {
    i32 warps = ((i32)blockDim.x + 31) >> 5;
    f32 t = tid < warps ? sums[tid] : 0.0f;
    for (i32 off = 16; off > 0; off >>= 1) {
      t += __shfl_down_sync(ALL_LANES, t, (u32)off);
    }
    if (tid == 0) {
      sums[0] = t;
    }
  }
  __syncthreads();
}

// LayerNorm over one fp16 row a block: population mean and variance in
// fp32, `(x - mean) * rsqrt(var + eps) * gamma + beta`, stored as fp16.
//
// grid: (rows,). block: 256.
extern "C" __global__ void vision_layer_norm(
    const u16* x, u16* out, const u16* gamma, const u16* beta, i32 width, f32 eps) {
  __shared__ f32 WARP_SUMS[32];
  i32 tid = (i32)threadIdx.x;
  i32 step = (i32)blockDim.x;
  f32* sums = WARP_SUMS;
  u64 at = (u64)((i64)blockIdx.x * (i64)width);
  const u16* row = x + at;
  u16* dst = out + at;
  f32 sum = 0.0f;
  for (i32 j = tid; j < width; j += step) {
    sum += h2f(row[j]);
  }
  vision_block_total(sum, sums);
  f32 mean = sums[0] / (f32)width;
  __syncthreads();

  f32 var = 0.0f;
  for (i32 j = tid; j < width; j += step) {
    f32 d = h2f(row[j]) - mean;
    var = fmaf(d, d, var);
  }
  vision_block_total(var, sums);
  f32 inv = rsqrt_approx(sums[0] / (f32)width + eps);

  for (i32 j = tid; j < width; j += step) {
    f32 g = h2f(gamma[j]);
    f32 b = h2f(beta[j]);
    f32 centered = (h2f(row[j]) - mean) * inv;
    dst[j] = f2h(fmaf(centered, g, b));
  }
}
