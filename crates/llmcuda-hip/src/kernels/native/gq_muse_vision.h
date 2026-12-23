// muse-glimmer's vision tower (projector `muse-glimmer-1.5`) on HIP: what a
// block launches besides its products, which are gq's.
//
// The reference is `llmcuda_kernels::muse_vision::raster`, transcribed from llama.cpp
// b13574 (`tools/mtmd/models/muse-glimmer.cpp`, `mtmd-graph.cpp` `build_vit`,
// `build_rope_2d`). Activations are fp32 a token row of `width`; the
// attention reads its queries, keys and values in binary16, as llama.cpp's
// flash attention does, and accumulates in fp32.
//
// The tower runs in llama.cpp's window-grouped token order (`sp_perm`): a
// window of 32 x 32 patches is a contiguous run of rows, so a windowed
// layer's query reads one interval of keys, `range[row]`.
//
// Needs wmma.h.

#define GV_THREADS 1024
#define GV_WARPS (GV_THREADS / 32)
#define GV_HEAD 96
#define GV_HALF 48
#define GV_LOWEST (-1.0e30f)
#define GV_ROW_KERNEL __attribute__((amdgpu_flat_work_group_size(1, GV_THREADS)))
#define GV_ONE_WAVE __attribute__((amdgpu_flat_work_group_size(1, 32)))

// Sum over the block, the same tree in every block. `scratch` holds
// GV_WARPS floats; every thread gets the total.
__device__ __forceinline__ float gv_block_sum(float v, float* scratch) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < GV_WARPS; ++w) total += scratch[w];
  return total;
}

// `out = (x - mean) / sqrt(var + eps) * w + b` a row of `n`, the variance
// biased (ggml_norm). At most 2 values a thread. grid: rows, GV_THREADS.
extern "C" __global__ GV_ROW_KERNEL void gv_ln(const float* __restrict__ x,
                                               const float* __restrict__ w,
                                               const float* __restrict__ b,
                                               float* __restrict__ out, int n, float eps) {
  __shared__ float scratch[GV_WARPS];
  const long long row = blockIdx.x;
  const float* xr = x + row * n;
  float v[2];
  float s = 0.0f;
  for (int i = 0; i < 2; ++i) {
    const int c = threadIdx.x + i * GV_THREADS;
    v[i] = c < n ? xr[c] : 0.0f;
    s += v[i];
  }
  const float mean = gv_block_sum(s, scratch) / (float)n;
  float q = 0.0f;
  for (int i = 0; i < 2; ++i) {
    const int c = threadIdx.x + i * GV_THREADS;
    const float d = c < n ? v[i] - mean : 0.0f;
    q += d * d;
  }
  const float var = gv_block_sum(q, scratch) / (float)n;
  const float inv = 1.0f / sqrtf(var + eps);
  for (int i = 0; i < 2; ++i) {
    const int c = threadIdx.x + i * GV_THREADS;
    if (c < n) out[row * n + c] = (v[i] - mean) * inv * w[c] + b[c];
  }
}

__device__ __forceinline__ float gv_gelu_erf(float x) {
  return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// Over `rows` rows of `n`, `x` and `res` `[rows][n]`, `b` `[n]` or null:
//   mode 0: x += b
//   mode 1: x = gelu_erf(x + b)
//   mode 2: res += x + b
// grid: ceil(rows * n / 256), 256 threads.
extern "C" __global__ void gv_bias(float* __restrict__ x, const float* __restrict__ b,
                                   float* __restrict__ res, long long rows, int n, int mode) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * n) return;
  const float bias = b ? b[i % n] : 0.0f;
  const float y = x[i] + bias;
  if (mode == 0) {
    x[i] = y;
  } else if (mode == 1) {
    x[i] = gv_gelu_erf(y);
  } else {
    res[i] += y;
  }
}

// The biases, then the two-dimensional rotation of the queries and keys,
// then all three in binary16, `[rows][heads][96]`. `pos` `[rows][2]`: the
// patch's column and row, 1-indexed. A head's dims [0, 48) turn by the
// column and [48, 96) by the row, adjacent pairs (NORM), the angle of pair
// `j` of a section `pos * theta^(-2j/48)`, made as ggml does by repeated
// multiplication in fp32. grid: (rows, heads), 48 threads: a pair each.
extern "C" __global__ void gv_qkv(const float* __restrict__ q, const float* __restrict__ k,
                                  const float* __restrict__ v, const float* __restrict__ bq,
                                  const float* __restrict__ bk, const float* __restrict__ bv,
                                  const int* __restrict__ pos, unsigned short* __restrict__ q16,
                                  unsigned short* __restrict__ k16,
                                  unsigned short* __restrict__ v16, int heads, float theta) {
  const long long row = blockIdx.x;
  const int h = blockIdx.y, p = threadIdx.x;
  const int width = heads * GV_HEAD;
  const int section = p / 24, j = p % 24;
  const float scale = powf(theta, -2.0f / (float)GV_HALF);
  float angle = (float)pos[row * 2 + section];
  for (int i = 0; i < j; ++i) angle *= scale;
  const float c = cosf(angle), s = sinf(angle);
  const long long at = row * width + h * GV_HEAD + 2 * p;
  const int col = h * GV_HEAD + 2 * p;
  {
    const float x0 = q[at] + bq[col], x1 = q[at + 1] + bq[col + 1];
    const _Float16 y0 = (_Float16)(x0 * c - x1 * s), y1 = (_Float16)(x0 * s + x1 * c);
    __builtin_memcpy(q16 + at, &y0, 2);
    __builtin_memcpy(q16 + at + 1, &y1, 2);
  }
  {
    const float x0 = k[at] + bk[col], x1 = k[at + 1] + bk[col + 1];
    const _Float16 y0 = (_Float16)(x0 * c - x1 * s), y1 = (_Float16)(x0 * s + x1 * c);
    __builtin_memcpy(k16 + at, &y0, 2);
    __builtin_memcpy(k16 + at + 1, &y1, 2);
  }
  {
    const _Float16 y0 = (_Float16)(v[at] + bv[col]), y1 = (_Float16)(v[at + 1] + bv[col + 1]);
    __builtin_memcpy(v16 + at, &y0, 2);
    __builtin_memcpy(v16 + at + 1, &y1, 2);
  }
}

// Attention of one head over a tile of sixteen query rows: `out[row][h]
// [96] = softmax(q k^T * scale) v` over the keys `range[row]` gives,
// `[lo, hi)`, or every row with `range` null; fp32. The arithmetic is
// gq_muse_attn.h's `gm_scan` with the tile's sixteen queries in place of a
// group's heads:
//
//   scores  C[key 16][query 16] = K Q^T, the keys the A operand and the
//           queries the B; the head dimension contracted in a permuted
//           order, a lane of the first half walking dims [0, 48) and of the
//           second [48, 96), six steps.
//   softmax fp32, online, a running maximum a query, held by the two lanes
//           of its column.
//   values  O[query 16][dim 16] += P V, six times for the 96 dims, value
//           dim `6 line + d` in step `d`.
//
// grid: (heads, ceil(rows / 16)), 32 threads.
extern "C" __global__ GV_ONE_WAVE void gv_attn(const unsigned short* __restrict__ q16,
                                               const unsigned short* __restrict__ k16,
                                               const unsigned short* __restrict__ v16,
                                               const int* __restrict__ range,
                                               float* __restrict__ out, int rows, int heads,
                                               float scale) {
  const int lane = threadIdx.x & 31;
  const int line = wm_line(lane), half = wm_half(lane);
  const int h = blockIdx.x, q0 = blockIdx.y * 16;
  const int width = heads * GV_HEAD;

  // This lane's query: row q0 + line. A row past the end reads the last
  // and scores nothing.
  const int qr = q0 + line;
  const bool ok = qr < rows;
  const int qrow = ok ? qr : rows - 1;
  const int lo = range ? range[qrow * 2] : 0;
  const int hi = range ? range[qrow * 2 + 1] : rows;

  // The tile's keys: the union of its queries' intervals.
  int first = lo, last = hi - 1;
  for (int o = 1; o < 16; o <<= 1) {
    first = min(first, __shfl_xor_sync(0xffffffffu, first, o));
    last = max(last, __shfl_xor_sync(0xffffffffu, last, o));
  }

  wm_v8h qh[6];
  {
    const unsigned short* qp = q16 + (long long)qrow * width + h * GV_HEAD + GV_HALF * half;
    for (int s = 0; s < 6; ++s) qh[s] = wm_load_h8(qp + 8 * s);
  }

  wm_v8f acc[6];
  for (int d = 0; d < 6; ++d)
    for (int e = 0; e < 8; ++e) acc[d][e] = 0.0f;
  float top = GV_LOWEST, total = 0.0f;

  for (int j0 = first; j0 <= last; j0 += 16) {
    const int jk = min(j0 + line, last);
    wm_v8h keys[6];
    {
      const unsigned short* kp = k16 + (long long)jk * width + h * GV_HEAD + GV_HALF * half;
      for (int s = 0; s < 6; ++s) keys[s] = wm_load_h8(kp + 8 * s);
    }
    if (j0 + line > last) {
      for (int s = 0; s < 6; ++s) keys[s] = wm_zero_h8();
    }
    // Dims [6 line, 6 line + 6) of keys j0 + 8 half + e.
    wm_v8h vals[8];
    for (int e = 0; e < 8; ++e) {
      const int j = min(j0 + 8 * half + e, last);
      const unsigned short* vp = v16 + (long long)j * width + h * GV_HEAD + 6 * line;
      unsigned short raw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      __builtin_memcpy(raw, vp, 12);
      __builtin_memcpy(&vals[e], raw, 16);
      if (j0 + 8 * half + e > last) vals[e] = wm_zero_h8();
    }
    wm_v8f c;
    for (int e = 0; e < 8; ++e) c[e] = 0.0f;
    for (int s = 0; s < 6; ++s) c = wm_mma(keys[s], qh[s], c);

    // c[e]: this lane's query against key j0 + 8 half + e.
    wm_v8f sc;
    float x = GV_LOWEST;
    for (int e = 0; e < 8; ++e) {
      const int j = j0 + 8 * half + e;
      const bool live = ok && j >= lo && j < hi && j <= last;
      sc[e] = live ? c[e] * scale : GV_LOWEST;
      x = fmaxf(x, sc[e]);
    }
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 16));
    const float now = fmaxf(top, x);
    const float f = now != top ? expf(top - now) : 1.0f;
    top = now;
    wm_v8f pr;
    float sum = 0.0f;
    for (int e = 0; e < 8; ++e) {
      pr[e] = sc[e] > GV_LOWEST ? expf(sc[e] - now) : 0.0f;
      sum += pr[e];
    }
    total = total * f + sum;

    // An accumulator lane holds eight queries; each is rescaled by its own.
    wm_v8f fv;
    for (int e = 0; e < 8; ++e) fv[e] = __shfl_sync(0xffffffffu, f, 8 * half + e);
    const wm_v8h ph = __builtin_convertvector(pr, wm_v8h);
    for (int d = 0; d < 6; ++d) {
      wm_v8h vv;
      for (int e = 0; e < 8; ++e) vv[e] = vals[e][d];
      acc[d] = acc[d] * fv;
      acc[d] = wm_mma(ph, vv, acc[d]);
    }
  }
  total += __shfl_xor_sync(0xffffffffu, total, 16);

  // acc[d][e]: dim 6 line + d of query 8 half + e.
  for (int e = 0; e < 8; ++e) {
    const int qn = 8 * half + e;
    const float t = __shfl_sync(0xffffffffu, total, qn);
    if (q0 + qn >= rows) continue;
    float* o = out + (long long)(q0 + qn) * width + h * GV_HEAD + 6 * line;
    for (int d = 0; d < 6; ++d) o[d] = acc[d][e] / t;
  }
}

// The 2 x 2 merge: `out[o][c * 4 + s] = x[src[o * 4 + s]][c]`, `x` `[rows]
// [width]`, `out` `[outs][4 width]`. grid: outs, 256 threads.
extern "C" __global__ void gv_merge(const float* __restrict__ x, const int* __restrict__ src,
                                    float* __restrict__ out, int width) {
  const long long o = blockIdx.x;
  int from[4];
  for (int s = 0; s < 4; ++s) from[s] = src[o * 4 + s];
  for (int c = threadIdx.x; c < width; c += blockDim.x) {
    for (int s = 0; s < 4; ++s) out[o * 4 * width + c * 4 + s] = x[(long long)from[s] * width + c];
  }
}
