// `muse-glimmer` (Muse Glimmer 1.5) on this backend: everything its layers
// launch but the products, which are `gq`'s. CPU references:
// `llmcuda_kernels::muse` and `llmcuda_kernels::norm`.
//
// The row kernels are the CUDA set's (`llmcuda-cuda/src/kernels/muse/
// ops.cuh`) in this backend's spelling: a row of activations is one block
// of GM_THREADS threads, and every block reduction is the same fixed tree
// (lane butterflies, then the warps' sums added in warp order), so nothing
// here depends on how many rows a launch carries.
//
// The attention is this backend's own, on the wave matrix multiply
// (`wmma.h`), written from the scan of `inkling_attention.h` without its
// relative bias and sink. A wave takes one key-value head of one row and
// scores all sixteen query heads of its group against sixteen keys a step,
// the group's heads being the sixteen queries of the product, so a key is
// read once for the group. One kernel serves prefill and decode: a row is
// a query at its own position against its own sequence's cache, which a
// table of device addresses names ([`gm_segment`]), and its keys are cut
// into spans by its own position alone (`gm_spans`), merged afterwards.
//
// Caches, `[slots][kv_heads][128]` a layer: binary16, or q8_0 — a
// position's row is every head's 128 int8 codes, then every head's four
// binary16 scales, one a run of 32 (`kv_heads * 136` bytes), llama.cpp's
// `block_q8_0` arithmetic. Position `j` is cache row `j & mask`: a ring of
// a power of two of rows, or with `mask` -1 a linear cache.

#define GM_THREADS 1024
#define GM_WARPS (GM_THREADS / 32)
// Values of a row one thread keeps: rows up to 8,192 wide.
#define GM_PER_THREAD 8
#define GM_NEG_INF __int_as_float(0xff800000)
#define GM_LOWEST (-1.0e30f)
#define GM_HEAD 128
// The bytes of one head's q8_0 row: 128 codes and four binary16 scales.
#define GM_Q8_HEAD 136

#define GM_ROW_KERNEL __attribute__((amdgpu_flat_work_group_size(1, GM_THREADS)))
// The attention launches a wave a block; said, the compiler budgets the
// scan's registers for one wave rather than for blocks of 1,024 threads.
#define GM_ONE_WAVE __attribute__((amdgpu_flat_work_group_size(1, 32)))

// Sum over the block, the same tree in every block. `scratch` holds
// GM_WARPS floats; every thread gets the total.
__device__ __forceinline__ float gm_block_sum(float v, float* scratch) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < GM_WARPS; ++w) total += scratch[w];
  return total;
}

// A thread's run of a row: values `8 t` to `8 t + 7`, read and written as
// one access where the row holds all eight. Zeros past the row's end.
typedef float gm_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ gm_f8 gm_load8(const float* __restrict__ row, int e0, int n) {
  gm_f8 v = {0, 0, 0, 0, 0, 0, 0, 0};
  if (e0 + 8 <= n) {
    __builtin_memcpy(&v, row + e0, 32);
  } else {
    for (int i = 0; i < GM_PER_THREAD; ++i)
      if (e0 + i < n) v[i] = row[e0 + i];
  }
  return v;
}

__device__ __forceinline__ void gm_store8(float* row, int e0, int n, gm_f8 v) {
  if (e0 + 8 <= n) {
    __builtin_memcpy(row + e0, &v, 32);
  } else {
    for (int i = 0; i < GM_PER_THREAD; ++i)
      if (e0 + i < n) row[e0 + i] = v[i];
  }
}

__device__ __forceinline__ float gm_square8(gm_f8 v) {
  float sq = 0.0f;
  for (int i = 0; i < GM_PER_THREAD; ++i) sq += v[i] * v[i];
  return sq;
}

// `N` values of a run of 32, `32 / N` neighbouring lanes to a run, as
// `gq_quantize_q8_1` (gq.h) stores them: the q8_1 block of the run at `y`,
// a binary16 scale and sum and 32 codes. For a kernel whose output only
// the vector-dot products read, which then need no pass to quantize it.
template <int N>
__device__ __forceinline__ void gm_q8_1_store(unsigned char* y, const float* v) {
  const int sub = threadIdx.x % (32 / N);
  float amax = 0.0f, sum = 0.0f;
  for (int i = 0; i < N; ++i) {
    amax = fmaxf(amax, fabsf(v[i]));
    sum += v[i];
  }
  for (int o = 1; o < 32 / N; o <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    sum += __shfl_xor_sync(0xffffffffu, sum, o);
  }
  const float d = amax / 127.0f;
  signed char q[N];
  for (int i = 0; i < N; ++i) q[i] = amax == 0.0f ? 0 : (signed char)roundf(v[i] / d);
  __builtin_memcpy(y + 4 + sub * N, q, N);
  if (sub == 0) {
    const unsigned short ds[2] = {__llmcuda_f2h(d), __llmcuda_f2h(sum)};
    __builtin_memcpy(y, ds, 4);
  }
}

// `out = rms_norm(x, w, eps)` a row of `n`, `w` null for no weight (the
// embedding norm). `out` may be `x`: a thread reads its values before the
// reduction and writes them after.
extern "C" __global__ GM_ROW_KERNEL void gm_norm(const float* x, const float* __restrict__ w,
                                                 float* out, int n, float eps) {
  __shared__ float scratch[GM_WARPS];
  const long long base = (long long)blockIdx.x * n;
  const int e0 = threadIdx.x * GM_PER_THREAD;
  const gm_f8 v = gm_load8(x + base, e0, n);
  const gm_f8 wv = w ? gm_load8(w, e0, n) : (gm_f8)1.0f;
  const float total = gm_block_sum(gm_square8(v), scratch);
  const float scale = 1.0f / sqrtf(total / (float)n + eps);
  gm_store8(out + base, e0, n, (v * scale) * wv);
}

// The residual add after a branch, whose norm sits on the branch:
//   h += rms_norm(o, w_post, eps_post)
// then, with `w_next`, the next pre-norm of the new stream into `out`:
// rms_norm(h, w_next, eps_next). Everything a thread reads it asks for at
// once, before the first reduction. With `y`, `out` is written as q8_1 as
// well, a row every `n / 32` blocks (`n` then a multiple of 32).
extern "C" __global__ GM_ROW_KERNEL void gm_post(float* __restrict__ h,
                                                 const float* __restrict__ o,
                                                 const float* __restrict__ w_post,
                                                 const float* __restrict__ w_next,
                                                 float* __restrict__ out, int n, float eps_post,
                                                 float eps_next, unsigned char* __restrict__ y) {
  __shared__ float scratch[GM_WARPS];
  const long long base = (long long)blockIdx.x * n;
  const int e0 = threadIdx.x * GM_PER_THREAD;
  const gm_f8 v = gm_load8(o + base, e0, n);
  const gm_f8 hv = gm_load8(h + base, e0, n);
  const gm_f8 wp = gm_load8(w_post, e0, n);
  const gm_f8 wn = w_next ? gm_load8(w_next, e0, n) : (gm_f8)0.0f;
  const float total = gm_block_sum(gm_square8(v), scratch);
  const float scale = 1.0f / sqrtf(total / (float)n + eps_post);
  const gm_f8 sum = hv + (v * scale) * wp;
  gm_store8(h + base, e0, n, sum);
  if (w_next == nullptr) return;
  const float total2 = gm_block_sum(gm_square8(sum), scratch);
  const float scale2 = 1.0f / sqrtf(total2 / (float)n + eps_next);
  const gm_f8 r = (sum * scale2) * wn;
  gm_store8(out + base, e0, n, r);
  if (y != nullptr && e0 < n) {
    float f[8];
    for (int i = 0; i < 8; ++i) f[i] = r[i];
    gm_q8_1_store<8>(y + ((long long)blockIdx.x * (n / 32) + e0 / 32) * 36, f);
  }
}

// Where a pass's rows go: `segments` runs of consecutive positions, each of
// one sequence. Row `r` is in the last segment whose first row is <= r.
// `seg[2 s]` is segment s's first row and `seg[2 s + 1]` its first
// position; `table[(layer * max_segments + s) * 2 + {0, 1}]` are the device
// addresses of that layer's key and value caches for the segment.
__device__ __forceinline__ int gm_segment(const int* seg, int segments, int row) {
  int s = 0;
  for (int i = 1; i < segments; ++i)
    if (seg[2 * i] <= row) s = i;
  return s;
}

__device__ __forceinline__ int gm_position(const int* seg, int s, int row) {
  return seg[2 * s + 1] + (row - seg[2 * s]);
}

// The rotary pairs of a 128-wide head at each row's position: `out[row]` is
// 64 cosines, then 64 sines. Angles in double precision and reduced to
// [-pi, pi] before the sine: `llmcuda_kernels::muse::rope_angle`. The same
// for every layer that rotates, so a pass makes them once. A block a row,
// 64 threads.
extern "C" __global__ void gm_rope(float* __restrict__ out, const int* __restrict__ seg,
                                   int segments, float base) {
  const int row = blockIdx.x, i = threadIdx.x;
  const int pos = gm_position(seg, gm_segment(seg, segments, row), row);
  const double freq = pow((double)base, -2.0 * (double)i / 128.0);
  double theta = (double)pos * freq;
  const double tau = 6.283185307179586476925286766559;
  theta -= __builtin_rint(theta / tau) * tau;
  out[row * 128LL + i] = (float)cos(theta);
  out[row * 128LL + 64 + i] = (float)sin(theta);
}

// Four consecutive values of one head (`4 lane` to `4 lane + 3`) stored at
// `row` of a cache: binary16, or q8_0, whose runs of 32 are eight lanes'.
__device__ __forceinline__ void gm_cache_store(void* cache, long long row, int kv_heads, int head,
                                               int lane, bool q8, float x0, float x1, float x2,
                                               float x3) {
  if (!q8) {
    unsigned short* dst =
        (unsigned short*)cache + (row * kv_heads + head) * GM_HEAD + 4 * lane;
    dst[0] = __llmcuda_f2h(x0);
    dst[1] = __llmcuda_f2h(x1);
    dst[2] = __llmcuda_f2h(x2);
    dst[3] = __llmcuda_f2h(x3);
    return;
  }
  float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
  for (int o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  const float d = amax / 127.0f;
  const float id = d != 0.0f ? 1.0f / d : 0.0f;
  unsigned char* base = (unsigned char*)cache + row * (long long)(kv_heads * GM_Q8_HEAD);
  unsigned char* codes = base + head * GM_HEAD + 4 * lane;
  codes[0] = (unsigned char)(signed char)(int)roundf(x0 * id);
  codes[1] = (unsigned char)(signed char)(int)roundf(x1 * id);
  codes[2] = (unsigned char)(signed char)(int)roundf(x2 * id);
  codes[3] = (unsigned char)(signed char)(int)roundf(x3 * id);
  if ((lane & 7) == 0) {
    const unsigned short dh = __llmcuda_f2h(d);
    __builtin_memcpy(base + kv_heads * GM_HEAD + (head * 4 + (lane >> 3)) * 2, &dh, 2);
  }
}

// The query and key head norms, the rotation on a sliding layer (`rope`:
// `gm_rope`'s pairs, null for none), and the cache append. `qkv` is a row of `stride` floats a row with the queries at
// `q_off` (q_heads heads), keys at `k_off` and values at `v_off` (kv_heads
// heads each). The queries go to `q16` `[rows][q_heads][128]`, binary16;
// keys and values go to the row's segment's caches at row `position &
// mask`, binary16 or with `q8` q8_0. A block a row.
extern "C" __global__ GM_ROW_KERNEL void gm_qk(
    const float* __restrict__ qkv, int stride, int q_off, int k_off, int v_off,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    unsigned short* __restrict__ q16, const unsigned long long* __restrict__ table, int layer,
    int max_segments, const int* __restrict__ seg, int segments, int q_heads, int kv_heads,
    const float* __restrict__ rope, float eps, int mask, int q8) {
  const int row = blockIdx.x;
  const int s = gm_segment(seg, segments, row);
  const int pos = gm_position(seg, s, row);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  // A lane holds dims 4l..4l+3 of a head: pairs 2l and 2l+1.
  float cs[2] = {1.0f, 1.0f}, sn[2] = {0.0f, 0.0f};
  if (rope) {
    const float* pairs = rope + row * 128LL + 2 * lane;
    __builtin_memcpy(cs, pairs, 8);
    __builtin_memcpy(sn, pairs + 64, 8);
  }
  void* kc = (void*)table[((long long)layer * max_segments + s) * 2];
  void* vc = (void*)table[((long long)layer * max_segments + s) * 2 + 1];
  const long long slot = (long long)(pos & mask);
  const float* src = qkv + (long long)row * stride;
  const int heads = q_heads + 2 * kv_heads;
  for (int h = warp; h < heads; h += GM_WARPS) {
    if (h >= q_heads + kv_heads) {
      // A value head: stored as computed.
      const int vh = h - q_heads - kv_heads;
      const float4 x = *(const float4*)(src + v_off + vh * GM_HEAD + 4 * lane);
      gm_cache_store(vc, slot, kv_heads, vh, lane, q8 != 0, x.x, x.y, x.z, x.w);
      continue;
    }
    const bool is_q = h < q_heads;
    const float* in = is_q ? src + q_off + h * GM_HEAD : src + k_off + (h - q_heads) * GM_HEAD;
    const float* w = is_q ? q_norm : k_norm;
    float4 x = *(const float4*)(in + 4 * lane);
    float sq = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float scale = 1.0f / sqrtf(sq / 128.0f + eps);
    const float4 wv = *(const float4*)(w + 4 * lane);
    x.x = (x.x * scale) * wv.x;
    x.y = (x.y * scale) * wv.y;
    x.z = (x.z * scale) * wv.z;
    x.w = (x.w * scale) * wv.w;
    if (rope) {
      const float a0 = x.x * cs[0] - x.y * sn[0];
      const float b0 = x.x * sn[0] + x.y * cs[0];
      const float a1 = x.z * cs[1] - x.w * sn[1];
      const float b1 = x.z * sn[1] + x.w * cs[1];
      x.x = a0;
      x.y = b0;
      x.z = a1;
      x.w = b1;
    }
    if (is_q) {
      unsigned short* dst = q16 + ((long long)row * q_heads + h) * GM_HEAD + 4 * lane;
      dst[0] = __llmcuda_f2h(x.x);
      dst[1] = __llmcuda_f2h(x.y);
      dst[2] = __llmcuda_f2h(x.z);
      dst[3] = __llmcuda_f2h(x.w);
    } else {
      gm_cache_store(kc, slot, kv_heads, h - q_heads, lane, q8 != 0, x.x, x.y, x.z, x.w);
    }
  }
}

