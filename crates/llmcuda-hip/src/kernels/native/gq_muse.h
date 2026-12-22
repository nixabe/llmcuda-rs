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

// ---- attention ---------------------------------------------------------------

// The keys a row at position `p` reads, from `lo` (0, or the window's
// first), and how they are cut: spans of `len` from `first0` (`lo` rounded
// down to eight), `live` of them, as many as `min_keys` a span allows and
// at most `max_spans`. A function of the row's own position and the
// launch's two constants, so that a row's spans, and with them its bits,
// do not depend on the rows beside it.
__device__ __forceinline__ void gm_spans(int p, int window, int min_keys, int max_spans, int& lo,
                                         int& first0, int& len, int& live) {
  lo = (window > 0 && p + 1 > window) ? p + 1 - window : 0;
  first0 = lo & ~7;
  const int span = p + 1 - first0;
  int n = (span + min_keys - 1) / min_keys;
  n = min(max(n, 1), max_spans);
  len = (span + n - 1) / n;
  len = (len + 15) & ~15;
  live = (span + len - 1) / len;
}

struct gm_cache {
  const void* keys;
  const void* values;
  int kv_heads, kv, mask;
};

// Dims [64 half, 64 half + 64) of the key at position `j`, as the eight
// operands of a score: one run of the row as stored.
template <bool Q8>
__device__ __forceinline__ void gm_keys64(const gm_cache& c, int j, int half, wm_v8h out[8]) {
  const long long row = j & c.mask;
  if (Q8) {
    const unsigned char* base =
        (const unsigned char*)c.keys + row * (long long)(c.kv_heads * GM_Q8_HEAD);
    wm_v8i8 q[8];
    __builtin_memcpy(q, base + c.kv * GM_HEAD + 64 * half, 64);
    unsigned short d[2];
    __builtin_memcpy(d, base + c.kv_heads * GM_HEAD + (c.kv * 4 + 2 * half) * 2, 4);
    for (int s = 0; s < 8; ++s) out[s] = wm_scale_i8(q[s], d[s >> 2]);
    return;
  }
  __builtin_memcpy(out,
                   (const unsigned short*)c.keys + row * ((long long)c.kv_heads * GM_HEAD) +
                       c.kv * GM_HEAD + 64 * half,
                   128);
}

// Dims [8 line, 8 line + 8) of the value at position `j`, as binary16.
template <bool Q8>
__device__ __forceinline__ wm_v8h gm_values8(const gm_cache& c, int j, int line) {
  const long long row = j & c.mask;
  if (Q8) {
    const unsigned char* base =
        (const unsigned char*)c.values + row * (long long)(c.kv_heads * GM_Q8_HEAD);
    wm_v8i8 q;
    __builtin_memcpy(&q, base + c.kv * GM_HEAD + 8 * line, 8);
    unsigned short d;
    __builtin_memcpy(&d, base + c.kv_heads * GM_HEAD + (c.kv * 4 + (line >> 2)) * 2, 2);
    return wm_scale_i8(q, d);
  }
  return wm_load_h8((const unsigned short*)c.values + row * ((long long)c.kv_heads * GM_HEAD) +
                    c.kv * GM_HEAD + 8 * line);
}

// e^x for the softmax's `x <= 0`, by the hardware's 2^x: within a few units
// of fp32's last place where the weight is not already nothing, and the
// weight is rounded to binary16.
__device__ __forceinline__ float gm_exp(float x) {
  return __builtin_amdgcn_exp2f(x * 1.44269504f);
}

// One lane's running attention: `top` the maximum logit, `total` its
// query's sum of exp(logit - top) over the lane's keys (both lanes of a
// query hold half of it) and `acc[d][e]` that sum times dim 8 line + d of
// the values, for query 8 half + e.
struct gm_running {
  float top, total;
  wm_v8f acc[8];
};

__device__ __forceinline__ void gm_start(gm_running& r) {
  r.top = GM_LOWEST;
  r.total = 0.0f;
  for (int d = 0; d < 8; ++d)
    for (int e = 0; e < 8; ++e) r.acc[d][e] = 0.0f;
}

// Sixteen keys from position `j0`, of a span ending at `last`, as the
// operands of a step: `keys` this lane's share of the score product's,
// `v` its share of the values, a key each (`gm_dim`).
//
// A lane with no key of its own reads the last one, to which `gm_weigh`
// gives no weight there; no load is behind a test of the lane's own.
template <bool Q8>
__device__ __forceinline__ void gm_step_keys(const gm_cache& cache, int j0, int last,
                                             wm_v8h keys[8]) {
  const int lane = threadIdx.x & 31;
  gm_keys64<Q8>(cache, min(j0 + wm_line(lane), last), wm_half(lane), keys);
}

template <bool Q8>
__device__ __forceinline__ void gm_step_values(const gm_cache& cache, int j0, int last,
                                               wm_v8h v[8]) {
  const int lane = threadIdx.x & 31;
  const int line = wm_line(lane), half = wm_half(lane);
  for (int e = 0; e < 8; ++e) v[e] = gm_values8<Q8>(cache, min(j0 + 8 * half + e, last), line);
}

// Dim 8 line + d of a step's eight values, for the value product.
__device__ __forceinline__ wm_v8h gm_dim(const wm_v8h v[8], int d) {
  // Two keys' halves a word: a permute each, where an element at a time is
  // two moves.
  const unsigned pick = (d & 1) ? 0x07060302u : 0x05040100u;
  unsigned x[4];
  for (int i = 0; i < 4; ++i) {
    unsigned a[4], b[4];
    __builtin_memcpy(a, &v[2 * i], 16);
    __builtin_memcpy(b, &v[2 * i + 1], 16);
    x[i] = __builtin_amdgcn_perm(b[d >> 1], a[d >> 1], pick);
  }
  return __builtin_bit_cast(wm_v8h, x);
}

// This lane's scores of the sixteen keys `keys`.
//
//   scores  C[key 16][query 16] = K Q^T. The keys are the A operand, so a
//           lane's share of a key row is consecutive dims as stored; the
//           queries, binary16 as the CUDA forward rounds them, are the B
//           operand and live in registers for the whole scan. The head
//           dimension is contracted in a permuted order: the lanes holding
//           the first half of a step's sixteen dims walk dims [0, 64) and
//           the others [64, 128), so that a lane's share is one 64-dim run.
__device__ __forceinline__ wm_v8f gm_scores(const wm_v8h keys[8], const wm_v8h qh[8]) {
  wm_v8f c;
  for (int e = 0; e < 8; ++e) c[e] = 0.0f;
  for (int d = 0; d < 8; ++d) c = wm_mma(keys[d], qh[d], c);
  return c;
}

// The softmax of a step's scores `c`, online, into `r`: the weights the
// value product takes. The query sees keys `lo <= j <= hi`. In fp32, a
// running maximum a query. A lane of the score product holds eight keys of
// one query, so a query's state is two lanes'.
__device__ __forceinline__ wm_v8h gm_weigh(wm_v8f c, bool ok, int j0, int lo, int hi, float scale,
                                           gm_running& r) {
  const int half = wm_half(threadIdx.x & 31);
  wm_v8f s;
  // Only a span's ends hold keys a query does not see.
  const bool whole = j0 >= lo && j0 + 15 <= hi;
  for (int e = 0; e < 8; ++e) s[e] = c[e] * scale;
  if (!whole)
    for (int e = 0; e < 8; ++e) {
      const int j = j0 + 8 * half + e;
      if (j < lo || j > hi) s[e] = GM_LOWEST;
    }
  float x = GM_LOWEST;
  for (int e = 0; e < 8; ++e) x = fmaxf(x, s[e]);
  x = ok ? fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 16)) : GM_LOWEST;
  // The maximum settles early in a scan: a step that raises no query's
  // rescales nothing.
  if (__builtin_amdgcn_ballot_w32(x > r.top) != 0u) {
    const float now = fmaxf(r.top, x);
    const float f = now != r.top ? gm_exp(r.top - now) : 1.0f;
    r.top = now;
    r.total *= f;
    // An accumulator lane holds eight queries; each by its own.
    wm_v8f fv;
    for (int e = 0; e < 8; ++e) fv[e] = __shfl_sync(0xffffffffu, f, 8 * half + e);
    for (int d = 0; d < 8; ++d) r.acc[d] = r.acc[d] * fv;
  }
  wm_v8f pr;
  for (int e = 0; e < 8; ++e) pr[e] = gm_exp(s[e] - r.top);
  if (!whole)
    for (int e = 0; e < 8; ++e)
      if (!(s[e] > GM_LOWEST)) pr[e] = 0.0f;
  if (!ok)
    for (int e = 0; e < 8; ++e) pr[e] = 0.0f;
  for (int e = 0; e < 8; ++e) r.total += pr[e];
  return __builtin_convertvector(pr, wm_v8h);
}

// The scan of positions [first, last] for this lane's query (head), which
// sees keys `lo <= j <= p`. The values are O[query 16][dim 16] += P V, eight
// times for the 128 dims, the probabilities in binary16 where the score
// product left them.
template <bool Q8>
__device__ __forceinline__ void gm_scan(const gm_cache& cache, bool ok, int p, int lo,
                                        const wm_v8h qh[8], float scale, int first, int last,
                                        gm_running& r) {
  for (int j0 = first; j0 <= last; j0 += 16) {
    wm_v8h keys[8], vals[8];
    gm_step_keys<Q8>(cache, j0, last, keys);
    gm_step_values<Q8>(cache, j0, last, vals);
    const wm_v8h ph = gm_weigh(gm_scores(keys, qh), ok, j0, lo, min(p, last), scale, r);
    for (int d = 0; d < 8; ++d) r.acc[d] = wm_mma(ph, gm_dim(vals, d), r.acc[d]);
  }
}

// What a span leaves for the merge: this wave's row's group of heads.
__device__ __forceinline__ void gm_store_part(const gm_running& r, bool ok, int group,
                                              float* __restrict__ part, long long head, int nz,
                                              int z) {
  const int lane = threadIdx.x & 31;
  const int line = wm_line(lane), half = wm_half(lane);
  const float total = r.total + __shfl_xor_sync(0xffffffffu, r.total, 16);
  // acc[d][e]: dims 8 line + d of query 8 half + e.
  const long long per_head = (long long)nz * 130;
  float* base = part + (head * nz + z) * 130;
  for (int e = 0; e < 8; ++e) {
    const int qn = 8 * half + e;
    if (qn >= group) break;
    for (int d = 0; d < 8; ++d) base[qn * per_head + 2 + 8 * line + d] = r.acc[d][e];
  }
  if (half == 0 && ok) {
    base[line * per_head] = r.top;
    base[line * per_head + 1] = total;
  }
}

// Partial attention of one row's query heads of one key-value head over
// span `blockIdx.z` of the keys the row reads (`gm_spans`). Writes, a
// (row, head, span), `[max logit, sum exp(logit - max), dim sums of
// exp(logit - max) * value]`, 130 floats at `part + ((row * q_heads + h) *
// gridDim.z + z) * 130`; `gm_attn_merge` joins the spans. A span past the
// row's keys writes nothing, and the merge does not read it.
//
// `q16` `[rows][q_heads][128]`, binary16. A row is a query at its own
// position against its own segment's caches (`gm_segment`): the rows of a
// prefill piece, of one sequence, or the rows of a decode step, a sequence
// each. Every row's keys must be in the cache before any row's attention:
// `gm_qk` runs over all of them first. The group (`q_heads / kv_heads`) is
// at most sixteen. grid: (kv_heads, rows, max_spans), 32 threads.
template <bool Q8>
__device__ __forceinline__ void gm_attn_impl(const unsigned short* __restrict__ q16,
                                             const unsigned long long* __restrict__ table,
                                             int layer, int max_segments,
                                             const int* __restrict__ seg, int segments,
                                             float* __restrict__ part, int q_heads, int kv_heads,
                                             int window, int mask, int min_keys, float scale) {
  const int lane = threadIdx.x & 31;
  const int line = wm_line(lane), half = wm_half(lane);
  const int kv = blockIdx.x, row = blockIdx.y, z = blockIdx.z, nz = gridDim.z;
  const int group = q_heads / kv_heads;
  const int s = gm_segment(seg, segments, row);
  const int p = gm_position(seg, s, row);
  int lo, first0, len, live;
  gm_spans(p, window, min_keys, nz, lo, first0, len, live);
  if (z >= live) return;
  const int first = first0 + z * len;
  const int last = min(p, first + len - 1);

  gm_cache cache;
  cache.keys = (const void*)table[((long long)layer * max_segments + s) * 2];
  cache.values = (const void*)table[((long long)layer * max_segments + s) * 2 + 1];
  cache.kv_heads = kv_heads;
  cache.kv = kv;
  cache.mask = mask;

  // This lane's query is head `kv * group + line`; a lane past the group
  // reads the group's first and scores nothing with it.
  const bool ok = line < group;
  const int h = kv * group + (ok ? line : 0);
  wm_v8h qh[8];
  __builtin_memcpy(qh, q16 + ((long long)row * q_heads + h) * GM_HEAD + 64 * half, 128);

  gm_running r;
  gm_start(r);
  gm_scan<Q8>(cache, ok, p, lo, qh, scale, first, last, r);
  gm_store_part(r, ok, group, part, (long long)row * q_heads + kv * group, nz, z);
}

// `gm_attn` for a prefill piece: consecutive rows of one sequence, GM_WR a
// block, a wave a row. The rows read the same keys but for their ends, and
// a q8_0 key's decoding costs what its contraction does, so the block
// decodes every key once: of each GM_WT steps of sixteen keys a wave
// decodes a share, a step's keys or its values, into shared memory, and
// then every wave contracts all of them with its own row's queries, which
// see no key past their own position (or, `window`, before their window).
// The buffers fill a block's shared memory.
//
// The spans are cut for the block, by its last row's position and its
// first row's window; `gm_attn_merge` cuts them the same. grid: (kv_heads,
// blocks of rows, max_spans).
#define GM_WR 16
#define GM_WT 8
__device__ __forceinline__ void gm_block_spans(int p0, int p1, int window, int min_keys,
                                               int max_spans, int& first0, int& len, int& live) {
  first0 = (window > 0 && p0 + 1 > window) ? (p0 + 1 - window) & ~7 : 0;
  const int span = p1 + 1 - first0;
  int n = (span + min_keys - 1) / min_keys;
  n = min(max(n, 1), max_spans);
  len = (((span + n - 1) / n) + 15) & ~15;
  live = (span + len - 1) / len;
}

template <bool Q8>
__device__ __forceinline__ void gm_attn_wide_impl(
    const unsigned short* __restrict__ q16, const unsigned long long* __restrict__ table,
    int layer, int max_segments, const int* __restrict__ seg, int rows,
    float* __restrict__ part, int q_heads, int kv_heads, int window, int mask, int min_keys,
    float scale) {
  __shared__ wm_v8h kd[GM_WT][8][32], vd[GM_WT][8][32];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int line = wm_line(lane), half = wm_half(lane);
  const int kv = blockIdx.x, z = blockIdx.z, nz = gridDim.z;
  const int group = q_heads / kv_heads;
  const int r0 = blockIdx.y * GM_WR, row = r0 + wave;
  const bool live_row = row < rows;
  const int p = seg[1] + (live_row ? row : rows - 1);
  int first0, len, live;
  gm_block_spans(seg[1] + r0, seg[1] + min(r0 + GM_WR, rows) - 1, window, min_keys, nz, first0,
                 len, live);
  if (z >= live) return;
  const int first = first0 + z * len;
  const int last = min(seg[1] + min(r0 + GM_WR, rows) - 1, first + len - 1);
  const int lo = (window > 0 && p + 1 > window) ? p + 1 - window : 0;

  gm_cache cache;
  cache.keys = (const void*)table[(long long)layer * max_segments * 2];
  cache.values = (const void*)table[(long long)layer * max_segments * 2 + 1];
  cache.kv_heads = kv_heads;
  cache.kv = kv;
  cache.mask = mask;

  const bool ok = line < group;
  const int h = kv * group + (ok ? line : 0);
  wm_v8h qh[8];
  __builtin_memcpy(qh, q16 + ((long long)(live_row ? row : r0) * q_heads + h) * GM_HEAD + 64 * half,
                   128);
  gm_running r;
  gm_start(r);

  // This wave's share of a turn: step `wave / 2`, its keys or its values.
  const int share = wave >> 1;
  const bool values = wave & 1;
  auto decode = [&](int j) {
    if (j + share * 16 > last) return;
    wm_v8h x[8];
    if (values)
      gm_step_values<Q8>(cache, j + share * 16, last, x);
    else
      gm_step_keys<Q8>(cache, j + share * 16, last, x);
    for (int d = 0; d < 8; ++d) {
      if (values)
        vd[share][d][lane] = gm_dim(x, d);
      else
        kd[share][d][lane] = x[d];
    }
  };
  for (int j = first; j <= last; j += 16 * GM_WT) {
    decode(j);
    __syncthreads();
    if (live_row) {
#pragma unroll
      for (int t = 0; t < GM_WT; ++t) {
        const int j0 = j + 16 * t;
        if (j0 > min(p, last)) break;
        wm_v8f c;
        for (int e = 0; e < 8; ++e) c[e] = 0.0f;
        for (int d = 0; d < 8; ++d) c = wm_mma(kd[t][d][lane], qh[d], c);
        const wm_v8h ph = gm_weigh(c, ok, j0, lo, min(p, last), scale, r);
        for (int d = 0; d < 8; ++d) r.acc[d] = wm_mma(ph, vd[t][d][lane], r.acc[d]);
      }
    }
    __syncthreads();
  }
  if (live_row) gm_store_part(r, ok, group, part, (long long)row * q_heads + kv * group, nz, z);
}

#define GM_ATTN_WIDE_ENTRY(NAME, Q8)                                                           \
  extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(1, 32 * GM_WR), amdgpu_num_vgpr(192))) void NAME( \
      const unsigned short* __restrict__ q16, const unsigned long long* __restrict__ table,    \
      int layer, int max_segments, const int* __restrict__ seg, int rows,                      \
      float* __restrict__ part, int q_heads, int kv_heads, int window, int mask, int min_keys, \
      float scale) {                                                                           \
    gm_attn_wide_impl<Q8>(q16, table, layer, max_segments, seg, rows, part, q_heads, kv_heads, \
                          window, mask, min_keys, scale);                                      \
  }
GM_ATTN_WIDE_ENTRY(gm_attn_wide, false)
GM_ATTN_WIDE_ENTRY(gm_attn_wide_q8, true)

#define GM_ATTN_ENTRY(NAME, Q8)                                                                \
  extern "C" __global__ GM_ONE_WAVE void NAME(                                                 \
      const unsigned short* __restrict__ q16, const unsigned long long* __restrict__ table,    \
      int layer, int max_segments, const int* __restrict__ seg, int segments,                  \
      float* __restrict__ part, int q_heads, int kv_heads, int window, int mask, int min_keys, \
      float scale) {                                                                           \
    gm_attn_impl<Q8>(q16, table, layer, max_segments, seg, segments, part, q_heads, kv_heads,  \
                     window, mask, min_keys, scale);                                           \
  }
GM_ATTN_ENTRY(gm_attn, false)
GM_ATTN_ENTRY(gm_attn_q8, true)

// Most spans a row, `MAX_SPANS` in gq/muse.rs.
#define GM_MAX_SPANS 1024
typedef float float2_u __attribute__((ext_vector_type(2)));

// The spans of `gm_attn` joined, normalized and gated:
// `out[row][h][d] = (sum_z e^(m_z - M) o_z[d]) / (sum_z e^(m_z - M) l_z) *
// sigmoid(gate[row][gate_off + h * 128 + d])`, fp32, `out` `[rows][q_heads]
// [128]`. The spans that hold keys are recomputed from the row's position
// as `gm_attn` cut them, or, of a launch of `wide_rows` rows,
// `gm_attn_wide`. With `y`, `out` as q8_1 as well. grid: (q_heads, rows), 128 threads.
extern "C" __global__ void gm_attn_merge(const float* __restrict__ part,
                                         const float* __restrict__ gate, int gate_stride,
                                         int gate_off, const int* __restrict__ seg, int segments,
                                         float* __restrict__ out, int window, int min_keys,
                                         int max_spans, unsigned char* __restrict__ y,
                                         int wide_rows) {
  const int d = threadIdx.x, h = blockIdx.x, row = blockIdx.y, q_heads = gridDim.x;
  const int s = gm_segment(seg, segments, row);
  const int p = gm_position(seg, s, row);
  int lo, first0, len, live;
  if (wide_rows > 0) {
    const int r0 = row / GM_WR * GM_WR;
    gm_block_spans(seg[1] + r0, seg[1] + min(r0 + GM_WR, wide_rows) - 1, window, min_keys,
                   max_spans, first0, len, live);
  } else {
    gm_spans(p, window, min_keys, max_spans, lo, first0, len, live);
  }
  const float* base = part + ((long long)row * q_heads + h) * max_spans * 130;
  // The spans' weights, once a head: a thread a span at a time.
  __shared__ float tops[GM_MAX_SPANS], sums[GM_MAX_SPANS];
  float top = GM_LOWEST;
  for (int z = d; z < live; z += GM_HEAD) {
    float2_u b;
    __builtin_memcpy(&b, base + z * 130, 8);
    tops[z] = b[0];
    sums[z] = b[1];
  }
  __syncthreads();
  for (int z = d & 31; z < live; z += 32) top = fmaxf(top, tops[z]);
  for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
  // Eight spans' values asked for together: one at a time, a thread waits
  // for memory once a span.
  float total = 0.0f, acc = 0.0f;
  for (int z0 = 0; z0 < live; z0 += 8) {
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = base[min(z0 + i, live - 1) * 130 + 2 + d];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (z0 + i >= live) break;
      const float w = expf(tops[z0 + i] - top);
      total = fmaf(sums[z0 + i], w, total);
      acc = fmaf(v[i], w, acc);
    }
  }
  const float g = gate[(long long)row * gate_stride + gate_off + h * GM_HEAD + d];
  const long long head = (long long)row * q_heads + h;
  const float v = (acc / total) * (1.0f / (1.0f + expf(-g)));
  out[head * GM_HEAD + d] = v;
  if (y != nullptr) gm_q8_1_store<1>(y + (head * (GM_HEAD / 32) + d / 32) * 36, &v);
}

// ---- the head ----------------------------------------------------------------

// The logit transform, in place: `cap * tanh(scale * x / cap)`, or
// `scale * x` with no cap. Each step rounded as llama.cpp's graph does.
extern "C" __global__ void gm_cap(float* __restrict__ x, long long n, float scale, float cap) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = x[i] * scale;
  if (cap > 0.0f) v = tanhf(v * (1.0f / cap)) * cap;
  x[i] = v;
}

// The `k` largest of each row's `n` values, largest first and the lowest
// index first among equals, in two launches, as `muse_top_k_part` and
// `muse_top_k_merge` of llmcuda-cuda's `muse/ops.cuh`: each part of a row
// leaves its own `k` largest, and a block a row picks among those. An
// element among its row's largest is among its part's, so the two give what
// one pick over the row gives. One block for the whole of a row of 202,048
// is one workgroup processor's work of the card's 28.
//
// Pick `j` is the best of what orders after pick `j - 1`. Neither
// comparison admits a NaN, so none is picked; a pick with nothing left is
// -inf at index 0x7fffffff.
#define GM_TOP_THREADS 256
#define GM_TOP_WAVES (GM_TOP_THREADS / 32)
#define GM_TOP_PART 2048
#define GM_TOP_KERNEL __attribute__((amdgpu_flat_work_group_size(1, GM_TOP_THREADS)))

__device__ __forceinline__ void gm_better(float& v, int& id, float x, int i) {
  if (x > v || (x == v && i < id)) {
    v = x;
    id = i;
  }
}

// The `k` largest of `m` candidates: values `v`, and indices `ids`, or with
// `ids` null `base` plus the position. Into `ov` (unless null) and `oi`.
__device__ __forceinline__ void gm_top_pick(const float* __restrict__ v,
                                            const int* __restrict__ ids, int base, int m, int k,
                                            float* __restrict__ ov, int* __restrict__ oi) {
  __shared__ float wv[GM_TOP_WAVES];
  __shared__ int wi[GM_TOP_WAVES];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  float pv = -GM_NEG_INF;
  int pid = -1;
  for (int j = 0; j < k; ++j) {
    float bv = GM_NEG_INF;
    int bi = 0x7fffffff;
    for (int c = threadIdx.x; c < m; c += GM_TOP_THREADS) {
      const float x = v[c];
      const int i = ids ? ids[c] : base + c;
      if (x < pv || (x == pv && i > pid)) gm_better(bv, bi, x, i);
    }
    for (int o = 16; o > 0; o >>= 1)
      gm_better(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
    if (lane == 0) {
      wv[wave] = bv;
      wi[wave] = bi;
    }
    __syncthreads();
    // Every thread joins the waves' for itself.
    for (int w = 0; w < GM_TOP_WAVES; ++w) gm_better(bv, bi, wv[w], wi[w]);
    __syncthreads();
    if (threadIdx.x == 0) {
      if (ov) ov[j] = bv;
      oi[j] = bi;
    }
    pv = bv;
    pid = bi;
  }
}

// Each part's: grid (parts, rows); into `cv`, `ci` `[rows][parts][k]`.
extern "C" __global__ GM_TOP_KERNEL void gm_top_part(const float* __restrict__ x, int n, int k,
                                                     float* __restrict__ cv,
                                                     int* __restrict__ ci) {
  const int base = blockIdx.x * GM_TOP_PART;
  const long long out = ((long long)blockIdx.y * gridDim.x + blockIdx.x) * k;
  gm_top_pick(x + (long long)blockIdx.y * n + base, nullptr, base, min(GM_TOP_PART, n - base), k,
              cv + out, ci + out);
}

// The parts' joined: grid (rows). `values` may be null.
extern "C" __global__ GM_TOP_KERNEL void gm_top_merge(const float* __restrict__ cv,
                                                      const int* __restrict__ ci, int parts,
                                                      int k, int* __restrict__ ids,
                                                      float* __restrict__ values) {
  const long long in = (long long)blockIdx.x * parts * k, out = (long long)blockIdx.x * k;
  gm_top_pick(cv + in, ci + in, 0, parts * k, k, values ? values + out : nullptr, ids + out);
}
