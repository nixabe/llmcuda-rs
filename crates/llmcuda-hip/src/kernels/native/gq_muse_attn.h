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
