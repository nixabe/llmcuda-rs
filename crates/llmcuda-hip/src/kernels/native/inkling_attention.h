// inkling2_loop attention, on the wave matrix multiply.
//
// The contracts are the CUDA backend's kernels of the same names, entry for
// entry and argument for argument, so one launcher drives both. Three of
// them have no matrix multiply in them and are that source with its inline
// assembly spelled out (`ink_kv_q8_rows`, `ink_dec_attn_merge_live`,
// `ink_linear_tiled`). The two attention kernels are written for this
// backend's instruction, and share one scan.
//
// p_j = exp(s_j) / (1 + sum exp(s)), s_j = q . k_j * scale + bias(p - j) -
// sink, over the cache rows a query may see. head_dim is 128 and there are
// sixteen relative features.
//
// A wave scans sixteen keys a step against up to sixteen queries:
//
//   scores  C[key 16][query 16] = K Q^T. The keys are the A operand, so a
//           lane's share of a key row is consecutive dims as stored; the
//           queries are the B operand and live in registers for the whole
//           scan, as hi + lo binary16 (hi the nearest binary16, lo the
//           binary16 of what that rounding dropped: about 22 bits between
//           them, where one binary16 moved a score by ~1e-3). The head
//           dimension is contracted in a permuted order - the lanes holding
//           the first half of a step's sixteen dims walk dims [0, 64) and
//           the others [64, 128) - so that share is one 64-dim run.
//   softmax in fp32, online, a running maximum per query. A lane of the
//           score product holds eight keys of one query, so a query's state
//           is two lanes'.
//   values  O[query 16][dim 16] += P V, eight times for the 128 dims. The
//           score product's layout is the A operand's, so the probabilities
//           go in where they are, as hi + lo. A lane of the B operand is
//           one dim of eight keys; which sixteen dims a product takes is
//           free, and product d takes dims 8 line + d, so that what a lane
//           reads of a value row across the eight is one 8-dim run.
//
// A q8_0 cache row is `kv_heads * 136` bytes: every head's 128 int8, then
// every head's four binary16 scales, one a 32-element block. Each key and
// value becomes the binary16 of q * d as it is loaded.

typedef unsigned int am_v4u __attribute__((ext_vector_type(4)));

#define AM_LOWEST (-1.0e30f)

// Eight fp32 as hi + lo binary16.
__device__ __forceinline__ void am_split(wm_v8f v, wm_v8h& hi, wm_v8h& lo) {
  hi = __builtin_convertvector(v, wm_v8h);
  lo = __builtin_convertvector(v - __builtin_convertvector(hi, wm_v8f), wm_v8h);
}

// What a scan reads its keys and values from.
struct am_cache {
  const void* keys;
  const void* values;
  int kv_heads, kv, mask;
};

// Dims [64 half, 64 half + 64) of the key at position `j`, as the eight
// operands of a score: one run of the row as stored.
template <bool Q8>
__device__ __forceinline__ void am_keys64(const am_cache& c, int j, int half, wm_v8h out[8]) {
  const long long row = j & c.mask;
  if (Q8) {
    const unsigned char* base = (const unsigned char*)c.keys + row * (c.kv_heads * 136);
    wm_v8i8 q[8];
    __builtin_memcpy(q, base + c.kv * 128 + 64 * half, 64);
    unsigned short d[2];
    __builtin_memcpy(d, base + c.kv_heads * 128 + (c.kv * 4 + 2 * half) * 2, 4);
    for (int s = 0; s < 8; ++s) out[s] = wm_scale_i8(q[s], d[s >> 2]);
    return;
  }
  __builtin_memcpy(out,
                   (const unsigned short*)c.keys + row * ((long long)c.kv_heads * 128) +
                       c.kv * 128 + 64 * half,
                   128);
}

// Dims [8 line, 8 line + 8) of the value at position `j`, as binary16.
template <bool Q8>
__device__ __forceinline__ wm_v8h am_values8(const am_cache& c, int j, int line) {
  const long long row = j & c.mask;
  if (Q8) {
    const unsigned char* base = (const unsigned char*)c.values + row * (c.kv_heads * 136);
    wm_v8i8 q;
    __builtin_memcpy(&q, base + c.kv * 128 + 8 * line, 8);
    unsigned short d;
    __builtin_memcpy(&d, base + c.kv_heads * 128 + (c.kv * 4 + (line >> 2)) * 2, 2);
    return wm_scale_i8(q, d);
  }
  return wm_load_h8((const unsigned short*)c.values + row * ((long long)c.kv_heads * 128) +
                    c.kv * 128 + 8 * line);
}

// One query, as the two lanes that hold its halves see it.
struct am_query {
  bool ok;      // the query exists
  int p;        // its position: it sees keys j <= p
  int lo;       // and j >= lo
  wm_v8f x[8];  // this lane's 64 of its dims, [64 half, 64 half + 64)
  float rf[16]; // its relative features
  const float* table;  // its bias by distance, the sink subtracted
  float sink;
};

// The scan of positions [first, last] for this lane's query, `first` a
// multiple of eight. On return `top` is the running maximum logit (it
// starts where the caller put it), `total` this query's sum of exp(logit -
// top) (both lanes of a query hold the whole of it) and `acc[d][e]` the
// same sum times dim 8 line + d of the values, for query 8 half + e.
//
// Nothing a lane loads is behind a test of its own: a wave waits for a load
// where it first uses the value, so a load a lane might skip is a load the
// wave waits for alone. A lane with no key, value or query of its own reads
// a neighbour's and discards it. What is conditional is wave-uniform:
// `tabled` (the bias is a lookup, in `query.table`), and whether any query
// of the wave is within `extent` of the step's keys (`p_near` is the
// smallest position among them).
template <bool Q8, bool DEC>
__device__ __forceinline__ void am_scan(
    const am_cache& cache, const am_query& query, const float* __restrict__ rel_bias,
    bool tabled, int p_near, int extent, float scale, int first, int last, float& top,
    float& total, wm_v8f acc[8]) {
  const int lane = threadIdx.x & 31;
  const int line = wm_line(lane), half = wm_half(lane);

  // The query as the B operand, hi and lo.
  wm_v8h qh[8], ql[8];
  for (int d = 0; d < 8; ++d) am_split(query.x[d], qh[d], ql[d]);

  for (int j0 = first; j0 <= last; j0 += 16) {
    // This lane's key, in one run.
    wm_v8h keys[8];
    const int jk = j0 + line;
    am_keys64<Q8>(cache, min(jk, last), half, keys);
    float bias[8];
    for (int e = 0; e < 8; ++e) bias[e] = 0.0f;
    if (tabled) {
      for (int e = 0; e < 8; ++e) {
        const int dist = query.p - (j0 + 8 * half + e);
        bias[e] = query.table[min(max(dist, 0), extent)];
      }
    } else if (p_near - (j0 + 15) < extent) {
      for (int e = 0; e < 8; ++e) {
        const int dist = query.p - (j0 + 8 * half + e);
        float br[16];
        __builtin_memcpy(br, rel_bias + (long long)min(max(dist, 0), extent - 1) * 16, 64);
        float b = 0.0f;
        for (int f = 0; f < 16; ++f) b = fmaf(br[f], query.rf[f], b);
        bias[e] = dist < extent ? b : 0.0f;
      }
    }

    // Scores. A lane past the last key contracts zeros. The low parts
    // first: the small terms into the accumulator before the large ones.
    wm_v8f c;
    for (int e = 0; e < 8; ++e) c[e] = 0.0f;
    if (jk > last) {
      for (int d = 0; d < 8; ++d) keys[d] = wm_zero_h8();
    }
    for (int d = 0; d < 8; ++d) c = wm_mma(keys[d], ql[d], c);
    for (int d = 0; d < 8; ++d) c = wm_mma(keys[d], qh[d], c);

    // Its eight dims of each of the step's eight values, issued together
    // and ahead of the softmax, which is arithmetic enough to cover them.
    wm_v8h vals[8];
    for (int e = 0; e < 8; ++e) {
      vals[e] = am_values8<Q8>(cache, min(j0 + 8 * half + e, last), line);
    }

    // c[e]: this lane's query against key j0 + 8 half + e.
    wm_v8f s;
    float x = AM_LOWEST;
    for (int e = 0; e < 8; ++e) {
      const int j = j0 + 8 * half + e;
      const bool live = query.ok && j <= query.p && j >= query.lo && j <= last;
      float b = bias[e];
      if (!tabled && !DEC) b -= query.sink;
      float v = c[e] * scale + b;
      if (DEC) v -= query.sink;
      s[e] = live ? v : AM_LOWEST;
      x = fmaxf(x, s[e]);
    }
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 16));
    const float now = fmaxf(top, x);
    const float f = now != top ? expf(top - now) : 1.0f;
    top = now;
    wm_v8f p;
    float sum = 0.0f;
    for (int e = 0; e < 8; ++e) {
      p[e] = s[e] > AM_LOWEST ? expf(s[e] - now) : 0.0f;
      sum += p[e];
    }
    total = total * f + sum;

    // An accumulator lane holds eight queries; each is rescaled by its own.
    wm_v8f fv;
    for (int e = 0; e < 8; ++e) fv[e] = __shfl_sync(0xffffffffu, f, 8 * half + e);
    wm_v8h ph, pl;
    am_split(p, ph, pl);
    for (int e = 0; e < 8; ++e) {
      if (j0 + 8 * half + e > last) vals[e] = wm_zero_h8();
    }
    for (int d = 0; d < 8; ++d) {
      // Dim 8 line + d of the eight keys.
      wm_v8h v;
      for (int e = 0; e < 8; ++e) v[e] = vals[e][d];
      acc[d] = acc[d] * fv;
      acc[d] = wm_mma(pl, v, acc[d]);
      acc[d] = wm_mma(ph, v, acc[d]);
    }
  }
  total += __shfl_xor_sync(0xffffffffu, total, 16);
}

// Sixteen consecutive query rows of one head against the cache: rows j <= p
// (and j > p - window when window > 0), p = pos[0] + row. Position j is
// cache row `j & mask`.
//
// The bias comes one of two ways. With `table` (rows x heads x (extent + 1),
// the sink already subtracted, the last entry every distance past the
// extent) it is a lookup. Without, it is computed for the distances a row
// reaches: bias(d) = rel_bias[d] . r[row][head] for d < extent and zero
// past it, less the sink.
//
// grid: (heads, ceil(tokens / 16)), one wave a block.
template <bool Q8>
__device__ __forceinline__ void ink_attn_mma_impl(
    const float* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ table,
    const float* __restrict__ r, const float* __restrict__ sink,
    const float* __restrict__ rel_bias, float* __restrict__ out, const int* __restrict__ pos,
    int window, int extent, int heads, int kv_heads, int tokens, float scale, int mask) {
  const int lane = threadIdx.x & 31;
  const int line = wm_line(lane), half = wm_half(lane);
  const int h = blockIdx.x, r0 = blockIdx.y * 16;
  const int p0 = pos[0];
  const int p_first = p0 + r0;
  const int p_last = p0 + min(r0 + 15, tokens - 1);

  am_cache cache;
  cache.keys = k_cache;
  cache.values = v_cache;
  cache.kv_heads = kv_heads;
  cache.kv = h / (heads / kv_heads);
  cache.mask = mask;

  // A lane past the last row reads the last row's query, and scores
  // nothing with it.
  am_query query;
  const int row = r0 + line;
  const long long at = (long long)min(row, tokens - 1) * heads + h;
  query.ok = row < tokens;
  query.p = p0 + row;
  query.lo = window > 0 ? query.p - window + 1 : 0;
  __builtin_memcpy(query.x, q + at * 128 + 64 * half, 256);
  const bool tabled = table != nullptr;
  query.table = table + at * (extent + 1);
  query.sink = 0.0f;
  for (int i = 0; i < 16; ++i) query.rf[i] = 0.0f;
  if (!tabled) {
    __builtin_memcpy(query.rf, r + at * 16, 64);
    query.sink = sink[at];
  }

  wm_v8f acc[8];
  for (int d = 0; d < 8; ++d)
    for (int e = 0; e < 8; ++e) acc[d][e] = 0.0f;
  // The sink: logit zero, weight one, attending to nothing.
  float top = 0.0f, total = half == 0 ? 1.0f : 0.0f;
  int first = (window > 0 && p_first + 1 > window) ? p_first + 1 - window : 0;
  first &= ~7;
  am_scan<Q8, false>(cache, query, rel_bias, tabled, p_first, extent, scale, first, p_last, top,
                     total, acc);

  const float inv = 1.0f / total;
  for (int e = 0; e < 8; ++e) {
    const int qrow = r0 + 8 * half + e;
    const float iq = __shfl_sync(0xffffffffu, inv, 8 * half + e);
    if (qrow >= tokens) continue;
    float* o = out + ((long long)qrow * heads + h) * 128 + 8 * line;
    for (int d = 0; d < 8; ++d) o[d] = acc[d][e] * iq;
  }
}

// Decode attention: one row's next position against its own cache, every
// query head of a key-value head in one walk, the heads of the group being
// the queries of the scan.
//
// A (key-value head, row) is cut into gridDim.z * waves contiguous spans of
// the visible keys, a wave a span, each at least `min_keys` long. A wave
// writes an unnormalized partial for the merge, per head: `[max logit, sum
// exp(logit - max), dim sums of exp(logit - max) * value]`, the sink's
// logit already subtracted.
//
// At most eight heads a group. grid: (kv_heads, rows, Z), a multiple of 32
// threads.
template <bool Q8>
__device__ __forceinline__ void ink_dec_attn_mma_impl(
    const float* __restrict__ proj, const unsigned long long* __restrict__ ptrs,
    const int* __restrict__ pos, const float* __restrict__ q_clip,
    const float* __restrict__ rel_clip, const float* __restrict__ rel_bias,
    float* __restrict__ part, int ldo, int q_off, int rel_off, int sink_off, int heads,
    int kv_heads, int window, int extent, float qk_clip, float rel_bound, float alpha,
    float floor_at, int mask, int min_keys) {
  const int lane = threadIdx.x & 31;
  const int line = wm_line(lane), half = wm_half(lane);
  const int waves = blockDim.x >> 5;
  const int z = blockIdx.z * waves + (threadIdx.x >> 5), nz = gridDim.z * waves;
  const int kv = blockIdx.x, row = blockIdx.y;
  const int group = heads / kv_heads;

  const int p = pos[row];
  const int lo = (window > 0 && p + 1 > window) ? p + 1 - window : 0;
  const int lo8 = lo & ~7;
  int len = (p + 1 - lo8 + nz - 1) / nz;
  len = (max(len, min_keys) + 7) & ~7;
  const long long first_ll = (long long)lo8 + (long long)z * len;
  // An accumulator lane holds dims [8 line, 8 line + 8) of heads
  // `8 half + e`.
  float* base = part + (((long long)row * heads + kv * group) * nz + z) * 130;
  const long long per_head = (long long)nz * 130;
  // A span past the row's position holds no key, and the merge, which
  // counts the spans that do from the same arithmetic, does not read it.
  if (first_ll > p) return;
  const int first = (int)first_ll;
  const int last = min(p, first + len - 1);

  const float* prow = proj + (long long)row * ldo;
  const float tau =
      alpha >= 0.0f ? 1.0f + alpha * logf(fmaxf((float)(p + 1) / floor_at, 1.0f)) : 1.0f;

  am_cache cache;
  cache.keys = (const void*)ptrs[row * 6];
  cache.values = (const void*)ptrs[row * 6 + 1];
  cache.kv_heads = kv_heads;
  cache.kv = kv;
  cache.mask = mask;

  // The clipped query. A lane with no head of its own (the group has fewer
  // than sixteen) prepares the group's first and scores nothing with it.
  // The norm is over all 128 dims in order, thirty-two at a time; the
  // lane's own 64 are kept as they pass.
  am_query query;
  const int h = kv * group + (line < group ? line : 0);
  query.ok = line < group;
  query.p = p;
  query.lo = lo;
  query.table = nullptr;
  const float* qp = prow + q_off + h * 128;
  const float* qc = q_clip + h * 128;
  float ss = 0.0f;
  for (int blk = 0; blk < 4; ++blk) {
    wm_v8f a[4], b[4];
    __builtin_memcpy(a, qp + 32 * blk, 128);
    __builtin_memcpy(b, qc + 32 * blk, 128);
    for (int s = 0; s < 4; ++s) {
      const wm_v8f v = a[s] * b[s];
      for (int e = 0; e < 8; ++e) ss = fmaf(v[e], v[e], ss);
      if ((blk >> 1) == half) query.x[(blk & 1) * 4 + s] = v;
    }
  }
  float rr[16], rc[16];
  __builtin_memcpy(rr, prow + rel_off + h * 16, 64);
  __builtin_memcpy(rc, rel_clip + h * 16, 64);
  float rs = 0.0f;
  for (int i = 0; i < 16; ++i) {
    query.rf[i] = rr[i] * rc[i];
    rs = fmaf(query.rf[i], query.rf[i], rs);
  }
  const float qf = fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.0f) * tau;
  const float rfac = fminf(rel_bound / (sqrtf(rs) + 1e-6f), 1.0f) * tau;
  for (int i = 0; i < 16; ++i) query.rf[i] *= rfac;
  for (int d = 0; d < 8; ++d) {
    for (int e = 0; e < 8; ++e) query.x[d][e] = query.ok ? query.x[d][e] * qf : 0.0f;
  }
  query.sink = prow[sink_off + h];

  wm_v8f acc[8];
  for (int d = 0; d < 8; ++d)
    for (int e = 0; e < 8; ++e) acc[d][e] = 0.0f;
  float top = AM_LOWEST, total = 0.0f;
  am_scan<Q8, true>(cache, query, rel_bias, false, p, extent, 0.08838834764831845f, first, last,
                    top, total, acc);

  if (half == 0) {
    for (int e = 0; e < group; ++e)
      for (int d = 0; d < 8; ++d) base[e * per_head + 2 + 8 * line + d] = acc[d][e];
    if (line < group) {
      base[line * per_head] = top;
      base[line * per_head + 1] = total;
    }
  }
}

// The attention kernels launch a wave a block. Said, the compiler may give
// a lane every register the wave can have rather than budget for blocks of
// 1,024 threads, which held them at 192 and spilled the scan's state.
#define AM_ONE_WAVE __attribute__((amdgpu_flat_work_group_size(1, 32)))

#define INK_ATTN_ENTRY(NAME, Q8)                                                             \
  extern "C" __global__ AM_ONE_WAVE void NAME(                                               \
      const float* __restrict__ q, const unsigned short* __restrict__ k_cache,               \
      const unsigned short* __restrict__ v_cache, const float* __restrict__ table,           \
      const float* __restrict__ r, const float* __restrict__ sink,                           \
      const float* __restrict__ rel_bias, float* __restrict__ out,                           \
      const int* __restrict__ pos, int window, int extent, int heads, int kv_heads,          \
      int tokens, float scale, int mask) {                                                   \
    ink_attn_mma_impl<Q8>(q, k_cache, v_cache, table, r, sink, rel_bias, out, pos, window,   \
                          extent, heads, kv_heads, tokens, scale, mask);                     \
  }
INK_ATTN_ENTRY(ink_attn_mma, false)
INK_ATTN_ENTRY(ink_attn_mma_q8, true)

#define INK_DEC_ATTN_ENTRY(NAME, Q8)                                                         \
  extern "C" __global__ AM_ONE_WAVE void NAME(                                               \
      const float* __restrict__ proj, const unsigned long long* __restrict__ ptrs,           \
      const int* __restrict__ pos, const float* __restrict__ q_clip,                         \
      const float* __restrict__ rel_clip, const float* __restrict__ rel_bias,                \
      float* __restrict__ part, int ldo, int q_off, int rel_off, int sink_off, int heads,    \
      int kv_heads, int window, int extent, float qk_clip, float rel_bound, float alpha,     \
      float floor_at, int mask, int min_keys) {                                              \
    ink_dec_attn_mma_impl<Q8>(proj, ptrs, pos, q_clip, rel_clip, rel_bias, part, ldo, q_off, \
                              rel_off, sink_off, heads, kv_heads, window, extent, qk_clip,   \
                              rel_bound, alpha, floor_at, mask, min_keys);                   \
  }
INK_DEC_ATTN_ENTRY(ink_dec_attn_mma, false)
INK_DEC_ATTN_ENTRY(ink_dec_attn_mma_q8, true)

// `ink_dec_attn_mma` for a full-attention layer, several rows of one
// sequence in one walk: a verify window's rows read the same cache, and a
// group of three heads leaves thirteen of a walk's sixteen queries idle.
// A pack's queries are its rows' heads, row-major; each keeps its own
// position, bias and scale, and the scan masks each by its own position.
//
// The partials are those `ink_dec_attn_mma` writes for each row on its
// own, to the bit: the host packs only rows whose spans it would cut the
// same (`full_span_keys`), a span reaches the furthest row's position, and
// a key past a row's position scores nothing for it and adds zeros to its
// sums. A row a span starts past is not written, as there.
//
// packs: [first row, rows] a pack, consecutive rows of one sequence.
// grid: (kv_heads, packs, Z), a multiple of 32 threads.
template <bool Q8>
__device__ __forceinline__ void ink_dec_attn_mma_packed_impl(
    const float* __restrict__ proj, const unsigned long long* __restrict__ ptrs,
    const int* __restrict__ pos, const int* __restrict__ packs,
    const float* __restrict__ q_clip, const float* __restrict__ rel_clip,
    const float* __restrict__ rel_bias, float* __restrict__ part, int ldo, int q_off,
    int rel_off, int sink_off, int heads, int kv_heads, int extent, float qk_clip,
    float rel_bound, float alpha, float floor_at, int mask, int min_keys) {
  const int lane = threadIdx.x & 31;
  const int line = wm_line(lane), half = wm_half(lane);
  const int waves = blockDim.x >> 5;
  const int z = blockIdx.z * waves + (threadIdx.x >> 5), nz = gridDim.z * waves;
  const int kv = blockIdx.x;
  const int group = heads / kv_heads;
  const int row0 = packs[2 * blockIdx.y], count = packs[2 * blockIdx.y + 1];
  const int queries = count * group;

  // The furthest row's span, which is every row's.
  const int far = pos[row0 + count - 1];
  int len = (far + 1 + nz - 1) / nz;
  len = (max(len, min_keys) + 7) & ~7;
  const long long first_ll = (long long)z * len;
  if (first_ll > far) return;
  const int first = (int)first_ll;
  const int last = min(far, first + len - 1);

  // This line's query: a lane past the pack's prepares its first and
  // scores nothing with it, as a row's own walk does past its group.
  const int mine = line < queries ? line : 0;
  const int row = row0 + mine / group;
  const int h = kv * group + mine % group;
  const int p = pos[row];
  const float* prow = proj + (long long)row * ldo;
  const float tau =
      alpha >= 0.0f ? 1.0f + alpha * logf(fmaxf((float)(p + 1) / floor_at, 1.0f)) : 1.0f;

  am_cache cache;
  cache.keys = (const void*)ptrs[row0 * 6];
  cache.values = (const void*)ptrs[row0 * 6 + 1];
  cache.kv_heads = kv_heads;
  cache.kv = kv;
  cache.mask = mask;

  am_query query;
  query.ok = line < queries && first <= p;
  query.p = p;
  query.lo = 0;
  query.table = nullptr;
  const float* qp = prow + q_off + h * 128;
  const float* qc = q_clip + h * 128;
  float ss = 0.0f;
  for (int blk = 0; blk < 4; ++blk) {
    wm_v8f a[4], b[4];
    __builtin_memcpy(a, qp + 32 * blk, 128);
    __builtin_memcpy(b, qc + 32 * blk, 128);
    for (int s = 0; s < 4; ++s) {
      const wm_v8f v = a[s] * b[s];
      for (int e = 0; e < 8; ++e) ss = fmaf(v[e], v[e], ss);
      if ((blk >> 1) == half) query.x[(blk & 1) * 4 + s] = v;
    }
  }
  float rr[16], rc[16];
  __builtin_memcpy(rr, prow + rel_off + h * 16, 64);
  __builtin_memcpy(rc, rel_clip + h * 16, 64);
  float rs = 0.0f;
  for (int i = 0; i < 16; ++i) {
    query.rf[i] = rr[i] * rc[i];
    rs = fmaf(query.rf[i], query.rf[i], rs);
  }
  const float qf = fminf(qk_clip / (sqrtf(ss) + 1e-6f), 1.0f) * tau;
  const float rfac = fminf(rel_bound / (sqrtf(rs) + 1e-6f), 1.0f) * tau;
  for (int i = 0; i < 16; ++i) query.rf[i] *= rfac;
  for (int d = 0; d < 8; ++d) {
    for (int e = 0; e < 8; ++e) query.x[d][e] = query.ok ? query.x[d][e] * qf : 0.0f;
  }
  query.sink = prow[sink_off + h];

  wm_v8f acc[8];
  for (int d = 0; d < 8; ++d)
    for (int e = 0; e < 8; ++e) acc[d][e] = 0.0f;
  float top = AM_LOWEST, total = 0.0f;
  // The bias is computed for a run of keys when a query is near enough to
  // it, and the nearest is the pack's first row.
  am_scan<Q8, true>(cache, query, rel_bias, false, pos[row0], extent, 0.08838834764831845f,
                    first, last, top, total, acc);

  // acc[d][e]: dims 8 line + d of query 8 half + e.
  for (int e = 0; e < 8; ++e) {
    const int qn = 8 * half + e;
    if (qn >= queries) break;
    const int qrow = row0 + qn / group;
    if (first > pos[qrow]) continue;
    float* base = part + (((long long)qrow * heads + kv * group + qn % group) * nz + z) * 130;
    for (int d = 0; d < 8; ++d) base[2 + 8 * line + d] = acc[d][e];
  }
  if (half == 0 && query.ok) {
    float* base = part + (((long long)row * heads + h) * nz + z) * 130;
    base[0] = top;
    base[1] = total;
  }
}

#define INK_DEC_ATTN_PACKED_ENTRY(NAME, Q8)                                                    \
  extern "C" __global__ AM_ONE_WAVE void NAME(                                                 \
      const float* __restrict__ proj, const unsigned long long* __restrict__ ptrs,             \
      const int* __restrict__ pos, const int* __restrict__ packs,                              \
      const float* __restrict__ q_clip, const float* __restrict__ rel_clip,                    \
      const float* __restrict__ rel_bias, float* __restrict__ part, int ldo, int q_off,        \
      int rel_off, int sink_off, int heads, int kv_heads, int extent, float qk_clip,           \
      float rel_bound, float alpha, float floor_at, int mask, int min_keys) {                  \
    ink_dec_attn_mma_packed_impl<Q8>(proj, ptrs, pos, packs, q_clip, rel_clip, rel_bias,       \
                                     part, ldo, q_off, rel_off, sink_off, heads, kv_heads,     \
                                     extent, qk_clip, rel_bound, alpha, floor_at, mask,        \
                                     min_keys);                                                \
  }
INK_DEC_ATTN_PACKED_ENTRY(ink_dec_attn_mma_packed, false)
INK_DEC_ATTN_PACKED_ENTRY(ink_dec_attn_mma_packed_q8, true)

// Rows of binary16 keys or values (`[rows][kv_heads * 128]`) quantized into
// q8_0 cache rows: per 32-element block d = amax / 127 and q = round(x / d),
// llama.cpp's quantize_row_q8_0_ref. Row `r` goes to `dst + r * row bytes`,
// or with `ptrs` to position `pos[r]` of the cache `ptrs[r * 6 + which]`
// names (a decode step's rows, each in its own sequence), at cache row
// `pos[r] & mask`.
//
// One thread a block. grid: ceil(rows * kv_heads * 4 / 128), 128 threads.
extern "C" __global__ void ink_kv_q8_rows(
    const unsigned short* __restrict__ src, unsigned char* __restrict__ dst,
    const unsigned long long* __restrict__ ptrs, const int* __restrict__ pos, int rows,
    int kv_heads, int which, int mask) {
  const int blocks = kv_heads * 4;
  const int idx = blockIdx.x * 128 + threadIdx.x;
  const int row = idx / blocks, b = idx - row * blocks;
  if (row >= rows) return;
  const unsigned short* x = src + (long long)row * kv_heads * 128 + b * 32;
  float v[32];
  float amax = 0.0f;
  for (int i = 0; i < 32; ++i) {
    v[i] = __llmcuda_h2f(x[i]);
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float d = amax / 127.0f;
  const float id = d != 0.0f ? 1.0f / d : 0.0f;
  unsigned char* o =
      ptrs ? (unsigned char*)ptrs[row * 6 + which] + (long long)(pos[row] & mask) * (kv_heads * 136)
           : dst + (long long)row * (kv_heads * 136);
  for (int i = 0; i < 32; ++i) o[b * 32 + i] = (unsigned char)(int)roundf(v[i] * id);
  const unsigned short dh = __llmcuda_f2h(d);
  __builtin_memcpy(o + blocks * 32 + b * 2, &dh, 2);
}

// The partials of the decode attention joined - the sink (weight one at
// logit zero), the normalization, the output gate, binary16 out - over the
// spans that hold keys only: the span length is recomputed from the row's
// position.
//
// grid: (heads, rows), 128 threads.
extern "C" __global__ void ink_dec_attn_merge_live(
    const float* __restrict__ part, const float* __restrict__ proj,
    const int* __restrict__ pos, unsigned short* __restrict__ out, int ldo, int gate_off,
    int nz, int window, int min_keys) {
  const int tid = threadIdx.x, h = blockIdx.x, row = blockIdx.y, heads = gridDim.x;
  const int p = pos[row];
  const int lo = (window > 0 && p + 1 > window) ? p + 1 - window : 0;
  const int span = p + 1 - (lo & ~7);
  int len = (span + nz - 1) / nz;
  len = (max(len, min_keys) + 7) & ~7;
  const int live = min(nz, (span + len - 1) / len);
  const float* base = part + ((long long)row * heads + h) * nz * 130;
  float top = 0.0f;
  for (int z = 0; z < live; ++z) top = fmaxf(top, base[z * 130]);
  float total = expf(-top), acc = 0.0f;
  for (int z = 0; z < live; ++z) {
    const float* b = base + z * 130;
    const float w = expf(b[0] - top);
    total = fmaf(b[1], w, total);
    acc = fmaf(b[2 + tid], w, acc);
  }
  const float gate = proj[(long long)row * ldo + gate_off + h * 128 + tid];
  const float y = acc / total / (1.0f + expf(-gate));
  out[((long long)row * heads + h) * 128 + tid] = __llmcuda_f2h(y);
}

// out[t][j] = sum_i w[j][i] * x[t][i] in fp32, ascending i, each product
// fused into the running sum, eight rows of x a block. A thread owns one
// output j and reads its weight row once for the eight; the rows of x come
// from a shared tile, 64 columns at a time.
//
// grid: (ceil(rows / 128), ceil(tokens / 8)), 128 threads.
extern "C" __global__ void ink_linear_tiled(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int rows,
    int k, int ldx, int tokens) {
  __shared__ float xs[64][8];
  const int tid = threadIdx.x;
  const int j = blockIdx.x * 128 + tid;
  const int t0 = blockIdx.y * 8;
  const float* wr = w + (long long)min(j, rows - 1) * k;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int c0 = 0; c0 < k; c0 += 64) {
    const int len = min(64, k - c0);
    for (int idx = tid; idx < 512; idx += 128) {
      const int kk = idx >> 3, tok = idx & 7;
      float v = 0.0f;
      if (kk < len && t0 + tok < tokens) v = x[(long long)(t0 + tok) * ldx + c0 + kk];
      xs[kk][tok] = v;
    }
    __syncthreads();
    for (int kk = 0; kk < len; ++kk) {
      const float wv = wr[c0 + kk];
      for (int tok = 0; tok < 8; ++tok) acc[tok] = fmaf(wv, xs[kk][tok], acc[tok]);
    }
    __syncthreads();
  }
  if (j < rows) {
    for (int tok = 0; tok < 8; ++tok)
      if (t0 + tok < tokens) out[(long long)(t0 + tok) * rows + j] = acc[tok];
  }
}
