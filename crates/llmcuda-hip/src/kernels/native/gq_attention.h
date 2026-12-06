// Gated attention over the cache, for `gq.h`'s set: the heads' normalization
// and rotation, the split softmax and its merge.

// ---- gated attention --------------------------------------------------------

// The cache in binary16, `[slots][KVH][D]`, or q8_0 (`KvCacheType::Q8_0`):
// a position's row is its `KVH * D` int8 codes, head after head, then
// their `KVH * D / 32` binary16 scales, one a run of 32 codes —
// llama.cpp's `block_q8_0` arithmetic (`d = amax / 127`, `q = round(x /
// d)`) in an order that keeps a lane's codes aligned.
__device__ __forceinline__ long long gq_q8_row_bytes(int KVH, int D) {
  return (long long)KVH * D + (long long)KVH * D / 16;
}

// Code `e` of a q8_0 row from `x`, the wave holding the 32 elements of
// its run: `e & ~31` to `e | 31` on lanes 0 to 31.
__device__ __forceinline__ void gq_q8_store(int8_t* __restrict__ row, int codes, int e, float x) {
  const float amax = gq_wave_max(fabsf(x));
  const float d = amax / 127.0f;
  const float id = d != 0.0f ? 1.0f / d : 0.0f;
  row[e] = (int8_t)roundf(x * id);
  if ((e & 31) == 0) reinterpret_cast<half*>(row + codes)[e >> 5] = (half)d;
}

// One position's query heads normalized and rotated, and its key and value
// heads normalized, rotated and written to the cache at `slot0 + t`.
//
// `qfull` is `[T][QH][2 * D]`: each head's query and then its output gate
// (`attn_q`'s layout); the query half is RMS-normalized with `qn`, rotated,
// and written to `q` `[T][QH][D]`. `kraw`, `vraw` are `[T][KVH][D]`; the
// key is normalized with `kn` and rotated. Rotation is NeoX over the first
// `rope_dim` dimensions, pair `(j, j + rope_dim / 2)` at frequency
// `theta^(-2j / rope_dim)` and the position `pos0 + t` — the text case of
// `llmcuda_kernels::mrope::apply_imrope`. With `mrope`, `[T][3]`, a
// position is its row's `(t, h, w)` there and a pair reads the one
// gq_mrope_position names: the whole of apply_imrope, for a pass of a
// sequence with images in it. One block a (position, head), `D` threads;
// `D` is at most 1,024. The caches are binary16, or q8_0 with `q8`.
extern "C" __global__ void gq_qk_prep(const float* __restrict__ qfull,
                                      const float* __restrict__ kraw,
                                      const float* __restrict__ vraw, const float* __restrict__ qn,
                                      const float* __restrict__ kn, float* __restrict__ q,
                                      void* __restrict__ kcache, void* __restrict__ vcache, int QH,
                                      int KVH, int D, int rope_dim, float theta, float eps,
                                      int pos0, int slot0, int q8,
                                      const int* __restrict__ mrope, int s1, int s2) {
  __shared__ float red[32];
  __shared__ float vals[1024];
  const int t = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  const bool is_q = h < QH;
  const int kvh = h - QH;
  if (h >= QH + KVH) return;
  const float x = is_q ? qfull[((long long)t * QH + h) * 2 * D + j]
                       : kraw[((long long)t * KVH + kvh) * D + j];
  // RMS over the head.
  float s = gq_wave_sum(x * x);
  if ((j & 31) == 0) red[j >> 5] = s;
  __syncthreads();
  if (j < 32) {
    float v = j < (D >> 5) ? red[j] : 0.0f;
    v = gq_wave_sum(v);
    if (j == 0) red[0] = v;
  }
  __syncthreads();
  const float scale = 1.0f / sqrtf(red[0] / (float)D + eps);
  float y = x * scale * (is_q ? qn[j] : kn[j]);
  vals[j] = y;
  __syncthreads();
  const int half_rd = rope_dim / 2;
  if (j < rope_dim) {
    const int jj = j < half_rd ? j : j - half_rd;
    const float freq = powf(theta, -2.0f * (float)jj / (float)rope_dim);
    const int p = mrope ? gq_mrope_position(mrope + 3 * t, jj, s1, s2) : pos0 + t;
    const float ang = (float)p * freq;
    const float cs = cosf(ang), sn = sinf(ang);
    const float x0 = vals[jj], x1 = vals[jj + half_rd];
    y = j < half_rd ? x0 * cs - x1 * sn : x0 * sn + x1 * cs;
  }
  if (is_q) {
    q[((long long)t * QH + h) * D + j] = y;
  } else {
    const float v = vraw[((long long)t * KVH + kvh) * D + j];
    const long long row = slot0 + t;
    if (q8) {
      const long long rb = gq_q8_row_bytes(KVH, D);
      gq_q8_store(static_cast<int8_t*>(kcache) + row * rb, KVH * D, kvh * D + j, y);
      gq_q8_store(static_cast<int8_t*>(vcache) + row * rb, KVH * D, kvh * D + j, v);
    } else {
      const long long at = (row * KVH + kvh) * D + j;
      static_cast<half*>(kcache)[at] = (half)y;
      static_cast<half*>(vcache)[at] = (half)v;
    }
  }
}

// A lane's `DL` elements of head `g` of cache row `row`, as floats: `DL`
// halves, or with `Q8` `DL` codes times their run's scale (`DL` is 8, so
// a lane's codes are one aligned 8-byte load inside one run).
template <int DL, bool Q8>
__device__ __forceinline__ void gq_cache_load(const void* __restrict__ cache, long long row,
                                              int KVH, int D, int g, int lane, float* out) {
  const int e = g * D + lane * DL;
  if (Q8) {
    static_assert(DL == 8, "a lane's codes are one 8-byte load");
    const int8_t* base = static_cast<const int8_t*>(cache) + row * gq_q8_row_bytes(KVH, D);
    const unsigned long long w = *reinterpret_cast<const unsigned long long*>(base + e);
    const float sc = (float)reinterpret_cast<const half*>(base + KVH * D)[e >> 5];
    for (int i = 0; i < DL; ++i) out[i] = (float)(int8_t)(w >> (8 * i)) * sc;
  } else {
    const half* p = static_cast<const half*>(cache) + row * KVH * D + e;
    for (int i = 0; i < DL; ++i) out[i] = (float)p[i];
  }
}

// Row `i` of what the query at position `p` reads. Dense, or sparse with
// no more complete blocks visible than it keeps: `i` itself. Sparse: the
// `keep` chosen blocks of `block` rows, in the indexer's order, then the
// open block's rows — `llmcuda_kernels::qwen4::sparse_selection`.
__device__ __forceinline__ int gq_attn_row(const int* blocks, int keep, int block, int p, int i,
                                           bool dense) {
  if (dense) return i;
  if (i < keep * block) return blocks[i / block] * block + (i % block);
  return ((p + 1) / block) * block + (i - keep * block);
}

// Partial attention of one query position, one KV head's `G` query heads
// (`G = blockDim.x / 32`, a wave a head) over split `blockIdx.z` of the
// rows it reads. Writes the split's unnormalized output and its running
// max and sum; `gq_attn_merge` combines the splits.
//
// `q` `[T][QH][D]`; the caches binary16 or, with `Q8`, q8_0. Position `t` of
// the pass is at `pos0 + t`, and so is its cache row. With `sparse`,
// `blocks` is `[T][keep]`, and a query with more than `keep` complete
// blocks behind it reads `keep * block` rows of its chosen blocks and its
// open block; any other query reads every row up to its own. `D` is 32
// times `DL`.
template <int DL, bool Q8>
__device__ __forceinline__ void gq_attn_part(const float* __restrict__ q,
                                             const void* __restrict__ kc,
                                             const void* __restrict__ vc,
                                             const int* __restrict__ blocks, int sparse, int keep,
                                             int block, float* __restrict__ part_o,
                                             float* __restrict__ part_ml, int QH, int KVH,
                                             int pos0, int splits, float scale) {
  constexpr int D = 32 * DL;
  const int t = blockIdx.x, g = blockIdx.y, s = blockIdx.z;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int G = QH / KVH;
  const int h = g * G + wave;
  const int p = pos0 + t;
  const bool dense = !sparse || (p + 1) / block <= keep;
  const int nrows = dense ? p + 1 : keep * block + (p + 1) % block;
  const int per = (nrows + splits - 1) / splits;
  const int r0 = s * per, r1 = min(nrows, r0 + per);
  float qv[DL];
  const float* qh = q + ((long long)t * QH + h) * D + lane * DL;
  for (int i = 0; i < DL; ++i) qv[i] = qh[i] * scale;
  const int* bl = sparse ? blocks + (long long)t * keep : blocks;
  float m = -GQ_INF, l = 0.0f, acc[DL];
  for (int i = 0; i < DL; ++i) acc[i] = 0.0f;
  for (int r = r0; r < r1; ++r) {
    const int row = gq_attn_row(bl, keep, block, p, r, dense);
    float kr[DL], vr[DL];
    gq_cache_load<DL, Q8>(kc, row, KVH, D, g, lane, kr);
    float dot = 0.0f;
    for (int i = 0; i < DL; ++i) dot = fmaf(qv[i], kr[i], dot);
    dot = gq_wave_sum(dot);
    const float mn = fmaxf(m, dot);
    const float a = expf(m - mn), b = expf(dot - mn);
    gq_cache_load<DL, Q8>(vc, row, KVH, D, g, lane, vr);
    for (int i = 0; i < DL; ++i) acc[i] = acc[i] * a + b * vr[i];
    l = l * a + b;
    m = mn;
  }
  const long long at = ((long long)t * QH + h) * splits + s;
  for (int i = 0; i < DL; ++i) part_o[at * D + lane * DL + i] = acc[i];
  if (lane == 0) {
    part_ml[2 * at] = m;
    part_ml[2 * at + 1] = l;
  }
}

extern "C" __global__ void gq_attn_part_256(const float* __restrict__ q,
                                            const void* __restrict__ kc,
                                            const void* __restrict__ vc,
                                            const int* __restrict__ blocks, int sparse, int keep,
                                            int block, float* __restrict__ part_o,
                                            float* __restrict__ part_ml, int QH, int KVH,
                                            int pos0, int splits, float scale) {
  gq_attn_part<8, false>(q, kc, vc, blocks, sparse, keep, block, part_o, part_ml, QH, KVH, pos0,
                         splits, scale);
}

extern "C" __global__ void gq_attn_part_256_q8(const float* __restrict__ q,
                                               const void* __restrict__ kc,
                                               const void* __restrict__ vc,
                                               const int* __restrict__ blocks, int sparse,
                                               int keep, int block, float* __restrict__ part_o,
                                               float* __restrict__ part_ml, int QH, int KVH,
                                               int pos0, int splits, float scale) {
  gq_attn_part<8, true>(q, kc, vc, blocks, sparse, keep, block, part_o, part_ml, QH, KVH, pos0,
                        splits, scale);
}

// Merge the splits of one (position, head) and apply the output gate:
// `out[t][h][d] = (sum_s e^(m_s - M) o_s[d]) / (sum_s e^(m_s - M) l_s) *
// sigmoid(gate[t][h][d])`, the gate being the second half of `qfull`'s
// head. One block a (position, head), `D` threads.
extern "C" __global__ void gq_attn_merge(const float* __restrict__ part_o,
                                         const float* __restrict__ part_ml,
                                         const float* __restrict__ qfull, float* __restrict__ out,
                                         int QH, int D, int splits) {
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const long long base = ((long long)t * QH + h) * splits;
  float M = -GQ_INF;
  for (int s = 0; s < splits; ++s) M = fmaxf(M, part_ml[2 * (base + s)]);
  float num = 0.0f, den = 0.0f;
  for (int s = 0; s < splits; ++s) {
    const float ms = part_ml[2 * (base + s)];
    if (ms == -GQ_INF) continue;
    const float f = expf(ms - M);
    num += f * part_o[(base + s) * D + d];
    den += f * part_ml[2 * (base + s) + 1];
  }
  const float gate = qfull[((long long)t * QH + h) * 2 * D + D + d];
  out[((long long)t * QH + h) * D + d] = (num / den) * gq_sigmoid(gate);
}
