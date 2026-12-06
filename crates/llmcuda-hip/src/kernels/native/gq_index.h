// The sparse-attention indexer, for `gq.h`'s set: its queries and block
// keys, the scores, and the selection of the blocks each query reads.

// ---- the indexer -------------------------------------------------------------

// Store a normalized indexer row: thread `j` holds `y`, element `j`; the
// first `2 * half` are rotated to `position` as the reference's
// index_rotate rotates them (the angle in f64), the rest stored as they are.
// With `triple`, a `(t, h, w)`, a pair is rotated to the one of those
// gq_mrope_position names instead. `vals` is `blockDim.x` floats of shared
// scratch.
__device__ __forceinline__ void gq_index_store(float* v, float y, float* vals, int half,
                                               double position, float theta,
                                               const int* triple, int s1, int s2) {
  const int j = threadIdx.x;
  vals[j] = y;
  __syncthreads();
  if (j < half) {
    const double freq = pow((double)theta, -2.0 * (double)j / (double)(2 * half));
    const double at = triple ? (double)gq_mrope_position(triple, j, s1, s2) : position;
    const double angle = at * freq;
    const float sin_a = (float)sin(angle);
    const float cos_a = (float)cos(angle);
    const float x0 = vals[j];
    const float x1 = vals[j + half];
    v[j] = x0 * cos_a - x1 * sin_a;
    v[j + half] = x0 * sin_a + x1 * cos_a;
  } else if (j >= 2 * half) {
    v[j] = y;
  }
  __syncthreads();
}

// The indexer's queries, `[positions][heads][d]`, RMS-normalized and rotated
// to their positions in place: qwen4.h's q4_index_query with a thread per
// element rather than one per row. grid: (positions, heads). block: `d`.
extern "C" __global__ void gq_index_query(float* __restrict__ q, const float* __restrict__ weight,
                                          const int* __restrict__ first_position, int d,
                                          float eps, int rotated, float theta,
                                          const int* __restrict__ mrope, int s1, int s2) {
  __shared__ float red[32];
  __shared__ float vals[1024];
  const int row = blockIdx.x, j = threadIdx.x;
  float* v = q + ((long long)row * gridDim.y + blockIdx.y) * d;
  const float x = v[j];
  const float total = gq_block_sum(x * x, red);
  const float scale = 1.0f / sqrtf(total / (float)d + eps);
  gq_index_store(v, x * scale * weight[j], vals, rotated / 2,
                 (double)(*first_position + row), theta, mrope ? mrope + 3 * row : nullptr, s1,
                 s2);
}

// The indexer's block keys for the blocks a pass of `t` positions completes,
// and the carry for the one it leaves open: qwen4.h's q4_index_pool with a
// thread per element, the blocks in turn. The carry is read and written by
// the thread of its element only. With `mrope`, `[blocks completed][3]`, a
// block's key is rotated to the `(t, h, w)` of its first member, given
// there: the member may be an image's, or text behind one, and before this
// pass. grid: 1. block: `d`.
extern "C" __global__ void gq_index_pool(const float* __restrict__ raw, float* __restrict__ partial,
                                         float* __restrict__ pooled,
                                         const float* __restrict__ weight,
                                         const int* __restrict__ first_position, int t, int d,
                                         int block, float eps, int rotated, float theta,
                                         const int* __restrict__ mrope, int s1, int s2) {
  __shared__ float red[32];
  __shared__ float vals[1024];
  const int j = threadIdx.x;
  const int p0 = *first_position;
  const int first_block = p0 / block;
  const int complete = (p0 + t) / block - first_block;
  const float carry = partial[j];
  for (int i = 0; i < complete; ++i) {
    const int b = first_block + i;
    // Members before the pass are in the carry, and only the first block
    // has any.
    float sum = i == 0 ? carry : 0.0f;
    for (int m = 0; m < block; ++m) {
      const int row = b * block + m - p0;
      if (row >= 0) sum += raw[(long long)row * d + j];
    }
    const float key = sum / (float)block;
    const float total = gq_block_sum(key * key, red);
    const float scale = 1.0f / sqrtf(total / (float)d + eps);
    gq_index_store(pooled + (long long)b * d, key * scale * weight[j], vals, rotated / 2,
                   (double)(b * block), theta, mrope ? mrope + 3 * i : nullptr, s1, s2);
  }
  const int open = (first_block + complete) * block;
  float sum = complete == 0 ? carry : 0.0f;
  for (int row = open > p0 ? open - p0 : 0; row < t; ++row) sum += raw[(long long)row * d + j];
  partial[j] = sum;
}

// The widest indexer head a lane's registers take.
#define GQ_INDEX_MAX_DIM 256

// The indexer's block scores, `scores[r][b]` for every complete block `b`
// visible to the query of row `r`: over the heads, the positive part of the
// head's dot with the block key, scaled by `1 / sqrt(d)` — what qwen4.h's
// q4_index_select scores, summed in the same head order. A wave a block,
// eight a workgroup; rows that keep every visible block are not scored.
// grid: (ceil(blocks / 8), queries). block: 256 threads.
extern "C" __global__ void gq_index_score(const float* __restrict__ queries,
                                          const float* __restrict__ pooled,
                                          float* __restrict__ scores_,
                                          const int* __restrict__ first_position, int heads,
                                          int d, int block, int keep, int stride) {
  const long long row = blockIdx.y;
  const int visible = (*first_position + (int)row + 1) / block;
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (visible <= keep || b >= visible) return;
  const float* q = queries + row * (long long)heads * d;
  const float* key = pooled + (long long)b * d;
  float kv[GQ_INDEX_MAX_DIM / 32];
#pragma unroll
  for (int e = 0; e < GQ_INDEX_MAX_DIM / 32; ++e) {
    const int j = lane + 32 * e;
    kv[e] = j < d ? key[j] : 0.0f;
  }
  const float scale = 1.0f / sqrtf((float)d);
  float score = 0.0f;
  for (int h = 0; h < heads; ++h) {
    float part = 0.0f;
#pragma unroll
    for (int e = 0; e < GQ_INDEX_MAX_DIM / 32; ++e) {
      const int j = lane + 32 * e;
      if (j < d) part += q[(long long)h * d + j] * kv[e];
    }
    const float dot = gq_wave_sum(part);
    if (dot > 0.0f) score += dot * scale;
  }
  if (lane == 0) scores_[row * (long long)stride + b] = score;
}

// gq_index_score for a pass of many queries, a tile of GQ_TILE_ROWS
// queries by GQ_TILE_BLOCKS blocks a workgroup: the tile's keys and a
// head's queries go through shared memory GQ_TILE_DEPTH elements at a
// time, so each key is read once a tile rather than once a query, where
// gq_index_score's wave a (query, block) reloads both. A thread holds two
// rows by four blocks, and sums each dot in element order, as qwen4.h's
// q4_index_select does. Rows that keep every visible block, and pairs
// past a row's visible blocks, are not written.
// grid: (ceil(blocks / GQ_TILE_BLOCKS), ceil(positions / GQ_TILE_ROWS)).
// block: 256 threads.
#define GQ_TILE_ROWS 32
#define GQ_TILE_BLOCKS 64
#define GQ_TILE_DEPTH 32
extern "C" __global__ void gq_index_score_tiled(const float* __restrict__ queries,
                                                const float* __restrict__ pooled,
                                                float* __restrict__ scores_,
                                                const int* __restrict__ first_position,
                                                int heads, int d, int block, int keep,
                                                int stride, int positions) {
  // One element of padding a row: the four blocks a thread reads are 16
  // rows apart, on different banks.
  __shared__ float ks[GQ_TILE_BLOCKS][GQ_TILE_DEPTH + 1];
  __shared__ float qs[GQ_TILE_ROWS][GQ_TILE_DEPTH + 1];
  const int tid = threadIdx.x;
  const int row0 = blockIdx.y * GQ_TILE_ROWS;
  const int b0 = blockIdx.x * GQ_TILE_BLOCKS;
  const int p0 = *first_position;
  const int last_row = min(row0 + GQ_TILE_ROWS, positions) - 1;
  // The tile's last row sees the most blocks; past those, or with every
  // row keeping all it sees, the tile has nothing to score.
  const int most = (p0 + last_row + 1) / block;
  if (b0 >= most || most <= keep) return;
  const int tx = tid & 15, ty = tid >> 4;
  const float scale = 1.0f / sqrtf((float)d);
  float score[2][4];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int i = 0; i < 4; ++i) score[r][i] = 0.0f;
  for (int h = 0; h < heads; ++h) {
    float dot[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i) dot[r][i] = 0.0f;
    for (int j0 = 0; j0 < d; j0 += GQ_TILE_DEPTH) {
      // 64 x 32 keys and 32 x 32 queries, eight and four a thread; a
      // block or row outside the pass reads as zeros.
      for (int e = tid; e < GQ_TILE_BLOCKS * GQ_TILE_DEPTH; e += 256) {
        const int bb = e / GQ_TILE_DEPTH, j = e % GQ_TILE_DEPTH;
        const int b = b0 + bb;
        ks[bb][j] = b < most && j0 + j < d ? pooled[(long long)b * d + j0 + j] : 0.0f;
      }
      for (int e = tid; e < GQ_TILE_ROWS * GQ_TILE_DEPTH; e += 256) {
        const int rr = e / GQ_TILE_DEPTH, j = e % GQ_TILE_DEPTH;
        const int row = row0 + rr;
        qs[rr][j] = row < positions && j0 + j < d
                        ? queries[((long long)row * heads + h) * d + j0 + j]
                        : 0.0f;
      }
      __syncthreads();
      const int depth = min(GQ_TILE_DEPTH, d - j0);
      for (int j = 0; j < depth; ++j) {
        const float q0 = qs[ty][j], q1 = qs[ty + 16][j];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float k = ks[tx + 16 * i][j];
          dot[0][i] += q0 * k;
          dot[1][i] += q1 * k;
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (dot[r][i] > 0.0f) score[r][i] += dot[r][i] * scale;
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = row0 + ty + 16 * r;
    if (row >= positions) continue;
    const int visible = (p0 + row + 1) / block;
    if (visible <= keep) continue;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int b = b0 + tx + 16 * i;
      if (b < visible) scores_[(long long)row * stride + b] = score[r][i];
    }
  }
}

// Most scores a selection holds in shared memory; one over more reads its
// scores from global memory instead.
#define GQ_INDEX_SHARED_SCORES 8192

// The `keep` best of `n` scored candidates (`n > keep`), their ids written
// ascending to `out`; ties go to the earlier candidate. Candidate `i` is
// block `base + i`, or with `VIA` block `via[i]`, ascending in `i`, and its
// score is `scores[block]`. This is how qwen4.h's q4_index_select chooses.
//
// The threshold is the `keep`-th largest score's bits (scores are not
// negative, so their bits order as they do), found a byte at a time from
// the top: a round counts the next byte of the scores that match the bytes
// chosen so far in a shared histogram, and takes the byte where the count
// from the top reaches what is still to be found — four rounds over the
// scores, read across the threads, where bisecting the bits took 32 over
// each thread's own run. The output offsets are block-wide scans.
// One workgroup of up to 1,024 threads (32 waves, gq_block_scan's most).
template <bool VIA>
__device__ __forceinline__ void gq_pick(const float* __restrict__ scores,
                                        const int* __restrict__ via, int base, int n, int keep,
                                        int* __restrict__ out) {
  __shared__ unsigned sh[32];
  __shared__ unsigned bits[GQ_INDEX_SHARED_SCORES];
  __shared__ unsigned hist[256];
  __shared__ unsigned chosen[2];
  const int tid = threadIdx.x, threads = blockDim.x;
#define GQ_PICK_ID(i) (VIA ? via[i] : base + (i))
  const bool cached = n <= GQ_INDEX_SHARED_SCORES;
  if (cached) {
    for (int b = tid; b < n; b += threads) bits[b] = __float_as_uint(scores[GQ_PICK_ID(b)]);
    __syncthreads();
  }
#define GQ_SCORE_BITS(i) (cached ? bits[i] : __float_as_uint(scores[GQ_PICK_ID(i)]))
  // Contiguous chunks, so that each thread's selected candidates are a run
  // of the ascending output.
  const int chunk = (n + threads - 1) / threads;
  const int lo = tid * chunk;
  const int hi = lo + chunk < n ? lo + chunk : n;
  unsigned threshold = 0u, decided = 0u, need = (unsigned)keep;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = tid; i < 256; i += threads) hist[i] = 0u;
    __syncthreads();
    for (int b0 = 0; b0 < n; b0 += threads) {
      const int b = b0 + tid;
      const unsigned key = b < n ? GQ_SCORE_BITS(b) : 0u;
      gq_wave_count(hist, (key >> shift) & 255u, b < n && (key & decided) == threshold);
    }
    __syncthreads();
    // Thread `i` holds byte `255 - i`: its exclusive scan is the count of
    // the larger bytes.
    const unsigned c = tid < 256 ? hist[255 - tid] : 0u;
    unsigned total;
    const unsigned larger = gq_block_scan(c, sh, &total);
    if (tid < 256 && larger < need && need <= larger + c) {
      chosen[0] = 255u - (unsigned)tid;
      chosen[1] = larger;
    }
    __syncthreads();
    threshold |= chosen[0] << shift;
    decided |= 255u << shift;
    need -= chosen[1];
    __syncthreads();
  }
  // Everything above the threshold is kept, and the earliest of those at it
  // until `keep` are: `need` of them, what the rounds left to find.
  unsigned above = 0u, at = 0u;
  for (int b = lo; b < hi; ++b) {
    const unsigned key = GQ_SCORE_BITS(b);
    if (key > threshold) {
      above += 1u;
    } else if (key == threshold) {
      at += 1u;
    }
  }
  unsigned all_at, all_kept;
  unsigned before = gq_block_scan(at, sh, &all_at);
  const unsigned taken = min(before + at, need) - min(before, need);
  unsigned offset = gq_block_scan(above + taken, sh, &all_kept);
  for (int b = lo; b < hi; ++b) {
    const unsigned key = GQ_SCORE_BITS(b);
    if (key > threshold || (key == threshold && before < need)) {
      out[offset] = GQ_PICK_ID(b);
      offset += 1u;
    }
    if (key == threshold) before += 1u;
  }
#undef GQ_SCORE_BITS
#undef GQ_PICK_ID
}

// The blocks one indexer query reads, from gq_index_score's scores: the
// `keep` best-scoring complete blocks visible to it, ascending, ties to the
// earlier block; every visible block where there are no more than `keep`.
// grid: (queries,). block: up to 1,024 threads.
extern "C" __global__ void gq_index_pick(const float* __restrict__ scores_,
                                         int* __restrict__ out_,
                                         const int* __restrict__ first_position, int block,
                                         int keep, int stride) {
  const long long row = blockIdx.x;
  const int visible = (*first_position + (int)row + 1) / block;
  int* out = out_ + row * (long long)keep;
  if (visible <= keep) {
    for (int b = threadIdx.x; b < visible; b += blockDim.x) out[b] = b;
    return;
  }
  gq_pick<false>(scores_ + row * (long long)stride, nullptr, 0, visible, keep, out);
}

// The slice of a query's visible blocks that workgroup `w` of `lists`
// shortlists, and the entries a full slice's list holds.
struct gq_slice {
  int size;   // blocks a slice
  int holds;  // entries a full slice lists: `keep`, or all of a smaller slice
};

__device__ __forceinline__ gq_slice gq_index_slice(int visible, int lists, int keep) {
  gq_slice s;
  s.size = (visible + lists - 1) / lists;
  s.holds = s.size < keep ? s.size : keep;
  return s;
}

// gq_index_pick's work spread over `gridDim.x` workgroups, for a query
// alone on the card (a decode step), whose selection is otherwise one
// workgroup's passes over every score: each takes a slice of the visible
// blocks and lists its `keep` best, ascending. A block the query keeps is
// among its slice's `keep` best — whatever beats it in the slice beats it
// among them all — so gq_index_pick_listed chooses from the lists alone.
// The lists are packed one after another, `holds` entries a full slice, in
// row `r`'s `gridDim.x * keep` ints of `lists_`. Rows that keep every
// visible block list nothing.
// grid: (lists, queries). block: up to 1,024 threads.
extern "C" __global__ void gq_index_shortlist(const float* __restrict__ scores_,
                                              int* __restrict__ lists_,
                                              const int* __restrict__ first_position,
                                              int block, int keep, int stride) {
  const long long row = blockIdx.y;
  const int lists = gridDim.x, w = blockIdx.x;
  const int visible = (*first_position + (int)row + 1) / block;
  if (visible <= keep) return;
  const gq_slice slice = gq_index_slice(visible, lists, keep);
  const int base = w * slice.size;
  const int n = min(slice.size, visible - base);
  if (n <= 0) return;
  int* out = lists_ + row * (long long)lists * keep + (long long)w * slice.holds;
  if (n <= slice.holds) {
    for (int b = threadIdx.x; b < n; b += blockDim.x) out[b] = base + b;
    return;
  }
  gq_pick<false>(scores_ + row * (long long)stride, nullptr, base, n, keep, out);
}

// gq_index_pick over the `lists` lists gq_index_shortlist left for each
// row: the same blocks, chosen among the listed ones.
// grid: (queries,). block: up to 1,024 threads.
extern "C" __global__ void gq_index_pick_listed(const float* __restrict__ scores_,
                                                const int* __restrict__ lists_,
                                                int* __restrict__ out_,
                                                const int* __restrict__ first_position,
                                                int block, int keep, int stride, int lists) {
  const long long row = blockIdx.x;
  const int visible = (*first_position + (int)row + 1) / block;
  int* out = out_ + row * (long long)keep;
  if (visible <= keep) {
    for (int b = threadIdx.x; b < visible; b += blockDim.x) out[b] = b;
    return;
  }
  const gq_slice slice = gq_index_slice(visible, lists, keep);
  const int full = visible / slice.size;
  const int listed = full * slice.holds + min(visible - full * slice.size, slice.holds);
  const int* list = lists_ + row * (long long)lists * keep;
  if (listed <= keep) {
    for (int b = threadIdx.x; b < listed; b += blockDim.x) out[b] = list[b];
    return;
  }
  gq_pick<true>(scores_ + row * (long long)stride, list, 0, listed, keep, out);
}
