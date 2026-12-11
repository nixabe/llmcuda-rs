// The routed experts of `gq.h`'s set: the router's top-k, the sort of its
// pairs by expert, the expert products over the sorted chunks and their sum.

// ---- routed experts -------------------------------------------------------

// One wave a token: softmax over `E` logits, the `k` largest probabilities
// (ties to the lower expert), renormalized to sum to one —
// `llmcuda_kernels::moe::route_token`. `E` is at most 32 a lane, 1,024.
//
// `PER` is a lane's share of the logits at most, a constant so that `v`
// stays in registers: an array indexed at run time is spilled to scratch,
// which made a decode step's routing several times its arithmetic.
template <int PER>
__device__ __forceinline__ void gq_moe_route_t(const float* __restrict__ logits, int T, int E,
                                               int k, int* __restrict__ ids,
                                               float* __restrict__ weights) {
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (t >= T) return;
  const float* l = logits + (long long)t * E;
  float v[PER];
  float mx = -GQ_INF;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int e = i * 32 + lane;
    v[i] = e < E ? l[e] : -GQ_INF;
    mx = fmaxf(mx, v[i]);
  }
  mx = gq_wave_max(mx);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    const int e = i * 32 + lane;
    v[i] = e < E ? expf(v[i] - mx) : -1.0f;
    s += e < E ? v[i] : 0.0f;
  }
  s = gq_wave_sum(s);
  float picked = 0.0f;
  for (int r = 0; r < k; ++r) {
    float best = -1.0f;
    int bi = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      const int e = i * 32 + lane;
      if (e < E && (v[i] > best || (v[i] == best && e < bi))) {
        best = v[i];
        bi = e;
      }
    }
    for (int o = 16; o > 0; o >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffu, best, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ob > best || (ob == best && oi < bi)) {
        best = ob;
        bi = oi;
      }
    }
#pragma unroll
    for (int i = 0; i < PER; ++i)
      if (bi == i * 32 + lane) v[i] = -1.0f;
    if (lane == 0) {
      ids[t * k + r] = bi;
      weights[t * k + r] = best / s;
    }
    picked += best / s;
  }
  if (lane == 0) {
    const float inv = picked > 0.0f ? 1.0f / picked : 0.0f;
    for (int r = 0; r < k; ++r) weights[t * k + r] = picked > 0.0f ? weights[t * k + r] * inv : 1.0f / k;
  }
}

extern "C" __global__ void gq_moe_route(const float* __restrict__ logits, int T, int E, int k,
                                        int* __restrict__ ids, float* __restrict__ weights) {
  gq_moe_route_t<32>(logits, T, E, k, ids, weights);
}

// As gq_moe_route, for at most 256 experts.
extern "C" __global__ void gq_moe_route_256(const float* __restrict__ logits, int T, int E, int k,
                                            int* __restrict__ ids, float* __restrict__ weights) {
  gq_moe_route_t<8>(logits, T, E, k, ids, weights);
}

// Group the `npairs` (token, slot) pairs by expert: `sorted` lists the pairs
// expert by expert, ascending within one, and `chunks` the runs of at most
// `width` pairs of one expert, `(expert, start, count)` each; `nchunks[0]`
// is how many. One block. Deterministic: no atomics, a thread an expert
// scanning the pairs. `ids` fits in shared memory (`npairs <= 8,192`).
extern "C" __global__ void gq_moe_sort(const int* __restrict__ ids, int npairs, int E, int width,
                                       int* __restrict__ sorted, int* __restrict__ chunks,
                                       int* __restrict__ nchunks) {
  extern __shared__ int sh[];
  int* sid = sh;              // [npairs]
  int* count = sh + npairs;   // [E]
  int* start = count + E;     // [E]
  int* cstart = start + E;    // [E]
  for (int p = threadIdx.x; p < npairs; p += blockDim.x) sid[p] = ids[p];
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    int n = 0;
    for (int p = 0; p < npairs; ++p) n += sid[p] == e;
    count[e] = n;
  }
  __syncthreads();
  // Each expert's first pair and first chunk: exclusive prefixes of the
  // counts and of their chunks, a block of experts at a time.
  __shared__ unsigned scan[32];
  unsigned s = 0u, c = 0u;
  for (int base = 0; base < E; base += blockDim.x) {
    const int e = base + threadIdx.x;
    const unsigned n = e < E ? (unsigned)count[e] : 0u;
    unsigned all_n, all_c;
    const unsigned at = gq_block_scan(n, scan, &all_n);
    const unsigned cat = gq_block_scan((n + width - 1) / width, scan, &all_c);
    if (e < E) {
      start[e] = (int)(s + at);
      cstart[e] = (int)(c + cat);
    }
    s += all_n;
    c += all_c;
  }
  if (threadIdx.x == 0) nchunks[0] = (int)c;
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    int at = start[e];
    for (int p = 0; p < npairs; ++p)
      if (sid[p] == e) sorted[at++] = p;
    const int n = count[e];
    for (int c = 0; c * width < n; ++c) {
      int* ch = chunks + 3 * (cstart[e] + c);
      ch[0] = e;
      ch[1] = start[e] + c * width;
      ch[2] = min(width, n - c * width);
    }
  }
}

// The same sort for a wide pass or a group of them, in three launches: a
// block of 256 threads cannot scan sixteen thousand pairs an expert in the
// time their products take. Blocks of `GQ_SORT_BLOCK` pairs, in pair order:
//
//   gq_moe_sort_count   block b counts its pairs of each expert, `hist[b][e]`;
//   gq_moe_sort_plan    one block turns `hist` into each expert's pairs
//                       before block b, writes each expert's first place
//                       (`estart`) and the chunks, as gq_moe_sort writes them;
//   gq_moe_sort_place   block b puts each of its pairs at its expert's
//                       first place, plus the expert's pairs in earlier
//                       blocks, plus those ahead of it in its own.
//
// No atomics: `sorted` and `chunks` are gq_moe_sort's, element for element.
#define GQ_SORT_BLOCK 256

extern "C" __global__ void gq_moe_sort_count(const int* __restrict__ ids, int npairs, int E,
                                             int* __restrict__ hist) {
  __shared__ int sid[GQ_SORT_BLOCK];
  const int p = blockIdx.x * GQ_SORT_BLOCK + threadIdx.x;
  sid[threadIdx.x] = p < npairs ? ids[p] : -1;
  __syncthreads();
  int* out = hist + (long long)blockIdx.x * E;
  for (int e = threadIdx.x; e < E; e += GQ_SORT_BLOCK) {
    int n = 0;
    for (int j = 0; j < GQ_SORT_BLOCK; ++j) n += sid[j] == e;
    out[e] = n;
  }
}

extern "C" __global__ void gq_moe_sort_plan(int* __restrict__ hist, int nblocks, int E, int width,
                                            int* __restrict__ estart, int* __restrict__ chunks,
                                            int* __restrict__ nchunks) {
  extern __shared__ int sh[];
  int* count = sh;           // [E]
  int* start = count + E;    // [E]
  int* cstart = start + E;   // [E]
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    int running = 0;
    for (int b = 0; b < nblocks; ++b) {
      int* h = hist + (long long)b * E + e;
      const int n = *h;
      *h = running;
      running += n;
    }
    count[e] = running;
  }
  __syncthreads();
  __shared__ unsigned scan[32];
  unsigned s = 0u, c = 0u;
  for (int base = 0; base < E; base += blockDim.x) {
    const int e = base + threadIdx.x;
    const unsigned n = e < E ? (unsigned)count[e] : 0u;
    unsigned all_n, all_c;
    const unsigned at = gq_block_scan(n, scan, &all_n);
    const unsigned cat = gq_block_scan((n + width - 1) / width, scan, &all_c);
    if (e < E) {
      start[e] = (int)(s + at);
      cstart[e] = (int)(c + cat);
    }
    s += all_n;
    c += all_c;
  }
  if (threadIdx.x == 0) nchunks[0] = (int)c;
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += blockDim.x) {
    estart[e] = start[e];
    const int n = count[e];
    for (int c = 0; c * width < n; ++c) {
      int* ch = chunks + 3 * (cstart[e] + c);
      ch[0] = e;
      ch[1] = start[e] + c * width;
      ch[2] = min(width, n - c * width);
    }
  }
}

extern "C" __global__ void gq_moe_sort_place(const int* __restrict__ ids, int npairs, int E,
                                             const int* __restrict__ hist,
                                             const int* __restrict__ estart,
                                             int* __restrict__ sorted) {
  __shared__ int sid[GQ_SORT_BLOCK];
  const int p = blockIdx.x * GQ_SORT_BLOCK + threadIdx.x;
  sid[threadIdx.x] = p < npairs ? ids[p] : -1;
  __syncthreads();
  if (p >= npairs) return;
  const int e = sid[threadIdx.x];
  int r = 0;
  for (int j = 0; j < (int)threadIdx.x; ++j) r += sid[j] == e;
  sorted[estart[e] + hist[(long long)blockIdx.x * E + e] + r] = p;
}

// One chunk of one expert: its rows for up to `NC` pairs. The chunk is
// `blockIdx.y`; slots past `nchunks[0]` return. A pair's activations are
// row `pair / per_token` of `vy` (its token's, for gate and up, with
// `per_token` the experts a token) or row `pair` (its own, for down).
// With `GATE_UP` the block contracts the gate stack `vx` and the up stack
// `vx2` alike and stores `silu(gate) * up`; otherwise the product. Output
// rows are by pair: `dst[pair][row]`.
template <int T, int NC, int GATE_UP>
__device__ __forceinline__ void gq_moe_mv(const uint8_t* __restrict__ vx,
                                          const uint8_t* __restrict__ vx2, long long expert_bytes,
                                          long long row_bytes, const block_q8_1* __restrict__ vy,
                                          long long y_stride, int per_token,
                                          const int* __restrict__ chunks,
                                          const int* __restrict__ nchunks,
                                          const int* __restrict__ sorted, float* __restrict__ dst,
                                          int nrows, int kblocks) {
  typedef gq_traits<T> tr;
  constexpr int qi = tr::qi, vdr = tr::vdr, qk = tr::qk;
  constexpr int per_iter = vdr * GQ_WAVE / qi;
  const int lane = threadIdx.x & 31;
  const int c = blockIdx.y;
  if (c >= nchunks[0]) return;
  const int e = chunks[3 * c], first = chunks[3 * c + 1], n = chunks[3 * c + 2];
  int row = blockIdx.x;
  const bool row_ok = row < nrows;
  if (!row_ok) row = nrows - 1;
  int pair[NC];
  const block_q8_1* ycol[NC];
  for (int j = 0; j < NC; ++j) {
    pair[j] = sorted[first + (j < n ? j : 0)];
    ycol[j] = vy + (long long)(pair[j] / per_token) * y_stride;
  }
  const uint8_t* w = vx + (long long)e * expert_bytes + (long long)row * row_bytes;
  const uint8_t* w2 = GATE_UP ? vx2 + (long long)e * expert_bytes + (long long)row * row_bytes : w;

  float acc[NC], acc2[NC];
  for (int j = 0; j < NC; ++j) acc[j] = acc2[j] = 0.0f;
  for (int kbx = lane / (qi / vdr); kbx < kblocks; kbx += per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (lane % (qi / vdr));
    for (int j = 0; j < NC; ++j) {
      acc[j] += tr::dot(w, ycol[j] + kby, kbx, kqs);
      if (GATE_UP) acc2[j] += tr::dot(w2, ycol[j] + kby, kbx, kqs);
    }
  }
  for (int j = 0; j < NC; ++j) {
    acc[j] = gq_wave_sum(acc[j]);
    if (GATE_UP) acc2[j] = gq_wave_sum(acc2[j]);
  }
  if (lane == 0 && row_ok) {
    for (int j = 0; j < NC; ++j) {
      if (j >= n) break;
      dst[(long long)pair[j] * nrows + row] = GATE_UP ? gq_silu(acc[j]) * acc2[j] : acc[j];
    }
  }
}

#define GQ_MOE(T, NC)                                                                           \
  extern "C" __global__ void gq_moe_gate_up_##T##_##NC(                                         \
      const uint8_t* __restrict__ vx, const uint8_t* __restrict__ vx2, long long expert_bytes,  \
      long long row_bytes, const block_q8_1* __restrict__ vy, long long y_stride,                \
      int per_token, const int* __restrict__ chunks, const int* __restrict__ nchunks,            \
      const int* __restrict__ sorted, float* __restrict__ dst, int nrows, int kblocks) {         \
    gq_moe_mv<T, NC, 1>(vx, vx2, expert_bytes, row_bytes, vy, y_stride, per_token, chunks,      \
                        nchunks, sorted, dst, nrows, kblocks);                                  \
  }                                                                                             \
  extern "C" __global__ void gq_moe_down_##T##_##NC(                                            \
      const uint8_t* __restrict__ vx, const uint8_t* __restrict__ vx2, long long expert_bytes,  \
      long long row_bytes, const block_q8_1* __restrict__ vy, long long y_stride,                \
      int per_token, const int* __restrict__ chunks, const int* __restrict__ nchunks,            \
      const int* __restrict__ sorted, float* __restrict__ dst, int nrows, int kblocks) {         \
    gq_moe_mv<T, NC, 0>(vx, vx2, expert_bytes, row_bytes, vy, y_stride, per_token, chunks,      \
                        nchunks, sorted, dst, nrows, kblocks);                                  \
  }

// The down product of chunks of one pair, for rows too short to fill a
// wave: a decode step's. An expert's down rows are two superblocks of the
// low-bit formats, sixteen lanes of dots, and a wave a row left the other
// sixteen idle. Here a group of `G` lanes takes a row, `32 / G` rows a
// wave: the same dots a lane in the same order, summed across the group
// as gq_moe_mv sums them across a wave whose other lanes hold zero.
template <int T, int G>
__device__ __forceinline__ void gq_moe_down_rows(const uint8_t* __restrict__ vx,
                                                 long long expert_bytes, long long row_bytes,
                                                 const block_q8_1* __restrict__ vy,
                                                 long long y_stride,
                                                 const int* __restrict__ chunks,
                                                 const int* __restrict__ nchunks,
                                                 const int* __restrict__ sorted,
                                                 float* __restrict__ dst, int nrows,
                                                 int kblocks) {
  typedef gq_traits<T> tr;
  constexpr int qi = tr::qi, vdr = tr::vdr, qk = tr::qk;
  constexpr int lanes = qi / vdr;
  constexpr int per_iter = G / lanes;
  static_assert(G >= lanes && G <= 32, "a group holds a block's lanes, within a wave");
  const int c = blockIdx.y;
  if (c >= nchunks[0]) return;
  const int e = chunks[3 * c], pair = sorted[chunks[3 * c + 1]];
  const int sub = threadIdx.x % G;
  const int row = blockIdx.x * (blockDim.x / G) + threadIdx.x / G;
  const bool ok = row < nrows;
  const uint8_t* w = vx + (long long)e * expert_bytes + (long long)(ok ? row : 0) * row_bytes;
  const block_q8_1* y = vy + (long long)pair * y_stride;
  float acc = 0.0f;
  if (ok) {
    for (int kbx = sub / lanes; kbx < kblocks; kbx += per_iter) {
      acc += tr::dot(w, y + kbx * (qk / QK8_1), kbx, vdr * (sub % lanes));
    }
  }
  for (int o = G / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (ok && sub == 0) dst[(long long)pair * nrows + row] = acc;
}

#define GQ_MOE_ROWS(T, G)                                                                       \
  extern "C" __global__ void gq_moe_down_rows_##T##_##G(                                        \
      const uint8_t* __restrict__ vx, long long expert_bytes, long long row_bytes,              \
      const block_q8_1* __restrict__ vy, long long y_stride, const int* __restrict__ chunks,    \
      const int* __restrict__ nchunks, const int* __restrict__ sorted, float* __restrict__ dst, \
      int nrows, int kblocks) {                                                                 \
    gq_moe_down_rows<T, G>(vx, expert_bytes, row_bytes, vy, y_stride, chunks, nchunks, sorted,  \
                           dst, nrows, kblocks);                                                \
  }

// ---- a cache of experts held in host memory ---------------------------------

// A layer whose routed stacks are in host memory keeps the experts its
// steps used last in `C` device slots: a step's bus traffic is then the
// experts it has not seen lately, not the eight it selects.
//
// gq_cache_admit gives each of a step's `k` distinct expert `ids` a slot:
// the one that holds it, or the slot least recently used (the lowest of
// equals) among those no id of this step has, whose expert it replaces.
// `slot_of[E]` is an expert's slot or -1, `expert_of[C]` a slot's expert or
// -1, `stamp[C]` the step a slot was last used in and `clock[0]` the last
// step. Writes `slot_ids[k]`, the ids' slots, and the `ncopy[0]` (slot,
// expert) pairs of `copies` that gq_cache_fill is to copy in.
// One block of `C` threads, a multiple of 32 no less than `k`: a thread a
// slot. `llmcuda_kernels::moe::ExpertCache::admit`.
extern "C" __global__ void gq_cache_admit(const int* __restrict__ ids, int k,
                                          int* __restrict__ slot_of, int* __restrict__ expert_of,
                                          int* __restrict__ stamp, int* __restrict__ clock, int C,
                                          int* __restrict__ slot_ids, int* __restrict__ copies,
                                          int* __restrict__ ncopy) {
  __shared__ int wave_stamp[8];
  __shared__ int wave_slot[8];
  const int slot = threadIdx.x;
  const int lane = slot & 31, wave = slot >> 5;
  const int now = clock[0] + 1;
  int mine = stamp[slot];
  int holds = expert_of[slot];
  for (int i = 0; i < k; ++i) {
    if (holds >= 0 && ids[i] == holds) {
      mine = now;
      slot_ids[i] = slot;
    }
  }
  int n = 0;
  for (int i = 0; i < k; ++i) {
    const int e = ids[i];
    // The same for every thread: an id's entry changes only where a thread
    // takes the id in, below, and an expert put out is no id of this step.
    if (slot_of[e] >= 0) continue;
    int bs = mine == now ? 0x7fffffff : mine, bi = slot;
    for (int o = 16; o > 0; o >>= 1) {
      const int os = __shfl_xor_sync(0xffffffffu, bs, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (os < bs || (os == bs && oi < bi)) {
        bs = os;
        bi = oi;
      }
    }
    if (lane == 0) {
      wave_stamp[wave] = bs;
      wave_slot[wave] = bi;
    }
    __syncthreads();
    int vs = 0x7fffffff, v = 0x7fffffff;
    for (int w = 0; w < C / 32; ++w) {
      if (wave_stamp[w] < vs || (wave_stamp[w] == vs && wave_slot[w] < v)) {
        vs = wave_stamp[w];
        v = wave_slot[w];
      }
    }
    __syncthreads();
    if (slot == v) {
      if (holds >= 0) slot_of[holds] = -1;
      holds = e;
      mine = now;
      slot_of[e] = v;
      slot_ids[i] = v;
      copies[2 * n] = v;
      copies[2 * n + 1] = e;
    }
    ++n;
  }
  stamp[slot] = mine;
  expert_of[slot] = holds;
  if (slot == 0) {
    ncopy[0] = n;
    clock[0] = now;
  }
}

// Copy the experts gq_cache_admit listed from a stack `src` of
// `expert_bytes` an expert into their slots of `dst`. Block
// (`blockIdx.x`, `blockIdx.y`) is 64 bytes a thread of pair `blockIdx.y`;
// pairs past `ncopy[0]` return. The loads are issued together and are of
// no alignment: a stack is where the file put it.
extern "C" __global__ void gq_cache_fill(const uint8_t* __restrict__ src,
                                         uint8_t* __restrict__ dst, long long expert_bytes,
                                         const int* __restrict__ copies,
                                         const int* __restrict__ ncopy) {
  const int j = blockIdx.y;
  if (j >= ncopy[0]) return;
  const int slot = copies[2 * j], e = copies[2 * j + 1];
  const long long at = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 64;
  if (at >= expert_bytes) return;
  const uint8_t* s = src + (long long)e * expert_bytes + at;
  uint8_t* d = dst + (long long)slot * expert_bytes + at;
  if (at + 64 <= expert_bytes) {
    unsigned long long v[8];
    __builtin_memcpy(v, s, 64);
    __builtin_memcpy(d, v, 64);
  } else {
    for (long long b = 0; at + b < expert_bytes; ++b) d[b] = s[b];
  }
}

// `out[t] = sum_k weights[t][k] * expert[t * k_ + k] + sigmoid(gate[t]) *
// shared[t]`, `n` wide. `shared` may be null (no shared expert); `gate`
// may be null (an ungated shared expert).
extern "C" __global__ void gq_moe_combine(const float* __restrict__ expert,
                                          const float* __restrict__ weights,
                                          const float* __restrict__ shared,
                                          const float* __restrict__ gate, float* __restrict__ out,
                                          int T, int n, int k) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)T * n) return;
  const int t = (int)(i / n), col = (int)(i % n);
  float acc = 0.0f;
  for (int s = 0; s < k; ++s) acc += weights[t * k + s] * expert[((long long)t * k + s) * n + col];
  if (shared) {
    const float g = gate ? gq_sigmoid(gate[t]) : 1.0f;
    acc += shared[(long long)t * n + col] * g;
  }
  out[i] = acc;
}
