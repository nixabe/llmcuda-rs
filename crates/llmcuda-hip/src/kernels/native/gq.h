// Matrix-vector products over ggml-format weights, and what a routed MoE
// and a gated attention layer need around them, on this backend.
//
// The weights are read in the file's own block layout (`gq_common.h`): no
// repack, no widening. Activations are quantized to q8_1 first, 32 values
// an int8 block with a binary16 scale and sum, as llama.cpp's
// `quantize_q8_1` does, and contracted with llama.cpp's integer vector dots
// (`gq_vecdot.h`), four products an instruction. The kernel around them is
// llama.cpp's `mul_mat_vec_q` (`ggml-cuda/mmvq.cu`) cut to what this engine
// launches: a block owns `RPB` weight rows for `NC` activation columns, its
// `NW` waves split the row's blocks, and the partial sums are added in wave
// order. Each entry point is one (format, columns) instance; the launcher
// asks for the instances a model's formats need (`gq.rs`).
//
// Products are those of quantized activations, as llama.cpp's are, so a
// projection agrees with an fp32 one to the activations' quantization —
// about one part in a few hundred — not bit for bit.

#define GQ_WAVE 32
#define GQ_INF __builtin_inff()

// A format's shape: elements and bytes a block, ints of quants a block
// (`qi`), ints a vector dot reads (`vdr`), and the dot itself.
template <int T> struct gq_traits;

#define GQ_TRAITS(CODE, BLOCK, QK_, QI_, VDR_, DOT)                                         \
  template <> struct gq_traits<CODE> {                                                       \
    static constexpr int qk = QK_;                                                           \
    static constexpr int qi = QI_;                                                           \
    static constexpr int vdr = VDR_;                                                         \
    static constexpr int bytes = sizeof(BLOCK);                                              \
    static __device__ __forceinline__ float dot(const void* vx, const block_q8_1* y, int kbx, \
                                                int iqs) {                                   \
      return DOT(vx, y, kbx, iqs);                                                           \
    }                                                                                        \
  };

// The codes are ggml's type ids.
GQ_TRAITS(2, block_q4_0, QK4_0, QI4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1)
GQ_TRAITS(3, block_q4_1, QK4_1, QI4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1)
GQ_TRAITS(6, block_q5_0, QK5_0, QI5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1)
GQ_TRAITS(7, block_q5_1, QK5_1, QI5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1)
GQ_TRAITS(8, block_q8_0, QK8_0, QI8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1)
GQ_TRAITS(10, block_q2_K, QK_K, QI2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1)
GQ_TRAITS(11, block_q3_K, QK_K, QI3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1)
GQ_TRAITS(12, block_q4_K, QK_K, QI4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1)
GQ_TRAITS(13, block_q5_K, QK_K, QI5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1)
GQ_TRAITS(14, block_q6_K, QK_K, QI6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1)
GQ_TRAITS(16, block_iq2_xxs, QK_K, QI2_XXS, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1)
GQ_TRAITS(17, block_iq2_xs, QK_K, QI2_XS, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1)
GQ_TRAITS(18, block_iq3_xxs, QK_K, QI3_XXS, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1)
GQ_TRAITS(20, block_iq4_nl, QK4_NL, QI4_NL, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1)
GQ_TRAITS(21, block_iq3_s, QK_K, QI3_S, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1)
GQ_TRAITS(22, block_iq2_s, QK_K, QI2_S, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1)
GQ_TRAITS(23, block_iq4_xs, QK_K, QI4_XS, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1)

// Waves a block, after llama.cpp's RDNA4 table (`calc_nwarps`): eight for
// one column of a format whose dot is cheap, one otherwise — the IQ dots'
// table lookups regress with more waves in flight.
template <int T, int NC> constexpr int gq_waves() {
  if (NC != 1) return 1;
  switch (T) {
    case 2: case 3: case 6: case 7: case 8: case 10: case 12: case 13: case 14: case 20: case 23:
      return 8;
    default:
      return 1;
  }
}

__device__ __forceinline__ float gq_wave_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float gq_wave_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// The sum of `v` over a block of whole waves (at most 1,024 threads), on
// every thread. `red` is 32 floats of shared scratch, free on entry.
__device__ __forceinline__ float gq_block_sum(float v, float* red) {
  const int j = threadIdx.x;
  const float s = gq_wave_sum(v);
  if ((j & 31) == 0) red[j >> 5] = s;
  __syncthreads();
  if (j < 32) {
    float r = j < (int)(blockDim.x >> 5) ? red[j] : 0.0f;
    r = gq_wave_sum(r);
    if (j == 0) red[0] = r;
  }
  __syncthreads();
  const float total = red[0];
  __syncthreads();
  return total;
}

// The exclusive prefix of `v` over a block's threads in order, and its total
// in `*total`. `sh` is 32 words of shared scratch, free on entry and on
// return.
__device__ __forceinline__ unsigned gq_block_scan(unsigned v, unsigned* sh, unsigned* total) {
  const int j = threadIdx.x, lane = j & 31, w = j >> 5, nw = (int)(blockDim.x >> 5);
  unsigned inc = v;
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned n = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += n;
  }
  if (lane == 31) sh[w] = inc;
  __syncthreads();
  unsigned before = 0u, all = 0u;
  for (int c = 0; c < nw; ++c) {
    const unsigned x = sh[c];
    if (c < w) before += x;
    all += x;
  }
  __syncthreads();
  *total = all;
  return before + inc - v;
}

// A wave's lanes each add one to bin `bin` of `hist` (shared memory) where
// `counted`: the lanes of a bin are counted together, a ballot a distinct
// bin, and one lane adds each count. The scores crowd a few bytes (a byte
// of a float is mostly its exponent), and a lane's atomic a score
// serialized 32 deep on a bin.
__device__ __forceinline__ void gq_wave_count(unsigned* hist, unsigned bin, bool counted) {
  unsigned pending = (unsigned)__builtin_amdgcn_ballot_w32(counted);
  while (pending != 0u) {
    const int leader = __builtin_ctz(pending);
    const unsigned leader_bin = __shfl_sync(0xffffffffu, bin, leader);
    const unsigned peers = (unsigned)__builtin_amdgcn_ballot_w32(counted && bin == leader_bin);
    if ((int)(threadIdx.x & 31) == leader)
      __atomic_fetch_add(&hist[leader_bin], (unsigned)__popc(peers), __ATOMIC_RELAXED);
    pending &= ~peers;
  }
}


__device__ __forceinline__ float gq_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float gq_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// ---- activations -----------------------------------------------------------

// `x` is `[ncols][ldx]` fp32; `y` is `[ncols][K / 32]` q8_1 blocks. One wave
// a block of 32 values: `d = amax / 127`, `q = round(x / d)`, and the block
// keeps `d` and the sum of the unquantized values, as llama.cpp's does.
extern "C" __global__ void gq_quantize_q8_1(const float* __restrict__ x, block_q8_1* __restrict__ y,
                                            int K, long long ldx, int ncols) {
  const int lane = threadIdx.x & 31;
  const long long blk = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int per_col = K / QK8_1;
  if (blk >= (long long)per_col * ncols) return;
  const long long col = blk / per_col;
  const int b = (int)(blk % per_col);
  const float xi = x[col * ldx + (long long)b * QK8_1 + lane];
  const float amax = gq_wave_max(fabsf(xi));
  const float sum = gq_wave_sum(xi);
  const float d = amax / 127.0f;
  const int8_t q = amax == 0.0f ? (int8_t)0 : (int8_t)roundf(xi / d);
  block_q8_1* out = y + col * per_col + b;
  out->qs[lane] = q;
  if (lane == 0) {
    out->ds.x = (half)d;
    out->ds.y = (half)sum;
  }
}

// ---- dense ----------------------------------------------------------------

// `dst[c][r] (+)= sum_k W[r][k] x[c][k]` for rows `r < nrows` and columns
// `c < ncols` of the group `blockIdx.y` of `NC`. `W` is `nrows` rows of
// `row_bytes`; `y` is a column of `kblocks * qk / 32` q8_1 blocks every
// `y_stride` blocks. A column past `ncols` reads column 0 and is not
// stored. `add` accumulates into `dst` instead of overwriting it.
template <int T, int NC>
__device__ __forceinline__ void gq_mv(const uint8_t* __restrict__ vx, long long row_bytes,
                                      const block_q8_1* __restrict__ vy, long long y_stride,
                                      int ncols, float* __restrict__ dst, long long dst_stride,
                                      int nrows, int kblocks, int add) {
  typedef gq_traits<T> tr;
  constexpr int NW = gq_waves<T, NC>();
  constexpr int qi = tr::qi, vdr = tr::vdr, qk = tr::qk;
  constexpr int per_iter = vdr * NW * GQ_WAVE / qi;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int tid = threadIdx.x;
  int row = blockIdx.x;
  const bool row_ok = row < nrows;
  if (!row_ok) row = nrows - 1;
  const int c0 = blockIdx.y * NC;
  const block_q8_1* ycol[NC];
  for (int j = 0; j < NC; ++j) ycol[j] = vy + (long long)((c0 + j < ncols) ? c0 + j : 0) * y_stride;
  const uint8_t* wrow = vx + (long long)row * row_bytes;

  float acc[NC];
  for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
  for (int kbx = tid / (qi / vdr); kbx < kblocks; kbx += per_iter) {
    const int kby = kbx * (qk / QK8_1);
    const int kqs = vdr * (tid % (qi / vdr));
    for (int j = 0; j < NC; ++j) acc[j] += tr::dot(wrow, ycol[j] + kby, kbx, kqs);
  }

  __shared__ float part[NW > 1 ? NW - 1 : 1][NC][GQ_WAVE];
  if (NW > 1) {
    if (wave > 0)
      for (int j = 0; j < NC; ++j) part[wave - 1][j][lane] = acc[j];
    __syncthreads();
    if (wave > 0) return;
    for (int w = 0; w < NW - 1; ++w)
      for (int j = 0; j < NC; ++j) acc[j] += part[w][j][lane];
  }
  for (int j = 0; j < NC; ++j) acc[j] = gq_wave_sum(acc[j]);
  if (lane == 0 && row_ok) {
    for (int j = 0; j < NC; ++j) {
      if (c0 + j >= ncols) break;
      float* o = dst + (long long)(c0 + j) * dst_stride + row;
      *o = add ? *o + acc[j] : acc[j];
    }
  }
}

// One column against rows too short to keep a block of `gq_waves` busy: a
// group of `G` lanes (16 or 32, at least the format's lanes a block) a row,
// `blockDim.x / G` rows a block. Same dots in the same per-lane order as
// gq_mv, summed across the group by shuffles.
template <int T, int G>
__device__ __forceinline__ void gq_mv_rows(const uint8_t* __restrict__ vx, long long row_bytes,
                                           const block_q8_1* __restrict__ vy,
                                           float* __restrict__ dst, int nrows, int kblocks,
                                           int add) {
  typedef gq_traits<T> tr;
  constexpr int qi = tr::qi, vdr = tr::vdr, qk = tr::qk;
  constexpr int lanes = qi / vdr;
  constexpr int per_iter = G / lanes;
  static_assert(G >= lanes && G <= 32, "a group holds a block's lanes, within a wave");
  const int sub = threadIdx.x % G;
  const int row = blockIdx.x * (blockDim.x / G) + threadIdx.x / G;
  const bool ok = row < nrows;
  const uint8_t* wrow = vx + (long long)(ok ? row : 0) * row_bytes;
  float acc = 0.0f;
  if (ok) {
    for (int kbx = sub / lanes; kbx < kblocks; kbx += per_iter) {
      acc += tr::dot(wrow, vy + kbx * (qk / QK8_1), kbx, vdr * (sub % lanes));
    }
  }
  for (int o = G / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (ok && sub == 0) {
    float* o = dst + row;
    *o = add ? *o + acc : acc;
  }
}

#define GQ_ROWS(T, G)                                                                         \
  extern "C" __global__ void gq_mvr_##T##_##G(const uint8_t* __restrict__ vx,                 \
                                              long long row_bytes,                            \
                                              const block_q8_1* __restrict__ vy,              \
                                              float* __restrict__ dst, int nrows, int kblocks,  \
                                              int add) {                                      \
    gq_mv_rows<T, G>(vx, row_bytes, vy, dst, nrows, kblocks, add);                            \
  }

#define GQ_DENSE(T, NC)                                                                       \
  extern "C" __global__ void gq_mv_##T##_##NC(                                                \
      const uint8_t* __restrict__ vx, long long row_bytes, const block_q8_1* __restrict__ vy, \
      long long y_stride, int ncols, float* __restrict__ dst, long long dst_stride, int nrows,  \
      int kblocks, int add) {                                                                   \
    gq_mv<T, NC>(vx, row_bytes, vy, y_stride, ncols, dst, dst_stride, nrows, kblocks, add);   \
  }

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

// ---- float weights ----------------------------------------------------------

// `dst[c][r] (+)= sum_k W[r][k] x[c][k]` for an F32 (FT 0), F16 (1) or BF16
// (2) weight of `nrows` rows of `K`, with fp32 activations `[ncols][ldx]`.
// A wave a row, four rows a block, `NC` columns of group `blockIdx.y`.
template <int FT>
__device__ __forceinline__ float gq_wf(const void* w, long long i) {
  if (FT == 0) return ((const float*)w)[i];
  if (FT == 1) return (float)((const half*)w)[i];
  const unsigned int b = ((const uint16_t*)w)[i];
  return __uint_as_float(b << 16);
}

template <int FT, int NC>
__device__ __forceinline__ void gq_fmv(const void* __restrict__ w, const float* __restrict__ x,
                                       long long ldx, int ncols, float* __restrict__ dst,
                                       long long dst_stride, int nrows, int K, int add) {
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= nrows) return;
  const int c0 = blockIdx.y * NC;
  const float* xc[NC];
  for (int j = 0; j < NC; ++j) xc[j] = x + (long long)((c0 + j < ncols) ? c0 + j : 0) * ldx;
  const long long base = (long long)row * K;
  float acc[NC];
  for (int j = 0; j < NC; ++j) acc[j] = 0.0f;
  for (int k = lane; k < K; k += 32) {
    const float wv = gq_wf<FT>(w, base + k);
    for (int j = 0; j < NC; ++j) acc[j] = fmaf(wv, xc[j][k], acc[j]);
  }
  for (int j = 0; j < NC; ++j) acc[j] = gq_wave_sum(acc[j]);
  if (lane == 0) {
    for (int j = 0; j < NC; ++j) {
      if (c0 + j >= ncols) break;
      float* o = dst + (long long)(c0 + j) * dst_stride + row;
      *o = add ? *o + acc[j] : acc[j];
    }
  }
}

// One column: a block a row, each thread sixteen bytes of the row at a
// time (four f32 or eight f16 / bf16 values), the row's sum a block
// reduction. For rows few enough or short enough that a wave a row leaves
// the device waiting on one wave's loads. `K` a multiple of the sixteen
// bytes' values, the rows sixteen-byte aligned.
typedef unsigned gq_u4 __attribute__((ext_vector_type(4)));

template <int FT>
__device__ __forceinline__ void gq_fmv_row(const void* __restrict__ w,
                                           const float* __restrict__ x,
                                           float* __restrict__ dst, int K, int add) {
  __shared__ float red[32];
  constexpr int ES = FT == 0 ? 4 : 2;
  constexpr int VEC = 16 / ES;
  const long long row = blockIdx.x;
  const char* wr = (const char*)w + row * (long long)K * ES;
  float acc = 0.0f;
  for (int k = threadIdx.x * VEC; k < K; k += blockDim.x * VEC) {
    const gq_u4 raw = *(const gq_u4*)(wr + (long long)k * ES);
    float wv[VEC];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned u = raw[i];
      if (FT == 0) {
        wv[i] = __uint_as_float(u);
      } else if (FT == 1) {
        wv[2 * i] = (float)__builtin_bit_cast(half, (unsigned short)(u & 0xffffu));
        wv[2 * i + 1] = (float)__builtin_bit_cast(half, (unsigned short)(u >> 16));
      } else {
        wv[2 * i] = __uint_as_float(u << 16);
        wv[2 * i + 1] = __uint_as_float(u & 0xffff0000u);
      }
    }
#pragma unroll
    for (int i = 0; i < VEC; ++i) acc = fmaf(wv[i], x[k + i], acc);
  }
  const float total = gq_block_sum(acc, red);
  if (threadIdx.x == 0) dst[row] = add ? dst[row] + total : total;
}

#define GQ_FLOAT_ROW(NAME, FT)                                                             \
  extern "C" __global__ void gq_fmv_row_##NAME(const void* __restrict__ w,                \
                                               const float* __restrict__ x,               \
                                               float* __restrict__ dst, int K, int add) { \
    gq_fmv_row<FT>(w, x, dst, K, add);                                                    \
  }

GQ_FLOAT_ROW(f32, 0)
GQ_FLOAT_ROW(f16, 1)
GQ_FLOAT_ROW(bf16, 2)

#define GQ_FLOAT(NAME, FT, NC)                                                                \
  extern "C" __global__ void gq_fmv_##NAME##_##NC(                                            \
      const void* __restrict__ w, const float* __restrict__ x, long long ldx, int ncols,      \
      float* __restrict__ dst, long long dst_stride, int nrows, int K, int add) {             \
    gq_fmv<FT, NC>(w, x, ldx, ncols, dst, dst_stride, nrows, K, add);                         \
  }

GQ_FLOAT(f32, 0, 1)
GQ_FLOAT(f32, 0, 8)
GQ_FLOAT(f16, 1, 1)
GQ_FLOAT(f16, 1, 8)
GQ_FLOAT(bf16, 2, 1)
GQ_FLOAT(bf16, 2, 8)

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
// `llmcuda_kernels::mrope::apply_imrope`. One block a (position, head),
// `D` threads; `D` is at most 1,024. The caches are binary16, or q8_0
// with `q8`.
extern "C" __global__ void gq_qk_prep(const float* __restrict__ qfull,
                                      const float* __restrict__ kraw,
                                      const float* __restrict__ vraw, const float* __restrict__ qn,
                                      const float* __restrict__ kn, float* __restrict__ q,
                                      void* __restrict__ kcache, void* __restrict__ vcache, int QH,
                                      int KVH, int D, int rope_dim, float theta, float eps,
                                      int pos0, int slot0, int q8) {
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
    const float ang = (float)(pos0 + t) * freq;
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

// ---- Gated DeltaNet glue ----------------------------------------------------

// The causal depthwise convolution over a pass's `qkv` channels, then SiLU,
// split into `q` `[T][key_dim]`, `k` `[T][key_dim]` and `v`
// `[T][value_dim]`. Channel `c` of position `t` is `qkvz[t * stride + c]`;
// the weight is `[channels][K]` and the carried state `[channels][K - 1]`,
// position -1 last, advanced to the pass's last `K - 1` inputs —
// `llmcuda_kernels::conv::causal_depthwise_conv1d`. A thread a channel.
extern "C" __global__ void gq_gdn_conv(const float* __restrict__ qkvz, long long stride,
                                       int key_dim, int value_dim,
                                       const float* __restrict__ weight, float* __restrict__ state,
                                       float* __restrict__ q, float* __restrict__ k,
                                       float* __restrict__ v, int T, int K) {
  const int channels = 2 * key_dim + value_dim;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  float w[8], hist[8];
  for (int i = 0; i < K; ++i) w[i] = weight[(long long)c * K + i];
  for (int i = 0; i < K - 1; ++i) hist[i] = state[(long long)c * (K - 1) + i];
  for (int t = 0; t < T; ++t) {
    const float x = qkvz[(long long)t * stride + c];
    float acc = w[K - 1] * x;
    for (int i = 0; i < K - 1; ++i) acc = fmaf(w[i], hist[i], acc);
    for (int i = 0; i + 1 < K - 1; ++i) hist[i] = hist[i + 1];
    if (K > 1) hist[K - 2] = x;
    const float y = gq_silu(acc);
    if (c < key_dim) q[(long long)t * key_dim + c] = y;
    else if (c < 2 * key_dim) k[(long long)t * key_dim + c - key_dim] = y;
    else v[(long long)t * value_dim + c - 2 * key_dim] = y;
  }
  for (int i = 0; i < K - 1; ++i) state[(long long)c * (K - 1) + i] = hist[i];
}

// `beta = sigmoid(ba[t][v])`, `log_decay = softplus(ba[t][vh + v] + dt[v]) *
// a[v]`, each `[T][vh]`.
extern "C" __global__ void gq_gdn_gates(const float* __restrict__ ba, const float* __restrict__ dt,
                                        const float* __restrict__ a, float* __restrict__ beta,
                                        float* __restrict__ log_decay, int T, int vh) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * vh) return;
  const int t = i / vh, h = i % vh;
  beta[i] = gq_sigmoid(ba[t * 2 * vh + h]);
  const float x = ba[t * 2 * vh + vh + h] + dt[h];
  const float sp = x > 20.0f ? x : log1pf(expf(x));
  log_decay[i] = sp * a[h];
}

// `gated[t][h][j] = rms(out[t][h])[j] * norm[j] * sigmoid(z[t][h][j])`, the
// gate `z` at `qkvz[t * stride + z_offset + h * D + j]`. One block a
// (position, head), `D` threads (at most 1,024).
extern "C" __global__ void gq_gdn_norm_gate(const float* __restrict__ out,
                                            const float* __restrict__ qkvz, long long stride,
                                            int z_offset, const float* __restrict__ norm,
                                            float* __restrict__ gated, int vh, int D, float eps) {
  __shared__ float red[32];
  const int t = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  const long long at = ((long long)t * vh + h) * D + j;
  const float x = out[at];
  float s = gq_wave_sum(x * x);
  if ((j & 31) == 0) red[j >> 5] = s;
  __syncthreads();
  if (j < 32) {
    float r = j < (D >> 5) ? red[j] : 0.0f;
    r = gq_wave_sum(r);
    if (j == 0) red[0] = r;
  }
  __syncthreads();
  const float scale = 1.0f / sqrtf(red[0] / (float)D + eps);
  const float z = qkvz[(long long)t * stride + z_offset + h * D + j];
  gated[at] = x * scale * norm[j] * gq_sigmoid(z);
}

// Store a normalized indexer row: thread `j` holds `y`, element `j`; the
// first `2 * half` are rotated to `position` as the reference's
// index_rotate rotates them (the angle in f64), the rest stored as they are.
// `vals` is `blockDim.x` floats of shared scratch.
__device__ __forceinline__ void gq_index_store(float* v, float y, float* vals, int half,
                                               double position, float theta) {
  const int j = threadIdx.x;
  vals[j] = y;
  __syncthreads();
  if (j < half) {
    const double freq = pow((double)theta, -2.0 * (double)j / (double)(2 * half));
    const double angle = position * freq;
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
                                          float eps, int rotated, float theta) {
  __shared__ float red[32];
  __shared__ float vals[1024];
  const int row = blockIdx.x, j = threadIdx.x;
  float* v = q + ((long long)row * gridDim.y + blockIdx.y) * d;
  const float x = v[j];
  const float total = gq_block_sum(x * x, red);
  const float scale = 1.0f / sqrtf(total / (float)d + eps);
  gq_index_store(v, x * scale * weight[j], vals, rotated / 2,
                 (double)(*first_position + row), theta);
}

// The indexer's block keys for the blocks a pass of `t` positions completes,
// and the carry for the one it leaves open: qwen4.h's q4_index_pool with a
// thread per element, the blocks in turn. The carry is read and written by
// the thread of its element only. grid: 1. block: `d`.
extern "C" __global__ void gq_index_pool(const float* __restrict__ raw, float* __restrict__ partial,
                                         float* __restrict__ pooled,
                                         const float* __restrict__ weight,
                                         const int* __restrict__ first_position, int t, int d,
                                         int block, float eps, int rotated, float theta) {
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
                   (double)(b * block), theta);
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

// `out[i] = silu(gate[i]) * up[i]`, `n` values.
extern "C" __global__ void gq_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                                     float* __restrict__ out, long long n) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = gq_silu(gate[i]) * up[i];
}
