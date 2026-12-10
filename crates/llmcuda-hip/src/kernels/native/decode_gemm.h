// The decode-shaped fp16 GEMM, on the wave matrix multiply.
//
// The contract is the CUDA backend's `dg_*` kernels', entry for entry and
// argument for argument, so one launcher drives both: a weight-only GEMM
// for at most eight token columns,
//
//   out[col][row] = alpha * sum_k x[col][k] * half(w[row][k])
//
// accumulated in fp32. A block owns sixteen weight rows; each of its waves
// (blockDim.x / 32 of them, at most eight) contracts an equal share of K
// for them, in 64-element chunks, and the partial sums are added in wave
// order at the end. There is no shared-memory staging: a lane's operands
// are loads of the weights and activations as stored.
//
// The sixteen rows are the A operand and the token columns the B operand,
// so a lane holds half of one row or of one column (wmma.h). Within a
// chunk the contraction is taken in a permuted order — the lanes holding
// the first half of a step's sixteen elements walk the chunk's first 32
// and the others its last 32 — so that what a lane reads of a row in a
// chunk is 32 consecutive elements. Weights and activations are permuted
// alike, and the sum is the same set of products.
//
// The formats are weights.h's. NVFP4, IQ2_S and Q2_0 are tile-major, whole
// tiles, so every row of a block exists; so is Q8_0 in records, which has
// a dense entry only, and a block's sixteen rows are one of its tiles. An NVFP4 row is contracted in
// byte order, and its activations are stored that way by the kernels that
// write them.
//
// MODE 0, dense: columns are rows 0..ntok of the activation plane that
//   weight rows [0, b1), [b1, b2), [b2, ..) read (planes 0, 1, 2, `K` apart
//   per row, `plane` elements apart per plane). Output stride `ldo`.
// MODE 1, gate/up: one (token, expert) pair a block row. Eight gate rows
//   and the eight up rows `rows / 2` on; the epilogue is SiTU and the
//   result is binary16, in byte order when `nv_out`.
// MODE 2, down: one pair a block row; the result is scaled by the pair's
//   router weight and written fp32.

// `N` consecutive 64-element chunks of one lane's row and column, from
// chunk `ch`, added to `c`. A lane's 32 elements of a chunk are four
// operands a side, and every load behind the `N` chunks' operands is
// issued before the first is contracted: the group costs the wave one
// wait, and the wave has the group's bytes in flight while it does.
template <int FMT, int N>
__device__ __forceinline__ wm_v8f dg_chunks(
    const unsigned char* w, const unsigned short* ws, const unsigned short* xcol, int row,
    int ch, int half, int K, float wscale, hg_tile_row at, wm_v8f c) {
  hg_raw32 raw[N];
  wm_v8h b[N][4];
  for (int i = 0; i < N; ++i) {
    const int k0 = (ch + i) * 64 + half * 32;
    hg_fetch32<FMT>(w, ws, row, k0, K, at, raw[i]);
    __builtin_memcpy(b[i], xcol + k0, 64);
  }
  hg_gath32 g[N];
  for (int i = 0; i < N; ++i) hg_gather32<FMT>(ws, raw[i], at, g[i]);
  for (int i = 0; i < N; ++i) {
    wm_v8h a[4];
    hg_unpack32<FMT>(raw[i], g[i], wscale, at, a);
    for (int s = 0; s < 4; ++s) c = wm_mma(a[s], b[i][s], c);
  }
  return c;
}

__device__ __forceinline__ float dg_situ(float gate, float up, float beta, float lb) {
  const float act = beta * tanhf(gate / beta) / (1.0f + expf(-gate));
  return act * (lb > 0.0f ? lb * tanhf(up / lb) : up);
}

template <int FMT, int MODE>
__device__ __forceinline__ void dg_gemm(
    const unsigned char* __restrict__ w, const unsigned short* __restrict__ ws,
    const unsigned short* __restrict__ x, void* __restrict__ out, const int* __restrict__ ids,
    const float* __restrict__ escale, const float* __restrict__ pair_w, int rows, int K, int ntok,
    int ldo, long long plane, int b1, int b2, long long wstride, long long wsstride, int topk,
    int nv_out, float alpha, float wscale, float beta, float lb) {
  __shared__ float part[8][32][8];
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int line = wm_line(lane), half = wm_half(lane);

  // This lane's weight row and its activation column. A lane with no
  // column of its own reads the block's first: what it accumulates is a
  // column of the product nobody stores, and reading the same activations
  // as a neighbour costs no traffic, where a branch around the load would
  // put a wait between one step's loads and the next's.
  const unsigned short* xcol;
  int row;
  if (MODE == 0) {
    const int r0 = blockIdx.x * 16;
    row = r0 + line;
    const int p = (r0 >= b1) + (r0 >= b2);
    xcol = x + p * plane + (long long)(line < ntok ? line : 0) * K;
  } else {
    const int pair = blockIdx.y;
    const int e = ids[pair];
    w += (long long)e * wstride;
    if (FMT == 0) ws += (long long)e * wsstride;
    if (escale) alpha *= escale[e];
    xcol = x + (long long)(pair / topk) * K;
    // Gate and up rows alternate, so that a lane's eight outputs are four
    // gate values each beside its up value.
    row = MODE == 1 ? blockIdx.x * 8 + (line >> 1) + (line & 1) * (rows / 2)
                    : blockIdx.x * 16 + line;
  }
  // A row past the end reads the last row's weights, for the same reason;
  // the epilogue stores nothing for it.
  if (row >= rows) row = rows - 1;
  const int partner = MODE == 1 ? rows / 2 : 8;

  wm_v8f c;
  for (int e = 0; e < 8; ++e) c[e] = 0.0f;
  const int chunks = K >> 6;
  const int nw = blockDim.x >> 5;
  const int share = (chunks + nw - 1) / nw;
  const int ch0 = wave * share, ch1 = min(ch0 + share, chunks);
  const hg_tile_row at = hg_locate(row, partner);
  // A wave takes its chunks several at a time where that pays: the two-bit
  // formats, whose chunk is under 350 bytes. The others have a kilobyte a
  // chunk in flight as it is, or (NVFP4) an unpack that fills the register
  // file with one chunk's operands, and measured slower in groups.
  int ch = ch0;
  if (FMT == 3 || FMT == 4) {
    for (; ch + 5 <= ch1; ch += 5) c = dg_chunks<FMT, 5>(w, ws, xcol, row, ch, half, K, wscale, at, c);
    for (; ch + 2 <= ch1; ch += 2) c = dg_chunks<FMT, 2>(w, ws, xcol, row, ch, half, K, wscale, at, c);
  }
  for (; ch < ch1; ++ch) c = dg_chunks<FMT, 1>(w, ws, xcol, row, ch, half, K, wscale, at, c);

  // Partials, summed by the first wave in wave order.
  for (int e = 0; e < 8; ++e) part[wave][lane][e] = c[e];
  __syncthreads();
  if (wave != 0) return;
  for (int wv = 1; wv < nw; ++wv)
    for (int e = 0; e < 8; ++e) c[e] += part[wv][lane][e];

  // A lane holds eight of the sixteen rows at one token column.
  if (MODE == 0) {
    if (line >= ntok) return;
    float* o = (float*)out + (long long)line * ldo;
    for (int e = 0; e < 8; ++e) {
      const int r = blockIdx.x * 16 + half * 8 + e;
      if (r < rows) o[r] = c[e] * alpha;
    }
  } else if (line == 0) {
    const int pair = blockIdx.y;
    if (MODE == 1) {
      const int half_rows = rows / 2;
      for (int i = 0; i < 4; ++i) {
        const int gate_row = blockIdx.x * 8 + half * 4 + i;
        if (gate_row >= half_rows) continue;
        const float v = dg_situ(c[2 * i] * alpha, c[2 * i + 1] * alpha, beta, lb);
        // Byte order: element e of a 16-element sub-block sits at pair
        // (e & 7), half (e >> 3).
        const int e16 = gate_row & 15;
        const int at = nv_out ? (gate_row & ~15) + ((e16 & 7) << 1) + (e16 >> 3) : gate_row;
        ((unsigned short*)out)[(long long)pair * half_rows + at] = __llmcuda_f2h(v);
      }
    } else {
      float* o = (float*)out + (long long)pair * rows;
      const float scale = alpha * pair_w[pair];
      for (int e = 0; e < 8; ++e) {
        const int r = blockIdx.x * 16 + half * 8 + e;
        if (r < rows) o[r] = c[e] * scale;
      }
    }
  }
}

#define DG_ENTRY(NAME, FMT, MODE)                                                            \
  extern "C" __global__ void NAME(                                                           \
      const unsigned char* __restrict__ w, const unsigned short* __restrict__ ws,            \
      const unsigned short* __restrict__ x, void* __restrict__ out,                          \
      const int* __restrict__ ids, const float* __restrict__ escale,                         \
      const float* __restrict__ pair_w, int rows, int K, int ntok, int ldo, long long plane, \
      int b1, int b2, long long wstride, long long wsstride, int topk, int nv_out,           \
      float alpha, float wscale, float beta, float lb) {                                     \
    dg_gemm<FMT, MODE>(w, ws, x, out, ids, escale, pair_w, rows, K, ntok, ldo, plane, b1,    \
                       b2, wstride, wsstride, topk, nv_out, alpha, wscale, beta, lb);        \
  }

DG_ENTRY(dg_q8_dense, 0, 0)
DG_ENTRY(dg_bf16_dense, 1, 0)
DG_ENTRY(dg_q8r_dense, 5, 0)
DG_ENTRY(dg_q8_gate_up, 0, 1)
DG_ENTRY(dg_bf16_gate_up, 1, 1)
DG_ENTRY(dg_nv_gate_up, 2, 1)
DG_ENTRY(dg_iq2s_gate_up, 3, 1)
DG_ENTRY(dg_q2_gate_up, 4, 1)
DG_ENTRY(dg_q8_down, 0, 2)
DG_ENTRY(dg_bf16_down, 1, 2)
DG_ENTRY(dg_nv_down, 2, 2)
DG_ENTRY(dg_iq2s_down, 3, 2)
DG_ENTRY(dg_q2_down, 4, 2)
