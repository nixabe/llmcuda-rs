// The weight-only fp16 GEMM, on the wave matrix multiply.
//
// The contract is the CUDA backend's `hg_*` kernels', entry for entry and
// argument for argument, so one launcher drives both:
//
//   out[m][n] (+)= alpha * sum_k x[m][k] * half(w[n][k])
//
// with `x` binary16, `half(w)` the correctly rounded binary16 of the stored
// weight, and the sum accumulated in fp32. The grid is the launcher's: a
// block is 128 tokens by BN weight rows (256 threads, eight waves as 2 x 4),
// walked in column groups of four token tiles; `gridDim.z` splits the
// contraction into fp32 partials; a grouped entry contracts each token tile
// with the matrix its owner names, and takes two arguments the CUDA entry
// does not (`dev::GROUPED_GEMM_TAKES_SLOTS`): `slots`, null or a table of
// what each token slot holds, and the value `empty` that marks one holding
// nothing. A grouped launch of 128 threads is of 32-token tiles
// (`dev::GROUPED_TILES`): four waves, each the tile's 32 tokens by BN / 4
// rows.
//
// What differs from the CUDA kernel is inside a block. A wave owns 64
// tokens by WN rows and reads its operands straight from global memory: a
// lane's operand is eight consecutive `k` of one row as stored (wmma.h), so
// there is no shared-memory stage to lay out and no barrier a step.
//
// FMT 0 is the split Q8_0 layout (`w` int8 [N][K], `ws` binary16 [N][K/32]);
// 1 is bf16 [N][K], converted as `w * wscale`; 2 is NVFP4, as ggml stores
// it or tile-major; 3 is IQ2_S and 4 Q2_0, both tile-major; 5 is Q8_0 in
// records (`w` int8 and `ws` binary16 as weights.h lays them out), which
// has no grouped entry. The layouts are the launcher's (`nv4_tile_major`,
// `iq2s_tile_major`, `q2_0_tile_major`, `q8_records`).

#define HG_BM 128
#define HG_GROUP 4

template <int FMT, int WN, bool G, int TILE = HG_BM>
__device__ __forceinline__ void hg_gemm(
    const unsigned char* __restrict__ w, const unsigned short* __restrict__ ws,
    const unsigned short* __restrict__ x, float* __restrict__ out, float* __restrict__ part,
    int M, int N, int K, int ldo, int accumulate, float alpha, float wscale, int kps,
    const int* __restrict__ owners = nullptr, const float* __restrict__ escale = nullptr,
    long long wstride = 0, long long wsstride = 0, const int* __restrict__ slots = nullptr,
    int empty = 0) {
  constexpr int BN = 4 * WN;
  // 16-token tiles a wave owns: a block's waves are 2 x 4 over 128 tokens,
  // or 1 x 4 over a grouped launch's 32.
  constexpr int MT = TILE == HG_BM ? 4 : TILE / 16;
  constexpr int NT = WN / 16;  // 16-row tiles a wave owns

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  // Blocks walk HG_GROUP token tiles fastest within each column of weight
  // tiles, so that neighbours in launch order share weight rows.
  int m0, n0;
  {
    const int nt = gridDim.x, mt = gridDim.y;
    const int lin = blockIdx.y * nt + blockIdx.x;
    const int per = HG_GROUP * nt;
    const int first = (lin / per) * HG_GROUP;
    const int gs = min(HG_GROUP, mt - first);
    const int r = lin % per;
    m0 = (first + r % gs) * TILE;
    n0 = (r / gs) * BN;
  }
  // For the low-bit formats the scale-stride argument is not a stride: it
  // is the row distance between tile partners, zero for NVFP4 as stored.
  const int partner = FMT >= 2 ? (int)wsstride : 0;
  if (G) {
    const int owner = owners[m0 / TILE];
    if (owner < 0) return;
    w += (long long)owner * wstride;
    if (FMT == 0) ws += (long long)owner * wsstride;
    if (escale) alpha *= escale[owner];
  }
  const int kblocks = K >> 5;
  const int kb0 = blockIdx.z * kps, kb1 = min(kb0 + kps, kblocks);

  const int line = wm_line(lane), half = wm_half(lane);
  const int mw = m0 + (wave >> 2) * 64, nw = n0 + (wave & 3) * WN;
  // A tile is filled from the front, so a wave whose first slot is empty
  // has no row to contract: it returns before it unpacks a weight, and the
  // rows of its slots stay as they were. A dispatch of a small pass leaves
  // most tiles with under 64 pairs, and half a block's waves go this way.
  if (G && slots && slots[mw] == empty) return;
  // Nor has a wave whose rows are all past the last.
  if (nw >= N) return;

  wm_v8f acc[MT][NT];
  for (int i = 0; i < MT; ++i)
    for (int j = 0; j < NT; ++j)
      for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

  // A lane past the last token or the last weight row reads the last one's
  // operand: what it accumulates is never stored (the epilogue masks it),
  // and a load a lane might skip is a load the wave waits for apart from
  // the step's others.
  const unsigned short* xr[MT];
  int nr[NT];
  for (int i = 0; i < MT; ++i) xr[i] = x + (long long)min(mw + i * 16 + line, M - 1) * K;
  for (int j = 0; j < NT; ++j) nr[j] = min(nw + j * 16 + line, N - 1);
  if (FMT == 5) {
    // Records (weights.h): a wave's load of a tile's k-block is 512
    // contiguous bytes, and a lane's sixteen of them are its operand at
    // both of the block's steps, under one scale.
    long long tl[NT];
    for (int j = 0; j < NT; ++j) tl[j] = (long long)min((nw >> 4) + j, (N - 1) >> 4) * (K >> 5);
    for (int kb = kb0; kb < kb1; ++kb) {
      const int k = kb * 32 + half * 8;
      wm_v8h a[MT], b[NT];
      wm_v8i8 q[NT][2];
      unsigned d[NT];
      for (int i = 0; i < MT; ++i) a[i] = wm_load_h8(xr[i] + k);
      for (int j = 0; j < NT; ++j) {
        const long long rec = tl[j] + kb;
        __builtin_memcpy(q[j], w + rec * 512 + line * 32 + half * 16, 16);
        d[j] = ws[rec * 16 + line];
      }
      for (int j = 0; j < NT; ++j) b[j] = wm_scale_i8_cvt(q[j][0], d[j]);
      for (int i = 0; i < MT; ++i)
        for (int j = 0; j < NT; ++j) acc[i][j] = wm_mma(a[i], b[j], acc[i][j]);
      for (int i = 0; i < MT; ++i) a[i] = wm_load_h8(xr[i] + k + 16);
      for (int j = 0; j < NT; ++j) b[j] = wm_scale_i8_cvt(q[j][1], d[j]);
      for (int i = 0; i < MT; ++i)
        for (int j = 0; j < NT; ++j) acc[i][j] = wm_mma(a[i], b[j], acc[i][j]);
    }
  }
  for (int k16 = kb0 * 32; FMT != 5 && k16 < kb1 * 32; k16 += 16) {
    const int k = k16 + half * 8;
    // Unrolled by name: left to itself the compiler keeps the loop over a
    // wave's four weight operands as a loop, and the operands in scratch
    // memory (a 32-slot tile's gate and up, 64 rows a wave: 10.1 s of a
    // prefill of 8,192 where unrolled it is 2.7).
    wm_v8h a[MT], b[NT];
#pragma unroll
    for (int i = 0; i < MT; ++i) a[i] = wm_load_h8(xr[i] + k);
#pragma unroll
    for (int j = 0; j < NT; ++j) b[j] = hg_weights<FMT>(w, ws, nr[j], k, K, wscale, partner);
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) acc[i][j] = wm_mma(a[i], b[j], acc[i][j]);
  }

  // A lane holds eight tokens of one output column.
  const bool split = gridDim.z > 1;
  for (int j = 0; j < NT; ++j) {
    const int n = nw + j * 16 + line;
    if (n >= N) continue;
    for (int i = 0; i < MT; ++i) {
      for (int e = 0; e < 8; ++e) {
        const int m = mw + i * 16 + half * 8 + e;
        if (m >= M) continue;
        const float v = acc[i][j][e] * alpha;
        if (split) {
          part[((long long)blockIdx.z * M + m) * N + n] = v;
        } else {
          float* at = out + (long long)m * ldo + n;
          *at = accumulate ? *at + v : v;
        }
      }
    }
  }
}

#define HG_ENTRY(NAME, FMT, WN)                                                              \
  extern "C" __global__ void NAME(                                                           \
      const unsigned char* __restrict__ w, const unsigned short* __restrict__ ws,            \
      const unsigned short* __restrict__ x, float* __restrict__ out,                         \
      float* __restrict__ part, int M, int N, int K, int ldo, int accumulate, float alpha,   \
      float wscale, int kps) {                                                               \
    hg_gemm<FMT, WN, false>(w, ws, x, out, part, M, N, K, ldo, accumulate, alpha, wscale,    \
                            kps);                                                            \
  }

#define HG_ENTRY_G(NAME, FMT, WN)                                                            \
  extern "C" __global__ void NAME(                                                           \
      const unsigned char* __restrict__ w, const unsigned short* __restrict__ ws,            \
      const unsigned short* __restrict__ x, float* __restrict__ out,                         \
      const int* __restrict__ owners, const float* __restrict__ escale, long long wstride,   \
      long long wsstride, int M, int N, int K, float alpha, float wscale,                    \
      const int* __restrict__ slots, int empty) {                                            \
    if (blockDim.x == 256) {                                                                 \
      hg_gemm<FMT, WN, true>(w, ws, x, out, out, M, N, K, N, 0, alpha, wscale, K >> 5,       \
                             owners, escale, wstride, wsstride, slots, empty);               \
    } else {                                                                                 \
      hg_gemm<FMT, WN, true, 32>(w, ws, x, out, out, M, N, K, N, 0, alpha, wscale, K >> 5,   \
                                 owners, escale, wstride, wsstride, slots, empty);           \
    }                                                                                        \
  }

HG_ENTRY(hg_q8_256, 0, 64)
HG_ENTRY(hg_q8_128, 0, 32)
HG_ENTRY(hg_bf16_256, 1, 64)
HG_ENTRY(hg_bf16_128, 1, 32)
HG_ENTRY(hg_nv_256, 2, 64)
HG_ENTRY(hg_nv_128, 2, 32)
HG_ENTRY(hg_q8r_256, 5, 64)
HG_ENTRY(hg_q8r_128, 5, 32)
HG_ENTRY_G(hg_q8_g256, 0, 64)
HG_ENTRY_G(hg_q8_g128, 0, 32)
HG_ENTRY_G(hg_bf16_g256, 1, 64)
HG_ENTRY_G(hg_bf16_g128, 1, 32)
HG_ENTRY_G(hg_nv_g256, 2, 64)
HG_ENTRY_G(hg_nv_g128, 2, 32)
HG_ENTRY_G(hg_iq2s_g256, 3, 64)
HG_ENTRY_G(hg_iq2s_g128, 3, 32)
HG_ENTRY_G(hg_q2_g256, 4, 64)
HG_ENTRY_G(hg_q2_g128, 4, 32)
