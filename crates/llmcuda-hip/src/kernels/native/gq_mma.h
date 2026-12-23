// `ncols` columns of `K` fp32 values, one every `ldx`, rounded to binary16
// into `h`, a column every `K`. A thread eight values; `K` a multiple of 8.
extern "C" __global__ void gq_to_half(const float* __restrict__ x, long long ldx, int K,
                                      long long ncols, _Float16* __restrict__ h) {
  typedef float f8 __attribute__((ext_vector_type(8)));
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const int per = K / 8;
  const long long c = i / per;
  if (c >= ncols) return;
  const int k = (int)(i % per) * 8;
  f8 f;
  __builtin_memcpy(&f, x + c * ldx + k, 32);
  const wm_v8h v = __builtin_convertvector(f, wm_v8h);
  __builtin_memcpy(h + c * K + k, &v, 16);
}

// Eight fp32 activations as binary16: gq_to_half's rounding.
__device__ __forceinline__ wm_v8h gq_act8(const float* __restrict__ x) {
  typedef float f8 __attribute__((ext_vector_type(8)));
  f8 f;
  __builtin_memcpy(&f, x, 32);
  return __builtin_convertvector(f, wm_v8h);
}

// dst[m][n] (+)= sum_k x[m][k] w[n][k] for M tokens and N rows of K.
//
// Decoding the weights is what a low-bit product costs, so a block decodes
// each of its rows once for all of its tokens. Its waves are GQ_MMA_TW
// token tiles by GQ_MMA_RW row tiles; of every GQ_MMA_TW steps of sixteen
// `k`, the waves of a row tile decode one each into shared memory, and
// then each contracts all of them with its own tokens. There are two
// buffers, so that a barrier a turn is enough: what a turn writes was last
// read in the turn before the last barrier. A wave with no tokens of its
// own decodes its share and contracts nothing.
//
// Each output's sum runs over `k` in order whatever the block's shape, so
// its bits do not depend on it.
//
// `x` is binary16, or with `F32X` the fp32 values themselves, rounded here
// as gq_to_half rounds them: for a matrix of one block of rows, whose
// input no wave would convert twice, and a pass to convert it first is a
// pass more. An instance each: the conversions and the test, in the loop of
// the binary16 one, are registers it wants for its operands.
template <int T, bool F32X>
__device__ __forceinline__ void gq_mma_dense(const uint8_t* __restrict__ w, long long row_bytes,
                                             const void* __restrict__ x, long long ldx,
                                             float* __restrict__ dst, long long ldd, int M,
                                             int N, int K, int add) {
  constexpr int MT = GQ_MMA_TOKENS / 16, NT = GQ_MMA_NT, TW = GQ_MMA_TW, RW = GQ_MMA_RW;
  __shared__ wm_v8h dec[2][TW][RW][NT][32];
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int tw = wave % TW, rw = wave / TW;
  const int line = wm_line(lane), half_ = wm_half(lane);
  const int m0 = (blockIdx.y * TW + tw) * GQ_MMA_TOKENS;
  const int n0 = (blockIdx.x * RW + rw) * 16 * NT;
  const bool live = m0 < M && n0 < N;
  const char* xr[MT];
  const int es = F32X ? 4 : 2;
  for (int i = 0; i < MT; ++i)
    xr[i] = static_cast<const char*>(x) + (long long)min(m0 + i * 16 + line, M - 1) * ldx * es;
  // What this lane decodes: thirty-two `k` of a row, of the row tile's
  // 16 * NT rows by TW / 2 such chunks a turn, one each.
  static_assert(TW * 32 == 16 * NT * (TW / 2), "a lane a chunk of a row");
  const int unit = tw * 32 + lane, chunk = unit / (16 * NT), row_tile = unit / 16 % NT;
  const int row = n0 + unit % (16 * NT);
  const uint8_t* wd = w + (long long)min(row, N - 1) * row_bytes;
  wm_v8f acc[MT][NT];
  for (int i = 0; i < MT; ++i)
    for (int j = 0; j < NT; ++j)
      for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;
  // The codes of the next turn are loaded before this turn's contraction
  // and unpacked after it.
  gq_codes32<T> codes;
  const bool decodes = row < N;
  auto unpack = [&](int to) {
    wm_v8h v[4];
    codes.unpack(v);
#pragma unroll
    for (int l = 0; l < 4; ++l)
      dec[to][2 * chunk + l / 2][rw][row_tile][(l & 1) * 16 + (row & 15)] = v[l];
  };
  if (decodes && chunk * 32 < K) {
    codes.load(wd, chunk * 32);
    unpack(0);
  }
  __syncthreads();
  int turn = 0;
  for (int k0 = 0; k0 < K; k0 += 16 * TW, turn ^= 1) {
    const int kd = k0 + 16 * TW + chunk * 32;
    const bool more = decodes && kd < K;
    if (more) codes.load(wd, kd);
    if (live) {
#pragma unroll
      for (int s = 0; s < TW; ++s) {
        const int k = k0 + s * 16 + half_ * 8;
        if (k0 + s * 16 >= K) break;
        wm_v8h a[MT];
        for (int i = 0; i < MT; ++i)
          a[i] = F32X ? gq_act8(reinterpret_cast<const float*>(xr[i] + k * 4))
                      : wm_load_h8(xr[i] + k * 2);
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          const wm_v8h b = dec[turn][s][rw][j][lane];
#pragma unroll
          for (int i = 0; i < MT; ++i) acc[i][j] = wm_mma(a[i], b, acc[i][j]);
        }
      }
    }
    if (more) unpack(turn ^ 1);
    __syncthreads();
  }
  if (!live) return;
  for (int j = 0; j < NT; ++j) {
    const int n = n0 + j * 16 + line;
    if (n >= N) continue;
    for (int i = 0; i < MT; ++i)
      for (int e = 0; e < 8; ++e) {
        const int m = m0 + i * 16 + half_ * 8 + e;
        if (m >= M) continue;
        float* at = dst + (long long)m * ldd + n;
        *at = add ? *at + acc[i][j][e] : acc[i][j][e];
      }
  }
}

// One chunk of one expert: up to GQ_MMA_CHUNK pairs, sixteen an operand, by
// a block's rows. Pair p's activations are row `p / per_token` of `x`;
// `dst[p][row]`.
//
// A wave decodes its weight rows once a step of sixteen `k` and contracts
// them with each sixteen of the chunk's pairs in turn, so a chunk of 64
// pairs decodes a row a quarter as often a pair as four chunks of sixteen
// did, and decoding is most of what the low-bit formats cost here. A
// chunk's last sixteen may be short and its later sixteens absent: `mt`
// operands are live. With `GATE_UP` a wave holds 16 rows of each of the
// two stacks and a block 64 rows; without, 32 rows and 128: eight
// accumulators either way.
//
// `x` is binary16, as every activation here. With `GATE_UP` so is `dst`:
// the activations are read by the down product alone, which would round
// them to binary16 itself.
template <int T, int GATE_UP>
__device__ __forceinline__ void gq_mma_moe(const uint8_t* __restrict__ vx,
                                           const uint8_t* __restrict__ vx2, long long expert_bytes,
                                           long long row_bytes, const _Float16* __restrict__ x,
                                           long long ldx, int per_token,
                                           const int* __restrict__ chunks,
                                           const int* __restrict__ nchunks,
                                           const int* __restrict__ sorted,
                                           void* __restrict__ vdst, int N, int K) {
  constexpr int MT = GQ_MMA_CHUNK / 16, NT = GATE_UP ? 1 : 2;
  const int c = blockIdx.y;
  if (c >= nchunks[0]) return;
  const int e = chunks[3 * c], first = chunks[3 * c + 1], n = chunks[3 * c + 2];
  const int mt = (n + 15) >> 4;
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int line = wm_line(lane), half_ = wm_half(lane);
  const int n0 = (blockIdx.x * 4 + wave) * 16 * NT;
  if (n0 >= N) return;
  const _Float16* xr[MT];
  for (int i = 0; i < MT; ++i) {
    const int pair = sorted[first + min(i * 16 + line, n - 1)];
    xr[i] = x + (long long)(pair / per_token) * ldx;
  }
  const uint8_t* wr[NT];
  const uint8_t* wr2[NT];
  for (int j = 0; j < NT; ++j) {
    const long long off = (long long)e * expert_bytes + (long long)min(n0 + j * 16 + line, N - 1) * row_bytes;
    wr[j] = vx + off;
    wr2[j] = GATE_UP ? vx2 + off : vx + off;
  }
  wm_v8f acc[MT][NT], acc2[MT][NT];
  for (int i = 0; i < MT; ++i)
    for (int j = 0; j < NT; ++j)
      for (int q = 0; q < 8; ++q) acc[i][j][q] = acc2[i][j][q] = 0.0f;
  for (int k16 = 0; k16 < K; k16 += 16) {
    const int k = k16 + half_ * 8;
    wm_v8h b[NT], b2[NT];
    for (int j = 0; j < NT; ++j) {
      b[j] = gq_weights8<T>(wr[j], k);
      if (GATE_UP) b2[j] = gq_weights8<T>(wr2[j], k);
    }
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if (i >= mt) break;
      const wm_v8h a = wm_load_h8(xr[i] + k);
      for (int j = 0; j < NT; ++j) {
        acc[i][j] = wm_mma(a, b[j], acc[i][j]);
        if (GATE_UP) acc2[i][j] = wm_mma(a, b2[j], acc2[i][j]);
      }
    }
  }
  // A lane holds eight pairs of one row: pairs i * 16 + half * 8 + q of
  // the chunk.
  for (int j = 0; j < NT; ++j) {
    const int row = n0 + j * 16 + line;
    if (row >= N) continue;
    for (int i = 0; i < mt; ++i)
      for (int q = 0; q < 8; ++q) {
        const int at = i * 16 + half_ * 8 + q;
        if (at >= n) continue;
        const long long o = (long long)sorted[first + at] * N + row;
        if (GATE_UP) {
          // Rounded from the fp32 product as stored: cast where it is
          // computed, the compiler rounds some products another way, and
          // the mixture is no longer the one the fp32 buffer gave.
          volatile float act = gq_silu(acc[i][j][q]) * acc2[i][j][q];
          static_cast<_Float16*>(vdst)[o] = (_Float16)act;
        } else {
          static_cast<float*>(vdst)[o] = acc[i][j][q];
        }
      }
  }
}

#define GQ_MMA(T)                                                                               \
  extern "C" __global__ void gq_mma_dense_##T(                                                  \
      const uint8_t* __restrict__ w, long long row_bytes, const void* __restrict__ x,           \
      long long ldx, float* __restrict__ dst, long long ldd, int M, int N, int K, int add) {    \
    gq_mma_dense<T, false>(w, row_bytes, x, ldx, dst, ldd, M, N, K, add);                       \
  }                                                                                             \
  extern "C" __global__ void gq_mma_dense_f32_##T(                                              \
      const uint8_t* __restrict__ w, long long row_bytes, const void* __restrict__ x,           \
      long long ldx, float* __restrict__ dst, long long ldd, int M, int N, int K, int add) {    \
    gq_mma_dense<T, true>(w, row_bytes, x, ldx, dst, ldd, M, N, K, add);                        \
  }

#define GQ_MMA_MOE(T)                                                                           \
  extern "C" __global__ void gq_mma_gate_up_##T(                                                \
      const uint8_t* __restrict__ vx, const uint8_t* __restrict__ vx2, long long expert_bytes,  \
      long long row_bytes, const _Float16* __restrict__ x, long long ldx, int per_token,           \
      const int* __restrict__ chunks, const int* __restrict__ nchunks,                          \
      const int* __restrict__ sorted, void* __restrict__ dst, int N, int K) {                  \
    gq_mma_moe<T, 1>(vx, vx2, expert_bytes, row_bytes, x, ldx, per_token, chunks, nchunks,      \
                     sorted, dst, N, K);                                                        \
  }                                                                                             \
  extern "C" __global__ void gq_mma_down_##T(                                                   \
      const uint8_t* __restrict__ vx, const uint8_t* __restrict__ vx2, long long expert_bytes,  \
      long long row_bytes, const _Float16* __restrict__ x, long long ldx, int per_token,           \
      const int* __restrict__ chunks, const int* __restrict__ nchunks,                          \
      const int* __restrict__ sorted, void* __restrict__ dst, int N, int K) {                  \
    gq_mma_moe<T, 0>(vx, vx2, expert_bytes, row_bytes, x, ldx, per_token, chunks, nchunks,      \
                     sorted, dst, N, K);                                                        \
  }
