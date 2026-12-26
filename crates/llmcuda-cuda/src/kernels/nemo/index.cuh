// The attention's indexer: a key a position, and for each query the
// `budget` positions that answer it best. CPU references:
// `llmcuda_kernels::nemochonk::{layer_norm, indexer_score,
// sparse_selection}`. The pick itself is `select.cuh`'s.
#define NI_DIM 128
#define NI_HEADS 4

// (x - mean) / sqrt(var + eps) * w + b of a block's row `x`, into binary16
// and/or fp32.
__device__ __forceinline__ void ni_layer_norm(const float* __restrict__ x,
                                              const float* __restrict__ w,
                                              const float* __restrict__ b,
                                              unsigned short* __restrict__ o16,
                                              float* __restrict__ o32, int n, float eps,
                                              float* scratch) {
    float v[NEMO_PER];
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        const int e = threadIdx.x + i * NEMO_THREADS;
        v[i] = e < n ? x[e] : 0.0f;
        s += v[i];
    }
    const float mean = nemo_block_sum(s, scratch) / (float)n;
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        v[i] -= mean;
        if (threadIdx.x + i * NEMO_THREADS < n) sq += v[i] * v[i];
    }
    __syncthreads();
    const float scale = rsqrtf(nemo_block_sum(sq, scratch) / (float)n + eps);
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        const int e = threadIdx.x + i * NEMO_THREADS;
        if (e >= n) continue;
        const float y = v[i] * scale * w[e] + b[e];
        if (o16) o16[e] = muse_f2h(y);
        if (o32) o32[e] = y;
    }
}
extern "C" __global__ void __launch_bounds__(NEMO_THREADS) nemo_layer_norm(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    unsigned short* __restrict__ o16, float* __restrict__ o32, int n, float eps) {
    __shared__ float scratch[NEMO_WARPS];
    const long long at = (long long)blockIdx.x * n;
    ni_layer_norm(x + at, w, b, o16 ? o16 + at : o16, o32 ? o32 + at : o32, n, eps, scratch);
}
// The index key of each row of a narrow pass at the end of its own cache.
extern "C" __global__ void __launch_bounds__(NEMO_THREADS) nemo_index_each(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    char* __restrict__ mem, NemoRows of, float eps) {
    __shared__ float scratch[NEMO_WARPS];
    const int row = blockIdx.x;
    unsigned short* to =
        (unsigned short*)(mem + nemo_of(of.index, row)) +
        (long long)(nemo_of(of.seen, row) - 1) * NI_DIM;
    ni_layer_norm(x + row * NI_DIM, w, b, to, 0, NI_DIM, eps, scratch);
}

// `y = half(x)`: rows into a cache, or a contraction's operand.
extern "C" __global__ void nemo_put16(const float* __restrict__ x, unsigned short* __restrict__ y,
                                      long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = muse_f2h(x[i]);
}

// scores[r][j] = sum_h max(q[r][h] . keys[j], 0) * w[r][h] * scale for the
// rows `r` of a narrow pass and the positions `j < of.seen[r]` of its own
// `[..][NI_DIM]` binary16 keys: none for a row that reads every position.
// `q` is `[rows][NI_HEADS][NI_DIM]`, a row of scores `stride` long.
// A thread a key. grid: (ceil(stride / 256), rows).
extern "C" __global__ void __launch_bounds__(256) nemo_score(
    const float* __restrict__ q, const float* __restrict__ w, const char* __restrict__ mem,
    NemoRows of, float* __restrict__ scores, int stride, float scale) {
    __shared__ __align__(16) float qs[NI_HEADS * NI_DIM];
    const int row = blockIdx.y, tid = threadIdx.x;
    const long long j = (long long)blockIdx.x * 256 + tid;
    const float* qr = q + (long long)row * NI_HEADS * NI_DIM;
    if (tid < NI_HEADS * NI_DIM / 4) ((float4*)qs)[tid] = ((const float4*)qr)[tid];
    __syncthreads();
    if (j >= nemo_of(of.seen, row)) return;
    const unsigned short* __restrict__ keys =
        (const unsigned short*)(mem + nemo_of(of.index, row));
    float dot[NI_HEADS] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int d = 0; d < NI_DIM; d += 8) {
        const uint4 v = *(const uint4*)(keys + j * NI_DIM + d);
        const float k[8] = {muse_h2f((unsigned short)v.x), muse_h2f((unsigned short)(v.x >> 16)),
                            muse_h2f((unsigned short)v.y), muse_h2f((unsigned short)(v.y >> 16)),
                            muse_h2f((unsigned short)v.z), muse_h2f((unsigned short)(v.z >> 16)),
                            muse_h2f((unsigned short)v.w), muse_h2f((unsigned short)(v.w >> 16))};
#pragma unroll
        for (int h = 0; h < NI_HEADS; ++h) {
            const float4 a = *(const float4*)(qs + h * NI_DIM + d);
            const float4 b = *(const float4*)(qs + h * NI_DIM + d + 4);
            dot[h] += a.x * k[0] + a.y * k[1] + a.z * k[2] + a.w * k[3] + b.x * k[4] + b.y * k[5] +
                      b.z * k[6] + b.w * k[7];
        }
    }
    const float* wr = w + (long long)row * NI_HEADS;
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < NI_HEADS; ++h) s += fmaxf(dot[h], 0.0f) * (wr[h] * scale);
    scores[(long long)row * stride + j] = s;
}

// The same for a wide pass, on the tensor cores: `q` in binary16, and every
// key up to `stride` scored for every row, those past a row's own to be
// left unread. A block takes 128 keys against 32 rows, sixteen warps of 32
// keys by 8 rows, and the rows' blocks of the same keys run together, so
// the keys are read from memory once a tile and not once a row.
//
// `na_mma`'s fragments: a lane has keys g and g + 8 against two heads of a
// row, and its neighbour the row's other two.
// grid: (ceil(rows / 32), ceil(stride / 128)).
#define NW_KEYS 128
#define NW_ROWS 32
#define NW_THREADS 512
#define NW_PART 32                      // dimensions staged at a time
#define NW_STRIDE (NW_PART / 2 + 4)     // words of a staged row
extern "C" __global__ void __launch_bounds__(NW_THREADS) nemo_score_wide(
    const unsigned short* __restrict__ q, const float* __restrict__ w,
    const unsigned short* __restrict__ keys, float* __restrict__ scores, int rows, int stride,
    float scale) {
    __shared__ __align__(16) unsigned ks[NW_KEYS * NW_STRIDE];
    __shared__ __align__(16) unsigned qs[NW_ROWS * NI_HEADS * NW_STRIDE];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tg = lane & 3;
    const long long key0 = (long long)blockIdx.y * NW_KEYS;
    const int row0 = blockIdx.x * NW_ROWS;
    // A thread stages eight halves of a key and of a query head.
    const int line = tid >> 2, quad = tid & 3;
    const bool has_key = key0 + line < stride, has_q = row0 + line / NI_HEADS < rows;
    const uint4* kp = (const uint4*)(keys + (key0 + line) * NI_DIM) + quad;
    const uint4* qp = (const uint4*)(q + ((long long)row0 * NI_HEADS + line) * NI_DIM) + quad;
    uint4 kr, qr;
    auto load = [&](int part) {
        kr = has_key ? kp[part * NW_PART / 8] : make_uint4(0u, 0u, 0u, 0u);
        qr = has_q ? qp[part * NW_PART / 8] : make_uint4(0u, 0u, 0u, 0u);
    };
    // The warp's 32 keys by 8 rows: two by four of the instruction's.
    const int wk = (warp >> 2) * 32, wq = (warp & 3) * 32;
    float d[2][4][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) d[a][b][0] = d[a][b][1] = d[a][b][2] = d[a][b][3] = 0.0f;
    load(0);
#pragma unroll
    for (int part = 0; part < NI_DIM / NW_PART; ++part) {
        __syncthreads();
        *(uint4*)(ks + line * NW_STRIDE + 4 * quad) = kr;
        *(uint4*)(qs + line * NW_STRIDE + 4 * quad) = qr;
        __syncthreads();
        if (part + 1 < NI_DIM / NW_PART) load(part + 1);
#pragma unroll
        for (int i = 0; i < NW_PART / 8; ++i) {
            unsigned a0[2], a1[2];
#pragma unroll
            for (int a = 0; a < 2; ++a) {
                const unsigned* k = ks + (wk + 16 * a + g) * NW_STRIDE + 4 * i + tg;
                a0[a] = k[0];
                a1[a] = k[8 * NW_STRIDE];
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const unsigned b0 = qs[(wq + 8 * b + g) * NW_STRIDE + 4 * i + tg];
#pragma unroll
                for (int a = 0; a < 2; ++a) na_mma(d[a][b], a0[a], a1[a], b0);
            }
        }
    }
    const int h = 2 * (tg & 1), side = tg >> 1;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int row = row0 + (wq + 8 * b) / NI_HEADS + side;
        const bool in = row < rows;
        const float* wr = w + (long long)row * NI_HEADS + h;
        const float w0 = in ? wr[0] * scale : 0.0f, w1 = in ? wr[1] * scale : 0.0f;
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const float* e = d[a][b];
            const float lo = fmaxf(e[0], 0.0f) * w0 + fmaxf(e[1], 0.0f) * w1;
            const float hi = fmaxf(e[2], 0.0f) * w0 + fmaxf(e[3], 0.0f) * w1;
            // The two lanes of a row split its two keys between them.
            const float mine = (tg & 1) ? hi : lo, theirs = (tg & 1) ? lo : hi;
            const float s = mine + __shfl_xor_sync(0xffffffff, theirs, 1);
            const long long key = key0 + wk + 16 * a + g + 8 * (tg & 1);
            if (in && key < stride) scores[(long long)row * stride + key] = s;
        }
    }
}
