// The attention's indexer: a key a position, and for each query the
// `budget` positions that answer it best. CPU references:
// `llmcuda_kernels::nemochonk::{layer_norm, indexer_score,
// sparse_selection}`.
#define NI_DIM 128
#define NI_HEADS 4

// (x - mean) / sqrt(var + eps) * w + b a row, into binary16 and/or fp32.
extern "C" __global__ void __launch_bounds__(NEMO_THREADS) nemo_layer_norm(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    unsigned short* __restrict__ o16, float* __restrict__ o32, int n, float eps) {
    __shared__ float scratch[NEMO_WARPS];
    const long long base = (long long)blockIdx.x * n;
    float v[NEMO_PER];
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        const int e = threadIdx.x + i * NEMO_THREADS;
        v[i] = e < n ? x[base + e] : 0.0f;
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
        if (o16) o16[base + e] = muse_f2h(y);
        if (o32) o32[base + e] = y;
    }
}

// `y = half(x)`: rows into a cache, or a contraction's operand.
extern "C" __global__ void nemo_put16(const float* __restrict__ x, unsigned short* __restrict__ y,
                                      long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = muse_f2h(x[i]);
}

// scores[r][j] = sum_h max(q[r][h] . keys[j], 0) * w[r][h] * scale for the
// positions `j < visible + r` row `r` may read. `q` is `[rows][NI_HEADS]
// [NI_DIM]`, `keys` `[..][NI_DIM]` binary16, a row of scores `stride` long.
// A thread a key. grid: (ceil((visible + rows - 1) / 256), rows).
extern "C" __global__ void __launch_bounds__(256) nemo_score(
    const float* __restrict__ q, const float* __restrict__ w,
    const unsigned short* __restrict__ keys, float* __restrict__ scores, int visible, int stride,
    float scale) {
    __shared__ __align__(16) float qs[NI_HEADS * NI_DIM];
    const int row = blockIdx.y, tid = threadIdx.x;
    const long long j = (long long)blockIdx.x * 256 + tid;
    const float* qr = q + (long long)row * NI_HEADS * NI_DIM;
    if (tid < NI_HEADS * NI_DIM / 4) ((float4*)qs)[tid] = ((const float4*)qr)[tid];
    __syncthreads();
    if (j >= visible + row) return;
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

// A score as an unsigned integer in the same order. Adding zero makes one
// zero of the two.
__device__ __forceinline__ unsigned ni_key(float x) {
    const unsigned u = __float_as_uint(x + 0.0f);
    return (u >> 31) ? ~u : u | 0x80000000u;
}

// The positions of the `budget` largest of row `r`'s first `visible + r`
// scores, ascending, the earlier among equals; every row has more than
// `budget`. A block a row.
//
// The least score kept is found exactly, a histogram of 1,024 bins at a
// time over the scores' integer order: first over the range they span, then
// over the one bin the budget runs out in, to a single value in at most
// four. One more read in order writes what reaches it.
#define NI_BINS 1024
extern "C" __global__ void __launch_bounds__(1024) nemo_select(
    const float* __restrict__ scores, int* __restrict__ sel, int visible, int stride, int budget) {
    __shared__ unsigned hist[NI_BINS];
    __shared__ unsigned red[2][32];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = visible + (int)blockIdx.x;
    const float* row = scores + (long long)blockIdx.x * stride;
    int* out = sel + (long long)blockIdx.x * budget;

    unsigned lo = 0xffffffffu, hi = 0u;
    for (int i = tid; i < n; i += 1024) {
        const unsigned k = ni_key(row[i]);
        lo = min(lo, k);
        hi = max(hi, k);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lo = min(lo, __shfl_xor_sync(0xffffffff, lo, o));
        hi = max(hi, __shfl_xor_sync(0xffffffff, hi, o));
    }
    if (lane == 0) { red[0][warp] = lo; red[1][warp] = hi; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 32; ++w) {
        lo = min(lo, red[0][w]);
        hi = max(hi, red[1][w]);
    }
    // The scores still in question are `lo .. lo + span`.
    unsigned span = hi - lo;
    int shift = max(0, 32 - __clz(span) - 10);
    unsigned need = (unsigned)budget, equal;
    for (;;) {
        hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < n; i += 1024) {
            const unsigned k = ni_key(row[i]);
            if (k >= lo && k - lo <= span) atomicAdd(&hist[(k - lo) >> shift], 1u);
        }
        __syncthreads();
        // The bin, from the top, in which the count reaches `need`: by the
        // warps' totals, then within the warp.
        unsigned c = hist[tid], run = c;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) run += __shfl_xor_sync(0xffffffff, run, o);
        if (lane == 0) red[0][warp] = run;
        __syncthreads();
        unsigned above = 0u;
#pragma unroll
        for (int w = 0; w < 32; ++w) above += w > warp ? red[0][w] : 0u;
        // Within the warp, the lanes above this one.
        unsigned up = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned t = __shfl_down_sync(0xffffffff, up, o);
            if (lane + o < 32) up += t;
        }
        above += up - c;
        const bool here = above < need && above + c >= need;
        __syncthreads();
        if (here) {
            red[0][0] = (unsigned)tid;
            red[0][1] = above;
            red[0][2] = c;
        }
        __syncthreads();
        lo += red[0][0] << shift;
        need -= red[0][1];
        equal = red[0][2];
        __syncthreads();
        if (shift == 0) break;
        span = (1u << shift) - 1u;
        shift = max(0, shift - 10);
    }
    // `lo` is the least score kept, `need` of the `equal` that have it are.
    unsigned done = 0u, ties = 0u;
    const unsigned below = (1u << lane) - 1u;
    for (int base = 0; base < n; base += 1024) {
        const int i = base + tid;
        const unsigned k = i < n ? ni_key(row[i]) : 0u;
        bool take = i < n && k >= lo;
        if (need < equal) {
            const unsigned m = __ballot_sync(0xffffffff, i < n && k == lo);
            if (lane == 0) red[1][warp] = (unsigned)__popc(m);
            __syncthreads();
            unsigned before = ties, total = 0u;
#pragma unroll
            for (int w = 0; w < 32; ++w) {
                before += w < warp ? red[1][w] : 0u;
                total += red[1][w];
            }
            if (k == lo) take = take && before + (unsigned)__popc(m & below) < need;
            ties += total;
            __syncthreads();
        }
        const unsigned m = __ballot_sync(0xffffffff, take);
        if (lane == 0) red[0][warp] = (unsigned)__popc(m);
        __syncthreads();
        unsigned at = done, total = 0u;
#pragma unroll
        for (int w = 0; w < 32; ++w) {
            at += w < warp ? red[0][w] : 0u;
            total += red[0][w];
        }
        if (take) out[at + (unsigned)__popc(m & below)] = i;
        done += total;
        __syncthreads();
    }
}
