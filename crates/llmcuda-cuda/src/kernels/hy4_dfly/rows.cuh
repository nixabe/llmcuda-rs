// What a draft pass does between its matrix products, a row of the block a
// block of threads: the block's input, and a sublayer's output added to the
// residual with the next one's input normed from it.

#define DF_THREADS 1024
#define DF_WARPS (DF_THREADS / 32)
// Channels a thread may hold: a hidden state of up to 4,096.
#define DF_HELD 4

// The sum of `v` over the block's threads, on every one of them.
__device__ __forceinline__ float df_block_sum(float v, float* shared) {
    v = hy_warp_sum(v);
    const int lane = threadIdx.x & 31;
    if (lane == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    v = hy_warp_sum(lane < DF_WARPS ? shared[lane] : 0.0f);
    __syncthreads();
    return v;
}

// A row's channels, each thread's own.
struct DfRow {
    float v[DF_HELD];
    int n;

    __device__ __forceinline__ explicit DfRow(int channels) : n(channels) {}
    __device__ __forceinline__ int at(int k) const { return threadIdx.x + k * DF_THREADS; }
    // The channels times `w`, over their root mean square.
    __device__ __forceinline__ void norm(const float* __restrict__ w, float eps, float* shared) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < DF_HELD; ++k)
            if (at(k) < n) sum += v[k] * v[k];
        const float unit = 1.0f / sqrtf(df_block_sum(sum, shared) / n + eps);
#pragma unroll
        for (int k = 0; k < DF_HELD; ++k)
            if (at(k) < n) v[k] *= unit * w[at(k)];
    }
    __device__ __forceinline__ void read(const float* __restrict__ from) {
#pragma unroll
        for (int k = 0; k < DF_HELD; ++k)
            if (at(k) < n) v[k] = from[at(k)];
    }
    __device__ __forceinline__ void write(float* __restrict__ to) const {
#pragma unroll
        for (int k = 0; k < DF_HELD; ++k)
            if (at(k) < n) to[at(k)] = v[k];
    }
    // Token `token`'s row of a table of raw Q8_0 blocks: 34 bytes for 32
    // channels, a binary16 scale and their codes.
    __device__ __forceinline__ void embed(const unsigned char* __restrict__ table, int token) {
        const unsigned char* row = table + (long long)token * (n / 32 * 34);
#pragma unroll
        for (int k = 0; k < DF_HELD; ++k) {
            if (at(k) >= n) continue;
            const unsigned char* b = row + at(k) / 32 * 34;
            float d;
            const unsigned short h = *(const unsigned short*)b;
            asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(h));
            v[k] = (float)(signed char)b[2 + (at(k) & 31)] * d;
        }
    }
};

// The block's embeddings `x`, `[rows][n]`: the token `last`, then `mask`; and
// `joined`, `[2][n]`: the last token's, normed, and the target's hidden
// state, normed.
//
// grid: (rows + 1,). block: 1024 threads.
extern "C" __global__ void dfly_open(
    const unsigned char* __restrict__ table, const float* __restrict__ hidden,
    const float* __restrict__ embed_norm, const float* __restrict__ hidden_norm,
    float* __restrict__ x, float* __restrict__ joined, int last, int mask, int n, float eps
) {
    __shared__ float shared[DF_WARPS];
    const int row = blockIdx.x, rows = gridDim.x - 1;
    DfRow v(n);
    if (row == rows) {
        v.read(hidden);
        v.norm(hidden_norm, eps, shared);
        v.write(joined + n);
        return;
    }
    v.embed(table, row == 0 ? last : mask);
    v.write(x + (long long)row * n);
    if (row == 0) {
        v.norm(embed_norm, eps, shared);
        v.write(joined);
    }
}

// What the target's state and the last token's embedding make, `fused`,
// added to the block's first rows through a gate each, `gates[fused rows]
// [n]`; and the first layer's normed input.
//
// grid: (rows,). block: 1024 threads.
extern "C" __global__ void dfly_fuse(
    float* __restrict__ x, const float* __restrict__ fused, const float* __restrict__ gates,
    const float* __restrict__ norm, float* __restrict__ normed, int gated, int n, float eps
) {
    __shared__ float shared[DF_WARPS];
    const long long at = (long long)blockIdx.x * n;
    DfRow v(n);
    v.read(x + at);
    if ((int)blockIdx.x < gated) {
#pragma unroll
        for (int k = 0; k < DF_HELD; ++k)
            if (v.at(k) < n) v.v[k] += fused[v.at(k)] * gates[at + v.at(k)];
        v.write(x + at);
    }
    v.norm(norm, eps, shared);
    v.write(normed + at);
}

// A sublayer's output `y` added to the residual `x`, normed by `post` first
// where there is one; and the next sublayer's input, `normed`.
//
// grid: (rows,). block: 1024 threads.
extern "C" __global__ void dfly_add(
    float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ post,
    const float* __restrict__ norm, float* __restrict__ normed, int n, float eps
) {
    __shared__ float shared[DF_WARPS];
    const long long at = (long long)blockIdx.x * n;
    DfRow v(n);
    v.read(y + at);
    if (post) v.norm(post, eps, shared);
#pragma unroll
    for (int k = 0; k < DF_HELD; ++k)
        if (v.at(k) < n) v.v[k] += x[at + v.at(k)];
    v.write(x + at);
    v.norm(norm, eps, shared);
    v.write(normed + at);
}
