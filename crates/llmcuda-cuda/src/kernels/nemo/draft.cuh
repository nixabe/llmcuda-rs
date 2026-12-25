// What the MTP block needs beside the layers' own kernels: its two inputs as
// streams, for `nemo_step` to norm each, and how sure its head is of its
// choice.

// Streams `h` `[rows][3][n]` of token embeddings and of the trunk's rows
// before them: row r has `x[r]`, then row r of `first` `[k][n]` and `rest`
// `[rows - k][n]` end to end, then zeros.
extern "C" __global__ void nemo_pair(const float* __restrict__ x, const float* __restrict__ first,
                                     const float* __restrict__ rest, float* __restrict__ h,
                                     long long k, long long rows, int n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n) return;
    const long long r = i / n, e = i - r * n;
    h[(3 * r) * n + e] = x[i];
    h[(3 * r + 1) * n + e] = r < k ? first[i] : rest[i - k * n];
    h[(3 * r + 2) * n + e] = 0.0f;
}

struct NemoSure {
    float most;
    int at;
    float sum;
    int pad;
};

// Of each NEMO_SURE_PART logits of a row, the largest, the first place of
// it, and the sum of `exp(logit - largest)`: a row's softmax at its largest
// follows from its parts'. A block a part, a part a row's in turn.
#define NEMO_SURE_PART 2048
#define NEMO_NEG_INF __int_as_float(0xff800000)
extern "C" __global__ void __launch_bounds__(256) nemo_sure(
    const float* __restrict__ x, NemoSure* __restrict__ out, int n) {
    __shared__ float value[8];
    __shared__ int place[8];
    const int parts = (n + NEMO_SURE_PART - 1) / NEMO_SURE_PART;
    const int row = blockIdx.x / parts, from = (blockIdx.x - row * parts) * NEMO_SURE_PART;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* in = x + (long long)row * n + from;
    const int len = n - from < NEMO_SURE_PART ? n - from : NEMO_SURE_PART;
    float v[8], most = NEMO_NEG_INF;
    int at = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = threadIdx.x + i * 256;
        v[i] = e < len ? in[e] : NEMO_NEG_INF;
        if (v[i] > most) { most = v[i]; at = e; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffff, most, o);
        const int there = __shfl_xor_sync(0xffffffff, at, o);
        if (other > most || (other == most && there < at)) { most = other; at = there; }
    }
    if (lane == 0) { value[warp] = most; place[warp] = at; }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (value[w] > most || (value[w] == most && place[w] < at)) { most = value[w]; at = place[w]; }
    }
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += expf(v[i] - most);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    if (lane == 0) value[warp] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += value[w];
        out[blockIdx.x].most = most;
        out[blockIdx.x].at = from + at;
        out[blockIdx.x].sum = total;
    }
}
