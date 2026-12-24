// The kernels between the contractions: residual streams, norms, the
// activation and the router. CPU references: `llmcuda_kernels::nemochonk`.
//
// A row is one block of NEMO_THREADS threads. Every block reduction is a
// fixed tree, and nothing depends on how many rows a launch carries, so a
// row's bits are the same in a pass of one and of many.
#define NEMO_THREADS 1024
#define NEMO_WARPS (NEMO_THREADS / 32)
#define NEMO_PER 4  // values a thread keeps: rows up to 4,096 wide

__device__ __forceinline__ float nemo_block_sum(float v, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < NEMO_WARPS; ++w) total += scratch[w];
    return total;
}

struct NemoRead {
    float w[3];
    int pad;
    const float* norm;    // null for no read
    unsigned short* o16;  // either may be null
    float* o32;
};
struct NemoWrite {
    float mix[9];
    float w[3];
};

// The end of one block and the start of the next, over a row's three
// residual streams `h` `[rows][3][n]`:
//   h[s] = sum_t mix[s][t] h[t] + w[s] (u + u2)
// and then, for each of two readers, rms_norm(sum_s r[s] h[s], norm, eps)
// into binary16 and/or fp32. `u2` may be null; so may `u`, for no write.
extern "C" __global__ void __launch_bounds__(NEMO_THREADS) nemo_step(
    float* __restrict__ h, const float* __restrict__ u, const float* __restrict__ u2,
    const NemoWrite wr, const NemoRead r0, const NemoRead r1, int n, float eps) {
    __shared__ float scratch[NEMO_WARPS];
    const long long row = blockIdx.x, base = row * n;
    float* hr = h + 3 * base;
    float a[NEMO_PER], b[NEMO_PER];
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        const int e = threadIdx.x + i * NEMO_THREADS;
        a[i] = b[i] = 0.0f;
        if (e >= n) continue;
        float s[3] = {hr[e], hr[n + e], hr[2 * n + e]};
        if (u) {
            float o = u[base + e];
            if (u2) o += u2[base + e];
            const float t0 = s[0], t1 = s[1], t2 = s[2];
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                s[k] = wr.mix[3 * k] * t0 + wr.mix[3 * k + 1] * t1 + wr.mix[3 * k + 2] * t2 +
                       wr.w[k] * o;
                hr[k * n + e] = s[k];
            }
        }
        a[i] = r0.w[0] * s[0] + r0.w[1] * s[1] + r0.w[2] * s[2];
        b[i] = r1.w[0] * s[0] + r1.w[1] * s[1] + r1.w[2] * s[2];
        sa += a[i] * a[i];
        sb += b[i] * b[i];
    }
    if (r0.norm) {
        const float scale = rsqrtf(nemo_block_sum(sa, scratch) / (float)n + eps);
#pragma unroll
        for (int i = 0; i < NEMO_PER; ++i) {
            const int e = threadIdx.x + i * NEMO_THREADS;
            if (e >= n) continue;
            const float y = (a[i] * scale) * r0.norm[e];
            if (r0.o16) r0.o16[base + e] = muse_f2h(y);
            if (r0.o32) r0.o32[base + e] = y;
        }
    }
    if (r1.norm) {
        __syncthreads();
        const float scale = rsqrtf(nemo_block_sum(sb, scratch) / (float)n + eps);
#pragma unroll
        for (int i = 0; i < NEMO_PER; ++i) {
            const int e = threadIdx.x + i * NEMO_THREADS;
            if (e >= n) continue;
            const float y = (b[i] * scale) * r1.norm[e];
            if (r1.o16) r1.o16[base + e] = muse_f2h(y);
            if (r1.o32) r1.o32[base + e] = y;
        }
    }
}

// The three streams a row starts with: its embedding, three times.
extern "C" __global__ void nemo_fan_out(const float* __restrict__ x, float* __restrict__ h,
                                        long long rows, int n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n) return;
    const long long r = i / n, e = i - r * n;
    const float v = x[i];
    h[(3 * r) * n + e] = v;
    h[(3 * r + 1) * n + e] = v;
    h[(3 * r + 2) * n + e] = v;
}

// relu(16 tanh(x / 16))^2, into binary16, fp32 and/or the GEMV's planes.
// `count` is a multiple of 32 when the planes are asked for.
extern "C" __global__ void nemo_act(const float* __restrict__ x, unsigned short* __restrict__ o16,
                                    float* __restrict__ o32, MUSE_Q22_PARAMS, long long count) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v = tanhf(x[i] * 0.0625f) * 16.0f;
    v = v > 0.0f ? v * v : 0.0f;
    if (o16) o16[i] = muse_f2h(v);
    if (o32) o32[i] = v;
    MUSE_Q22_PUT(i, v);
}

// The router: `used` experts of `n` a row by sigmoid(logit) + bias (or
// logit + bias), best first, the lower index among equals; each weighed by
// its unbiased sigmoid over their sum, times `scale`. A block a row, a
// thread an expert.
extern "C" __global__ void __launch_bounds__(512) nemo_route(
    const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids,
    float* __restrict__ weights, int n, int used, float scale, int on_logits) {
    __shared__ float key[512];
    __shared__ int best[16];
    __shared__ float prob[512];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const long long row = blockIdx.x;
    float mine = __int_as_float(0xff800000);
    if (t < n) {
        const float x = logits[row * n + t];
        const float p = 1.0f / (1.0f + expf(-x));
        prob[t] = p;
        mine = (on_logits ? x : p) + bias[t];
    }
    key[t] = mine;
    __syncthreads();
    float sum = 0.0f;
    for (int u = 0; u < used; ++u) {
        // The warp's best, then the block's, comparing (key, -index).
        float bk = mine;
        int bi = t;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ok = __shfl_xor_sync(0xffffffff, bk, o);
            const int oi = __shfl_xor_sync(0xffffffff, bi, o);
            if (ok > bk || (ok == bk && oi < bi)) { bk = ok; bi = oi; }
        }
        if (lane == 0) best[warp] = bi;
        __syncthreads();
        int top = best[0];
#pragma unroll
        for (int w = 1; w < 16; ++w)
            if (key[best[w]] > key[top]) top = best[w];
        __syncthreads();
        if (t == top) {
            mine = __int_as_float(0xff800000);
            key[t] = mine;
        }
        sum += prob[top];
        if (t == 0) ids[row * used + u] = top;
        __syncthreads();
    }
    sum = fmaxf(sum, 6.103515625e-5f);
    if (t < used) {
        const int e = ids[row * used + t];
        weights[row * used + t] = prob[e] / sum * scale;
    }
}

// The routed experts' outputs `[rows * used][n]` weighed and summed a row,
// then rms_norm(.., norm, eps) into binary16 and/or fp32.
extern "C" __global__ void __launch_bounds__(NEMO_THREADS) nemo_combine(
    const float* __restrict__ y, const float* __restrict__ weights, const float* __restrict__ norm,
    unsigned short* __restrict__ o16, float* __restrict__ o32, int used, int n, float eps) {
    __shared__ float scratch[NEMO_WARPS];
    const long long row = blockIdx.x;
    const int e = threadIdx.x;
    float v = 0.0f;
    if (e < n) {
        for (int u = 0; u < used; ++u) v += y[(row * used + u) * n + e] * weights[row * used + u];
    }
    const float scale = rsqrtf(nemo_block_sum(v * v, scratch) / (float)n + eps);
    if (e < n) {
        const float o = (v * scale) * norm[e];
        if (o16) o16[row * n + e] = muse_f2h(o);
        if (o32) o32[row * n + e] = o;
    }
}
