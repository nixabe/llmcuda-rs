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

// One of a few values in a kernel's argument. Indexed with what is not known
// before it runs, an argument is copied whole to every thread's stack.
template <class T, int N>
__device__ __forceinline__ T nemo_of(const T (&of)[N], int i) {
    T v = of[0];
#pragma unroll
    for (int j = 1; j < N; ++j)
        if (i == j) v = of[j];
    return v;
}

struct NemoRead {
    float w[3];
    int pad;
    const float* norm;    // null for no read
    unsigned short* o16;  // each may be null
    float* o32;
    signed char* q_hi;  // the GEMV's planes (`muse_q22_put`), all or none
    unsigned char *q_mid, *q_lo;
    float *q_d, *q_sum;
    __device__ __forceinline__ void put(long long at, float y) const {
        if (o16) o16[at] = muse_f2h(y);
        if (o32) o32[at] = y;
        MUSE_Q22_PUT(at, y);
    }
};
struct NemoWrite {
    float mix[9];
    float w[3];
};

// The end of one block and the start of the next, over a row's three
// residual streams `h` `[rows][3][n]`:
//   h[s] = sum_t mix[s][t] h[t] + w[s] (u + u2)
// and then, for each of two readers, rms_norm(sum_s r[s] h[s], norm, eps)
// into binary16, fp32 and/or the GEMV's planes, for which `n` is a multiple
// of 32. `u2` may be null; so may `u`, for no write.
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
            r0.put(base + e, (a[i] * scale) * r0.norm[e]);
        }
    }
    if (r1.norm) {
        __syncthreads();
        const float scale = rsqrtf(nemo_block_sum(sb, scratch) / (float)n + eps);
#pragma unroll
        for (int i = 0; i < NEMO_PER; ++i) {
            const int e = threadIdx.x + i * NEMO_THREADS;
            if (e >= n) continue;
            r1.put(base + e, (b[i] * scale) * r1.norm[e]);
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
//
// As many warps as there are places each have an expert no worse than the
// last of those warps' best, so what is worse than that is not among the
// picks: only the rest, a few dozen, are ranked against each other.
#define NR_WARPS 16
__device__ __forceinline__ void nr_route(const float* __restrict__ logits,
                                         const float* __restrict__ bias, int* __restrict__ ids,
                                         float* __restrict__ weights, int n, int used,
                                         float scale, int on_logits, long long row) {
    __shared__ float key[NR_WARPS * 32], prob[NR_WARPS * 32], best[NR_WARPS], floor_;
    __shared__ short id[NR_WARPS * 32];
    __shared__ int count[NR_WARPS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float none = __int_as_float(0xff800000);
    float mine = none, p = 0.0f;
    if (t < n) {
        const float x = logits[row * n + t];
        p = 1.0f / (1.0f + expf(-x));
        mine = (on_logits ? x : p) + bias[t];
    }
    float top = mine;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, o));
    if (lane == 0) best[warp] = top;
    if (t == 0) floor_ = none;
    // A NaN is never picked: what it leaves unpicked is still an expert.
    if (t < used) {
        ids[row * used + t] = t;
        prob[t] = 0.0f;
    }
    __syncthreads();
    if (t < NR_WARPS) {
        const float b = best[t];
        int over = 0;
#pragma unroll
        for (int w = 0; w < NR_WARPS; ++w) over += best[w] > b || (best[w] == b && w < t);
        if (over == used - 1) floor_ = b;
    }
    __syncthreads();
    const bool in = t < n && mine >= floor_;
    const unsigned ins = __ballot_sync(0xffffffff, in);
    if (lane == 0) count[warp] = __popc(ins);
    __syncthreads();
    int at = __popc(ins & ((1u << lane) - 1)), all = 0;
#pragma unroll
    for (int w = 0; w < NR_WARPS; ++w) {
        if (w < warp) at += count[w];
        all += count[w];
    }
    if (in) {
        key[at] = mine;
        id[at] = (short)t;
    }
    __syncthreads();
    if (in) {
        int rank = 0;
        for (int i = 0; i < all && rank < used; ++i)
            rank += key[i] > mine || (key[i] == mine && id[i] < t);
        if (rank < used) {
            ids[row * used + rank] = t;
            prob[rank] = p;
        }
    }
    __syncthreads();
    if (t < used) {
        float sum = 0.0f;
        for (int u = 0; u < used; ++u) sum += prob[u];
        weights[row * used + t] = prob[t] / fmaxf(sum, 6.103515625e-5f) * scale;
    }
}
extern "C" __global__ void __launch_bounds__(NR_WARPS * 32) nemo_route(
    const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids,
    float* __restrict__ weights, int n, int used, float scale, int on_logits) {
    nr_route(logits, bias, ids, weights, n, used, scale, on_logits, blockIdx.x);
}

// The same, and beside it `x` `[rows][k]` into the planes, which is what the
// picked experts read: two launches of a narrow pass that wait for the same
// one. grid: (1 + ceil(k / 512), rows), the first block a row the router's.
extern "C" __global__ void __launch_bounds__(NR_WARPS * 32) nemo_route_quant(
    const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids,
    float* __restrict__ weights, int n, int used, float scale, int on_logits,
    const float* __restrict__ x, MUSE_Q22_PARAMS, int k) {
    if (blockIdx.x == 0) {
        nr_route(logits, bias, ids, weights, n, used, scale, on_logits, blockIdx.y);
        return;
    }
    const int e = (blockIdx.x - 1) * (NR_WARPS * 32) + threadIdx.x;
    if (e >= k) return;
    const long long at = (long long)blockIdx.y * k + e;
    muse_q22_put(q_hi, q_mid, q_lo, q_d, q_sum, at, x[at]);
}

// rms_norm(x, w, eps) a row, in fp32 and into the planes. `n` is a multiple
// of 32.
extern "C" __global__ void __launch_bounds__(NEMO_THREADS) nemo_norm(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ o32,
    MUSE_Q22_PARAMS, int n, float eps) {
    __shared__ float scratch[NEMO_WARPS];
    const long long base = (long long)blockIdx.x * n;
    float v[NEMO_PER], sq = 0.0f;
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        const int e = threadIdx.x + i * NEMO_THREADS;
        v[i] = e < n ? x[base + e] : 0.0f;
        sq += v[i] * v[i];
    }
    const float scale = rsqrtf(nemo_block_sum(sq, scratch) / (float)n + eps);
#pragma unroll
    for (int i = 0; i < NEMO_PER; ++i) {
        const int e = threadIdx.x + i * NEMO_THREADS;
        if (e >= n) continue;
        const float y = (v[i] * scale) * w[e];
        o32[base + e] = y;
        MUSE_Q22_PUT(base + e, y);
    }
}
