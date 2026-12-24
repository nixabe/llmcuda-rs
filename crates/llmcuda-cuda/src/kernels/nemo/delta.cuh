// The recurrent layer: a short convolution, a delta rule of several updates
// a token, and a gated norm a head. CPU references:
// `llmcuda_kernels::conv::causal_depthwise_conv1d` and
// `llmcuda_kernels::nemochonk::delta_product`.
//
// A head has one query and ND_R keys of ND_K, and ND_R values of ND_V.
#define ND_K 128
#define ND_V 64
#define ND_R 3
#define ND_REC (ND_K + ND_R * (ND_K + ND_V))  // a head's floats a token

// silu(conv(x)) for every channel of one head of one row, its query and
// keys L2-normalized, as the scan reads them: `mixed[head][row]` holds the
// query, the keys by step, the values by step.
//
// The projections come apart as they were computed: `q` `[rows][heads *
// ND_K]`, `k` `[rows][ND_R * heads * ND_K]` and `v` alike, a step's heads
// together. `weight` is `[channels][4]` over q | k | v, the current token's
// tap last, and `hist` `[3][channels]` the three rows before the first,
// oldest first. grid: (heads, rows); block: six warps — the query, a key
// each, two values, one value.
extern "C" __global__ void __launch_bounds__(192) nemo_conv(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ weight, const float* __restrict__ hist, float* __restrict__ mixed,
    int heads, int rows) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x, row = blockIdx.y;
    const int qn = heads * ND_K, kn = ND_R * heads * ND_K, vn = ND_R * heads * ND_V;
    const int channels = qn + kn + vn;
    // This warp's 128 channels (64 for the last), in the record, in its
    // projection and in the convolution.
    const float* src;
    int width, at, rec, ch0;
    if (warp == 0) {
        src = q; width = qn; at = head * ND_K; rec = 0; ch0 = 0;
    } else if (warp <= ND_R) {
        const int s = warp - 1;
        src = k; width = kn; at = (s * heads + head) * ND_K; rec = ND_K * warp; ch0 = qn;
    } else {
        // Two steps' values are not adjacent: half the lanes take each.
        const int s = (warp - ND_R - 1) * 2 + (lane >> 4);
        if (s >= ND_R) return;
        src = v; width = vn; at = (s * heads + head) * ND_V - (lane >> 4) * 64;
        rec = ND_K * (ND_R + 1) + (warp - ND_R - 1) * 128; ch0 = qn + kn;
    }
    float y[4];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = at + 4 * lane + i;
        float acc = 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int r = row - 3 + t;
            const float x = r >= 0 ? src[(long long)r * width + c]
                                   : hist[(long long)(r + 3) * channels + ch0 + c];
            acc = __fadd_rn(acc, __fmul_rn(x, weight[(long long)(ch0 + c) * 4 + t]));
        }
        y[i] = acc / (1.0f + expf(-acc));
        sq += y[i] * y[i];
    }
    if (warp <= ND_R) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
        const float scale = rsqrtf(sq + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] *= scale;
    }
    float* out = mixed + ((long long)head * rows + row) * ND_REC + rec + 4 * lane;
    *(float4*)out = make_float4(y[0], y[1], y[2], y[3]);
}

// The three rows a next pass's convolution reads: the last three of
// `hist`'s and this pass's together. A thread a channel, which reads all
// three before it writes one.
extern "C" __global__ void nemo_carry(const float* __restrict__ q, const float* __restrict__ k,
                                      const float* __restrict__ v, float* __restrict__ hist,
                                      int heads, int rows) {
    const int qn = heads * ND_K, kn = ND_R * heads * ND_K, vn = ND_R * heads * ND_V;
    const int channels = qn + kn + vn;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* src = c < qn ? q + c : c < qn + kn ? k + (c - qn) : v + (c - qn - kn);
    const int width = c < qn ? qn : c < qn + kn ? kn : vn;
    float y[3];
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const int r = rows - 3 + t;
        y[t] = r >= 0 ? src[(long long)r * width] : hist[(long long)(r + 3) * channels + c];
    }
#pragma unroll
    for (int t = 0; t < 3; ++t) hist[(long long)t * channels + c] = y[t];
}

// The delta rule over a pass's rows, one after another. For each token the
// state decays by exp(softplus(alpha + dt) * a), is corrected toward each
// step's value along its key at rate sigmoid(beta), and is read by the
// query after the last.
//
// `state` is `[heads][ND_V][ND_K]`: a column of values never meets another,
// so a warp carries four of them in registers, eight lanes each, through
// the whole pass (llama.cpp's `gated_delta_net_cuda`, `ggml-cuda/
// gated_delta_net.cu`, whose columns are 128 and whose tokens are steps).
// `alpha` is `[rows][heads]`, `beta` `[rows][ND_R][heads]`, `out`
// `[rows][heads][ND_V]`. `floor` bounds the log decay when it is negative.
// grid: (heads, ND_V / (4 * warps)).
#define ND_COLS 4                  // columns a warp
#define ND_LANES (32 / ND_COLS)    // lanes a column
#define ND_PER (ND_K / ND_LANES)   // rows of a column a lane holds
__device__ __forceinline__ float nd_col_sum(float v) {
#pragma unroll
    for (int o = ND_LANES / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
extern "C" __global__ void __launch_bounds__(128) nemo_scan(
    const float* __restrict__ mixed, const float* __restrict__ alpha,
    const float* __restrict__ beta, const float* __restrict__ dt, const float* __restrict__ a,
    float* __restrict__ state, float* __restrict__ out, int heads, int rows, float floor) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int head = blockIdx.x;
    const int col = (blockIdx.y * (blockDim.x >> 5) + warp) * ND_COLS + lane / ND_LANES;
    const int l = lane % ND_LANES;
    float* st = state + ((long long)head * ND_V + col) * ND_K;
    // A lane's rows are its fours of every 32: whole float4 loads.
    __align__(16) float s[ND_PER];
#pragma unroll
    for (int i = 0; i < ND_PER / 4; ++i) *(float4*)(s + 4 * i) = *(const float4*)(st + 4 * l + 32 * i);
    const float* rec = mixed + (long long)head * rows * ND_REC;
    const float h_dt = dt[head], h_a = a[head];
    const float unit = 1.0f / sqrtf((float)ND_K);
    for (int t = 0; t < rows; ++t, rec += ND_REC) {
        const float x = alpha[(long long)t * heads + head] + h_dt;
        float g_log = (x > 20.0f ? x : logf(1.0f + expf(x))) * h_a;
        if (floor < 0.0f) g_log = fminf(fmaxf(g_log, floor), 0.0f);
        float g = expf(g_log);
#pragma unroll
        for (int step = 0; step < ND_R; ++step) {
            __align__(16) float k[ND_PER];
            const float* kp = rec + ND_K * (1 + step) + 4 * l;
#pragma unroll
            for (int i = 0; i < ND_PER / 4; ++i) *(float4*)(k + 4 * i) = *(const float4*)(kp + 32 * i);
            const float v = rec[ND_K * (1 + ND_R) + step * ND_V + col];
            const float rate = 1.0f / (1.0f + expf(-beta[((long long)t * ND_R + step) * heads + head]));
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < ND_PER; ++i) dot = __fmaf_rn(s[i], k[i], dot);
            dot = nd_col_sum(dot);
            if (step == 0) {
                const float delta = (v - g * dot) * rate;
#pragma unroll
                for (int i = 0; i < ND_PER; ++i) s[i] = __fmaf_rn(k[i], delta, g * s[i]);
            } else {
                const float delta = (v - dot) * rate;
#pragma unroll
                for (int i = 0; i < ND_PER; ++i) s[i] = __fmaf_rn(k[i], delta, s[i]);
            }
        }
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < ND_PER / 4; ++i) {
            const float4 q = *(const float4*)(rec + 4 * l + 32 * i);
            o = __fmaf_rn(s[4 * i], q.x, o);
            o = __fmaf_rn(s[4 * i + 1], q.y, o);
            o = __fmaf_rn(s[4 * i + 2], q.z, o);
            o = __fmaf_rn(s[4 * i + 3], q.w, o);
        }
        o = nd_col_sum(o);
        if (l == 0) out[((long long)t * heads + head) * ND_V + col] = o * unit;
    }
#pragma unroll
    for (int i = 0; i < ND_PER / 4; ++i) *(float4*)(st + 4 * l + 32 * i) = *(const float4*)(s + 4 * i);
}

// rms_norm(out * silu(gate), norm, eps) a head: the output projection's
// input, into binary16, fp32 and/or the GEMV's planes. `norm` holds every
// head's weights. A warp a head of a row, two values a lane.
extern "C" __global__ void nemo_gated_norm(
    const float* __restrict__ x, const float* __restrict__ gate, const float* __restrict__ norm,
    unsigned short* __restrict__ o16, float* __restrict__ o32, MUSE_Q22_PARAMS, int heads, int rows,
    float eps) {
    const int lane = threadIdx.x & 31;
    const long long i = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (i >= (long long)heads * rows) return;
    const int head = (int)(i % heads);
    const long long at = i * ND_V + lane;
    float y[2];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float g = gate[at + 32 * j];
        y[j] = x[at + 32 * j] * (g / (1.0f + expf(-g)));
        sq += y[j] * y[j];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
    const float scale = rsqrtf(sq / (float)ND_V + eps);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float v = (y[j] * scale) * norm[head * ND_V + lane + 32 * j];
        if (o16) o16[at + 32 * j] = muse_f2h(v);
        if (o32) o32[at + 32 * j] = v;
        MUSE_Q22_PUT(at + 32 * j, v);
    }
}
