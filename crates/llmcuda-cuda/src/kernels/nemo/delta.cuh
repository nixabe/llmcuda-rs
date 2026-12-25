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

// silu(conv(x)) for every channel of one head, its query and keys
// L2-normalized, as the scan reads them: `mixed[head][row]` holds the query,
// the keys by step, the values by step. And what the scan scales by, once a
// head of a row: `gates[head][row]` is the state's decay
// `exp(softplus(alpha + dt) * a)` and each step's rate `sigmoid(beta)`.
// `floor` bounds the log decay when it is negative.
//
// The projections come apart as they were computed: `q` `[rows][heads *
// ND_K]`, `k` `[rows][ND_R * heads * ND_K]` and `v` alike, a step's heads
// together. `weight` is `[channels][4]` over q | k | v, the current token's
// tap last, and `hist` `[3][channels]` the three rows before the first,
// oldest first. `alpha` is `[rows][heads]`, `beta` `[rows][ND_R][heads]`.
//
// A block walks down ND_RUN rows with the last three in registers, so that a
// row is loaded once and the weights once a run; the next row is on its way
// while one is worked. grid: (heads, ceil(rows / ND_RUN)); block: six warps,
// the query, a key each, two values, one value.
#define ND_RUN 16
extern "C" __global__ void __launch_bounds__(192) nemo_conv(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ weight, const float* __restrict__ hist,
    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ dt,
    const float* __restrict__ a, float* __restrict__ mixed, float* __restrict__ gates, int heads,
    int rows, float floor) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x, first = blockIdx.y * ND_RUN, end = min(first + ND_RUN, rows);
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
        if (s >= ND_R) {
            // A lane of those left over has a row's gates.
            for (int r = first + lane - 16; r < end; r += 16) {
                const float x = alpha[(long long)r * heads + head] + dt[head];
                float g = (x > 20.0f ? x : logf(1.0f + expf(x))) * a[head];
                if (floor < 0.0f) g = fminf(fmaxf(g, floor), 0.0f);
                float rate[ND_R];
#pragma unroll
                for (int i = 0; i < ND_R; ++i)
                    rate[i] = 1.0f / (1.0f + expf(-beta[((long long)r * ND_R + i) * heads + head]));
                ((float4*)gates)[(long long)head * rows + r] =
                    make_float4(expf(g), rate[0], rate[1], rate[2]);
            }
            return;
        }
        src = v; width = vn; at = (s * heads + head) * ND_V - (lane >> 4) * 64;
        rec = ND_K * (ND_R + 1) + (warp - ND_R - 1) * 128; ch0 = qn + kn;
    }
    // A lane's four channels, four taps each.
    const int c = at + 4 * lane;
    const float4* taps = (const float4*)(weight + (long long)(ch0 + c) * 4);
    const float4 w0 = taps[0], w1 = taps[1], w2 = taps[2], w3 = taps[3];
    const auto row_of = [&](int r) {
        return *(const float4*)(r >= 0 ? src + (long long)r * width + c
                                       : hist + (long long)(r + 3) * channels + ch0 + c);
    };
    float4 x0 = row_of(first - 3), x1 = row_of(first - 2), x2 = row_of(first - 1);
    float4 next = row_of(first);
    float4* out = (float4*)(mixed + ((long long)head * rows + first) * ND_REC + rec) + lane;
    for (int r = first; r < end; ++r) {
        const float4 x3 = next;
        if (r + 1 < end) next = row_of(r + 1);
        const auto tap = [](float a0, float a1, float a2, float a3, float4 w) {
            float y = __fadd_rn(0.0f, __fmul_rn(a0, w.x));
            y = __fadd_rn(y, __fmul_rn(a1, w.y));
            y = __fadd_rn(y, __fmul_rn(a2, w.z));
            y = __fadd_rn(y, __fmul_rn(a3, w.w));
            return y / (1.0f + expf(-y));
        };
        float4 y = make_float4(tap(x0.x, x1.x, x2.x, x3.x, w0), tap(x0.y, x1.y, x2.y, x3.y, w1),
                               tap(x0.z, x1.z, x2.z, x3.z, w2), tap(x0.w, x1.w, x2.w, x3.w, w3));
        if (warp <= ND_R) {
            float sq = __fmul_rn(y.x, y.x);
            sq = __fmaf_rn(y.y, y.y, sq);
            sq = __fmaf_rn(y.z, y.z, sq);
            sq = __fmaf_rn(y.w, y.w, sq);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
            const float scale = rsqrtf(sq + 1e-6f);
            y = make_float4(y.x * scale, y.y * scale, y.z * scale, y.w * scale);
        }
        *out = y;
        out += ND_REC / 4;
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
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
// state decays, is corrected toward each step's value along its key at the
// step's rate, and is read by the query after the last.
//
// `state` is `[heads][ND_V][ND_K]`: a column of values never meets another,
// so a warp carries four of them in registers, eight lanes each, through
// the whole pass (llama.cpp's `gated_delta_net_cuda`, `ggml-cuda/
// gated_delta_net.cu`, whose columns are 128 and whose tokens are steps).
// `mixed` and `gates` are `nemo_conv`'s, `out` `[rows][heads][ND_V]`.
//
// What a token reads depends on nothing before it, and its steps on each
// other: a token's record is asked for while the one before it is worked,
// or every step would wait for memory with nothing to do.
// grid: (heads, ND_V / (4 * warps)).
#define ND_COLS 4                  // columns a warp
#define ND_LANES (32 / ND_COLS)    // lanes a column
#define ND_PER (ND_K / ND_LANES)   // rows of a column a lane holds
__device__ __forceinline__ float nd_col_sum(float v) {
#pragma unroll
    for (int o = ND_LANES / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
}
// What a lane reads of a token: its rows of the query and the keys, its
// column's values, and the gates.
struct NdToken {
    float4 q[ND_PER / 4], k[ND_R][ND_PER / 4], gate;
    float v[ND_R];
    __device__ __forceinline__ void load(const float* rec, const float* g, int l, int col) {
        const float4* at = (const float4*)rec + l;
#pragma unroll
        for (int i = 0; i < ND_PER / 4; ++i) q[i] = at[8 * i];
#pragma unroll
        for (int s = 0; s < ND_R; ++s) {
#pragma unroll
            for (int i = 0; i < ND_PER / 4; ++i) k[s][i] = at[ND_K / 4 * (1 + s) + 8 * i];
            v[s] = rec[ND_K * (1 + ND_R) + s * ND_V + col];
        }
        gate = *(const float4*)g;
    }
};
extern "C" __global__ void __launch_bounds__(128) nemo_scan(
    const float* __restrict__ mixed, const float* __restrict__ gates, float* __restrict__ state,
    float* __restrict__ out, int heads, int rows) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int head = blockIdx.x;
    const int col = (blockIdx.y * (blockDim.x >> 5) + warp) * ND_COLS + lane / ND_LANES;
    const int l = lane % ND_LANES;
    // A lane's rows are its fours of every 32: whole float4 loads.
    float4* st = (float4*)(state + ((long long)head * ND_V + col) * ND_K) + l;
    float4 s[ND_PER / 4];
#pragma unroll
    for (int i = 0; i < ND_PER / 4; ++i) s[i] = st[8 * i];
    const float* rec = mixed + (long long)head * rows * ND_REC;
    const float* gate = gates + (long long)head * rows * 4;
    const float unit = 1.0f / sqrtf((float)ND_K);
    NdToken now, next;
    next.load(rec, gate, l, col);
    for (int t = 0; t < rows; ++t) {
        now = next;
        rec += ND_REC;
        gate += 4;
        if (t + 1 < rows) next.load(rec, gate, l, col);
#pragma unroll
        for (int step = 0; step < ND_R; ++step) {
            const float4(&k)[ND_PER / 4] = now.k[step];
            const float rate = step == 0 ? now.gate.y : step == 1 ? now.gate.z : now.gate.w;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < ND_PER / 4; ++i) {
                dot = __fmaf_rn(s[i].x, k[i].x, dot);
                dot = __fmaf_rn(s[i].y, k[i].y, dot);
                dot = __fmaf_rn(s[i].z, k[i].z, dot);
                dot = __fmaf_rn(s[i].w, k[i].w, dot);
            }
            dot = nd_col_sum(dot);
            // The first step's correction is of the decayed state.
            const float g = now.gate.x;
            const float delta = (now.v[step] - (step == 0 ? g * dot : dot)) * rate;
#pragma unroll
            for (int i = 0; i < ND_PER / 4; ++i) {
                if (step == 0) s[i] = make_float4(g * s[i].x, g * s[i].y, g * s[i].z, g * s[i].w);
                s[i].x = __fmaf_rn(k[i].x, delta, s[i].x);
                s[i].y = __fmaf_rn(k[i].y, delta, s[i].y);
                s[i].z = __fmaf_rn(k[i].z, delta, s[i].z);
                s[i].w = __fmaf_rn(k[i].w, delta, s[i].w);
            }
        }
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < ND_PER / 4; ++i) {
            o = __fmaf_rn(s[i].x, now.q[i].x, o);
            o = __fmaf_rn(s[i].y, now.q[i].y, o);
            o = __fmaf_rn(s[i].z, now.q[i].z, o);
            o = __fmaf_rn(s[i].w, now.q[i].w, o);
        }
        o = nd_col_sum(o);
        if (l == 0) out[((long long)t * heads + head) * ND_V + col] = o * unit;
    }
#pragma unroll
    for (int i = 0; i < ND_PER / 4; ++i) st[8 * i] = s[i];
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
