// The recurrent layer: a short convolution, a delta rule of several updates
// a token, and a gated norm a head. What passes of every width share, and the
// ends of a wide one; its middle is `chunk.cuh` and `chain.cuh`, and all of a
// narrow one `turn.cuh`. CPU references:
// `llmcuda_kernels::conv::causal_depthwise_conv1d` and
// `llmcuda_kernels::nemochonk::delta_product`.
//
// A head has one query and ND_R keys of ND_K, and ND_R values of ND_V.
#define ND_K 128
#define ND_V 64
#define ND_R 3
#define ND_REC (ND_K + ND_R * (ND_K + ND_V))  // a head's floats a token

// A head's decay and its steps' rates at a row, `[rows][heads]` and
// `[rows][ND_R][heads]` as they are projected.
__device__ __forceinline__ float4 nd_gate(const float* __restrict__ alpha,
                                          const float* __restrict__ beta,
                                          const float* __restrict__ dt,
                                          const float* __restrict__ a, int heads, int head, int r,
                                          float floor) {
    const float x = alpha[(long long)r * heads + head] + dt[head];
    float g = (x > 20.0f ? x : logf(1.0f + expf(x))) * a[head];
    if (floor < 0.0f) g = fminf(fmaxf(g, floor), 0.0f);
    float rate[ND_R];
#pragma unroll
    for (int i = 0; i < ND_R; ++i)
        rate[i] = 1.0f / (1.0f + expf(-beta[((long long)r * ND_R + i) * heads + head]));
    return make_float4(expf(g), rate[0], rate[1], rate[2]);
}

// The four channels a lane of the convolution has: its warp's 128 (64 for the
// last), in their projection, in a record and in the convolution. A lane of
// the 16 left over has none.
struct NdLane {
    const float* src;
    int width, c, rec, ch;
    __device__ __forceinline__ bool of(const float* q, const float* k, const float* v, int heads,
                                       int head, int warp, int lane) {
        const int qn = heads * ND_K, kn = ND_R * heads * ND_K, vn = ND_R * heads * ND_V;
        int ch0;
        if (warp == 0) {
            src = q; width = qn; c = head * ND_K; rec = 0; ch0 = 0;
        } else if (warp <= ND_R) {
            src = k; width = kn; c = ((warp - 1) * heads + head) * ND_K; rec = ND_K * warp;
            ch0 = qn;
        } else {
            // Two steps' values are not adjacent: half the lanes take each.
            const int s = (warp - ND_R - 1) * 2 + (lane >> 4);
            if (s >= ND_R) return false;
            src = v; width = vn; c = (s * heads + head) * ND_V - (lane >> 4) * 64;
            rec = ND_K * (ND_R + 1) + (warp - ND_R - 1) * 128; ch0 = qn + kn;
        }
        c += 4 * lane;
        rec += 4 * lane;
        ch = ch0 + c;
        return true;
    }
};
__device__ __forceinline__ float nd_tap(float a0, float a1, float a2, float a3, float4 w) {
    float y = __fadd_rn(0.0f, __fmul_rn(a0, w.x));
    y = __fadd_rn(y, __fmul_rn(a1, w.y));
    y = __fadd_rn(y, __fmul_rn(a2, w.z));
    y = __fadd_rn(y, __fmul_rn(a3, w.w));
    return y / (1.0f + expf(-y));
}
// A warp's 128, L2-normalized.
__device__ __forceinline__ float4 nd_unit(float4 y) {
    float sq = __fmul_rn(y.x, y.x);
    sq = __fmaf_rn(y.y, y.y, sq);
    sq = __fmaf_rn(y.z, y.z, sq);
    sq = __fmaf_rn(y.w, y.w, sq);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
    const float scale = rsqrtf(sq + 1e-6f);
    return make_float4(y.x * scale, y.y * scale, y.z * scale, y.w * scale);
}
// A lane's part of the product of two of them, and the sums over the lanes.
__device__ __forceinline__ float nd_part(float4 a, float4 b) {
    float v = __fmul_rn(a.x, b.x);
    v = __fmaf_rn(a.y, b.y, v);
    v = __fmaf_rn(a.z, b.z, v);
    return __fmaf_rn(a.w, b.w, v);
}
template <int N>
__device__ __forceinline__ void nd_sums(float (&p)[N]) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int j = 0; j < N; ++j) p[j] += __shfl_xor_sync(0xffffffff, p[j], o);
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

// The delta rule, a token at a time (`turn.cuh`; a wide pass's is `chunk.cuh`
// and `chain.cuh`). The state decays, is corrected toward each step's value
// along its key at the step's rate, and is read by the query after the last.
//
// The state is `[heads][ND_V][ND_K]`: a column of values never meets another,
// so a warp carries ND_COLS of them in registers through all of a pass's rows
// (llama.cpp's `gated_delta_net_cuda`, `ggml-cuda/gated_delta_net.cu`, whose
// columns are 128 and whose tokens are steps).
//
// A step's product is with the state its predecessors left, which is the
// decayed one and their corrections along their keys. So a token takes its
// three keys' products, and its query's, with the state as it finds it, all
// at once, and puts the corrections in through the products of the keys
// themselves: one sum over the lanes to wait for where there were four, one
// after another. There are fewer warps than would hide a wait.
//
// A lane holds the same four rows of every column its warp has, so a warp
// reads a token's keys once and not once a column. Slot `c` of lane `l` is
// column `c ^ (l / ND_TEAM)`: what a lane sends to be summed is then what the
// other one keeps, and a column's sums end in a team of its own.
#define ND_COLS 8                // columns a warp
#define ND_TEAM (32 / ND_COLS)   // lanes that correct one of them
// What a lane reads of a token: its rows of the keys and, behind them, the
// query, the values of its team's column, the state's decay and each step's
// rate; the products of the first key and the second, the first and the third,
// the second and the third; those of the query and each key.
struct NdToken {
    float4 x[ND_R + 1], gate, keys, read;
    float v[ND_R];
};
// One token of a warp's columns, and what the query reads of its team's.
__device__ __forceinline__ float nd_turn(float4 (&s)[ND_COLS], const NdToken& now) {
    // The products with each key, and the query's.
    float p[ND_COLS][ND_R + 1];
#pragma unroll
    for (int c = 0; c < ND_COLS; ++c)
#pragma unroll
        for (int j = 0; j <= ND_R; ++j) p[c][j] = __fmul_rn(s[c].x, now.x[j].x);
#pragma unroll
    for (int c = 0; c < ND_COLS; ++c)
#pragma unroll
        for (int j = 0; j <= ND_R; ++j) p[c][j] = __fmaf_rn(s[c].y, now.x[j].y, p[c][j]);
#pragma unroll
    for (int c = 0; c < ND_COLS; ++c)
#pragma unroll
        for (int j = 0; j <= ND_R; ++j) p[c][j] = __fmaf_rn(s[c].z, now.x[j].z, p[c][j]);
#pragma unroll
    for (int c = 0; c < ND_COLS; ++c)
#pragma unroll
        for (int j = 0; j <= ND_R; ++j) p[c][j] = __fmaf_rn(s[c].w, now.x[j].w, p[c][j]);
#pragma unroll
    for (int n = ND_COLS / 2; n > 0; n >>= 1)
#pragma unroll
        for (int c = 0; c < n; ++c)
#pragma unroll
            for (int j = 0; j <= ND_R; ++j)
                p[c][j] += __shfl_xor_sync(0xffffffff, p[n + c][j], n * ND_TEAM);
#pragma unroll
    for (int o = ND_TEAM / 2; o > 0; o >>= 1)
#pragma unroll
        for (int j = 0; j <= ND_R; ++j) p[0][j] += __shfl_xor_sync(0xffffffff, p[0][j], o);
    const float g = now.gate.x;
    float d[ND_COLS][ND_R];
    d[0][0] = (now.v[0] - g * p[0][0]) * now.gate.y;
    d[0][1] = (now.v[1] - __fmaf_rn(now.keys.x, d[0][0], g * p[0][1])) * now.gate.z;
    const float seen = __fmaf_rn(now.keys.z, d[0][1], __fmaf_rn(now.keys.y, d[0][0], g * p[0][2]));
    d[0][2] = (now.v[2] - seen) * now.gate.w;
    float o = __fmaf_rn(now.read.x, d[0][0], g * p[0][3]);
    o = __fmaf_rn(now.read.y, d[0][1], o);
    o = __fmaf_rn(now.read.z, d[0][2], o);
#pragma unroll
    for (int c = 1; c < ND_COLS; ++c)
#pragma unroll
        for (int j = 0; j < ND_R; ++j) d[c][j] = __shfl_xor_sync(0xffffffff, d[0][j], c * ND_TEAM);
#pragma unroll
    for (int c = 0; c < ND_COLS; ++c)
        s[c] = make_float4(g * s[c].x, g * s[c].y, g * s[c].z, g * s[c].w);
#pragma unroll
    for (int j = 0; j < ND_R; ++j)
#pragma unroll
        for (int c = 0; c < ND_COLS; ++c)
            s[c] = make_float4(
                __fmaf_rn(now.x[j].x, d[c][j], s[c].x), __fmaf_rn(now.x[j].y, d[c][j], s[c].y),
                __fmaf_rn(now.x[j].z, d[c][j], s[c].z), __fmaf_rn(now.x[j].w, d[c][j], s[c].w));
    return o * (1.0f / sqrtf((float)ND_K));
}

// rms_norm(x * silu(gate), norm, eps) of a head's ND_V, two values a lane.
__device__ __forceinline__ void nd_gated_norm(const float x[2], const float* gate,
                                              const float* norm, float eps, float y[2]) {
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float g = gate[32 * j];
        y[j] = x[j] * (g / (1.0f + expf(-g)));
        sq += y[j] * y[j];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
    const float scale = rsqrtf(sq / (float)ND_V + eps);
#pragma unroll
    for (int j = 0; j < 2; ++j) y[j] = (y[j] * scale) * norm[32 * j];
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
    const float in[2] = {x[at], x[at + 32]};
    float y[2];
    nd_gated_norm(in, gate + at, norm + head * ND_V + lane, eps, y);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float v = y[j];
        if (o16) o16[at + 32 * j] = muse_f2h(v);
        if (o32) o32[at + 32 * j] = v;
        MUSE_Q22_PUT(at + 32 * j, v);
    }
}
