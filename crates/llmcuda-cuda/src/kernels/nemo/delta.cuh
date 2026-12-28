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
#define ND_GATE 12                            // and what the scan has beside them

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

// silu(conv(x)) for every channel of one head, its query and keys
// L2-normalized, as the scan reads them: `mixed[head][row]` holds the query,
// the keys by step, the values by step. And what every column of the scan
// wants alike, in `gates[head][row]`, three fours: the state's decay
// `exp(softplus(alpha + dt) * a)` and each step's rate `sigmoid(beta)`; the
// products of the first key and the second, the first and the third, the
// second and the third; those of the query and each key. `floor` bounds the
// log decay when it is negative.
//
// The projections come apart as they were computed: `q` `[rows][heads *
// ND_K]`, `k` `[rows][ND_R * heads * ND_K]` and `v` alike, a step's heads
// together. `weight` is `[channels][4]` over q | k | v, the current token's
// tap last, and `hist` `[3][channels]` the three rows before the first,
// oldest first. `alpha` is `[rows][heads]`, `beta` `[rows][ND_R][heads]`.
//
// A block walks down ND_RUN rows with the last three in registers, so that a
// row is loaded once and the weights once a run; the next row is on its way
// while one is worked. The query and the keys meet in shared memory, a row at
// a time in two buffers by turns. grid: (heads, ceil(rows / ND_RUN)); block:
// six warps, the query, a key each, two values, one value.
#define ND_RUN 16
extern "C" __global__ void __launch_bounds__(192) nemo_conv(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ weight, const float* __restrict__ hist,
    const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ dt,
    const float* __restrict__ a, float* __restrict__ mixed, float* __restrict__ gates, int heads,
    int rows, float floor) {
    __shared__ __align__(16) float4 unit[2][1 + ND_R][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x, first = blockIdx.y * ND_RUN, end = min(first + ND_RUN, rows);
    const long long at = (long long)head * rows;
    NdLane my;
    if (!my.of(q, k, v, heads, head, warp, lane)) {
        // A lane of those left over has a row's gates.
        for (int r = first + lane - 16; r < end; r += 16)
            *(float4*)(gates + (at + r) * ND_GATE) =
                nd_gate(alpha, beta, dt, a, heads, head, r, floor);
        return;
    }
    const float4* taps = (const float4*)(weight + (long long)my.ch * 4);
    const float4 w0 = taps[0], w1 = taps[1], w2 = taps[2], w3 = taps[3];
    const auto row_of = [&](int r) {
        return *(const float4*)(r >= 0 ? my.src + (long long)r * my.width + my.c
                                       : hist + (long long)(r + 3) * heads * ND_REC + my.ch);
    };
    float4 x0 = row_of(first - 3), x1 = row_of(first - 2), x2 = row_of(first - 1);
    float4 next = row_of(first);
    float4* out = (float4*)(mixed + (at + first) * ND_REC + my.rec);
    for (int r = first; r < end; ++r) {
        const float4 x3 = next;
        if (r + 1 < end) next = row_of(r + 1);
        float4 y =
            make_float4(nd_tap(x0.x, x1.x, x2.x, x3.x, w0), nd_tap(x0.y, x1.y, x2.y, x3.y, w1),
                        nd_tap(x0.z, x1.z, x2.z, x3.z, w2), nd_tap(x0.w, x1.w, x2.w, x3.w, w3));
        if (warp <= ND_R) {
            y = nd_unit(y);
            unit[r & 1][warp][lane] = y;
        }
        // A buffer is written again only past the next row's barrier, which
        // is behind what reads it here.
        __syncthreads();
        if (warp < ND_R) {
            float p[ND_R] = {};
#pragma unroll
            for (int j = 1; j <= ND_R; ++j)
                if (j > warp) p[j - 1] = nd_part(y, unit[r & 1][j][lane]);
            nd_sums(p);
            if (lane == 0) {
                float* to = gates + (at + r) * ND_GATE;
                if (warp == 0) *(float4*)(to + 8) = make_float4(p[0], p[1], p[2], 0.0f);
                if (warp == 1) *(float2*)(to + 4) = make_float2(p[1], p[2]);
                if (warp == 2) *(float2*)(to + 6) = make_float2(p[2], 0.0f);
            }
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
// so a warp carries ND_COLS of them in registers through the whole pass
// (llama.cpp's `gated_delta_net_cuda`, `ggml-cuda/gated_delta_net.cu`, whose
// columns are 128 and whose tokens are steps). `mixed` and `gates` are
// `nemo_conv`'s, `out` `[rows][heads][ND_V]`.
//
// A step's product is with the state its predecessors left, which is the
// decayed one and their corrections along their keys. So a token takes its
// three keys' products, and its query's, with the state as it finds it, all
// at once, and puts the corrections in through the products of the keys
// themselves: one sum over the lanes to wait for where there were four, one
// after another. There are fewer warps than would hide a wait.
//
// What a token reads depends on nothing before it: a token's record is asked
// for while the one before it is worked. A lane holds the same
// four rows of every column its warp has, so a warp reads a token's keys once
// and not once a column. Slot `c` of lane `l` is column `c ^ (l / ND_TEAM)`:
// what a lane sends to be summed is then what the other one keeps, and a
// column's sums end in a team of its own.
//
// Most of the card has nothing to do meanwhile, and another stream's kernel
// can use it if there is room on a processor beside this one's blocks. So a
// block has several of a head's warps, and there are fewer processors with
// one. grid: (heads, blocks of a head); block: a warp for every ND_COLS
// columns.
#define ND_COLS 8                // columns a warp
#define ND_TEAM (32 / ND_COLS)   // lanes that correct one of them
// What a lane reads of a token: its rows of the keys and, behind them, the
// query, the values of its team's column, and the gates.
struct NdToken {
    float4 x[ND_R + 1], gate, keys, read;
    float v[ND_R];
    __device__ __forceinline__ void load(const float* rec, const float* g, int lane, int col) {
#pragma unroll
        for (int s = 0; s <= ND_R; ++s)
            x[s] = ((const float4*)rec)[(s < ND_R ? 1 + s : 0) * (ND_K / 4) + lane];
#pragma unroll
        for (int s = 0; s < ND_R; ++s) v[s] = rec[ND_K * (1 + ND_R) + s * ND_V + col];
        gate = ((const float4*)g)[0];
        keys = ((const float4*)g)[1];
        read = ((const float4*)g)[2];
    }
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
extern "C" __global__ void __launch_bounds__(256) nemo_scan(
    const float* __restrict__ mixed, const float* __restrict__ gates, float* __restrict__ state,
    float* __restrict__ out, int heads, int rows) {
    const int lane = threadIdx.x & 31, head = blockIdx.x, team = lane / ND_TEAM;
    const int first = (blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5)) * ND_COLS;
    const int col = first + team;
    float4* st = (float4*)(state + ((long long)head * ND_V + first) * ND_K) + lane;
    float4 s[ND_COLS];
#pragma unroll
    for (int c = 0; c < ND_COLS; ++c) s[c] = st[(c ^ team) * (ND_K / 4)];
    const float* rec = mixed + (long long)head * rows * ND_REC;
    const float* gate = gates + (long long)head * rows * ND_GATE;
    NdToken now, next;
    next.load(rec, gate, lane, col);
    for (int t = 0; t < rows; ++t) {
        now = next;
        rec += ND_REC;
        gate += ND_GATE;
        if (t + 1 < rows) next.load(rec, gate, lane, col);
        const float o = nd_turn(s, now);
        if (lane % ND_TEAM == 0) out[((long long)t * heads + head) * ND_V + col] = o;
    }
#pragma unroll
    for (int c = 0; c < ND_COLS; ++c) st[(c ^ team) * (ND_K / 4)] = s[c];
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
