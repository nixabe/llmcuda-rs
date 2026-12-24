// Between two blocks of a layer: add the last block's normalized output to
// the residual streams, then read the streams through the next block's gate
// and normalize what was read. One block of threads a position.
//
// The gate needs the streams' root mean square and eight dot products with
// them, all linear in the streams, so both come out of one pass over them.

#define H4_THREADS 1024
#define H4_WARPS (H4_THREADS / 32)
#define H4_STREAMS 4
#define H4_PER_THREAD 4  // channels a thread may hold: n <= 4096

// `o` null: nothing is written to the streams. `norm` null: nothing is read.
// `gates` is 2 * streams, or streams for the head, which writes no `w_out`.
extern "C" __global__ void h4_turn(
    float* __restrict__ streams, const float* __restrict__ o, const float* __restrict__ o_norm,
    const float* __restrict__ w_in, const float* __restrict__ mix, const float* __restrict__ base,
    const float* __restrict__ scale, const float* __restrict__ norm, float* __restrict__ out32,
    unsigned short* __restrict__ out16, float* __restrict__ w_out,
    int n, int gates, float eps, float gate_eps, float magnitude) {
    __shared__ float sh[9 * H4_WARPS];
    const int t = blockIdx.x, me = threadIdx.x;
    float* st = streams + (long long)t * H4_STREAMS * n;
    const int mine = me < n ? (n - me + H4_THREADS - 1) / H4_THREADS : 0;
    float r[H4_STREAMS][H4_PER_THREAD];
    float v[H4_PER_THREAD];

    if (o) {
        float sq[1] = { 0.0f };
        #pragma unroll
        for (int k = 0; k < H4_PER_THREAD; ++k) {
            v[k] = k < mine ? o[(long long)t * n + me + k * H4_THREADS] : 0.0f;
            sq[0] += v[k] * v[k];
        }
        h4_block_sum<H4_WARPS, 1>(sq, sh);
        float unit = 1.0f / sqrtf(sq[0] / n + eps);
        #pragma unroll
        for (int k = 0; k < H4_PER_THREAD; ++k) {
            if (k < mine) v[k] *= unit * o_norm[me + k * H4_THREADS];
        }
    }
    #pragma unroll
    for (int s = 0; s < H4_STREAMS; ++s) {
        float w = o ? w_in[t * H4_STREAMS + s] : 0.0f;
        #pragma unroll
        for (int k = 0; k < H4_PER_THREAD; ++k) {
            if (k < mine) {
                int j = s * n + me + k * H4_THREADS;
                r[s][k] = st[j];
                if (o) { r[s][k] += v[k] * w; st[j] = r[s][k]; }
            } else {
                r[s][k] = 0.0f;
            }
        }
    }
    if (!norm) return;

    float sum[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) sum[i] = 0.0f;
    #pragma unroll
    for (int s = 0; s < H4_STREAMS; ++s) {
        #pragma unroll
        for (int k = 0; k < H4_PER_THREAD; ++k) {
            if (k < mine) {
                int j = s * n + me + k * H4_THREADS;
                float x = r[s][k];
                sum[8] += x * x;
                #pragma unroll
                for (int g = 0; g < 2 * H4_STREAMS; ++g) {
                    if (g < gates) sum[g] += mix[(long long)g * H4_STREAMS * n + j] * x;
                }
            }
        }
    }
    h4_block_sum<H4_WARPS, 9>(sum, sh);
    float unit = 1.0f / sqrtf(sum[8] / (H4_STREAMS * n) + eps);
    float sq[1] = { 0.0f };
    #pragma unroll
    for (int k = 0; k < H4_PER_THREAD; ++k) v[k] = 0.0f;
    #pragma unroll
    for (int s = 0; s < H4_STREAMS; ++s) {
        float g = h4_sigmoid(sum[s] * unit * scale[0] + base[s]) + gate_eps;
        #pragma unroll
        for (int k = 0; k < H4_PER_THREAD; ++k) v[k] += r[s][k] * g;
        if (gates > H4_STREAMS && me == s) {
            float o_gate = h4_sigmoid(sum[H4_STREAMS + s] * unit * scale[1] + base[H4_STREAMS + s]);
            w_out[t * H4_STREAMS + s] = o_gate * magnitude + gate_eps;
        }
    }
    #pragma unroll
    for (int k = 0; k < H4_PER_THREAD; ++k) sq[0] += v[k] * v[k];
    h4_block_sum<H4_WARPS, 1>(sq, sh);
    float inv = 1.0f / sqrtf(sq[0] / n + eps);
    #pragma unroll
    for (int k = 0; k < H4_PER_THREAD; ++k) {
        if (k < mine) {
            int j = me + k * H4_THREADS;
            float y = v[k] * inv * norm[j];
            if (out32) out32[(long long)t * n + j] = y;
            if (out16) out16[(long long)t * n + j] = h4_narrow(y);
        }
    }
}

// The same turn for a pass of a few positions, over many blocks a position.
//
// A turn reads 432 KiB a position, most of it the gate's, and one processor
// takes some 20 us over that however few positions there are. Spread, no
// block sees the whole of a sum, and the turn has three, each of which needs
// the one before: the output's norm, the gate's products with the streams
// that output was added to, and the norm of what the gate lets through. All
// three follow from sums over the streams as they were. With `x` the streams,
// `p` the output times its norm's weight, `u` one over its root mean square
// and `w` the writing weights, the streams become `x + u w p`, so
//
//   mix . (x + u w p)        = mix . x + u (mix . w p)
//   |sum_s g_s (x_s + u w_s p)|^2
//       = sum_st g_s g_t (x_s . x_t + 2 u w_s (x_t . p) + u^2 w_s w_t p . p)
//
// `h4_turn_sums` takes those sums, a row of them a block, and `h4_turn_parts`
// adds the rows up, in one fixed order, and writes.

#define H4_PART 256  // channels, and threads, a block
#define H4_PART_WARPS (H4_PART / 32)
// Sums a block: `mix . x` by gate, `mix . w p` by gate, `x_s . x_t` for
// s <= t, `x_s . p`, `p . p`, and the output with itself.
#define H4_SUM_X 0
#define H4_SUM_P 8
#define H4_SUM_XX 16
#define H4_SUM_XP 26
#define H4_SUM_PP 30
#define H4_SUM_OO 31

// Lane `i` returns the warp's sum of `v[i]`: each step halves the values a
// lane still has.
__device__ __forceinline__ float h4_warp_sums(float (&v)[32]) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int half = 16; half > 0; half >>= 1) {
        const bool upper = lane & half;
        #pragma unroll
        for (int i = 0; i < half; ++i) {
            float keep = upper ? v[i + half] : v[i], give = upper ? v[i] : v[i + half];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, give, half);
        }
    }
    return v[0];
}

extern "C" __global__ void h4_turn_sums(
    const float* __restrict__ streams, const float* __restrict__ o,
    const float* __restrict__ o_norm, const float* __restrict__ w_in,
    const float* __restrict__ mix, float* __restrict__ sums, int n, int gates) {
    __shared__ float sh[H4_PART_WARPS * 32];
    const int t = blockIdx.y, c = blockIdx.x * H4_PART + threadIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bool in = c < n;
    float x[H4_STREAMS], w[H4_STREAMS], v[32];
    #pragma unroll
    for (int s = 0; s < H4_STREAMS; ++s) {
        x[s] = in ? streams[((long long)t * H4_STREAMS + s) * n + c] : 0.0f;
        w[s] = o ? w_in[t * H4_STREAMS + s] : 0.0f;
    }
    const float raw = in && o ? o[(long long)t * n + c] : 0.0f;
    const float p = in && o ? raw * o_norm[c] : 0.0f;
    #pragma unroll
    for (int g = 0; g < 2 * H4_STREAMS; ++g) {
        float with_x = 0.0f, with_w = 0.0f;
        if (in && g < gates) {
            #pragma unroll
            for (int s = 0; s < H4_STREAMS; ++s) {
                float m = mix[((long long)g * H4_STREAMS + s) * n + c];
                with_x += m * x[s];
                with_w += m * w[s];
            }
        }
        v[H4_SUM_X + g] = with_x;
        v[H4_SUM_P + g] = with_w * p;
    }
    int at = H4_SUM_XX;
    #pragma unroll
    for (int a = 0; a < H4_STREAMS; ++a) {
        #pragma unroll
        for (int b = a; b < H4_STREAMS; ++b) v[at++] = x[a] * x[b];
        v[H4_SUM_XP + a] = x[a] * p;
    }
    v[H4_SUM_PP] = p * p;
    v[H4_SUM_OO] = raw * raw;
    sh[warp * 32 + lane] = h4_warp_sums(v);
    __syncthreads();
    if (warp == 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < H4_PART_WARPS; ++i) sum += sh[i * 32 + lane];
        sums[((long long)t * gridDim.x + blockIdx.x) * 32 + lane] = sum;
    }
}

extern "C" __global__ void h4_turn_parts(
    float* __restrict__ streams, const float* __restrict__ o, const float* __restrict__ o_norm,
    const float* __restrict__ w_in, const float* __restrict__ base,
    const float* __restrict__ scale, const float* __restrict__ norm, float* __restrict__ out32,
    unsigned short* __restrict__ out16, float* __restrict__ w_out,
    const float* __restrict__ sums, int n, int gates, float eps, float gate_eps,
    float magnitude) {
    __shared__ float sh[(H4_PART_WARPS + 1) * 32];
    const int t = blockIdx.y, c = blockIdx.x * H4_PART + threadIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float sum = 0.0f;
    for (int i = warp; i < (int)gridDim.x; i += H4_PART_WARPS)
        sum += sums[((long long)t * gridDim.x + i) * 32 + lane];
    sh[(warp + 1) * 32 + lane] = sum;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int i = 2; i <= H4_PART_WARPS; ++i) sum += sh[i * 32 + lane];
        sh[lane] = sum;
    }
    __syncthreads();

    float w[H4_STREAMS], xp[H4_STREAMS], xx[H4_STREAMS][H4_STREAMS];
    const float u = o ? 1.0f / sqrtf(sh[H4_SUM_OO] / n + eps) : 0.0f;
    const float pp = sh[H4_SUM_PP];
    int at = H4_SUM_XX;
    #pragma unroll
    for (int a = 0; a < H4_STREAMS; ++a) {
        // The weight of `p` in stream `a`.
        w[a] = o ? u * w_in[t * H4_STREAMS + a] : 0.0f;
        xp[a] = sh[H4_SUM_XP + a];
        #pragma unroll
        for (int b = a; b < H4_STREAMS; ++b) xx[a][b] = xx[b][a] = sh[at++];
    }
    // The streams' products with each other once the output is in them.
    float all = 0.0f;
    #pragma unroll
    for (int a = 0; a < H4_STREAMS; ++a) {
        #pragma unroll
        for (int b = a; b < H4_STREAMS; ++b) {
            float to = xx[a][b] + (w[a] * xp[b] + w[b] * xp[a]) + w[a] * w[b] * pp;
            xx[a][b] = xx[b][a] = to;
        }
        all += xx[a][a];
    }
    const float unit = 1.0f / sqrtf(all / (H4_STREAMS * n) + eps);
    float g[H4_STREAMS];
    #pragma unroll
    for (int s = 0; s < H4_STREAMS; ++s) {
        float dot = sh[H4_SUM_X + s] + u * sh[H4_SUM_P + s];
        g[s] = h4_sigmoid(dot * unit * scale[0] + base[s]) + gate_eps;
    }
    if (gates > H4_STREAMS && blockIdx.x == 0 && threadIdx.x < H4_STREAMS) {
        const int s = threadIdx.x, i = H4_STREAMS + s;
        float dot = sh[H4_SUM_X + i] + u * sh[H4_SUM_P + i];
        float o_gate = h4_sigmoid(dot * unit * scale[1] + base[i]);
        w_out[t * H4_STREAMS + s] = o_gate * magnitude + gate_eps;
    }
    float square = 0.0f;
    #pragma unroll
    for (int a = 0; a < H4_STREAMS; ++a) {
        square += g[a] * g[a] * xx[a][a];
        #pragma unroll
        for (int b = a + 1; b < H4_STREAMS; ++b) square += 2.0f * g[a] * g[b] * xx[a][b];
    }
    const float inv = 1.0f / sqrtf(fmaxf(square, 0.0f) / n + eps);

    if (c >= n) return;
    const float p = o ? o[(long long)t * n + c] * o_norm[c] : 0.0f;
    float y = 0.0f;
    #pragma unroll
    for (int s = 0; s < H4_STREAMS; ++s) {
        float* x = streams + ((long long)t * H4_STREAMS + s) * n + c;
        float to = *x;
        if (o) { to += p * w[s]; *x = to; }
        y += to * g[s];
    }
    y *= inv * norm[c];
    if (out32) out32[(long long)t * n + c] = y;
    if (out16) out16[(long long)t * n + c] = h4_narrow(y);
}
