// Between two blocks of a layer: add the last block's normalized output to
// the residual streams, then read the streams through the next block's gate
// and normalize what was read. One block of threads a position.
//
// The gate needs the streams' root mean square and eight dot products with
// them, all linear in the streams, so both come out of one pass over them.

#define H4_THREADS 1024
#define H4_WARPS (H4_THREADS / 32)
#define H4_PER_THREAD 4  // channels a thread may hold: n <= 4096

// `o` null: nothing is written to the streams. `norm` null: nothing is read.
// `gates` is 2 * streams, or streams for the head, which writes no `w_out`.
// The first block's position is `first`.
extern "C" __global__ void h4_turn(
    float* __restrict__ streams, const float* __restrict__ o, const float* __restrict__ o_norm,
    const float* __restrict__ w_in, const float* __restrict__ mix, const float* __restrict__ base,
    const float* __restrict__ scale, const float* __restrict__ norm, float* __restrict__ out32,
    unsigned short* __restrict__ out16, float* __restrict__ w_out,
    int n, int gates, float eps, float gate_eps, float magnitude, int first) {
    __shared__ float sh[9 * H4_WARPS];
    const int t = first + blockIdx.x, me = threadIdx.x;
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
