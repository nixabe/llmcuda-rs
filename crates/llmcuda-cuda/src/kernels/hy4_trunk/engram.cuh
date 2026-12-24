// The n-gram embedding. Its rows are gathered on the host, from a table a
// third of the model's size, and come here as the file stores them.

__constant__ float h4_nl[16] = { -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
                                 1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f };

// `rows` is [positions][heads][row_dim / 32] IQ4_NL blocks of 18 bytes: a
// binary16 scale, then 32 indices, the first sixteen in the low halves of
// the sixteen bytes. Each row leaves with a root mean square of one, scaled
// by its head's weight, or as zeros where the position is not `live`. A warp
// a row, three elements a lane.
extern "C" __global__ void h4_engram_rows(
    const unsigned char* __restrict__ rows, const int* __restrict__ live,
    const float* __restrict__ weight, float* __restrict__ out32, unsigned short* __restrict__ out16,
    int positions, int heads, int row_dim, float eps) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= positions * heads) return;
    int lane = threadIdx.x & 31, blocks = row_dim / 32;
    const unsigned char* b = rows + (long long)row * blocks * 18;
    float sq = 0.0f, v[4];
    for (int k = 0; k < blocks && k < 4; ++k, b += 18) {
        float d = h4_widen((unsigned short)(b[0] | (b[1] << 8)));
        unsigned char q = b[2 + (lane & 15)];
        v[k] = d * h4_nl[lane < 16 ? (q & 15) : (q >> 4)];
        sq += v[k] * v[k];
    }
    float unit = 1.0f / sqrtf(h4_warp_sum(sq) / row_dim + eps);
    if (!live[row / heads]) unit = 0.0f;
    const float* w = weight + (row % heads) * row_dim;
    for (int k = 0; k < blocks && k < 4; ++k) {
        int j = k * 32 + lane;
        float y = v[k] * unit * w[j];
        if (out32) out32[(long long)row * row_dim + j] = y;
        if (out16) out16[(long long)row * row_dim + j] = h4_narrow(y);
    }
}

// Add the embedding: `kv` is [positions][streams + 1][n], a key a stream and
// the value they share, before its bias. One block of threads a position.
extern "C" __global__ void h4_engram_add(
    float* __restrict__ streams, const float* __restrict__ kv, const float* __restrict__ bias,
    const int* __restrict__ live, const float* __restrict__ gate, const float* __restrict__ value_scale,
    const float* __restrict__ stream_scale, float* __restrict__ gates_out, int n, float eps) {
    __shared__ float sh[(3 * H4_STREAMS + 1) * H4_WARPS];
    const int t = blockIdx.x, me = threadIdx.x;
    if (!live[t]) return;
    float* st = streams + (long long)t * H4_STREAMS * n;
    const float* row = kv + (long long)t * (H4_STREAMS + 1) * n;
    float r[H4_STREAMS][H4_PER_THREAD], value[H4_PER_THREAD];
    // A stream's squares, its key's, and their weighted product; then the
    // value's squares.
    float sum[3 * H4_STREAMS + 1];
    #pragma unroll
    for (int i = 0; i < 3 * H4_STREAMS + 1; ++i) sum[i] = 0.0f;
    #pragma unroll
    for (int k = 0; k < H4_PER_THREAD; ++k) {
        int c = me + k * H4_THREADS;
        value[k] = 0.0f;
        if (c < n) {
            value[k] = row[H4_STREAMS * n + c] + bias[H4_STREAMS * n + c];
            sum[3 * H4_STREAMS] += value[k] * value[k];
        }
        #pragma unroll
        for (int s = 0; s < H4_STREAMS; ++s) {
            r[s][k] = 0.0f;
            if (c < n) {
                int j = s * n + c;
                float x = st[j], key = row[j] + bias[j];
                r[s][k] = x;
                sum[3 * s] += x * x;
                sum[3 * s + 1] += key * key;
                sum[3 * s + 2] += x * key * gate[j];
            }
        }
    }
    h4_block_sum<H4_WARPS, 3 * H4_STREAMS + 1>(sum, sh);
    float value_unit = 1.0f / sqrtf(sum[3 * H4_STREAMS] / n + eps);
    #pragma unroll
    for (int s = 0; s < H4_STREAMS; ++s) {
        float units = 1.0f / (sqrtf(sum[3 * s] / n + eps) * sqrtf(sum[3 * s + 1] / n + eps));
        float dot = sum[3 * s + 2] * units / sqrtf((float)n);
        float root = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        float g = h4_sigmoid(dot < 0.0f ? -root : root);
        if (gates_out && me == s) gates_out[t * H4_STREAMS + s] = g;
        #pragma unroll
        for (int k = 0; k < H4_PER_THREAD; ++k) {
            int c = me + k * H4_THREADS;
            if (c < n) {
                int j = s * n + c;
                st[j] = r[s][k] + value[k] * value_unit * value_scale[c] * (g + stream_scale[j]);
            }
        }
    }
}
