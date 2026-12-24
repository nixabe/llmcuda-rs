// Routing: the experts with the largest sigmoid(logit) + bias, best first,
// equal ones by the lower index; weighted by the sigmoid alone, normalized
// over those picked. A warp a position: each lane keeps `experts / 32`
// candidates in registers and the warp agrees on the best, `top_k` times.
#define H4_LANE_EXPERTS 16

extern "C" __global__ void h4_route(
    const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids,
    float* __restrict__ weights, int positions, int experts, int top_k, float scale) {
    int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= positions) return;
    int lane = threadIdx.x & 31;
    const unsigned all = 0xffffffffu;
    float p[H4_LANE_EXPERTS], key[H4_LANE_EXPERTS];
    #pragma unroll
    for (int i = 0; i < H4_LANE_EXPERTS; ++i) {
        int e = i * 32 + lane;
        p[i] = e < experts ? h4_sigmoid(logits[(long long)t * experts + e]) : 0.0f;
        key[i] = e < experts ? p[i] + bias[e] : -H4_INF;
    }
    float sum = 0.0f;
    // Lane `i` keeps the probability of pick `i`: at most 32 picks.
    float kept = 0.0f;
    for (int pick = 0; pick < top_k; ++pick) {
        // Tracked rather than indexed: a register array read at a run-time
        // index goes to local memory.
        int at = 0;
        float mine = key[0], prob = p[0];
        #pragma unroll
        for (int i = 1; i < H4_LANE_EXPERTS; ++i) {
            bool more = key[i] > mine;
            at = more ? i : at;
            prob = more ? p[i] : prob;
            mine = more ? key[i] : mine;
        }
        float best = mine;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) best = fmaxf(best, __shfl_xor_sync(all, best, o));
        // Of the lanes that hold it, the one whose expert comes first.
        int e = mine == best ? at * 32 + lane : 0x7fffffff;
        int first = e;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            int other = __shfl_xor_sync(all, first, o);
            first = other < first ? other : first;
        }
        int owner = first & 31;
        prob = __shfl_sync(all, prob, owner);
        #pragma unroll
        for (int i = 0; i < H4_LANE_EXPERTS; ++i) {
            if (lane == owner && i == at) key[i] = -H4_INF;
        }
        sum += prob;
        if (lane == pick) {
            kept = prob;
            ids[(long long)t * top_k + pick] = first;
        }
    }
    sum = fmaxf(sum, 6.103515625e-5f);
    if (lane < top_k) weights[(long long)t * top_k + lane] = kept / sum * scale;
}

// y = v * sigmoid(gate), elementwise: the attention output's gate.
extern "C" __global__ void h4_gate(const float* __restrict__ v, const float* __restrict__ gate,
                                   float* __restrict__ out32, unsigned short* __restrict__ out16,
                                   long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        float y = v[i] * h4_sigmoid(gate[i]);
        if (out32) out32[i] = y;
        if (out16) out16[i] = h4_narrow(y);
    }
}

// The input of a feed-forward block's last product, a position a row of
// `stride`: silu(gate) * up over `width` channels, then `latent` channels of
// the routed experts' output, then zeros.
extern "C" __global__ void h4_join(
    const float* __restrict__ gate_up, const float* __restrict__ routed, float* __restrict__ out32,
    unsigned short* __restrict__ out16, int width, int latent, int stride, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        long long t = i / stride;
        int j = (int)(i - t * stride);
        float y = 0.0f;
        if (j < width) {
            const float* row = gate_up + t * 2 * width;
            y = h4_silu(row[j]) * row[width + j];
        } else if (j < width + latent) {
            y = routed[t * latent + (j - width)];
        }
        if (out32) out32[i] = y;
        if (out16) out16[i] = h4_narrow(y);
    }
}
