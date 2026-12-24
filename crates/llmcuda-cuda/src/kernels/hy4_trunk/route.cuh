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

// The same picks for a pass of a few positions, a block a position: every
// warp sorts its 32 experts, then half of the warps left hand their list to
// the other half, which keep the better 32 of the two, until one is left.
#define H4_ROUTE_THREADS 512
#define H4_ROUTE_WARPS (H4_ROUTE_THREADS / 32)

// The better of two for a lane whose partner `apart` lanes over keeps the
// other: larger is better, and no two are alike.
__device__ __forceinline__ unsigned long long h4_exchange(
    unsigned long long mine, int apart, bool better) {
    unsigned long long other = __shfl_xor_sync(0xffffffffu, mine, apart);
    return (mine > other) == better ? mine : other;
}

extern "C" __global__ void h4_route_few(
    const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ ids,
    float* __restrict__ weights, int positions, int experts, int top_k, float scale) {
    __shared__ unsigned long long lists[H4_ROUTE_THREADS];
    __shared__ float probs[H4_ROUTE_THREADS];
    const int t = blockIdx.x, e = threadIdx.x, lane = e & 31, warp = e >> 5;
    float p = e < experts ? h4_sigmoid(logits[(long long)t * experts + e]) : 0.0f;
    float key = e < experts ? p + bias[e] : -H4_INF;
    probs[e] = p;
    // The key's order as an integer's, then the lower index first.
    unsigned bits = __float_as_uint(key);
    bits = bits & 0x80000000u ? ~bits : bits | 0x80000000u;
    unsigned long long mine = ((unsigned long long)bits << 32) | (unsigned)(~e);
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        mine = h4_exchange(mine, size - 1, !(lane & (size >> 1)));
        #pragma unroll
        for (int apart = size >> 2; apart > 0; apart >>= 1)
            mine = h4_exchange(mine, apart, !(lane & apart));
    }
    #pragma unroll
    for (int apart = 1; apart < H4_ROUTE_WARPS; apart <<= 1) {
        if ((warp & (2 * apart - 1)) == apart) lists[e] = mine;
        __syncthreads();
        if ((warp & (2 * apart - 1)) == 0) {
            unsigned long long other = lists[(warp + apart) * 32 + 31 - lane];
            mine = mine > other ? mine : other;
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) mine = h4_exchange(mine, d, !(lane & d));
        }
    }
    if (warp != 0) return;
    const int pick = (int)~(unsigned)mine;
    p = lane < top_k ? probs[pick] : 0.0f;
    float sum = fmaxf(h4_warp_sum(p), 6.103515625e-5f);
    if (lane < top_k) {
        ids[(long long)t * top_k + lane] = pick;
        weights[(long long)t * top_k + lane] = p / sum * scale;
    }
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
