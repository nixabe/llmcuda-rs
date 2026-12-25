// -------------------------------------------------------------------------
// Around the wide path's projections: the input, the dispatch table, the sum.
// -------------------------------------------------------------------------

extern "C" {

// The layer's input from row `row0` as binary16, in `ml_position`'s order.
// grid: (rows, ML_K / 256), 64 threads, an eight to two.
__global__ void ml_to_half(
    const float* __restrict__ x, int row0, unsigned short* __restrict__ xh
) {
    const int n = blockIdx.y * 256 + threadIdx.x * 4;
    const float4 v = *(const float4*)(x + (long long)(row0 + blockIdx.x) * ML_K + n);
    *(uint2*)(xh + (long long)blockIdx.x * ML_K + ml_position(n)) =
        make_uint2(kq_pack_f16x2(v.x, v.z), kq_pack_f16x2(v.y, v.w));
}

// The pairs `pair0 ..` of `ids`, grouped by expert into blocks of `ML_M`:
// `expert_of[b]` the expert of block `b` and `sorted[b][..]` its pairs
// counted from `pair0`, -1 behind the last. Blocks past the last live one
// are -1. A negative id is a pair without an expert.
//
// Which slot of its expert's blocks a pair takes is a race. Nothing
// computed for a pair depends on its slot.
//
// grid: one block of 1024 threads.
__global__ void ml_dispatch(
    const int* __restrict__ ids, int pair0, int pairs, int capacity,
    int* __restrict__ sorted, int* __restrict__ expert_of
) {
    __shared__ int count[ML_EXPERTS], upto[ML_EXPERTS], taken[ML_EXPERTS];
    const int tid = threadIdx.x;
    if (tid < ML_EXPERTS) { count[tid] = 0; taken[tid] = 0; }
    __syncthreads();
    for (int p = tid; p < pairs; p += 1024) {
        const int e = ids[pair0 + p];
        if (e >= 0) atomicAdd(&count[e], 1);
    }
    __syncthreads();
    const int own = tid < ML_EXPERTS ? (count[tid] + ML_M - 1) / ML_M : 0;
    // Running totals of blocks, doubling the reach a round.
    int sum = own;
    if (tid < ML_EXPERTS) upto[tid] = sum;
    __syncthreads();
    for (int off = 1; off < ML_EXPERTS; off <<= 1) {
        if (tid < ML_EXPERTS && tid >= off) sum += upto[tid - off];
        __syncthreads();
        if (tid < ML_EXPERTS) upto[tid] = sum;
        __syncthreads();
    }
    if (tid < ML_EXPERTS) {
        for (int b = sum - own; b < sum; ++b) expert_of[b] = tid;
        for (int s = count[tid]; s < own * ML_M; ++s)
            sorted[(long long)(sum - own) * ML_M + s] = -1;
    }
    for (int b = upto[ML_EXPERTS - 1] + tid; b < capacity; b += 1024) expert_of[b] = -1;
    for (int p = tid; p < pairs; p += 1024) {
        const int e = ids[pair0 + p];
        if (e < 0) continue;
        const int first = e == 0 ? 0 : upto[e - 1];
        sorted[(long long)first * ML_M + atomicAdd(&taken[e], 1)] = p;
    }
}

// A token's experts summed, in the order the router gave them.
//
// grid: (tokens, ML_OUT / 256), 256 threads.
__global__ void ml_sum(
    const float* __restrict__ partial, const int* __restrict__ ids, int row0,
    float* __restrict__ out
) {
    const int t = blockIdx.x, n = blockIdx.y * 256 + threadIdx.x;
    // Every load is out before the first of them is waited for.
    float part[ML_TOPK];
    bool there[ML_TOPK];
    #pragma unroll
    for (int k = 0; k < ML_TOPK; ++k) {
        part[k] = partial[((long long)t * ML_TOPK + k) * ML_OUT + n];
        there[k] = ids[(row0 + t) * ML_TOPK + k] >= 0;
    }
    __syncwarp();
    float v = 0.0f;
    #pragma unroll
    for (int k = 0; k < ML_TOPK; ++k)
        if (there[k]) v += part[k];
    out[(long long)(row0 + t) * ML_OUT + n] = v;
}

}  // extern "C"
