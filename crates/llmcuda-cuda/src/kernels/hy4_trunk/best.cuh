// The largest logit of each row and where it is, the lowest index of equals:
// `[rows][2]`, the value's bits and the index. A card that has a part of the
// vocabulary gives its part's, so the value is needed to tell the parts'
// apart.
//
// A block a (row, slice), then a block a row over the slices' bests.
#define H4_BEST_SLICES 64

struct H4Best {
    float v;
    int at;
};

__device__ __forceinline__ H4Best h4_better(H4Best a, H4Best b) {
    bool other = b.v > a.v || (b.v == a.v && b.at < a.at);
    a.v = other ? b.v : a.v;
    a.at = other ? b.at : a.at;
    return a;
}

__device__ __forceinline__ H4Best h4_warp_best(H4Best b) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        H4Best other = { __shfl_xor_sync(0xffffffffu, b.v, o), __shfl_xor_sync(0xffffffffu, b.at, o) };
        b = h4_better(b, other);
    }
    return b;
}

extern "C" __global__ void h4_best_slices(const float* __restrict__ logits, float* __restrict__ part_v,
                                          int* __restrict__ part_at, int n) {
    __shared__ float sh_v[8];
    __shared__ int sh_at[8];
    int slice = blockIdx.x, row = blockIdx.y;
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* v = logits + (long long)row * n;
    H4Best best = { -H4_INF, 0x7fffffff };
    for (int j = slice * blockDim.x + threadIdx.x; j < n; j += H4_BEST_SLICES * blockDim.x) {
        H4Best one = { v[j], j };
        best = h4_better(best, one);
    }
    best = h4_warp_best(best);
    if (lane == 0) {
        sh_v[warp] = best.v;
        sh_at[warp] = best.at;
    }
    __syncthreads();
    if (warp == 0) {
        H4Best one = { lane < 8 ? sh_v[lane] : -H4_INF, lane < 8 ? sh_at[lane] : 0x7fffffff };
        one = h4_warp_best(one);
        if (lane == 0) {
            part_v[row * H4_BEST_SLICES + slice] = one.v;
            part_at[row * H4_BEST_SLICES + slice] = one.at;
        }
    }
}

extern "C" __global__ void h4_best(const float* __restrict__ part_v, const int* __restrict__ part_at,
                                   int* __restrict__ out) {
    int row = blockIdx.x, lane = threadIdx.x;
    H4Best best = { -H4_INF, 0x7fffffff };
    #pragma unroll
    for (int k = 0; k < H4_BEST_SLICES / 32; ++k) {
        int i = row * H4_BEST_SLICES + k * 32 + lane;
        H4Best one = { part_v[i], part_at[i] };
        best = h4_better(best, one);
    }
    best = h4_warp_best(best);
    if (lane == 0) {
        out[2 * row] = __float_as_int(best.v);
        out[2 * row + 1] = best.at;
    }
}
