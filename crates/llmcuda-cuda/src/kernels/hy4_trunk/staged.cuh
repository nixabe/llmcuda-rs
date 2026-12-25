// The product of one row by the matrices that read it, with what makes the
// row out of the launch before's output done in front, by every block for
// itself and into its shared memory: a launch less, for work that is little
// beside the weights a block reads. The row has the bits that `h4_norm` and
// `h4_join` give it, so a pass of one row and one of several agree.

#define H4_STAGED_MOST 3072  // columns

// `h4_norm`'s row: x / rms(x) * weight. Its sum is over the warps of a block
// of 256 threads, of which each thread here stands for two.
struct H4Normed {
    float *row, *sh;
    const float *x, *weight;
    int n;
    float eps;
    __device__ __forceinline__ void stage() const {
        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float sq = 0.0f;
            for (int j = tid + 128 * half; j < n; j += 256) sq += x[j] * x[j];
            sq = h4_warp_sum(sq);
            if (lane == 0) sh[warp + 4 * half] = sq;
        }
        __syncthreads();
        const float sum = h4_warp_sum(lane < 8 ? sh[lane] : 0.0f);
        const float unit = 1.0f / sqrtf(sum / n + eps);
        for (int j = tid; j < n; j += 128) row[j] = x[j] * unit * weight[j];
        __syncthreads();
    }
    __device__ __forceinline__ float4 at(int, int e) const { return *(const float4*)(row + e); }
};

// `h4_join`'s row. Only the shared expert's channels are made; the routed
// experts' are read where they are, which is cheaper than for every block to
// copy them.
struct H4Joined {
    float* row;
    const float *gate_up, *routed;
    int width, latent;
    __device__ __forceinline__ void stage() const {
        for (int j = 4 * threadIdx.x; j < width; j += 512) {
            const float4 g = *(const float4*)(gate_up + j);
            const float4 u = *(const float4*)(gate_up + width + j);
            *(float4*)(row + j) = make_float4(h4_silu(g.x) * u.x, h4_silu(g.y) * u.y,
                                              h4_silu(g.z) * u.z, h4_silu(g.w) * u.w);
        }
        __syncthreads();
    }
    __device__ __forceinline__ float4 at(int, int e) const {
        if (e < width) return *(const float4*)(row + e);
        if (e < width + latent) return *(const float4*)(routed + e - width);
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
};

extern "C" __global__ void h4_gemv_normed(
    const float* __restrict__ x, const float* __restrict__ weight, float eps, H4_GEMV_ARGS) {
    __shared__ __align__(16) float row[H4_STAGED_MOST];
    __shared__ float sh[8];
    const H4Stack of = H4_GEMV_STACK;
    H4Normed from;
    from.row = row;
    from.sh = sh;
    from.x = x;
    from.weight = weight;
    from.n = k_dim;
    from.eps = eps;
    h4_gemv_body<1, 8>(of, from, k_dim, n_rows, n_tokens);
}

extern "C" __global__ void h4_gemv_joined(
    const float* __restrict__ gate_up, const float* __restrict__ routed, int width, int latent,
    H4_GEMV_ARGS) {
    __shared__ __align__(16) float row[H4_STAGED_MOST];
    const H4Stack of = H4_GEMV_STACK;
    H4Joined from;
    from.row = row;
    from.gate_up = gate_up;
    from.routed = routed;
    from.width = width;
    from.latent = latent;
    h4_gemv_body<1, 8>(of, from, k_dim, n_rows, n_tokens);
}
