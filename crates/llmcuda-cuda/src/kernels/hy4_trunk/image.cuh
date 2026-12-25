// What an image adds to a pass: its rows in place of tokens' embeddings, and
// the norm between the tower that makes them and its projector.

// fp32 rows of consecutive positions, each written to all of `copies`
// streams, as `h4_embed` writes a token's.
extern "C" __global__ void h4_place(const float* __restrict__ rows, float* __restrict__ out, int n,
                                    int copies) {
    const long long t = blockIdx.x;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        for (int s = 0; s < copies; ++s) out[(t * copies + s) * n + j] = rows[t * n + j];
}

// `h4_norm` over binary16 rows. A row's largest elements square past what
// binary16 holds, so the sum is in fp32.
extern "C" __global__ void h4_norm_half(const unsigned short* __restrict__ x,
                                        const float* __restrict__ weight,
                                        unsigned short* __restrict__ out, int n, float eps) {
    __shared__ float sh[8];
    const long long row = (long long)blockIdx.x * n;
    float sq[1] = { 0.0f };
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float v = h4_widen(x[row + j]);
        sq[0] += v * v;
    }
    h4_block_sum<8, 1>(sq, sh);
    const float unit = 1.0f / sqrtf(sq[0] / n + eps);
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        out[row + j] = h4_narrow(h4_widen(x[row + j]) * unit * weight[j]);
}
