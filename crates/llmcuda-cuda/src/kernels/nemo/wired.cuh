// Rows of floats from one card to another that works on the same narrow pass,
// a word at a time (`comm/words.cuh`).

// `count` floats of `x` for the other card. A thread four of them.
// grid: (ceil(count / 1024)); block: 256.
extern "C" __global__ void nemo_leave(const float* __restrict__ x, const WireOut to,
                                      long long count) {
    const long long first = (long long)blockIdx.x * 1024 + threadIdx.x;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = first + 256 * j < count ? x[first + 256 * j] : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        if (first + 256 * j < count) wire_put(to, first + 256 * j, __float_as_uint(v[j]));
}

// Rows `[rows][k]` of `from` into the planes, `k` a multiple of 32, as
// `muse_quant22` those of an array.
// grid: (ceil(k / 256), rows); block: 256.
extern "C" __global__ void __launch_bounds__(256) nemo_take_planes(const WireIn from,
                                                                   MUSE_Q22_PARAMS, int k) {
    const int e = blockIdx.x * 256 + threadIdx.x;
    if (e >= k) return;
    const long long at = (long long)blockIdx.y * k + e;
    u32 word[1];
    // A warp stores all of its block or none of it.
    if (!wire_get(from, at, 1, at + 1, word)) word[0] = 0;
    muse_q22_put(q_hi, q_mid, q_lo, q_d, q_sum, at, __uint_as_float(word[0]));
}
