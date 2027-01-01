// What a wide `qwen4exp` pass runs in one launch where it had two
// (`qwen4_wide.rs`): the Gated DeltaNet's gated norm, writing binary16, which
// is what the next projection reads.

__device__ __forceinline__ unsigned int q4w_half(float v) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
    return h;
}

// Four adjacent elements as binary16, rounded to nearest even: `hg_to_half`'s
// rounding.
__device__ __forceinline__ uint2 q4w_half4(float4 v) {
    return make_uint2(q4w_half(v.x) | (q4w_half(v.y) << 16),
                      q4w_half(v.z) | (q4w_half(v.w) << 16));
}

// The Rust kernels' sigmoid: no multiply of `expf` fused into the sum.
__device__ __forceinline__ float q4w_sigmoid(float v) {
    return 1.0f / __fadd_rn(1.0f, expf(-v));
}

extern "C" {

// The Gated DeltaNet's output gate, `q4_rms_norm_sigmoid_rows`, as binary16:
// `sigmoid(gate) * (x / rms(x) * weight)` over rows of 128, the operand of
// the output projection. Neither the norm nor the product is written in fp32.
//
// That kernel's arithmetic to the bit, its summation order included: four
// warps an element a thread, each summed by shuffles sixteen apart, then
// eight, four, two and one, the four sums added in order. Here a warp has
// the row, four elements a lane, so the first three steps are four, two and
// one lanes apart and the last two inside a lane; there is no barrier.
//
// grid: (ceil(rows / warps a block)).
__global__ void q4w_norm_sigmoid_half(
    const float* __restrict__ x, const float* __restrict__ weight,
    const float* __restrict__ gate, unsigned short* __restrict__ out_half, int rows, float eps
) {
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    long long at = (long long)row * 128 + lane * 4;
    float4 v = *(const float4*)(x + at);
    float4 q = make_float4(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y),
                           __fmul_rn(v.z, v.z), __fmul_rn(v.w, v.w));
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        q.x += __shfl_down_sync(0xffffffff, q.x, off);
        q.y += __shfl_down_sync(0xffffffff, q.y, off);
        q.z += __shfl_down_sync(0xffffffff, q.z, off);
        q.w += __shfl_down_sync(0xffffffff, q.w, off);
    }
    float part = (q.x + q.z) + (q.y + q.w);
    float total = __shfl_sync(0xffffffff, part, 0);
    total += __shfl_sync(0xffffffff, part, 8);
    total += __shfl_sync(0xffffffff, part, 16);
    total += __shfl_sync(0xffffffff, part, 24);
    float inv = 1.0f / sqrtf(total / 128.0f + eps);
    float4 w = *(const float4*)(weight + lane * 4);
    float4 g = *(const float4*)(gate + at);
    *(uint2*)(out_half + at) = q4w_half4(make_float4(
        q4w_sigmoid(g.x) * (v.x * inv * w.x), q4w_sigmoid(g.y) * (v.y * inv * w.y),
        q4w_sigmoid(g.z) * (v.z * inv * w.z), q4w_sigmoid(g.w) * (v.w * inv * w.w)));
}

}  // extern "C"
