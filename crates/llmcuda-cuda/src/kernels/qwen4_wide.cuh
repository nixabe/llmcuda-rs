// What a wide `qwen4exp` pass runs in one launch where it had two or three
// (`qwen4_wide.rs`): the stream combine with the next mixer's norm, that
// mixer's output, and the Gated DeltaNet's gated norm, each writing binary16
// where the next projection or block reads binary16.

// `q4w_combine_norm` is launched with a word a warp.
extern __shared__ float q4w_shared[];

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

// A block's output added to every stream's row of the residual, in place,
// and the row's RMS norm under `weight` as binary16: the operand of the
// mixer's projections. The fp32 rows are not written. `inv_rms` is left with
// each row's factor, from which `q4w_mix_gate` makes the same fp32 values
// again out of the residual, for a quarter of the traffic of storing them.
//
// grid: (positions * streams). `hidden <= 4 * blockDim.x`, a multiple of
// four: a thread holds its four floats across the reduction, so the residual
// is read once and written once.
__global__ void q4w_combine_norm(
    float* __restrict__ residual, const float* __restrict__ output,
    const float* __restrict__ inject, const float* __restrict__ weight,
    float* __restrict__ inv_rms, unsigned short* __restrict__ out_half,
    int width, int streams, int inject_stride, int inject_offset, float eps
) {
    int row = blockIdx.x;
    int t = row / streams;
    int s = row % streams;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int warps = blockDim.x >> 5;
    long long at = (long long)row * width + tid * 4;
    bool mine = tid * 4 < width;

    float gain = inject[(long long)t * inject_stride + inject_offset + s];
    float w = 2.0f * (1.0f / (1.0f + expf(-gain)));
    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sq = 0.0f;
    if (mine) {
        r = *(const float4*)(residual + at);
        float4 o = *(const float4*)(output + (long long)t * width + tid * 4);
        r.x += o.x * w;
        r.y += o.y * w;
        r.z += o.z * w;
        r.w += o.w * w;
        *(float4*)(residual + at) = r;
        sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffff, sq, off);
    if (lane == 0) q4w_shared[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float v = lane < warps ? q4w_shared[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, off);
        if (lane == 0) {
            float inv = rsqrtf(v / (float)width + eps);
            q4w_shared[0] = inv;
            inv_rms[row] = inv;
        }
    }
    __syncthreads();
    float inv = q4w_shared[0];
    if (mine) {
        float4 g = *(const float4*)(weight + (long long)s * width + tid * 4);
        *(uint2*)(out_half + at) = q4w_half4(make_float4(
            r.x * inv * g.x, r.y * inv * g.y, r.z * inv * g.z, r.w * inv * g.w));
    }
}

// Positions a block of `q4w_mix_gate` walks on one read of its weights.
#define Q4W_MIX_POSITIONS 4

// The mixer's output, `q4_mix_gate`'s, from the residual `q4w_combine_norm`
// left: per position and channel, the mean over streams of the normalized
// residual times sigmoid(gate). Each product and sum is rounded by itself,
// as that kernel's are. `mixed_half`, when not null, is given the same in
// binary16, which is what the block it goes to contracts.
//
// grid: (ceil(hidden / (4 * blockDim.x)), ceil(positions / Q4W_MIX_POSITIONS)),
// a thread four channels. `streams <= 4`.
__global__ void q4w_mix_gate(
    const float* __restrict__ residual, const float* __restrict__ weight,
    const float* __restrict__ inv_rms, const float* __restrict__ gate,
    float* __restrict__ mixed, unsigned short* __restrict__ mixed_half,
    int positions, int hidden, int streams, float inv
) {
    int j = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (j >= hidden) return;
    float4 w[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s)
        if (s < streams) w[s] = *(const float4*)(weight + s * hidden + j);
    #pragma unroll 1
    for (int k = 0; k < Q4W_MIX_POSITIONS; ++k) {
        int t = blockIdx.y * Q4W_MIX_POSITIONS + k;
        if (t >= positions) return;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s < streams) {
                long long row = (long long)t * streams + s;
                float4 r = *(const float4*)(residual + row * hidden + j);
                float4 g = *(const float4*)(gate + row * hidden + j);
                float n = inv_rms[row];
                acc.x = __fadd_rn(acc.x, __fmul_rn(r.x * n * w[s].x, q4w_sigmoid(g.x)));
                acc.y = __fadd_rn(acc.y, __fmul_rn(r.y * n * w[s].y, q4w_sigmoid(g.y)));
                acc.z = __fadd_rn(acc.z, __fmul_rn(r.z * n * w[s].z, q4w_sigmoid(g.z)));
                acc.w = __fadd_rn(acc.w, __fmul_rn(r.w * n * w[s].w, q4w_sigmoid(g.w)));
            }
        }
        float4 m = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
        *(float4*)(mixed + (long long)t * hidden + j) = m;
        if (mixed_half) *(uint2*)(mixed_half + (long long)t * hidden + j) = q4w_half4(m);
    }
}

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
