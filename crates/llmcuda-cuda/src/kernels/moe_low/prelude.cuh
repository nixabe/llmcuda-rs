// Routed experts in the low-bit ggml formats, for one compile-time shape:
// the launcher (`source.rs`) defines ML_K, ML_FF, ML_OUT, ML_EXPERTS,
// ML_TOPK, ML_GATED, ML_LIMIT, ML_SUMS and the block shapes ahead of this.

// Format codes, `LowFormat::code`.
#define ML_IQ2XXS 0
#define ML_IQ2S   1
#define ML_IQ3XXS 2
#define ML_IQ3S   3
#define ML_IQ4XS  4
#define ML_Q4K    5

__device__ __forceinline__ float ml_half(unsigned short bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

__device__ __forceinline__ float ml_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

// What the down projection contracts, of one row's gate and up sums.
//
// Gated: `ggml_compute_forward_swiglu_clamp_f32` (llama.cpp,
// `ggml/src/ggml-cpu/ops.cpp`), or plain SwiGLU at no limit. Ungated:
// `relu(up)^2`.
__device__ __forceinline__ float ml_activate(float g, float u) {
#if ML_GATED
#if ML_CLAMPED
    g = fminf(g, ML_LIMIT);
    u = fminf(fmaxf(u, -ML_LIMIT), ML_LIMIT);
#endif
    return g / (1.0f + expf(-g)) * u;
#else
    u = fmaxf(u, 0.0f);
    return u * u;
#endif
}
