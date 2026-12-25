// What the Hy4.1 trunk kernels share. NVRTC compiles from a string with no
// include path, so the binary16 conversions are inline PTX and infinity is
// spelled here.

#define H4_INF (__int_as_float(0x7f800000))

// Residual streams.
#define H4_STREAMS 4

__device__ __forceinline__ float h4_widen(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ unsigned short h4_narrow(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

// Sum over the warp, the same butterfly wherever it runs: replicated work on
// two cards adds in one order and gives the same bits.
__device__ __forceinline__ float h4_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float h4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float h4_silu(float x) { return x / (1.0f + expf(-x)); }

// Sum of `N` values over a block of `WARPS` warps, in warp order. `shared`
// holds `WARPS * N` floats. Every thread returns the sums.
template <int WARPS, int N>
__device__ __forceinline__ void h4_block_sum(float (&v)[N], float* shared) {
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        v[i] = h4_warp_sum(v[i]);
        if (lane == 0) shared[i * WARPS + warp] = v[i];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        // One lane a warp's sum, then the butterfly over the lanes.
        float s = lane < WARPS ? shared[i * WARPS + lane] : 0.0f;
        v[i] = h4_warp_sum(s);
    }
    __syncthreads();
}
