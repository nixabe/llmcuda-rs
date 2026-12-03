// The kernel dialect, as this backend supplies it.
//
// `llmcuda-backend` fixes one source dialect for every backend: device C++
// with `extern "C" __global__` entry points. On CUDA the compiler knows that
// dialect itself. Here the compiler is clang in HIP mode driven through
// comgr, which knows the attributes and nothing else — the spellings a
// kernel actually writes come from HIP's headers, and those ship with the
// SDK rather than with the driver. This file is those spellings, written
// against the same compiler builtins and device-library entry points HIP's
// own headers use (hip/amd_detail/amd_hip_runtime.h, amd_device_functions.h
// and amd_warp_functions.h, ROCm 7.1), and force-included ahead of every
// kernel source.
//
// It holds what has been compiled and run on a device, not everything a CUDA
// kernel may write. Add a spelling here together with a check in
// tests/dialect.rs.
//
// One thing no header can paper over: integer widths follow the host's ABI,
// so `long` is 32 bits when the engine runs on Windows and 64 on Linux.
// Kernel parameter lists are written in `int` and `long long`.

#ifndef LLMCUDA_HIP_RUNTIME_H
#define LLMCUDA_HIP_RUNTIME_H

#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __global__ __attribute__((global))
#define __constant__ __attribute__((constant))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#if !defined(__has_feature) || !__has_feature(cuda_noinline_keyword)
#define __noinline__ __attribute__((noinline))
#endif

// ---- where a thread is ------------------------------------------------------

extern "C" __device__ __attribute__((const)) __SIZE_TYPE__ __ockl_get_local_id(unsigned int);
extern "C" __device__ __attribute__((const)) __SIZE_TYPE__ __ockl_get_group_id(unsigned int);
extern "C" __device__ __attribute__((const)) __SIZE_TYPE__ __ockl_get_local_size(unsigned int);
extern "C" __device__ __attribute__((const)) __SIZE_TYPE__ __ockl_get_num_groups(unsigned int);

#define __LLMCUDA_COORDINATE(AXIS, DIMENSION, QUERY)                                    \
  __declspec(property(get = __get_##AXIS)) unsigned int AXIS;                           \
  __device__ __forceinline__ unsigned int __get_##AXIS() const {                        \
    return (unsigned int)QUERY(DIMENSION);                                              \
  }
#define __LLMCUDA_COORDINATES(NAME, QUERY)                                              \
  struct NAME {                                                                         \
    __LLMCUDA_COORDINATE(x, 0, QUERY)                                                   \
    __LLMCUDA_COORDINATE(y, 1, QUERY)                                                   \
    __LLMCUDA_COORDINATE(z, 2, QUERY)                                                   \
  }

__LLMCUDA_COORDINATES(__llmcuda_threadIdx_t, __ockl_get_local_id);
__LLMCUDA_COORDINATES(__llmcuda_blockIdx_t, __ockl_get_group_id);
__LLMCUDA_COORDINATES(__llmcuda_blockDim_t, __ockl_get_local_size);
__LLMCUDA_COORDINATES(__llmcuda_gridDim_t, __ockl_get_num_groups);

#undef __LLMCUDA_COORDINATES
#undef __LLMCUDA_COORDINATE

extern const __device__ __attribute__((weak)) __llmcuda_threadIdx_t threadIdx;
extern const __device__ __attribute__((weak)) __llmcuda_blockIdx_t blockIdx;
extern const __device__ __attribute__((weak)) __llmcuda_blockDim_t blockDim;
extern const __device__ __attribute__((weak)) __llmcuda_gridDim_t gridDim;

// ---- a block acting together ------------------------------------------------

// A barrier for the block, fenced so that what was written to shared and
// global memory before it is what is read after it.
__device__ __forceinline__ __attribute__((convergent)) void __syncthreads() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

// ---- a wave acting together -------------------------------------------------

// Threads that execute in lockstep: a wavefront. 32 on the RDNA cards this
// backend was brought up on, 64 on others; a kernel that reduces across one
// is written for a width and must check it.
__device__ const struct __llmcuda_warpSize_t final {
  __device__ __forceinline__ operator int() const noexcept {
    return __builtin_amdgcn_wavefrontsize();
  }
} warpSize{};

__device__ __forceinline__ unsigned int __llmcuda_lane_id() {
  if ((int)warpSize == 32) return __builtin_amdgcn_mbcnt_lo(-1, 0);
  return __builtin_amdgcn_mbcnt_hi(-1, __builtin_amdgcn_mbcnt_lo(-1, 0));
}

// Read `var` as lane `index` of this wave holds it. One 32-bit value: a
// wider one is two of these, and nothing here pretends otherwise.
template <typename T> __device__ __forceinline__ T __llmcuda_read_lane(T var, int index) {
  static_assert(sizeof(T) == 4, "a wave shuffle moves one 32-bit value");
  return __builtin_bit_cast(
      T, __builtin_amdgcn_ds_bpermute(index << 2, __builtin_bit_cast(int, var)));
}

// The `_sync` shuffles. Lanes of a wave do not make independent progress, so
// the mask a caller passes to say which lanes take part has nothing to
// select and is not read. A source lane outside the caller's `width`-wide
// segment yields the caller's own value, as on CUDA.

template <typename T>
__device__ __forceinline__ T __shfl_sync(unsigned int, T var, int src_lane, int width = warpSize) {
  int self = (int)__llmcuda_lane_id();
  return __llmcuda_read_lane(var, (src_lane & (width - 1)) + (self & ~(width - 1)));
}

template <typename T>
__device__ __forceinline__ T __shfl_up_sync(unsigned int, T var, unsigned int delta,
                                            int width = warpSize) {
  int self = (int)__llmcuda_lane_id();
  int index = self - (int)delta;
  return __llmcuda_read_lane(var, index < (self & ~(width - 1)) ? self : index);
}

template <typename T>
__device__ __forceinline__ T __shfl_down_sync(unsigned int, T var, unsigned int delta,
                                              int width = warpSize) {
  int self = (int)__llmcuda_lane_id();
  int index = self + (int)delta;
  return __llmcuda_read_lane(var, (int)((self & (width - 1)) + delta) >= width ? self : index);
}

template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned int, T var, int lane_mask,
                                             int width = warpSize) {
  int self = (int)__llmcuda_lane_id();
  int index = self ^ lane_mask;
  return __llmcuda_read_lane(var, index >= ((self + width) & ~(width - 1)) ? self : index);
}

#endif  // LLMCUDA_HIP_RUNTIME_H
