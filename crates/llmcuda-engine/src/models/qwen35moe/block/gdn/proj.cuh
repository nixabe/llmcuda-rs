
extern "C" {

// Sum across one warp, leaving the total in every lane.
//
// `__shfl_xor_sync` rather than `__shfl_down_sync` because every lane needs the
// result in the projection kernels' epilogue guard-free form; the butterfly
// costs the same five instructions.
__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

// Reinterpret two little-endian bytes as an IEEE half and widen to float.
//
// Copied verbatim from `llmcuda_cuda::kernels::dequant`. NVRTC compiles from a
// string with no include path, so <cuda_fp16.h> is unreachable and
// `__half2float` is not available; `cvt.f32.f16` is the same hardware
// conversion it lowers to.
__device__ __forceinline__ float load_half_le(const unsigned char* p) {
    unsigned short bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

// out[t][n] = sum_k weight[n][k] * x[t][k], with `weight` a Q8_0 GGUF tensor.
//
// A GGUF tensor with dims [K, N] is N rows of K contiguous elements — ne[0] is
// the input width — so row n starts at byte `n * (K/32) * 34`. That is the
// whole of the layout convention `docs/ORACLE.md` section 6.1 proves, applied.
//
// grid: (ceil(N / warps), tokens). block: (32, warps) — one warp per output
// row, one lane per element within a Q8_0 block.
//
// fp32 accumulation against dequantized weights, deliberately: see the module
// docs on what llama.cpp does instead.
__global__ void gdn_proj_q8_0(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    int k_dim,
    int n_rows
) {
    int lane = threadIdx.x;
    int n    = blockIdx.x * blockDim.y + threadIdx.y;
    if (n >= n_rows) return;
    int t = blockIdx.y;

    int blocks = k_dim / 32;
    const unsigned char* row = weight + (long long)n * blocks * 34;
    const float* xr = x + (long long)t * k_dim;

    float acc = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const unsigned char* blk = row + (long long)b * 34;
        float d = load_half_le(blk);
        signed char q = (signed char)blk[2 + lane];
        acc += (float)q * d * xr[b * 32 + lane];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[(long long)t * n_rows + n] = acc;
    }
}

// -------------------------------------------------------------------------
// The same projection over the formats a community quant produces.
// -------------------------------------------------------------------------
//
// `attn_qkv`, `attn_gate` and `ssm_out` are Q8_0 in both shipped files; these
// readers are what lets a uniformly quantized community file load its
// projections too.
//
// **These are separate entry points, not arms of `gdn_proj_q8_0`.** Same rule
// the MoE prologue arrived at the expensive way (`40f7fc6`, -5.05%): a
// runtime format inside a hot `__forceinline__` body is a shared resource and
// the formats already there pay for the new ones. `gdn_proj_q8_0` and the
// `gdn_proj_q8_0_t*` tiles are untouched, which is checkable rather than
// assertable.
//
// **They are deliberately plain**, and slower than the Q8_0 path by more than
// the unpacking costs: one warp per (row, token) with no token tile, so the
// weight is re-read once per token. At prefill that is the 59.1% the tiled
// kernels exist to avoid. A community file pays it. That is the documented
// trade -- these formats have no route to the int8 repack either, so a file
// storing projections this way was always going to be slow, and the choice
// here is between slow and not loading at all.
//
// Each lane walks `i = lane, lane + 32, ...` and unpacks one element at a
// time, re-reading the block header per element. That is wasteful and it is
// the point: a scalar unpacker straight off `ggml-quants.c` is the form whose
// correctness can be read, and no shipped file reaches it.

// Q4_0: 32 elements per 18-byte block. Element `e` and `e + 16` share byte
// `e`, low nibble first, and the codes are centred by -8.
__device__ __forceinline__ float gdn_dq_q4_0(const unsigned char* row, int i) {
    const unsigned char* blk = row + (long long)(i >> 5) * 18;
    int e = i & 31;
    unsigned int q = blk[2 + (e & 15)];
    int code = (e < 16) ? (int)(q & 0xFu) : (int)(q >> 4);
    return (float)(code - 8) * load_half_le(blk);
}

// Q8_0: 32 elements per 34-byte block, read signed.
__device__ __forceinline__ float gdn_dq_q8_0(const unsigned char* row, int i) {
    const unsigned char* blk = row + (long long)(i >> 5) * 34;
    return (float)(signed char)blk[2 + (i & 31)] * load_half_le(blk);
}

// Q6_K: 256 elements per **210** bytes. Not 224 -- the MoE stacks are
// re-strided on upload for an `int4` staging load, and these are aliased out
// of the arena exactly as the file holds them, so the stride is the file's.
__device__ __forceinline__ float gdn_dq_q6_k(const unsigned char* row, int i) {
    const unsigned char* sb = row + (long long)(i >> 8) * 210;
    int r    = i & 255;
    int half = r >> 7;
    int rr   = r & 127;
    int grp  = rr >> 5;
    int l    = rr & 31;
    const unsigned char* ql = sb + half * 64;
    const unsigned char* qh = sb + 128 + half * 32;
    const signed char*   sc = (const signed char*)(sb + 192 + half * 8);
    unsigned int q = ql[(grp & 1) ? l + 32 : l];
    int lo = (grp < 2) ? (int)(q & 0xFu) : (int)(q >> 4);
    int code = lo | ((int)((qh[l] >> (2 * grp)) & 3u) << 4);
    // Operand order `(d * sc) * q`, as `dequantize_row_q6_K` evaluates it.
    return load_half_le(sb + 208) * (float)sc[(l >> 4) + 2 * grp]
         * (float)(code - 32);
}

// `get_scale_min_k4` from `ggml-quants.c`: eight 6-bit scale/min pairs in
// twelve bytes. The `j >= 4` branch takes its high bits from a *different*
// byte than its low nibble, and reading it as the `j < 4` branch yields
// scales up to 4x too small -- finite and plausible, so it gets a
// differential rather than an eyeball.
__device__ __forceinline__ void gdn_scale_min_k4(
    int j, const unsigned char* q, int* sc, int* m
) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// Q4_K (144 B) and Q5_K (176 B), affine: `d*sc*code - dmin*m`. `HIGH` selects
// Q5_K, whose fifth bit lives in a 32-byte plane indexed by `l` with the bit
// position moving instead of the byte.
//
// The subtraction is pinned with `mul.rn`/`sub.rn`: nvcc contracts `a*b - c`
// into an FMA, which rounds once where the reference rounds twice, and that
// is a divergence in the weight itself. Inline PTX because NVRTC compiles
// from a string with no include path.
__device__ __forceinline__ float gdn_affine(float d1, int code, float m1) {
    float c = (float)code;
    float t, r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(d1), "f"(c));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(t), "f"(m1));
    return r;
}

__device__ __forceinline__ float gdn_dq_k_affine(
    const unsigned char* row, int i, int high
) {
    int sbb = high ? 176 : 144;
    int qsb = high ? 48 : 16;
    const unsigned char* sb = row + (long long)(i >> 8) * sbb;
    int r   = i & 255;
    int g   = r >> 6;
    int sub = (r >> 5) & 1;
    int l   = r & 31;
    int js  = 2 * g + sub;

    int sc, m;
    gdn_scale_min_k4(js, sb + 4, &sc, &m);
    unsigned int byte = sb[qsb + g * 32 + l];
    int code = (int)(sub ? (byte >> 4) : (byte & 0xFu));
    if (high) code |= (int)((sb[16 + l] >> js) & 1u) << 4;
    return gdn_affine(load_half_le(sb) * (float)sc, code,
                      load_half_le(sb + 2) * (float)m);
}

__device__ __forceinline__ float gdn_dq_q4_k(const unsigned char* row, int i) {
    return gdn_dq_k_affine(row, i, 0);
}

__device__ __forceinline__ float gdn_dq_q5_k(const unsigned char* row, int i) {
    return gdn_dq_k_affine(row, i, 1);
}

__device__ __forceinline__ float gdn_dq_f16(const unsigned char* row, int i) {
    return load_half_le(row + (long long)i * 2);
}

// bf16 is the top 16 bits of an fp32, so widening is a shift -- no table, no
// rounding, and it is exact.
__device__ __forceinline__ float gdn_dq_bf16(const unsigned char* row, int i) {
    const unsigned char* p = row + (long long)i * 2;
    unsigned int bits = ((unsigned int)p[1] << 24) | ((unsigned int)p[0] << 16);
    return __int_as_float((int)bits);
}

// One warp per output row, one token per `blockIdx.y`, lane-strided over the
// contraction. `ROW_BYTES` is the row stride in bytes as a function of
// `k_dim`, because it differs per format and a wrong stride reads a plausible
// neighbouring row rather than faulting.
#define GDN_PROJ_QUANT(NAME, DQ, ROW_BYTES)                                  \
extern "C" __global__ void NAME(                                             \
    const unsigned char* __restrict__ weight,                                \
    const float* __restrict__ x,                                             \
    float* __restrict__ out,                                                 \
    int k_dim,                                                               \
    int n_rows                                                               \
) {                                                                          \
    int lane = threadIdx.x;                                                  \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                        \
    if (n >= n_rows) return;                                                 \
    int t = blockIdx.y;                                                      \
                                                                             \
    const unsigned char* row = weight + (long long)n * (ROW_BYTES);          \
    const float* xr = x + (long long)t * k_dim;                              \
                                                                             \
    float acc = 0.0f;                                                        \
    for (int i = lane; i < k_dim; i += 32) {                                 \
        acc += DQ(row, i) * xr[i];                                           \
    }                                                                        \
    acc = warp_reduce_sum(acc);                                              \
    if (lane == 0) {                                                         \
        out[(long long)t * n_rows + n] = acc;                                \
    }                                                                        \
}

GDN_PROJ_QUANT(gdn_proj_qgeneric_q8_0, gdn_dq_q8_0, (long long)(k_dim / 32) * 34)
GDN_PROJ_QUANT(gdn_proj_qgeneric_q4_0, gdn_dq_q4_0, (long long)(k_dim / 32) * 18)
GDN_PROJ_QUANT(gdn_proj_qgeneric_q6_k, gdn_dq_q6_k, (long long)(k_dim / 256) * 210)
GDN_PROJ_QUANT(gdn_proj_qgeneric_q4_k, gdn_dq_q4_k, (long long)(k_dim / 256) * 144)
GDN_PROJ_QUANT(gdn_proj_qgeneric_q5_k, gdn_dq_q5_k, (long long)(k_dim / 256) * 176)
GDN_PROJ_QUANT(gdn_proj_qgeneric_f16,  gdn_dq_f16,  (long long)k_dim * 2)
GDN_PROJ_QUANT(gdn_proj_qgeneric_bf16, gdn_dq_bf16, (long long)k_dim * 2)

