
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

// Coalesced, token-tiled projections for Q6_K, Q5_K, Q4_K and bf16.
//
// Each lane walks `i = lane, lane + 32, ...` in strictly ascending order and
// evaluates the identical per-element dequantization formula as
// `gdn_proj_qgeneric_*`, so every output is bit-identical to `gdn_proj_f32`
// while hoisting superblock headers (`d`, `dmin`, `ql`, `qh`, `qs`) once per
// superblock and reusing each weight across `TT` tokens.
#define GDN_PROJ_Q6K_TILED(NAME, TT)                                          \
__global__ void NAME(                                                         \
    const unsigned char* __restrict__ weight,                                 \
    const float* __restrict__ x,                                              \
    float* __restrict__ out,                                                  \
    int k_dim,                                                                \
    int n_rows,                                                               \
    int n_tokens                                                              \
) {                                                                           \
    int lane = threadIdx.x;                                                   \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                         \
    if (n >= n_rows) return;                                                  \
    int t0 = blockIdx.y * (TT);                                               \
    if (t0 >= n_tokens) return;                                               \
                                                                              \
    int sbs = k_dim >> 8;                                                     \
    const unsigned char* row = weight + (long long)n * sbs * 210;             \
    int sc_base = lane >> 4;                                                  \
    float acc[TT];                                                            \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) acc[u] = 0.0f;                             \
                                                                              \
    if (t0 + (TT) <= n_tokens) {                                              \
        for (int b = 0; b < sbs; ++b) {                                       \
            const unsigned char* sb = row + (long long)b * 210;               \
            float d = load_half_le(sb + 208);                                 \
            _Pragma("unroll")                                                 \
            for (int half = 0; half < 2; ++half) {                            \
                const unsigned char* ql = sb + half * 64;                     \
                const unsigned char* qh = sb + 128 + half * 32;               \
                const signed char* sc =                                       \
                    (const signed char*)(sb + 192 + half * 8);                \
                unsigned int ql0 = ql[lane];                                  \
                unsigned int ql1 = ql[lane + 32];                             \
                unsigned int qhb = qh[lane];                                  \
                _Pragma("unroll")                                             \
                for (int grp = 0; grp < 4; ++grp) {                           \
                    unsigned int q = (grp & 1) ? ql1 : ql0;                   \
                    int lo = (grp < 2) ? (int)(q & 0xFu) : (int)(q >> 4);     \
                    int code = lo | ((int)((qhb >> (2 * grp)) & 3u) << 4);    \
                    float w = d * (float)sc[sc_base + 2 * grp]                \
                            * (float)(code - 32);                             \
                    int kidx = b * 256 + half * 128 + grp * 32 + lane;        \
                    _Pragma("unroll")                                         \
                    for (int u = 0; u < (TT); ++u) {                          \
                        acc[u] += w * x[(long long)(t0 + u) * k_dim + kidx];  \
                    }                                                         \
                }                                                             \
            }                                                                 \
        }                                                                     \
    } else {                                                                  \
        for (int b = 0; b < sbs; ++b) {                                       \
            const unsigned char* sb = row + (long long)b * 210;               \
            float d = load_half_le(sb + 208);                                 \
            _Pragma("unroll")                                                 \
            for (int half = 0; half < 2; ++half) {                            \
                const unsigned char* ql = sb + half * 64;                     \
                const unsigned char* qh = sb + 128 + half * 32;               \
                const signed char* sc =                                       \
                    (const signed char*)(sb + 192 + half * 8);                \
                unsigned int ql0 = ql[lane];                                  \
                unsigned int ql1 = ql[lane + 32];                             \
                unsigned int qhb = qh[lane];                                  \
                _Pragma("unroll")                                             \
                for (int grp = 0; grp < 4; ++grp) {                           \
                    unsigned int q = (grp & 1) ? ql1 : ql0;                   \
                    int lo = (grp < 2) ? (int)(q & 0xFu) : (int)(q >> 4);     \
                    int code = lo | ((int)((qhb >> (2 * grp)) & 3u) << 4);    \
                    float w = d * (float)sc[sc_base + 2 * grp]                \
                            * (float)(code - 32);                             \
                    int kidx = b * 256 + half * 128 + grp * 32 + lane;        \
                    _Pragma("unroll")                                         \
                    for (int u = 0; u < (TT); ++u) {                          \
                        float xv = (t0 + u < n_tokens)                        \
                            ? x[(long long)(t0 + u) * k_dim + kidx]           \
                            : 0.0f;                                           \
                        acc[u] += w * xv;                                     \
                    }                                                         \
                }                                                             \
            }                                                                 \
        }                                                                     \
    }                                                                         \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) {                                          \
        float sum = warp_reduce_sum(acc[u]);                                  \
        if (lane == 0 && t0 + u < n_tokens) {                                 \
            out[(long long)(t0 + u) * n_rows + n] = sum;                      \
        }                                                                     \
    }                                                                         \
}

#define GDN_PROJ_K_AFFINE_TILED(NAME, HIGH, TT)                               \
__global__ void NAME(                                                         \
    const unsigned char* __restrict__ weight,                                 \
    const float* __restrict__ x,                                              \
    float* __restrict__ out,                                                  \
    int k_dim,                                                                \
    int n_rows,                                                               \
    int n_tokens                                                              \
) {                                                                           \
    int lane = threadIdx.x;                                                   \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                         \
    if (n >= n_rows) return;                                                  \
    int t0 = blockIdx.y * (TT);                                               \
    if (t0 >= n_tokens) return;                                               \
                                                                              \
    int sbs = k_dim >> 8;                                                     \
    int sbb = (HIGH) ? 176 : 144;                                             \
    int qsb = (HIGH) ? 48 : 16;                                               \
    const unsigned char* row = weight + (long long)n * sbs * sbb;             \
    float acc[TT];                                                            \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) acc[u] = 0.0f;                             \
                                                                              \
    if (t0 + (TT) <= n_tokens) {                                              \
        for (int b = 0; b < sbs; ++b) {                                       \
            const unsigned char* sb = row + (long long)b * sbb;               \
            float d = load_half_le(sb);                                       \
            float dmin = load_half_le(sb + 2);                                \
            unsigned int qhb = (HIGH) ? sb[16 + lane] : 0u;                   \
            _Pragma("unroll")                                                 \
            for (int g = 0; g < 4; ++g) {                                     \
                unsigned int qbyte = sb[qsb + g * 32 + lane];                 \
                _Pragma("unroll")                                             \
                for (int sub = 0; sub < 2; ++sub) {                           \
                    int js = 2 * g + sub;                                     \
                    int sc, m;                                                \
                    gdn_scale_min_k4(js, sb + 4, &sc, &m);                    \
                    int code = (int)(sub ? (qbyte >> 4) : (qbyte & 0xFu));    \
                    if (HIGH) code |= (int)((qhb >> js) & 1u) << 4;           \
                    float w = gdn_affine(d * (float)sc, code,                 \
                                         dmin * (float)m);                    \
                    int kidx = b * 256 + g * 64 + sub * 32 + lane;            \
                    _Pragma("unroll")                                         \
                    for (int u = 0; u < (TT); ++u) {                          \
                        acc[u] += w * x[(long long)(t0 + u) * k_dim + kidx];  \
                    }                                                         \
                }                                                             \
            }                                                                 \
        }                                                                     \
    } else {                                                                  \
        for (int b = 0; b < sbs; ++b) {                                       \
            const unsigned char* sb = row + (long long)b * sbb;               \
            float d = load_half_le(sb);                                       \
            float dmin = load_half_le(sb + 2);                                \
            unsigned int qhb = (HIGH) ? sb[16 + lane] : 0u;                   \
            _Pragma("unroll")                                                 \
            for (int g = 0; g < 4; ++g) {                                     \
                unsigned int qbyte = sb[qsb + g * 32 + lane];                 \
                _Pragma("unroll")                                             \
                for (int sub = 0; sub < 2; ++sub) {                           \
                    int js = 2 * g + sub;                                     \
                    int sc, m;                                                \
                    gdn_scale_min_k4(js, sb + 4, &sc, &m);                    \
                    int code = (int)(sub ? (qbyte >> 4) : (qbyte & 0xFu));    \
                    if (HIGH) code |= (int)((qhb >> js) & 1u) << 4;           \
                    float w = gdn_affine(d * (float)sc, code,                 \
                                         dmin * (float)m);                    \
                    int kidx = b * 256 + g * 64 + sub * 32 + lane;            \
                    _Pragma("unroll")                                         \
                    for (int u = 0; u < (TT); ++u) {                          \
                        float xv = (t0 + u < n_tokens)                        \
                            ? x[(long long)(t0 + u) * k_dim + kidx]           \
                            : 0.0f;                                           \
                        acc[u] += w * xv;                                     \
                    }                                                         \
                }                                                             \
            }                                                                 \
        }                                                                     \
    }                                                                         \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) {                                          \
        float sum = warp_reduce_sum(acc[u]);                                  \
        if (lane == 0 && t0 + u < n_tokens) {                                 \
            out[(long long)(t0 + u) * n_rows + n] = sum;                      \
        }                                                                     \
    }                                                                         \
}

#define GDN_PROJ_BF16_TILED(NAME, TT)                                         \
__global__ void NAME(                                                         \
    const unsigned char* __restrict__ weight,                                 \
    const float* __restrict__ x,                                              \
    float* __restrict__ out,                                                  \
    int k_dim,                                                                \
    int n_rows,                                                               \
    int n_tokens                                                              \
) {                                                                           \
    int lane = threadIdx.x;                                                   \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                         \
    if (n >= n_rows) return;                                                  \
    int t0 = blockIdx.y * (TT);                                               \
    if (t0 >= n_tokens) return;                                               \
                                                                              \
    const unsigned short* row =                                               \
        (const unsigned short*)(weight + (long long)n * k_dim * 2);           \
    float acc[TT];                                                            \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) acc[u] = 0.0f;                             \
                                                                              \
    if (t0 + (TT) <= n_tokens) {                                              \
        for (int i = lane; i < k_dim; i += 32) {                              \
            float w = __uint_as_float((unsigned int)row[i] << 16);            \
            _Pragma("unroll")                                                 \
            for (int u = 0; u < (TT); ++u) {                                  \
                acc[u] += w * x[(long long)(t0 + u) * k_dim + i];             \
            }                                                                 \
        }                                                                     \
    } else {                                                                  \
        for (int i = lane; i < k_dim; i += 32) {                              \
            float w = __uint_as_float((unsigned int)row[i] << 16);            \
            _Pragma("unroll")                                                 \
            for (int u = 0; u < (TT); ++u) {                                  \
                float xv = (t0 + u < n_tokens)                                \
                    ? x[(long long)(t0 + u) * k_dim + i]                      \
                    : 0.0f;                                                   \
                acc[u] += w * xv;                                             \
            }                                                                 \
        }                                                                     \
    }                                                                         \
    _Pragma("unroll")                                                         \
    for (int u = 0; u < (TT); ++u) {                                          \
        float sum = warp_reduce_sum(acc[u]);                                  \
        if (lane == 0 && t0 + u < n_tokens) {                                 \
            out[(long long)(t0 + u) * n_rows + n] = sum;                      \
        }                                                                     \
    }                                                                         \
}

GDN_PROJ_Q6K_TILED(gdn_proj_q6_k_t1, 1)
GDN_PROJ_Q6K_TILED(gdn_proj_q6_k_t2, 2)
GDN_PROJ_Q6K_TILED(gdn_proj_q6_k_t3, 3)
GDN_PROJ_Q6K_TILED(gdn_proj_q6_k_t4, 4)
GDN_PROJ_Q6K_TILED(gdn_proj_q6_k_t8, 8)

// The same projection, staged, for `k_dim % 1024 == 0` and `n_rows % RT == 0`.
//
// The tiled body reads a superblock as single-byte loads -- three of codes a
// half, eight of scales and two of the delta -- and converts every code and
// scale with `I2F`, which issues at a quarter rate on Turing. This body
// streams a warp's RT rows four superblocks at a time (840 bytes, 105
// `uint2`; a multiple of 8, so every stage of every row is `uint2`-aligned
// when the row stride is a whole number of stages and the tensor is, which
// GGUF's alignment guarantees) into shared memory, with the next four in
// flight in registers, and turns codes and scales into floats through the
// mantissa of 2^23, exactly.
//
// Everything that decides the result is the tiled body's: a lane owns
// elements `lane + 32 j` and adds them in ascending order, the weight is
// `(d * sc) * (code - 32)`, each step is `acc += w * x`, and the sum is one
// `warp_reduce_sum`. So every output stays bit-identical to `gdn_proj_f32`.
//
// grid: (n_rows / (warps * RT), ceil(tokens / TT)). block: (32, warps).
// Shared: warps * RT * 840 bytes.
#define GDN_Q6K_STAGE_U2 105

}  // extern "C": the body below is a template.

__device__ __forceinline__ uint2 gdn_ldg8(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L2::128B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

// A 6-bit code `raw` as the float `raw - 32`, exactly.
__device__ __forceinline__ float gdn_q6_code(unsigned int raw) {
    return __uint_as_float(0x4B000000u | raw) - 8388640.0f;
}

// A byte read as `signed char`, as a float, exactly.
__device__ __forceinline__ float gdn_q6_scale(unsigned int b) {
    return __uint_as_float(0x4B000000u | ((b & 0xFFu) ^ 0x80u)) - 8388736.0f;
}

template <int TT, int RT>
__device__ __forceinline__ void gdn_proj_q6_k_staged_rows(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    int k_dim,
    int n_rows,
    int n_tokens
) {
    extern __shared__ uint2 gdn_q6_stage[];
    uint2* stage = gdn_q6_stage + threadIdx.y * (GDN_Q6K_STAGE_U2 * RT);
    const unsigned char* mine = reinterpret_cast<const unsigned char*>(stage);
    int lane = threadIdx.x;
    int n0 = (blockIdx.x * blockDim.y + threadIdx.y) * RT;
    if (n0 >= n_rows) return;
    int t0 = blockIdx.y * TT;
    if (t0 >= n_tokens) return;

    int sbs = k_dim >> 8;
    const uint2* src[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r)
        src[r] = reinterpret_cast<const uint2*>(weight + (long long)(n0 + r) * sbs * 210);
    // A ragged last tile reads the last live token in place of the missing
    // ones, so no load is behind a branch; those sums are never stored.
    const float* xt[TT];
    #pragma unroll
    for (int u = 0; u < TT; ++u) {
        int t = t0 + u < n_tokens ? t0 + u : n_tokens - 1;
        xt[u] = x + (long long)t * k_dim;
    }
    int sc_base = lane >> 4;

    float acc[RT][TT];
    #pragma unroll
    for (int r = 0; r < RT; ++r)
        #pragma unroll
        for (int u = 0; u < TT; ++u) acc[r][u] = 0.0f;

    uint2 pre[RT][4];
    #pragma unroll
    for (int r = 0; r < RT; ++r)
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = lane + k * 32;
            if (idx < GDN_Q6K_STAGE_U2) pre[r][k] = gdn_ldg8(src[r] + idx);
        }

    for (int seg = 0; seg < sbs; seg += 4) {
        #pragma unroll
        for (int r = 0; r < RT; ++r)
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int idx = lane + k * 32;
                if (idx < GDN_Q6K_STAGE_U2) stage[r * GDN_Q6K_STAGE_U2 + idx] = pre[r][k];
            }
        __syncwarp();
        if (seg + 4 < sbs) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                const uint2* next = src[r] + ((seg + 4) >> 2) * GDN_Q6K_STAGE_U2;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int idx = lane + k * 32;
                    if (idx < GDN_Q6K_STAGE_U2) pre[r][k] = gdn_ldg8(next + idx);
                }
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int b = seg + s;
            float d[RT];
            #pragma unroll
            for (int r = 0; r < RT; ++r)
                d[r] = load_half_le(mine + r * (GDN_Q6K_STAGE_U2 * 8) + s * 210 + 208);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                float xv[4][TT];
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    int kidx = b * 256 + half * 128 + grp * 32 + lane;
                    #pragma unroll
                    for (int u = 0; u < TT; ++u) xv[grp][u] = xt[u][kidx];
                }
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const unsigned char* sb = mine + r * (GDN_Q6K_STAGE_U2 * 8) + s * 210;
                    const unsigned char* ql = sb + half * 64;
                    const unsigned char* qh = sb + 128 + half * 32;
                    const unsigned char* sc = sb + 192 + half * 8;
                    unsigned int ql0 = ql[lane];
                    unsigned int ql1 = ql[lane + 32];
                    unsigned int qhb = qh[lane];
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        unsigned int q = (grp & 1) ? ql1 : ql0;
                        unsigned int lo = (grp < 2) ? (q & 0xFu) : (q >> 4);
                        unsigned int code = lo | (((qhb >> (2 * grp)) & 3u) << 4);
                        float w = d[r] * gdn_q6_scale(sc[sc_base + 2 * grp])
                                * gdn_q6_code(code);
                        #pragma unroll
                        for (int u = 0; u < TT; ++u) acc[r][u] += w * xv[grp][u];
                    }
                }
            }
        }
        __syncwarp();
    }
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int u = 0; u < TT; ++u) {
            float sum = warp_reduce_sum(acc[r][u]);
            if (lane == 0 && t0 + u < n_tokens) {
                out[(long long)(t0 + u) * n_rows + n0 + r] = sum;
            }
        }
    }
}

extern "C" {

#define GDN_PROJ_Q6K_STAGED(NAME, TT, RT)                                     \
__global__ void NAME(                                                         \
    const unsigned char* __restrict__ weight,                                 \
    const float* __restrict__ x,                                              \
    float* __restrict__ out,                                                  \
    int k_dim,                                                                \
    int n_rows,                                                               \
    int n_tokens                                                              \
) {                                                                           \
    gdn_proj_q6_k_staged_rows<TT, RT>(weight, x, out, k_dim, n_rows, n_tokens); \
}

// Row tiles mirrored by `Q6K_STAGED_ROWS`.
GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t1, 1, 2)
GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t2, 2, 2)
GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t3, 3, 4)
GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t4, 4, 4)
GDN_PROJ_Q6K_STAGED(gdn_proj_q6_k_staged_t8, 8, 2)

GDN_PROJ_K_AFFINE_TILED(gdn_proj_q4_k_t1, 0, 1)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q4_k_t2, 0, 2)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q4_k_t3, 0, 3)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q4_k_t4, 0, 4)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q4_k_t8, 0, 8)

GDN_PROJ_K_AFFINE_TILED(gdn_proj_q5_k_t1, 1, 1)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q5_k_t2, 1, 2)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q5_k_t3, 1, 3)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q5_k_t4, 1, 4)
GDN_PROJ_K_AFFINE_TILED(gdn_proj_q5_k_t8, 1, 8)

GDN_PROJ_BF16_TILED(gdn_proj_bf16_t1, 1)
GDN_PROJ_BF16_TILED(gdn_proj_bf16_t2, 2)
GDN_PROJ_BF16_TILED(gdn_proj_bf16_t3, 3)
GDN_PROJ_BF16_TILED(gdn_proj_bf16_t4, 4)
GDN_PROJ_BF16_TILED(gdn_proj_bf16_t8, 8)

// The same projection, tiled over tokens.
//
// `gdn_proj_q8_0` above gives each (output row, token) pair its own warp, so
// the weight matrix is re-read once per token. That is invisible at decode,
// where there is one token and the weight is read exactly once — and it is
// catastrophic at prefill, where 512 tokens re-read 1.07 GiB of Gated
// DeltaNet projections 512 times. Measured before this kernel existed:
// `gdn_proj_q8_0` was 1,491.6 ms of a 2,523 ms prefill pass, 59.1%, moving
// 548 GB at 367 GB/s — an efficient kernel doing 512x the necessary work.
//
// Here a warp owns one output row and PROJ_TILE *tokens*. The dequantized
// weight element is loaded once and multiplied into all PROJ_TILE
// accumulators before being dropped, so the stack is read once per tile of
// tokens rather than once per token. This is exactly the transformation that
// took the MoE grouped GEMM from 110.9 ms to 11.9 ms per layer at 512 tokens.
//
// The activations are *not* staged in shared memory. One tile is
// PROJ_TILE * k_dim * 4 = 64 KiB at k_dim 2048, which does not fit in the
// 48 KiB a block may request. They do not need to be: every block in a row
// band reads the same tile, so the 6 MiB L2 serves them, and lanes read
// consecutive `kidx` so each access is coalesced.
//
// grid: (ceil(N / warps), ceil(tokens / PROJ_TILE)). block: (32, warps).
// A warp owns RR output rows and TT tokens.
//
// Two reuses, and both are load-bearing:
//
//   - the dequantized weight element is multiplied into all TT accumulators
//     before being dropped, so the weight stack is read once per *token tile*
//     rather than once per token. Without it, 512 tokens re-read 1.07 GiB of
//     projections 512 times — 59.1% of a prefill pass.
//   - the activation column is loaded into registers once and reused across
//     all RR rows. Without it, every weight row re-reads x, which is ~2.1 GB
//     of L2 traffic per call at 512 tokens.
//
// The tile width is specialized rather than fixed, because a fixed width is
// wrong at one end or the other. Measured tok/s with a fixed width and RR = 1:
//
//   tokens    tile 8   tile 16   tile 32   tile 64
//       19    208.80    208.57    164.52    115.85
//      128    319.15    324.89    332.28    328.05
//      512    339.94    347.20    359.18    360.12
//
// A wide tile wins at 512 and collapses at 19. The cause is the guarded path:
// when fewer tokens are live than the tile is wide, every thread still carries
// the full accumulator array — the register pressure is paid and the work is
// not done. `proj_tile_for` picks the tile.
#define GDN_PROJ_TILED(NAME, TT, RR)                                          \
__global__ void NAME(                                                         \
    const unsigned char* __restrict__ weight,                                 \
    const float* __restrict__ x,                                              \
    float* __restrict__ out,                                                  \
    int k_dim,                                                                \
    int n_rows,                                                               \
    int n_tokens                                                              \
) {                                                                           \
    int lane = threadIdx.x;                                                   \
    int n0   = (blockIdx.x * blockDim.y + threadIdx.y) * (RR);                \
    if (n0 >= n_rows) return;                                                 \
    int t0 = blockIdx.y * (TT);                                               \
    if (t0 >= n_tokens) return;                                               \
                                                                              \
    int blocks = k_dim / 32;                                                  \
    int live_t = n_tokens - t0; if (live_t > (TT)) live_t = (TT);             \
    int live_r = n_rows  - n0; if (live_r > (RR)) live_r = (RR);              \
                                                                              \
    float acc[RR][TT];                                                        \
    _Pragma("unroll")                                                         \
    for (int r = 0; r < (RR); ++r)                                            \
        _Pragma("unroll")                                                     \
        for (int i = 0; i < (TT); ++i) acc[r][i] = 0.0f;                      \
                                                                              \
    if (live_t == (TT) && live_r == (RR)) {                                   \
        for (int b = 0; b < blocks; ++b) {                                    \
            int kidx = b * 32 + lane;                                         \
            /* One load of the activation column, reused across all RR    */  \
            /* weight rows. This is the whole point: without it each row   */  \
            /* re-reads x, and x is re-read ~500 times per pass at 512     */  \
            /* tokens -- 2.1 GB of L2 traffic per projection call.         */  \
            float xv[TT];                                                     \
            _Pragma("unroll")                                                 \
            for (int i = 0; i < (TT); ++i)                                    \
                xv[i] = x[(long long)(t0 + i) * k_dim + kidx];                \
            _Pragma("unroll")                                                 \
            for (int r = 0; r < (RR); ++r) {                                  \
                const unsigned char* blk =                                    \
                    weight + (long long)(n0 + r) * blocks * 34 + b * 34;      \
                float w = (float)(signed char)blk[2 + lane]                   \
                        * load_half_le(blk);                                  \
                _Pragma("unroll")                                             \
                for (int i = 0; i < (TT); ++i) acc[r][i] += w * xv[i];        \
            }                                                                 \
        }                                                                     \
    } else {                                                                  \
        /* Same TT/RR-wide unrolled shape as the fully-live branch above --  \
         * the live count gates each element with a predicate, never bounds \
         * the loop, so `acc`/`xv` stay register-resident instead of        \
         * spilling to local memory the way a runtime trip count forces.    \
         * Out-of-range activation slots read as zero, which makes their    \
         * contribution to `acc` exactly zero; out-of-range row slots       \
         * re-address a real, already-in-bounds row (`n0`) rather than walk \
         * off the end of `weight`, and are simply never read back below.   \
         * See docs/BENCHMARKS.md for the measured \
         * cost of the runtime-bound form this replaced. */                 \
        for (int b = 0; b < blocks; ++b) {                                    \
            int kidx = b * 32 + lane;                                         \
            float xv[TT];                                                     \
            _Pragma("unroll")                                                 \
            for (int i = 0; i < (TT); ++i)                                    \
                xv[i] = (t0 + i < n_tokens)                                    \
                    ? x[(long long)(t0 + i) * k_dim + kidx]                   \
                    : 0.0f;                                                    \
            _Pragma("unroll")                                                 \
            for (int r = 0; r < (RR); ++r) {                                  \
                int rr = (n0 + r < n_rows) ? (n0 + r) : n0;                    \
                const unsigned char* blk =                                    \
                    weight + (long long)rr * blocks * 34 + b * 34;            \
                float w = (float)(signed char)blk[2 + lane]                   \
                        * load_half_le(blk);                                  \
                _Pragma("unroll")                                             \
                for (int i = 0; i < (TT); ++i) acc[r][i] += w * xv[i];        \
            }                                                                 \
        }                                                                     \
    }                                                                         \
                                                                              \
    for (int r = 0; r < live_r; ++r) {                                        \
        for (int i = 0; i < live_t; ++i) {                                    \
            float sum = warp_reduce_sum(acc[r][i]);                           \
            if (lane == 0)                                                    \
                out[(long long)(t0 + i) * n_rows + (n0 + r)] = sum;           \
        }                                                                     \
    }                                                                         \
}

GDN_PROJ_TILED(gdn_proj_q8_0_t2,  2,  1)
GDN_PROJ_TILED(gdn_proj_q8_0_t4,  4,  1)
GDN_PROJ_TILED(gdn_proj_q8_0_t8,  8,  4)
GDN_PROJ_TILED(gdn_proj_q8_0_t16, 16, 4)

// alpha-N / beta-N and the three gate quantities they feed, in one launch.
//
// `ssm_alpha.weight` and `ssm_beta.weight` are both f32 `[hidden, heads]`,
// both contract the same `normed` activations, and `gdn_gates` reads nothing
// but their two outputs. That was three launches per layer to produce 32
// numbers each -- 0.32 ms of a 10 ms decode step spent on three kernel
// floors, for 131,072 multiply-adds that take microseconds.
//
// Both dot products keep `warp_reduce_sum` and the same lane-strided order
// `gdn_proj_f32` used, so the projections are bit-identical to the kernel
// they replace; the gate arithmetic is elementwise and unchanged. `alpha`
// and `beta_raw` are still written because the golden capture has a waypoint
// on each.
//
// Tokens one warp carries.
//
// The two weight matrices are `[hidden, heads]` f32 -- 256 KiB each -- and a
// warp that owns one (head, token) reads all 16 KiB of its two rows to do
// 4,096 multiply-adds. That is one and a half memory instructions per
// multiply-add, and it made a kernel with 2 GFLOP of work in it cost 4.2 ms of
// a 512-token pass. Carrying GATE_TT tokens reads the same two weight rows
// once for GATE_TT times the arithmetic.
//
// Bit-identical: each (head, token) accumulator still sums `i` lane-strided
// ascending and still finishes in the same `warp_reduce_sum`.
#define GATE_TT 8

#define GDN_GATES(NAME, TT)                                                    \
__global__ void NAME(                                                           \
    const float* __restrict__ w_alpha,                                          \
    const float* __restrict__ w_beta,                                           \
    const float* __restrict__ x,                                                \
    const float* __restrict__ dt_bias,                                          \
    const float* __restrict__ ssm_a,                                            \
    float* __restrict__ alpha,                                                  \
    float* __restrict__ beta_raw,                                               \
    float* __restrict__ a_softplus,                                             \
    float* __restrict__ log_decay,                                              \
    float* __restrict__ beta,                                                   \
    int k_dim,                                                                  \
    int heads,                                                                  \
    int tokens                                                                  \
) {                                                                             \
    int lane = threadIdx.x;                                                     \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                           \
    if (n >= heads) return;                                                     \
    int t0 = blockIdx.y * TT;                                                   \
                                                                                \
    const float* ra = w_alpha + (long long)n * k_dim;                           \
    const float* rb = w_beta  + (long long)n * k_dim;                           \
                                                                                \
    float aa[TT];                                                               \
    float bb[TT];                                                               \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) { aa[u] = 0.0f; bb[u] = 0.0f; }                \
                                                                                \
    for (int i = lane; i < k_dim; i += 32) {                                    \
        float av = ra[i];                                                       \
        float bv = rb[i];                                                       \
        _Pragma("unroll")                                                       \
        for (int u = 0; u < TT; ++u) {                                          \
            int t = t0 + u;                                                     \
            float xv = t < tokens ? x[(long long)t * k_dim + i] : 0.0f;         \
            aa[u] += av * xv;                                                   \
            bb[u] += bv * xv;                                                   \
        }                                                                       \
    }                                                                           \
                                                                                \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) {                                              \
        float a_sum = warp_reduce_sum(aa[u]);                                   \
        float b_sum = warp_reduce_sum(bb[u]);                                   \
        int t = t0 + u;                                                         \
        if (lane == 0 && t < tokens) {                                          \
            long long i = (long long)t * heads + n;                             \
            alpha[i] = a_sum;                                                   \
            beta_raw[i] = b_sum;                                                \
            float a = a_sum + dt_bias[n];                                       \
            float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));                  \
            a_softplus[i] = sp;                                                 \
            log_decay[i] = sp * ssm_a[n];                                       \
            beta[i] = 1.0f / (1.0f + expf(-b_sum));                             \
        }                                                                       \
    }                                                                           \
}

// grid: (ceil(heads / warps), ceil(tokens / TT)). block: (32, warps).
//
// Eight tokens per warp for prefill. One for decode, where seven of the eight
// bands would be masked off and the warp would run eight times the
// multiply-adds and eight `warp_reduce_sum`s to throw seven of them away.
// Measured 105.1 -> 99.6 tok/s before this instantiation existed, which is the
// same trap the flash kernel's query tile set.
GDN_GATES(gdn_alpha_beta_gates,    8)
GDN_GATES(gdn_alpha_beta_gates_t1, 1)


// The same kernel over Q8_0 `ssm_alpha` / `ssm_beta`.
//
// `Qwen3.6-35B-A3B-UD-Q6_K_XL` stores these two f32; `Qwen3.8-27B-UD-Q8_K_XL`
// stores them Q8_0. They cannot simply be widened on the host: the forward
// path *aliases* the weight arena rather than copying it, so a widened copy
// would be an owned allocation inside a `ManuallyDrop<GdnLayerWeights>` and
// would leak once per pass shape.
//
// Written as a second macro rather than by making the f32 one generic. The
// f32 kernel is the measured path on the model this engine's whole benchmark
// record is about, and templating its body would move its codegen for no
// reason — see the SASS-oracle note in `docs/KERNELS.md`. The duplication is
// 40 lines and the arithmetic is the same arithmetic, which is what the
// differential test checks.
//
// The summation order is deliberately identical to the f32 body's. There,
// lane `l` accumulates elements `l, l+32, l+64, ...`; here block `m` supplies
// element `m*32 + lane` to lane `lane`, which is the same sequence in the
// same order, so the two agree in the last bits on weights that agree.
#define GDN_GATES_Q8(NAME, TT)                                                  \
__global__ void NAME(                                                           \
    const unsigned char* __restrict__ w_alpha,                                  \
    const unsigned char* __restrict__ w_beta,                                   \
    const float* __restrict__ x,                                                \
    const float* __restrict__ dt_bias,                                          \
    const float* __restrict__ ssm_a,                                            \
    float* __restrict__ alpha,                                                  \
    float* __restrict__ beta_raw,                                               \
    float* __restrict__ a_softplus,                                             \
    float* __restrict__ log_decay,                                              \
    float* __restrict__ beta,                                                   \
    int k_dim,                                                                  \
    int heads,                                                                  \
    int tokens                                                                  \
) {                                                                             \
    int lane = threadIdx.x;                                                     \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                           \
    if (n >= heads) return;                                                     \
    int t0 = blockIdx.y * TT;                                                   \
    int nblocks = k_dim >> 5;                                                   \
                                                                                \
    const unsigned char* ra = w_alpha + (long long)n * nblocks * 34;             \
    const unsigned char* rb = w_beta  + (long long)n * nblocks * 34;             \
                                                                                \
    float aa[TT];                                                               \
    float bb[TT];                                                               \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) { aa[u] = 0.0f; bb[u] = 0.0f; }                \
                                                                                \
    for (int m = 0; m < nblocks; ++m) {                                         \
        const unsigned char* ba = ra + m * 34;                                  \
        const unsigned char* bb_ = rb + m * 34;                                 \
        /* `(float)q * d`, the operand order every other Q8_0 unpack in this */ \
        /* project uses; `d * q` rounds differently. */                         \
        float av = (float)(signed char)ba[2 + lane] * load_half_le(ba);          \
        float bv = (float)(signed char)bb_[2 + lane] * load_half_le(bb_);        \
        int i = (m << 5) + lane;                                                \
        _Pragma("unroll")                                                       \
        for (int u = 0; u < TT; ++u) {                                          \
            int t = t0 + u;                                                     \
            float xv = t < tokens ? x[(long long)t * k_dim + i] : 0.0f;         \
            aa[u] += av * xv;                                                   \
            bb[u] += bv * xv;                                                   \
        }                                                                       \
    }                                                                           \
                                                                                \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) {                                              \
        float a_sum = warp_reduce_sum(aa[u]);                                   \
        float b_sum = warp_reduce_sum(bb[u]);                                   \
        int t = t0 + u;                                                         \
        if (lane == 0 && t < tokens) {                                          \
            long long i = (long long)t * heads + n;                             \
            alpha[i] = a_sum;                                                   \
            beta_raw[i] = b_sum;                                                \
            float a = a_sum + dt_bias[n];                                       \
            float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));                  \
            a_softplus[i] = sp;                                                 \
            log_decay[i] = sp * ssm_a[n];                                       \
            beta[i] = 1.0f / (1.0f + expf(-b_sum));                             \
        }                                                                       \
    }                                                                           \
}

GDN_GATES_Q8(gdn_alpha_beta_gates_q8,    8)
GDN_GATES_Q8(gdn_alpha_beta_gates_q8_t1, 1)

// The same fused gate, over Q6_K `ssm_alpha` / `ssm_beta`.
//
// Neither shipped file stores these as Q6_K — Qwen3.6 has them f32 and
// Qwen3.8 Q8_0 — but a uniform community quant does, and these two tensors
// are the last thing standing between such a file and loading. They are the
// two smallest matrices in the layer, so this kernel's speed is irrelevant;
// its correctness is not, because alpha and beta feed the recurrent decay and
// an error here degrades every token that follows rather than one.
//
// **This is a whole new entry point, not another arm of an existing one**,
// and that is deliberate. The MoE regression recorded in docs/BENCHMARKS.md
// came from adding formats to a runtime ladder inside a `__forceinline__`
// function, where every arm is emitted at every call site and the formats
// already there pay for the new ones. A macro that emits its own `__global__`
// per format has no such shared resource: `gdn_alpha_beta_gates{,_t1}` and
// `gdn_alpha_beta_gates_q8{,_t1}` cannot change, because nothing they contain
// changed. Checked with `ptxas -v` rather than argued.
//
// The summation order is deliberately identical to the f32 and Q8_0 bodies'.
// There, lane `l` accumulates elements `l, l+32, l+64, ...` ascending. Here a
// superblock is walked as (half, group) pairs in order and lane `l` takes flat
// offset `half*128 + grp*32 + l` — the same sequence in the same order, so all
// three agree in the last bits on weights that agree.
//
// The unpacking is `dequantize_row_q6_K`'s with `l` fixed to the lane: the four
// interleaved codes of a half live at `l, l+32, l+64, l+96`, groups 0 and 2
// take the low and high nibble of `ql[l]`, groups 1 and 3 the same nibbles of
// `ql[l+32]`, the two high bits are bit-pair `2*grp` of `qh[l]`, and the
// sub-scale is `sc[(l>>4) + 2*grp]`. Operand order `(d * scale) * q`, with no
// addition to contract into an FMA.
#define GDN_GATES_Q6K(NAME, TT)                                                 \
__global__ void NAME(                                                           \
    const unsigned char* __restrict__ w_alpha,                                  \
    const unsigned char* __restrict__ w_beta,                                   \
    const float* __restrict__ x,                                                \
    const float* __restrict__ dt_bias,                                          \
    const float* __restrict__ ssm_a,                                            \
    float* __restrict__ alpha,                                                  \
    float* __restrict__ beta_raw,                                               \
    float* __restrict__ a_softplus,                                             \
    float* __restrict__ log_decay,                                              \
    float* __restrict__ beta,                                                   \
    int k_dim,                                                                  \
    int heads,                                                                  \
    int tokens                                                                  \
) {                                                                             \
    int lane = threadIdx.x;                                                     \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                           \
    if (n >= heads) return;                                                     \
    int t0 = blockIdx.y * TT;                                                   \
    int nsb = k_dim >> 8;                                                       \
                                                                                \
    const unsigned char* ra = w_alpha + (long long)n * nsb * 210;                \
    const unsigned char* rb = w_beta  + (long long)n * nsb * 210;                \
                                                                                \
    float aa[TT];                                                               \
    float bb[TT];                                                               \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) { aa[u] = 0.0f; bb[u] = 0.0f; }                \
                                                                                \
    int is = lane >> 4;                                                         \
    for (int sb = 0; sb < nsb; ++sb) {                                          \
        const unsigned char* sa  = ra + (long long)sb * 210;                    \
        const unsigned char* sbp = rb + (long long)sb * 210;                    \
        float da = load_half_le(sa + 208);                                      \
        float db = load_half_le(sbp + 208);                                     \
        _Pragma("unroll")                                                       \
        for (int half = 0; half < 2; ++half) {                                  \
            const signed char* sca =                                            \
                (const signed char*)(sa + 192 + half * 8);                      \
            const signed char* scb =                                            \
                (const signed char*)(sbp + 192 + half * 8);                     \
            unsigned int qha = sa[128 + half * 32 + lane];                      \
            unsigned int qhb = sbp[128 + half * 32 + lane];                     \
            _Pragma("unroll")                                                   \
            for (int grp = 0; grp < 4; ++grp) {                                 \
                int off = half * 64 + ((grp & 1) ? lane + 32 : lane);           \
                unsigned int qla = sa[off];                                     \
                unsigned int qlb = sbp[off];                                    \
                int loa = (grp < 2) ? (int)(qla & 0xFu) : (int)(qla >> 4);      \
                int lob = (grp < 2) ? (int)(qlb & 0xFu) : (int)(qlb >> 4);      \
                int rawa = loa | ((int)((qha >> (2 * grp)) & 3u) << 4);         \
                int rawb = lob | ((int)((qhb >> (2 * grp)) & 3u) << 4);         \
                int si = is + 2 * grp;                                          \
                float av = da * (float)sca[si] * (float)(rawa - 32);            \
                float bv = db * (float)scb[si] * (float)(rawb - 32);            \
                int i = (sb << 8) + half * 128 + grp * 32 + lane;               \
                _Pragma("unroll")                                               \
                for (int u = 0; u < TT; ++u) {                                  \
                    int t = t0 + u;                                             \
                    float xv = t < tokens ? x[(long long)t * k_dim + i] : 0.0f; \
                    aa[u] += av * xv;                                           \
                    bb[u] += bv * xv;                                           \
                }                                                               \
            }                                                                   \
        }                                                                       \
    }                                                                           \
                                                                                \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) {                                              \
        float a_sum = warp_reduce_sum(aa[u]);                                   \
        float b_sum = warp_reduce_sum(bb[u]);                                   \
        int t = t0 + u;                                                         \
        if (lane == 0 && t < tokens) {                                          \
            long long i = (long long)t * heads + n;                             \
            alpha[i] = a_sum;                                                   \
            beta_raw[i] = b_sum;                                                \
            float a = a_sum + dt_bias[n];                                       \
            float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));                  \
            a_softplus[i] = sp;                                                 \
            log_decay[i] = sp * ssm_a[n];                                       \
            beta[i] = 1.0f / (1.0f + expf(-b_sum));                             \
        }                                                                       \
    }                                                                           \
}

GDN_GATES_Q6K(gdn_alpha_beta_gates_q6k,    8)
GDN_GATES_Q6K(gdn_alpha_beta_gates_q6k_t1, 1)

// The same fused gate, over bf16 `ssm_alpha` / `ssm_beta` (`ssm_beta_alpha`).
//
// `Swift-Qwen4-35B-A3B-QUASAR` stores `ssm_beta_alpha.weight` as bf16. Each
// bf16 element widens to fp32 by shifting its 16 bits left by 16 -- exact, no
// rounding -- and the loop walks the same lane-strided offsets in the same
// order as `GDN_GATES`, so the outputs are bit-identical to widening the
// tensor on the host while keeping half the weight footprint and traffic.
// Separate entry points so the f32, Q8_0 and Q6_K kernels' codegen does not
// move.
#define GDN_GATES_BF16(NAME, TT)                                                \
__global__ void NAME(                                                           \
    const unsigned char* __restrict__ w_alpha,                                  \
    const unsigned char* __restrict__ w_beta,                                   \
    const float* __restrict__ x,                                                \
    const float* __restrict__ dt_bias,                                          \
    const float* __restrict__ ssm_a,                                            \
    float* __restrict__ alpha,                                                  \
    float* __restrict__ beta_raw,                                               \
    float* __restrict__ a_softplus,                                             \
    float* __restrict__ log_decay,                                              \
    float* __restrict__ beta,                                                   \
    int k_dim,                                                                  \
    int heads,                                                                  \
    int tokens                                                                  \
) {                                                                             \
    int lane = threadIdx.x;                                                     \
    int n    = blockIdx.x * blockDim.y + threadIdx.y;                           \
    if (n >= heads) return;                                                     \
    int t0 = blockIdx.y * TT;                                                   \
                                                                                \
    const unsigned short* ra = (const unsigned short*)w_alpha + (long long)n * k_dim; \
    const unsigned short* rb = (const unsigned short*)w_beta  + (long long)n * k_dim; \
                                                                                \
    float aa[TT];                                                               \
    float bb[TT];                                                               \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) { aa[u] = 0.0f; bb[u] = 0.0f; }                \
                                                                                \
    for (int i = lane; i < k_dim; i += 32) {                                    \
        float av = __uint_as_float((unsigned int)ra[i] << 16);                  \
        float bv = __uint_as_float((unsigned int)rb[i] << 16);                  \
        _Pragma("unroll")                                                       \
        for (int u = 0; u < TT; ++u) {                                          \
            int t = t0 + u;                                                     \
            float xv = t < tokens ? x[(long long)t * k_dim + i] : 0.0f;         \
            aa[u] += av * xv;                                                   \
            bb[u] += bv * xv;                                                   \
        }                                                                       \
    }                                                                           \
                                                                                \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < TT; ++u) {                                              \
        float a_sum = warp_reduce_sum(aa[u]);                                   \
        float b_sum = warp_reduce_sum(bb[u]);                                   \
        int t = t0 + u;                                                         \
        if (lane == 0 && t < tokens) {                                          \
            long long i = (long long)t * heads + n;                             \
            alpha[i] = a_sum;                                                   \
            beta_raw[i] = b_sum;                                                \
            float a = a_sum + dt_bias[n];                                       \
            float sp = (a > 20.0f) ? a : logf(1.0f + expf(a));                  \
            a_softplus[i] = sp;                                                 \
            log_decay[i] = sp * ssm_a[n];                                       \
            beta[i] = 1.0f / (1.0f + expf(-b_sum));                             \
        }                                                                       \
    }                                                                           \
}

GDN_GATES_BF16(gdn_alpha_beta_gates_bf16,    8)
GDN_GATES_BF16(gdn_alpha_beta_gates_bf16_t1, 1)

}

// The split-layout projection family: out[t][n] = sum_k w[n][k] * x[t][k]
// over `GdnLayerInt8`'s repacked layout (contiguous int8 quants, separate f32
// scales), for every decode and sub-tensor-core batch width.
//
// One template, every width. `run_batch_decode` at N sequences and
// single-stream decode at one are the same arithmetic per (row, token) by
// construction: the accumulation chain for a given (row, token) below never
// depends on TT or RT, which is what makes batch-vs-single bit-equality a
// property of the source rather than of a differential that happens to pass.
// `gdn_proj_differential.rs` still asserts it.
//
// What changed against the char4-per-lane predecessor, and why:
//
//   - **A lane owns 16 consecutive quants, loaded as one `uint4`.** The warp
//     still covers 512 contiguous, 16-byte-aligned weight bytes per step —
//     coalescing is unchanged — but in 1 load instruction per lane instead
//     of 4. A lane's 16 elements start at a multiple of 16 and a Q8_0 block
//     is 32 wide, so they never straddle a scale boundary: one scale load
//     covers the whole `uint4`.
//   - **RT adjacent rows per warp.** The activation `float4`s are loaded
//     once per step and feed all RT rows' FMAs from the same registers —
//     the LM head's row tile (`lm_head.rs`), which reaches 89% of the
//     streaming roofline on this card, applied to the shape where this
//     kernel was measured at 64%.
//   - **The next step's weights are prefetched into registers.** The card
//     has no `cp.async`; a register double buffer is what hand-rolled
//     prefetch looks like here, and it is what keeps enough bytes in flight
//     when the grid is only a wave or two deep: at 2,048 rows and RT = 4
//     there are 512 warps, and without the prefetch each has a single
//     16-byte load outstanding — an order of magnitude below what 672 GB/s
//     at DRAM latency requires in flight.
//
// The per-(row, token) chain is: for each 512-element step, for each of its
// four `uint4` words in order, `acc += w0*x0; acc += w1*x1; acc += w2*x2;
// acc += w3*x3` with `wN = (float)qN * d` — the same four sequential `+=`
// per four elements as before, over a different assignment of elements to
// lanes, closed by the same `warp_reduce_sum` butterfly. Reassociation of a
// plain dot product feeding a projection, the ordinary kind, re-gated by the
// golden capture.
//
// ADD fuses the residual: `summed[t][n] = sum + residual[t][n]`, and `out`
// is still written because it is a captured waypoint. The template fuses it
// at every width, which saves a `tensor_add` launch per GDN layer in the
// batched decode step.
//
// grid: (ceil(n_rows / (warps * RT)), ceil(tokens / TT)). block: (32, warps).
// Host guarantees `k_dim % 512 == 0` and `n_rows % RT == 0` (checked at
// launch), so no partially-live warp group exists and the early returns
// below are warp-uniform.
// One weight scale, widened from the fp16 the split layout stores.
//
// NVRTC compiles from a string with no include path, so <cuda_fp16.h> is
// unreachable and the conversion is the same inline `cvt` every other kernel
// in this workspace uses.
__device__ __forceinline__ float gdn_scale(const unsigned short* p, long long i) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(p[i]));
    return f;
}

// `n0` is the warp's first row, computed by the entry point rather than
// here so that `gdn_proj_split_pair` can put two matrices under one grid:
// the entry decides which matrix a warp group belongs to and hands the body
// that matrix's own row index, and the arithmetic per output is this body's
// either way. Callers guarantee `n0 < n_rows`.
template <int TT, int RT, bool ADD>
__device__ __forceinline__ void gdn_proj_split_rows(
    const signed char* __restrict__ wq,
    const unsigned short* __restrict__ ws,
    const float* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    float* __restrict__ summed,
    int k_dim,
    int n_rows,
    int n_tokens,
    int n0
) {
    int lane = threadIdx.x;
    int t0 = blockIdx.y * TT;
    if (t0 >= n_tokens) return;
    int live_t = n_tokens - t0; if (live_t > TT) live_t = TT;

    const signed char* row[RT];
    const unsigned short* sc[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        row[r] = wq + (long long)(n0 + r) * k_dim;
        sc[r]  = ws + (long long)(n0 + r) * (k_dim >> 5);
    }

    float acc[RT][TT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int i = 0; i < TT; ++i) acc[r][i] = 0.0f;
    }

    int off = 16 * lane;
    uint4 cur[RT];
    float dcur[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        cur[r]  = *(const uint4*)(row[r] + off);
        dcur[r] = gdn_scale(sc[r], off >> 5);
    }

    for (int c = 0; c < k_dim; c += 512) {
        int cn = c + 512;
        uint4 nxt[RT];
        float dnxt[RT];
        if (cn < k_dim) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                nxt[r]  = *(const uint4*)(row[r] + cn + off);
                dnxt[r] = gdn_scale(sc[r], (cn + off) >> 5);
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int e0 = c + off + 4 * u;
            float4 xv[TT];
            #pragma unroll
            for (int i = 0; i < TT; ++i) {
                int t = t0 + i;
                xv[i] = (t < n_tokens)
                    ? *(const float4*)(x + (long long)t * k_dim + e0)
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                unsigned int wrd = ((const unsigned int*)&cur[r])[u];
                float d = dcur[r];
                // Low byte first: the split repack keeps quants in element
                // order, and narrowing through `unsigned char` first makes
                // the int8 sign-extend rather than taking an
                // implementation-defined conversion from a value above 127
                // — the same idiom as `lm_head.rs`.
                float w0 = (float)(signed char)(unsigned char)(wrd)       * d;
                float w1 = (float)(signed char)(unsigned char)(wrd >> 8)  * d;
                float w2 = (float)(signed char)(unsigned char)(wrd >> 16) * d;
                float w3 = (float)(signed char)(unsigned char)(wrd >> 24) * d;
                #pragma unroll
                for (int i = 0; i < TT; ++i) {
                    acc[r][i] += w0 * xv[i].x;
                    acc[r][i] += w1 * xv[i].y;
                    acc[r][i] += w2 * xv[i].z;
                    acc[r][i] += w3 * xv[i].w;
                }
            }
        }
        if (cn < k_dim) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) { cur[r] = nxt[r]; dcur[r] = dnxt[r]; }
        }
    }

    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        for (int i = 0; i < live_t; ++i) {
            float sum = warp_reduce_sum(acc[r][i]);
            if (lane == 0) {
                long long o = (long long)(t0 + i) * n_rows + (n0 + r);
                out[o] = sum;
                if (ADD) summed[o] = sum + residual[o];
            }
        }
    }
}

// The warp group's first row. Uniform across the warp, so the early return
// on a group past the matrix is warp-uniform too.
#define GDN_PROJ_SPLIT_ROW0(RT) ((blockIdx.x * blockDim.y + threadIdx.y) * (RT))

#define GDN_PROJ_SPLIT_ENTRY(NAME, TT, RT)                                   \
extern "C" __global__ void NAME(                                             \
    const signed char* __restrict__ wq,                                      \
    const unsigned short* __restrict__ ws,                                   \
    const float* __restrict__ x,                                             \
    float* __restrict__ out,                                                 \
    int k_dim,                                                               \
    int n_rows,                                                              \
    int n_tokens                                                             \
) {                                                                          \
    int n0 = GDN_PROJ_SPLIT_ROW0(RT);                                        \
    if (n0 >= n_rows) return;                                                \
    gdn_proj_split_rows<TT, RT, false>(                                      \
        wq, ws, x, nullptr, out, nullptr, k_dim, n_rows, n_tokens, n0);      \
}

// Two matrices that read the same activation under one grid: the `qkv` and
// `gate` input projections of the Gated DeltaNet block. Row groups below
// `n_rows0` belong to the first matrix and the rest, re-based, to the
// second. Each warp group runs the single-matrix body on its own matrix,
// so every output is the same chain of additions the separate launches
// produce — the tests assert it rather than trusting this sentence.
//
// Why one grid: at decode width the two launches are 1.78 and 0.89 waves
// of a 1,152-warp residency, each paying its own ramp and drain against a
// half-empty machine (BENCHMARKS.md, "Decode is a GEMV"). Forking the second
// onto a side stream was measured and reverted — the events cost more than
// the overlap at one token. One launch has no events to pay for.
//
// Host guarantees `n_rows0 % RT == 0`, so no warp group straddles the seam.
//
// `BOUNDS` pins the entry to the single-matrix kernel's residency where
// that is needed and possible. Left to itself ptxas spends the second
// pointer set on registers — 80 -> 96 at `t1` — which crosses a
// blocks-per-SM line for no arithmetic gain; `__launch_bounds__(128, 6)`
// puts it back at 80 with no spill, and `t2`..`t4` hold their counts under
// the same bound. The two widest tiles are left unbounded: at `t8` the
// bound that restores four blocks costs 24 bytes of spill, and at `t16`
// `(128, 2)` relaxes ptxas's own heuristic to 255 registers *and* spills,
// against 208 unbounded — the `(T, 1)` trap from BENCHMARKS.md, one notch
// up.
#define GDN_PROJ_SPLIT_PAIR_ENTRY(NAME, TT, RT, BOUNDS)                      \
extern "C" __global__ void BOUNDS NAME(                                      \
    const signed char* __restrict__ wq0,                                     \
    const unsigned short* __restrict__ ws0,                                  \
    float* __restrict__ out0,                                                \
    int n_rows0,                                                             \
    const signed char* __restrict__ wq1,                                     \
    const unsigned short* __restrict__ ws1,                                  \
    float* __restrict__ out1,                                                \
    int n_rows1,                                                             \
    const float* __restrict__ x,                                             \
    int k_dim,                                                               \
    int n_tokens                                                             \
) {                                                                          \
    int n0 = GDN_PROJ_SPLIT_ROW0(RT);                                        \
    const signed char* wq = wq0;                                             \
    const unsigned short* ws = ws0;                                          \
    float* out = out0;                                                       \
    int n_rows = n_rows0;                                                    \
    if (n0 >= n_rows0) {                                                     \
        n0 -= n_rows0;                                                       \
        wq = wq1; ws = ws1; out = out1; n_rows = n_rows1;                    \
    }                                                                        \
    if (n0 >= n_rows) return;                                                \
    gdn_proj_split_rows<TT, RT, false>(                                      \
        wq, ws, x, nullptr, out, nullptr, k_dim, n_rows, n_tokens, n0);      \
}

#define GDN_PROJ_SPLIT_ADD_ENTRY(NAME, TT, RT)                               \
extern "C" __global__ void NAME(                                             \
    const signed char* __restrict__ wq,                                      \
    const unsigned short* __restrict__ ws,                                   \
    const float* __restrict__ x,                                             \
    const float* __restrict__ residual,                                      \
    float* __restrict__ out,                                                 \
    float* __restrict__ summed,                                              \
    int k_dim,                                                               \
    int n_rows,                                                              \
    int n_tokens                                                             \
) {                                                                          \
    int n0 = GDN_PROJ_SPLIT_ROW0(RT);                                        \
    if (n0 >= n_rows) return;                                                \
    gdn_proj_split_rows<TT, RT, true>(                                       \
        wq, ws, x, residual, out, summed, k_dim, n_rows, n_tokens, n0);      \
}

// RT falls as TT rises to hold the accumulator array at or below 16 floats
// per thread; the tile selection lives in `split_tile_for`, which mirrors
// these pairs.
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t1,  1, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t2,  2, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t3,  3, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t4,  4, 4)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t8,  8, 2)
GDN_PROJ_SPLIT_ENTRY(gdn_proj_split_t16, 16, 1)
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t1,  1, 4, __launch_bounds__(128, 6))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t2,  2, 4, __launch_bounds__(128, 5))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t3,  3, 4, __launch_bounds__(128, 4))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t4,  4, 4, __launch_bounds__(128, 4))
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t8,  8, 2, )
GDN_PROJ_SPLIT_PAIR_ENTRY(gdn_proj_split_pair_t16, 16, 1, )

GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t1_add,  1, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t2_add,  2, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t3_add,  3, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t4_add,  4, 4)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t8_add,  8, 2)
GDN_PROJ_SPLIT_ADD_ENTRY(gdn_proj_split_t16_add, 16, 1)
