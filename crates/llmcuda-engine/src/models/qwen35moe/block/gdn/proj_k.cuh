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

