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

