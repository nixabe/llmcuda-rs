// ---------------------------------------------------------------------------
// The same GEMV over Q4_0, Q4_K and Q5_K weight tensors.
// ---------------------------------------------------------------------------
//
// These three are what an ordinary community quant is built from. `Q4_K_M` in
// particular is a *mixture* — Q4_K for most projections, Q5_K and Q6_K for the
// ones llama.cpp's heuristics protect — so a file of that name needs all of
// these bodies plus the Q6_K one below, not any single reader.
//
// All three are fallbacks, written the same way as the Q6_K body and for the
// same reason: their block strides (18, 144 and 176 bytes) do not put a warp's
// weight read on a sector boundary the way Q8_0's staging pass arranges, so
// they take the format's own indexing instead and accept the coalescing that
// gives.
//
// # The affine formats need their rounding pinned
//
// Q6_K and Q8_0 reconstruct with multiplications only, so the compiler has no
// addition to contract and the device value is bit-identical to the scalar
// reference for free. Q4_K and Q5_K are *affine* — `d*sc*q - dmin*m` — and
// `nvcc` will happily contract that subtraction into an `fma(d1, q, -m1)`,
// which rounds once where the reference rounds twice. That is a real
// divergence in the weight itself, not in the sum, and it would turn an exact
// agreement into a fuzzy one for no gain.
//
// `k_affine_value` pins it with `mul.rn` and `sub.rn` in inline PTX. Inline
// PTX rather than `__fmul_rn`/`__fsub_rn` because NVRTC compiles from a string
// with no include path — the same constraint that makes `load_half_le` use
// `cvt.f32.f16` — and the two instructions were going to be issued anyway, so
// this costs nothing but the compiler's freedom to be wrong.
__device__ __forceinline__ float k_affine_value(float d1, int code, float m1) {
    float c = (float)code;
    float t, r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(d1), "f"(c));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(t), "f"(m1));
    return r;
}

// The packed 6-bit sub-scale/sub-min reader shared by Q4_K and Q5_K.
//
// A transcription of `get_scale_min_k4` in `ggml-quants.c`. Eight pairs in
// twelve bytes, and the packing is not uniform: pairs 0-3 are the low 6 bits
// of `q[j]` and `q[j+4]`, pairs 4-7 take a low nibble from `q[j+4]` and borrow
// a high bit-pair from `q[j-4]` (scale) or `q[j]` (min). Reading the second
// branch as if it were the first yields scales up to 4x too small — finite,
// plausible, and invisible except as a quietly worse model.
__device__ __forceinline__ void get_scale_min_k4(
    int j, const unsigned char* __restrict__ q, int* sc, int* m
) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

// Q4_0: 32 elements per 18-byte block, one fp16 delta, codes centred by -8.
//
// A warp covers two blocks (64 elements) per step: lane L takes block `L>>4`
// of the pair and byte `L&15` of it. The two nibbles of that byte are elements
// `j` and `j + 16` of the block — **not** adjacent outputs, which is the one
// way this format is easy to get wrong. `hidden_dim` must be a multiple of 64;
// the geometry check already requires a multiple of 512.
template <int BT>
__device__ __forceinline__ void lm_head_rows_q4_0(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ hidden_states,
    int hidden_dim,
    int vocab,
    int token_base,
    float* __restrict__ logits
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (row >= vocab) return;

    int nblocks = hidden_dim >> 5;
    const unsigned char* w = weight + (long long)row * nblocks * 18;
    const float* x = hidden_states + (long long)token_base * hidden_dim;

    float acc[BT];
    #pragma unroll
    for (int t = 0; t < BT; ++t) acc[t] = 0.0f;

    int sub = lane >> 4;        // which block of the pair
    int j   = lane & 15;        // which byte within it

    for (int b = 0; b < nblocks; b += 2) {
        const unsigned char* blk = w + (long long)(b + sub) * 18;
        float d = load_half_le(blk);
        unsigned int q = blk[2 + j];

        // Operand order `q * d`, as in `dequantize_row_q4_0` and every other
        // Q8_0-family unpack here; `d * q` rounds differently.
        float w0 = (float)((int)(q & 0xFu) - 8) * d;
        float w1 = (float)((int)(q >> 4) - 8) * d;

        int i = ((b + sub) << 5) + j;
        #pragma unroll
        for (int t = 0; t < BT; ++t) {
            const float* xt = x + (long long)t * hidden_dim + i;
            acc[t] += w0 * xt[0] + w1 * xt[16];
        }
    }

    #pragma unroll
    for (int t = 0; t < BT; ++t) {
        float v = acc[t];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) {
            logits[(long long)(token_base + t) * vocab + row] = v;
        }
    }
}

// Q4_K (144 B) and Q5_K (176 B): 256 elements as four 64-element passes, each
// pass split into a low-nibble half under sub-scale `2g` and a high-nibble
// half under `2g+1`.
//
// One lane per `l`, so a lane owns eight elements per superblock at flat
// positions `64g + 32*sub + l`. Byte `qs[32g + l]` carries the two of them
// that share `g`.
//
// `HIGH` selects Q5_K, whose fifth bit lives in a separate 32-byte plane that
// is **not advanced between passes**: all four index `qh[l]` and it is the bit
// position `2g + sub` that moves. The reference spells this as two masks
// shifted left by two each pass, which is the same statement made less
// directly.
template <bool HIGH, int BT>
__device__ __forceinline__ void lm_head_rows_k_affine(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ hidden_states,
    int hidden_dim,
    int vocab,
    int token_base,
    float* __restrict__ logits
) {
    const int SB = HIGH ? 176 : 144;
    const int QS = HIGH ? 48 : 16;   // byte offset of `qs` within a superblock

    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (row >= vocab) return;

    int nsb = hidden_dim >> 8;
    const unsigned char* w = weight + (long long)row * nsb * SB;
    const float* x = hidden_states + (long long)token_base * hidden_dim;

    float acc[BT];
    #pragma unroll
    for (int t = 0; t < BT; ++t) acc[t] = 0.0f;

    for (int sb = 0; sb < nsb; ++sb) {
        const unsigned char* base = w + (long long)sb * SB;
        float d    = load_half_le(base);
        float dmin = load_half_le(base + 2);
        const unsigned char* scales = base + 4;
        const unsigned char* qh     = base + 16;   // Q5_K only
        const unsigned char* qs     = base + QS;

        unsigned int hbits = HIGH ? qh[lane] : 0u;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            unsigned int byte = qs[g * 32 + lane];
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int js = 2 * g + sub;
                int sc, m;
                get_scale_min_k4(js, scales, &sc, &m);
                float d1 = d * (float)sc;
                float m1 = dmin * (float)m;

                int code = (int)(sub ? (byte >> 4) : (byte & 0xFu));
                if (HIGH) code |= (int)((hbits >> js) & 1u) << 4;

                float wv = k_affine_value(d1, code, m1);
                int i = (sb << 8) + g * 64 + sub * 32 + lane;
                #pragma unroll
                for (int t = 0; t < BT; ++t) {
                    acc[t] += wv * x[(long long)t * hidden_dim + i];
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < BT; ++t) {
        float v = acc[t];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (lane == 0) {
            logits[(long long)(token_base + t) * vocab + row] = v;
        }
    }
}

#define LM_HEAD_Q4_0_ENTRY(NAME, BT)                                        \
extern "C" __global__ void NAME(                                            \
    const unsigned char* __restrict__ weight,                               \
    const float* __restrict__ hidden_states,                                \
    int hidden_dim, int vocab, int token_base,                              \
    float* __restrict__ logits                                              \
) {                                                                         \
    lm_head_rows_q4_0<BT>(weight, hidden_states, hidden_dim, vocab,         \
                          token_base, logits);                              \
}

#define LM_HEAD_KAFF_ENTRY(NAME, HIGH, BT)                                  \
extern "C" __global__ void NAME(                                            \
    const unsigned char* __restrict__ weight,                               \
    const float* __restrict__ hidden_states,                                \
    int hidden_dim, int vocab, int token_base,                              \
    float* __restrict__ logits                                              \
) {                                                                         \
    lm_head_rows_k_affine<HIGH, BT>(weight, hidden_states, hidden_dim,      \
                                    vocab, token_base, logits);             \
}

LM_HEAD_Q4_0_ENTRY(lm_head_q4_0_b1, 1)
LM_HEAD_Q4_0_ENTRY(lm_head_q4_0_b2, 2)
LM_HEAD_Q4_0_ENTRY(lm_head_q4_0_b3, 3)
LM_HEAD_Q4_0_ENTRY(lm_head_q4_0_b4, 4)
LM_HEAD_Q4_0_ENTRY(lm_head_q4_0_b5, 5)
LM_HEAD_Q4_0_ENTRY(lm_head_q4_0_b6, 6)
LM_HEAD_Q4_0_ENTRY(lm_head_q4_0_b7, 7)
LM_HEAD_Q4_0_ENTRY(lm_head_q4_0_b8, 8)

LM_HEAD_KAFF_ENTRY(lm_head_q4_k_b1, false, 1)
LM_HEAD_KAFF_ENTRY(lm_head_q4_k_b2, false, 2)
LM_HEAD_KAFF_ENTRY(lm_head_q4_k_b3, false, 3)
LM_HEAD_KAFF_ENTRY(lm_head_q4_k_b4, false, 4)
LM_HEAD_KAFF_ENTRY(lm_head_q4_k_b5, false, 5)
LM_HEAD_KAFF_ENTRY(lm_head_q4_k_b6, false, 6)
LM_HEAD_KAFF_ENTRY(lm_head_q4_k_b7, false, 7)
LM_HEAD_KAFF_ENTRY(lm_head_q4_k_b8, false, 8)

LM_HEAD_KAFF_ENTRY(lm_head_q5_k_b1, true, 1)
LM_HEAD_KAFF_ENTRY(lm_head_q5_k_b2, true, 2)
LM_HEAD_KAFF_ENTRY(lm_head_q5_k_b3, true, 3)
LM_HEAD_KAFF_ENTRY(lm_head_q5_k_b4, true, 4)
LM_HEAD_KAFF_ENTRY(lm_head_q5_k_b5, true, 5)
LM_HEAD_KAFF_ENTRY(lm_head_q5_k_b6, true, 6)
LM_HEAD_KAFF_ENTRY(lm_head_q5_k_b7, true, 7)
LM_HEAD_KAFF_ENTRY(lm_head_q5_k_b8, true, 8)

