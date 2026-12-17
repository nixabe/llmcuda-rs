// ---------------------------------------------------------------------------
// The same GEMV over a Q6_K weight tensor.
// ---------------------------------------------------------------------------
//
// The `qwen35moe` and `qwen35` files put their projections and their head at
// Q8_0 or bf16; the community quants of either architecture, and the
// `qwen4exp` QUASAR quants (`output.weight` and every `attn_q`), store them
// as Q6_K. A `hidden_dim` that is a multiple of 1,024 takes the staged body
// below this one; this one serves any other multiple of 256.
//
// It is a fallback: no staging pass, no row tile and no prefetch. A 210-byte
// superblock stride defeats the alignment trick the Q8_0 body is built
// around, and the file that needs this path is not the one whose numbers are
// in docs/BENCHMARKS.md. It uses the format's own indexing, one lane per `l`
// as `dequantize_row_q6_K` walks a superblock, so every load below is a
// 32-lane contiguous byte read and the 6-bit unpacking is the reference's
// arithmetic with nothing rearranged.
//
// A warp covers one 128-element half per step and two halves per superblock,
// so `hidden_dim` must be a multiple of 256. GGUF already refuses
// `ne[0] % blck_size != 0` at parse and `with_row_tile` requires a multiple
// of 512, so the check in `forward` is a guard rail, not a live branch.
//
// Operand order is `(d * scale) * q`, as in `dequant.rs`'s `dequantize_q6_k`
// and `llmcuda_kernels::quant::dequantize_q6_k`. `d * (scale * q)` rounds
// differently and would cost the weight-level bit-identity.
template <int BT>
__device__ __forceinline__ void lm_head_rows_q6_k(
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

    int nsb = hidden_dim >> 8;
    const unsigned char* w = weight + (long long)row * nsb * 210;
    const float* x = hidden_states + (long long)token_base * hidden_dim;

    float acc[BT];
    #pragma unroll
    for (int t = 0; t < BT; ++t) acc[t] = 0.0f;

    // `is` selects which of the two per-16-element scales in a lane's quarter
    // applies; it depends only on the lane.
    int is = lane >> 4;

    for (int sb = 0; sb < nsb; ++sb) {
        const unsigned char* base = w + (long long)sb * 210;
        // One broadcast load of the superblock delta for all 256 elements.
        float d = load_half_le(base + 208);

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned char* ql = base + half * 64;
            const unsigned char* qh = base + 128 + half * 32;
            const signed char*   sc = (const signed char*)(base + 192 + half * 8);

            // Three contiguous 32-byte warp reads. The four codes a lane owns
            // are interleaved across the half at l, l+32, l+64, l+96, the
            // format's own layout.
            unsigned int ql0 = ql[lane];
            unsigned int ql1 = ql[lane + 32];
            unsigned int qhb = qh[lane];

            int raw1 = (int)((ql0 & 0xFu) | ((qhb & 3u) << 4));
            int raw2 = (int)((ql1 & 0xFu) | (((qhb >> 2) & 3u) << 4));
            int raw3 = (int)((ql0 >> 4)   | (((qhb >> 4) & 3u) << 4));
            int raw4 = (int)((ql1 >> 4)   | (((qhb >> 6) & 3u) << 4));

            float w0 = d * (float)sc[is]     * (float)(raw1 - 32);
            float w1 = d * (float)sc[is + 2] * (float)(raw2 - 32);
            float w2 = d * (float)sc[is + 4] * (float)(raw3 - 32);
            float w3 = d * (float)sc[is + 6] * (float)(raw4 - 32);

            int j = (sb << 8) + half * 128 + lane;
            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                const float* xt = x + (long long)t * hidden_dim + j;
                acc[t] += w0 * xt[0] + w1 * xt[32] + w2 * xt[64] + w3 * xt[96];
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

#define LM_HEAD_Q6_K_ENTRY(NAME, BT)                                        \
extern "C" __global__ void NAME(                                            \
    const unsigned char* __restrict__ weight,                               \
    const float* __restrict__ hidden_states,                                \
    int hidden_dim,                                                         \
    int vocab,                                                              \
    int token_base,                                                         \
    float* __restrict__ logits                                              \
) {                                                                         \
    lm_head_rows_q6_k<BT>(weight, hidden_states, hidden_dim, vocab,         \
                          token_base, logits);                              \
}

LM_HEAD_Q6_K_ENTRY(lm_head_q6_k_b1, 1)
LM_HEAD_Q6_K_ENTRY(lm_head_q6_k_b2, 2)
LM_HEAD_Q6_K_ENTRY(lm_head_q6_k_b3, 3)
LM_HEAD_Q6_K_ENTRY(lm_head_q6_k_b4, 4)
LM_HEAD_Q6_K_ENTRY(lm_head_q6_k_b5, 5)
LM_HEAD_Q6_K_ENTRY(lm_head_q6_k_b6, 6)
LM_HEAD_Q6_K_ENTRY(lm_head_q6_k_b7, 7)
LM_HEAD_Q6_K_ENTRY(lm_head_q6_k_b8, 8)

// ---------------------------------------------------------------------------
// The staged Q6_K body, for `hidden_dim % 1024 == 0`.
// ---------------------------------------------------------------------------
//
// The body above reads each superblock as 18 single-byte warp loads and
// converts its codes with `I2F`, which on Turing issues at a quarter rate:
// measured 1.04--1.07 ms for a 248,320 x 2,048 head at one token, 67% of the
// card's streaming ceiling, and 1.65 ms at three. This body streams a warp's
// row four superblocks (840 bytes, 105 `uint2`) at a time through shared
// memory, with the next four already in flight in registers, and turns a
// 6-bit code into a float through the mantissa of 2^23. Measured 0.70 ms at
// one token (596 GB/s) and, with four rows a warp, 0.83--0.87 ms at three.
//
// Four superblocks are 840 bytes, a multiple of 8: every stage of every row
// is `uint2`-aligned exactly when the row's superblock count is a multiple
// of four, which is the `hidden_dim % 1024` the host requires.
//
// A lane owns four consecutive elements of each 128-element half: group
// `lane >> 3` (offsets 0, 32, 64, 96 in the half) and `(lane & 7) * 4`
// within it, so one `float4` load of the activations feeds it. The weights
// are `(d * scale) * q`, the reference's operand order, so they are
// bit-identical to `dequantize_q6_k`; only the summation order differs from
// the scalar reference. Every batch tile and row tile takes each row's sum in
// the same order, so they are bit-identical to each other.
#define LM_HEAD_Q6_K_STAGE_U2 105

__device__ __forceinline__ uint2 lm_head_ldg8(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L2::128B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

// A 6-bit code `raw` (0..63) as the float `raw - 32`, exactly.
__device__ __forceinline__ float lm_head_q6_code(unsigned int raw) {
    return __uint_as_float(0x4B000000u | raw) - 8388640.0f;
}

// An int8 scale byte as a float, exactly.
__device__ __forceinline__ float lm_head_q6_scale(unsigned int b) {
    return __uint_as_float(0x4B000000u | ((b & 0xFFu) ^ 0x80u)) - 8388736.0f;
}

template <int BT, int RT>
__device__ __forceinline__ void lm_head_rows_q6_k_staged(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ hidden_states,
    int hidden_dim,
    int vocab,
    int token_base,
    float* __restrict__ logits
) {
    extern __shared__ uint4 lm_head_stage[];
    uint2* stage = reinterpret_cast<uint2*>(lm_head_stage)
                 + threadIdx.y * (LM_HEAD_Q6_K_STAGE_U2 * RT);
    const unsigned char* mine = reinterpret_cast<const unsigned char*>(stage);
    int row = (blockIdx.x * blockDim.y + threadIdx.y) * RT;
    int lane = threadIdx.x;
    // A row tile is only built for a vocabulary that is a multiple of RT, so
    // a live first row means every row of the tile is live.
    if (row >= vocab) return;

    int nsb = hidden_dim >> 8;
    const float* x = hidden_states + (long long)token_base * hidden_dim;
    const uint2* src[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r)
        src[r] = reinterpret_cast<const uint2*>(weight + (long long)(row + r) * nsb * 210);

    float acc[RT * BT];
    #pragma unroll
    for (int i = 0; i < RT * BT; ++i) acc[i] = 0.0f;

    int grp = lane >> 3;
    int sub = (lane & 7) * 4;
    int ql_off = (grp & 1) * 32 + sub;
    int ql_sh = (grp >= 2) ? 4 : 0;
    int qh_sh = grp * 2;
    int sc_idx = grp * 2 + (sub >> 4);

    uint2 pre[RT][4];
    #pragma unroll
    for (int r = 0; r < RT; ++r)
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int idx = lane + k * 32;
            if (idx < LM_HEAD_Q6_K_STAGE_U2) pre[r][k] = lm_head_ldg8(src[r] + idx);
        }

    for (int seg = 0; seg < nsb; seg += 4) {
        #pragma unroll
        for (int r = 0; r < RT; ++r)
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int idx = lane + k * 32;
                if (idx < LM_HEAD_Q6_K_STAGE_U2) stage[r * LM_HEAD_Q6_K_STAGE_U2 + idx] = pre[r][k];
            }
        __syncwarp();
        if (seg + 4 < nsb) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                const uint2* next = src[r] + ((seg + 4) >> 2) * LM_HEAD_Q6_K_STAGE_U2;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int idx = lane + k * 32;
                    if (idx < LM_HEAD_Q6_K_STAGE_U2) pre[r][k] = lm_head_ldg8(next + idx);
                }
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int sb = seg + s;
            float d[RT];
            #pragma unroll
            for (int r = 0; r < RT; ++r)
                d[r] = load_half_le(mine + r * (LM_HEAD_Q6_K_STAGE_U2 * 8) + s * 210 + 208);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int j = (sb << 8) + half * 128 + grp * 32 + sub;
                float4 xv[BT];
                #pragma unroll
                for (int t = 0; t < BT; ++t)
                    xv[t] = *reinterpret_cast<const float4*>(x + (long long)t * hidden_dim + j);
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const unsigned char* base = mine + r * (LM_HEAD_Q6_K_STAGE_U2 * 8) + s * 210;
                    // `s * 210` is even: two 16-bit shared loads a word.
                    const unsigned short* qlp =
                        reinterpret_cast<const unsigned short*>(base + half * 64 + ql_off);
                    const unsigned short* qhp =
                        reinterpret_cast<const unsigned short*>(base + 128 + half * 32 + sub);
                    unsigned int qlw = (unsigned int)qlp[0] | ((unsigned int)qlp[1] << 16);
                    unsigned int qhw = (unsigned int)qhp[0] | ((unsigned int)qhp[1] << 16);
                    unsigned int q4 = ((qlw >> ql_sh) & 0x0F0F0F0Fu)
                                    | (((qhw >> qh_sh) & 0x03030303u) << 4);
                    float ds = d[r] * lm_head_q6_scale(base[192 + half * 8 + sc_idx]);
                    float w0 = ds * lm_head_q6_code(q4 & 0xFFu);
                    float w1 = ds * lm_head_q6_code((q4 >> 8) & 0xFFu);
                    float w2 = ds * lm_head_q6_code((q4 >> 16) & 0xFFu);
                    float w3 = ds * lm_head_q6_code(q4 >> 24);
                    #pragma unroll
                    for (int t = 0; t < BT; ++t)
                        acc[r * BT + t] += w0 * xv[t].x + w1 * xv[t].y + w2 * xv[t].z + w3 * xv[t].w;
                }
            }
        }
        __syncwarp();
    }

    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int t = 0; t < BT; ++t) {
            float v = acc[r * BT + t];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (lane == 0) logits[(long long)(token_base + t) * vocab + row + r] = v;
        }
    }
}

#define LM_HEAD_Q6_K_STAGED_ENTRY(NAME, BT, RT)                             \
extern "C" __global__ void NAME(                                            \
    const unsigned char* __restrict__ weight,                               \
    const float* __restrict__ hidden_states,                                \
    int hidden_dim,                                                         \
    int vocab,                                                              \
    int token_base,                                                         \
    float* __restrict__ logits                                              \
) {                                                                         \
    lm_head_rows_q6_k_staged<BT, RT>(weight, hidden_states, hidden_dim,     \
                                     vocab, token_base, logits);            \
}

LM_HEAD_Q6_K_STAGED_ENTRY(lm_head_q6_k_staged_b1, 1, 1)
LM_HEAD_Q6_K_STAGED_ENTRY(lm_head_q6_k_staged_b2, 2, 1)
LM_HEAD_Q6_K_STAGED_ENTRY(lm_head_q6_k_staged_b3, 3, 1)
LM_HEAD_Q6_K_STAGED_ENTRY(lm_head_q6_k_staged_b4, 4, 1)
LM_HEAD_Q6_K_STAGED_ENTRY(lm_head_q6_k_staged_b5, 5, 1)
LM_HEAD_Q6_K_STAGED_ENTRY(lm_head_q6_k_staged_b6, 6, 1)
LM_HEAD_Q6_K_STAGED_ENTRY(lm_head_q6_k_staged_b7, 7, 1)
LM_HEAD_Q6_K_STAGED_ENTRY(lm_head_q6_k_staged_b8, 8, 1)
LM_HEAD_Q6_K_STAGED_ENTRY(lm_head_q6_k_staged_b3r2, 3, 2)
LM_HEAD_Q6_K_STAGED_ENTRY(lm_head_q6_k_staged_b3r4, 3, 4)
