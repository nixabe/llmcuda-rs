// ---------------------------------------------------------------------------
// The same GEMV over a Q6_K weight tensor.
// ---------------------------------------------------------------------------
//
// Neither shipped file stores a tensor this kernel family is asked for as
// Q6_K — both put their projections and their head at Q8_0 or bf16, and Q6_K
// appears only in the expert stacks, which `moe.rs` owns. This body exists for
// the *other* files: the ordinary community quant of either architecture is
// uniform, so `token_embd.weight` and every projection arrive as Q6_K.
//
// It is a fallback and is written as one. There is no staging pass, no row
// tile and no prefetch — a 210-byte superblock stride defeats the alignment
// trick the Q8_0 body is built around, and the file that needs this path is
// not the file whose numbers are in docs/BENCHMARKS.md. What it has instead is
// the indexing the format already wants: one lane per `l`, which is exactly
// how `dequantize_row_q6_K` walks a superblock, so every load below is a
// 32-lane contiguous byte read and the 6-bit unpacking is the reference's
// arithmetic with nothing rearranged.
//
// A warp covers one 128-element half per step and two halves per superblock,
// so `hidden_dim` must be a multiple of 256. GGUF enforces that already —
// `ne[0] % blck_size != 0` is refused at parse — and `with_row_tile` requires
// a multiple of 512 on top, so the check in `forward` is a guard rail rather
// than a live branch.
//
// Operand order is `(d * scale) * q`, the same as `dequant.rs`'s
// `dequantize_q6_k` and `llmcuda_kernels::quant::dequantize_q6_k`. Reassociating
// to `d * (scale * q)` is mathematically equal, rounds differently, and would
// cost the weight-level bit-identity for nothing.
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
    // applies, and depends only on the lane, so it is hoisted out of both
    // loops.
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
            // are interleaved across the half at l, l+32, l+64, l+96 — the
            // format's own layout, not a choice made here.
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
