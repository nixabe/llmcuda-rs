// ---------------------------------------------------------------------------
// The same GEMV over a bf16 weight tensor.
// ---------------------------------------------------------------------------
//
// `Qwen3.8-27B-UD-Q8_K_XL` stores `output.weight`, every attention `attn_q` /
// `attn_k` / `attn_v`, and `nextn.eh_proj` as bf16 — 53 of its 866 tensors,
// and the only ones this kernel family is asked for that are not Q8_0. They
// are also the *largest* ones it is asked for: the head alone is 2.54 GiB.
// Widening them to fp32 on the host would cost 5.1 GiB on the card and double
// the per-token read of the single most bandwidth-expensive tensor in the
// model, and requantizing them to Q8_0 would change the model. So the kernel
// reads them where they are.
//
// bf16 is a truncated fp32, so widening is `bits << 16` — exact, and with no
// hardware conversion instruction needed. That is also why there is no
// staging buffer here and no alignment prologue: a bf16 row is dense, every
// byte of a fetched sector is used, and a row starts at `v * hidden * 2` with
// `hidden` a multiple of 512, so every load below is naturally aligned. The
// Q8_0 path needs its staging pass only because a 34-byte block stride puts
// useful bytes across sector boundaries; that problem does not exist here.
//
// Each lane takes 8 consecutive elements — one `uint4`, 16 bytes, which is
// the widest load there is and matches what the Q8_0 path's staging pass
// achieves. A warp therefore covers 256 elements per iteration, and
// `hidden_dim` must be a multiple of 256 for the loop to have no ragged
// tail. `LmHeadKernels::with_row_tile` already requires a multiple of 512.
__device__ __forceinline__ float widen_bf16(unsigned int bits) {
    return __int_as_float((int)(bits << 16));
}

template <int BT, int RT>
__device__ __forceinline__ void lm_head_rows_bf16(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ hidden_states,
    int hidden_dim,
    int vocab,
    int token_base,
    float* __restrict__ logits
) {
    int row = (blockIdx.x * blockDim.y + threadIdx.y) * RT;
    int lane = threadIdx.x;
    if (row >= vocab) return;

    const uint4* g4[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        g4[rt] = (const uint4*)(weight + (long long)(row + rt) * hidden_dim * 2);
    }
    const float* x = hidden_states + (long long)token_base * hidden_dim;

    float acc[RT * BT];
    #pragma unroll
    for (int t = 0; t < RT * BT; ++t) acc[t] = 0.0f;

    for (int base = 0; base < hidden_dim; base += 32 * 8) {
        int j = base + lane * 8;
        // Two `float4` per token, loaded before the row loop so all RT rows'
        // FMAs feed from the same registers — the row tile's whole purpose,
        // as in the Q8_0 body above.
        float4 xa[BT];
        float4 xb[BT];
        #pragma unroll
        for (int t = 0; t < BT; ++t) {
            const float* xt = x + (long long)t * hidden_dim + j;
            xa[t] = *(const float4*)xt;
            xb[t] = *(const float4*)(xt + 4);
        }
        #pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            uint4 p = g4[rt][(base >> 3) + lane];
            float w0 = widen_bf16(p.x & 0xFFFFu);
            float w1 = widen_bf16(p.x >> 16);
            float w2 = widen_bf16(p.y & 0xFFFFu);
            float w3 = widen_bf16(p.y >> 16);
            float w4 = widen_bf16(p.z & 0xFFFFu);
            float w5 = widen_bf16(p.z >> 16);
            float w6 = widen_bf16(p.w & 0xFFFFu);
            float w7 = widen_bf16(p.w >> 16);
            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                acc[rt * BT + t] += w0 * xa[t].x + w1 * xa[t].y
                                  + w2 * xa[t].z + w3 * xa[t].w
                                  + w4 * xb[t].x + w5 * xb[t].y
                                  + w6 * xb[t].z + w7 * xb[t].w;
            }
        }
    }

    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (int t = 0; t < BT; ++t) {
            float v = acc[rt * BT + t];
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, off);
            }
            if (lane == 0) {
                logits[(long long)(token_base + t) * vocab + row + rt] = v;
            }
        }
    }
}

#define LM_HEAD_BF16_ENTRY(NAME, BT, RT)                                    \
extern "C" __global__ void NAME(                                            \
    const unsigned char* __restrict__ weight,                               \
    const float* __restrict__ hidden_states,                                \
    int hidden_dim,                                                         \
    int vocab,                                                              \
    int token_base,                                                         \
    float* __restrict__ logits                                              \
) {                                                                         \
    lm_head_rows_bf16<BT, RT>(weight, hidden_states, hidden_dim, vocab,     \
                              token_base, logits);                          \
}

LM_HEAD_BF16_ENTRY(lm_head_bf16_b1, 1, 1)
LM_HEAD_BF16_ENTRY(lm_head_bf16_b2, 2, 1)
LM_HEAD_BF16_ENTRY(lm_head_bf16_b3, 3, 1)
LM_HEAD_BF16_ENTRY(lm_head_bf16_b4, 4, 1)
LM_HEAD_BF16_ENTRY(lm_head_bf16_b5, 5, 1)
LM_HEAD_BF16_ENTRY(lm_head_bf16_b6, 6, 1)
LM_HEAD_BF16_ENTRY(lm_head_bf16_b7, 7, 1)
LM_HEAD_BF16_ENTRY(lm_head_bf16_b8, 8, 1)
LM_HEAD_BF16_ENTRY(lm_head_bf16_b3r2, 3, 2)
LM_HEAD_BF16_ENTRY(lm_head_bf16_b3r4, 3, 4)

