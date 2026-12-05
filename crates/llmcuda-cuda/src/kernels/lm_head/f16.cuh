// ---------------------------------------------------------------------------
// The same GEMV over an F16 weight tensor.
// ---------------------------------------------------------------------------
//
// Structurally the bf16 body with one line changed: an IEEE half needs a real
// conversion where bf16 needs only a shift. Everything else — 8 elements per
// lane in one `uint4`, 256 per warp per step, no staging and no alignment
// prologue — holds for exactly the same reason, because an f16 row is dense
// and `hidden` is a multiple of 512.
//
// It is a separate body rather than a template parameter over the bf16 one on
// purpose. The bf16 GEMV serves `qwen35`'s head and its attn_q/k/v — 2.54 GiB
// of the shipped dense model — and it has **no differential test of its own**
// in `crates/llmcuda-engine/tests`. Refactoring a live, unguarded path to save
// forty lines trades a real risk for a cosmetic gain. If a bf16 differential
// lands later, folding the two together is a safe follow-up.
//
// `cvt.f32.f16` rather than a hand-rolled widening: NVRTC has no include path
// so `__half2float` is unreachable, and the hardware instruction gets
// subnormal halves right, which a shift-and-mask version has to be told about.
// The quantizer emits subnormals for near-zero values, so that path is live.
__device__ __forceinline__ float widen_f16(unsigned int bits) {
    unsigned short h = (unsigned short)(bits & 0xFFFFu);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

template <int BT>
__device__ __forceinline__ void lm_head_rows_f16(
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

    const uint4* g4 = (const uint4*)(weight + (long long)row * hidden_dim * 2);
    const float* x = hidden_states + (long long)token_base * hidden_dim;

    float acc[BT];
    #pragma unroll
    for (int t = 0; t < BT; ++t) acc[t] = 0.0f;

    for (int base = 0; base < hidden_dim; base += 32 * 8) {
        int j = base + lane * 8;
        uint4 p = g4[(base >> 3) + lane];
        float w0 = widen_f16(p.x);
        float w1 = widen_f16(p.x >> 16);
        float w2 = widen_f16(p.y);
        float w3 = widen_f16(p.y >> 16);
        float w4 = widen_f16(p.z);
        float w5 = widen_f16(p.z >> 16);
        float w6 = widen_f16(p.w);
        float w7 = widen_f16(p.w >> 16);

        #pragma unroll
        for (int t = 0; t < BT; ++t) {
            const float* xt = x + (long long)t * hidden_dim + j;
            float4 xa = *(const float4*)xt;
            float4 xb = *(const float4*)(xt + 4);
            acc[t] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w
                    + w4 * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w;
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

#define LM_HEAD_F16_ENTRY(NAME, BT)                                         \
extern "C" __global__ void NAME(                                            \
    const unsigned char* __restrict__ weight,                               \
    const float* __restrict__ hidden_states,                                \
    int hidden_dim,                                                         \
    int vocab,                                                              \
    int token_base,                                                         \
    float* __restrict__ logits                                              \
) {                                                                         \
    lm_head_rows_f16<BT>(weight, hidden_states, hidden_dim, vocab,          \
                         token_base, logits);                               \
}

LM_HEAD_F16_ENTRY(lm_head_f16_b1, 1)
LM_HEAD_F16_ENTRY(lm_head_f16_b2, 2)
LM_HEAD_F16_ENTRY(lm_head_f16_b3, 3)
LM_HEAD_F16_ENTRY(lm_head_f16_b4, 4)
LM_HEAD_F16_ENTRY(lm_head_f16_b5, 5)
LM_HEAD_F16_ENTRY(lm_head_f16_b6, 6)
LM_HEAD_F16_ENTRY(lm_head_f16_b7, 7)
LM_HEAD_F16_ENTRY(lm_head_f16_b8, 8)

