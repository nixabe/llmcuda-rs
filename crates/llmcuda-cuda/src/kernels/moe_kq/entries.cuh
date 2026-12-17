extern "C" {

#define KQ_FFN_GEMV(NAME, FG, FU) \
    __global__ void NAME( \
        const unsigned char* __restrict__ gate_q, const unsigned char* __restrict__ up_q, \
        const float* __restrict__ hidden_states, const int* __restrict__ sorted_token_ids, \
        const int* __restrict__ expert_ids, const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, float* __restrict__ inter \
    ) { \
        kq_ffn_gemv_impl<FG, FU>(gate_q, up_q, hidden_states, sorted_token_ids, expert_ids, \
            valid_tokens, top_k, block_size, hidden, intermediate, inter); \
    }

#define KQ_DOWN_GEMV(NAME, F) \
    __global__ void NAME( \
        const unsigned char* __restrict__ down_q, const float* __restrict__ inter, \
        const float* __restrict__ topk_weights, const int* __restrict__ sorted_token_ids, \
        const int* __restrict__ expert_ids, const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, float* __restrict__ partial \
    ) { \
        kq_down_gemv_impl<F>(down_q, inter, topk_weights, sorted_token_ids, expert_ids, \
            valid_tokens, top_k, block_size, hidden, intermediate, partial); \
    }

KQ_FFN_GEMV(kq_ffn_gemv_q4k_q4k,     KQ_Q4K,   KQ_Q4K)
KQ_FFN_GEMV(kq_ffn_gemv_q4k_q5k,     KQ_Q4K,   KQ_Q5K)
KQ_FFN_GEMV(kq_ffn_gemv_q4k_iq4xs,   KQ_Q4K,   KQ_IQ4XS)
KQ_FFN_GEMV(kq_ffn_gemv_q5k_q4k,     KQ_Q5K,   KQ_Q4K)
KQ_FFN_GEMV(kq_ffn_gemv_q5k_q5k,     KQ_Q5K,   KQ_Q5K)
KQ_FFN_GEMV(kq_ffn_gemv_q5k_iq4xs,   KQ_Q5K,   KQ_IQ4XS)
KQ_FFN_GEMV(kq_ffn_gemv_iq4xs_q4k,   KQ_IQ4XS, KQ_Q4K)
KQ_FFN_GEMV(kq_ffn_gemv_iq4xs_q5k,   KQ_IQ4XS, KQ_Q5K)
KQ_FFN_GEMV(kq_ffn_gemv_iq4xs_iq4xs, KQ_IQ4XS, KQ_IQ4XS)
KQ_DOWN_GEMV(kq_down_gemv_q4k,   KQ_Q4K)
KQ_DOWN_GEMV(kq_down_gemv_q5k,   KQ_Q5K)
KQ_DOWN_GEMV(kq_down_gemv_iq4xs, KQ_IQ4XS)
KQ_DOWN_GEMV(kq_down_gemv_q6k,   KQ_Q6K)

// `sums[b] = scales[b] * sum of the 32 int8 of block b`: the term a
// K-quant's minimum contracts against.
__global__ void kq_block_sums(
    const signed char* __restrict__ q, const float* __restrict__ scales,
    float* __restrict__ sums, long long blocks
) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x; b < blocks; b += stride) {
        const unsigned int* p = (const unsigned int*)(q + b * 32);
        int total = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned int v = p[i];
            total += (signed char)(v) + (signed char)(v >> 8)
                   + (signed char)(v >> 16) + (signed char)(v >> 24);
        }
        sums[b] = scales[b] * (float)total;
    }
}

#define KQ_FFN(NAME, FG, FU, M) \
    __global__ void __launch_bounds__(KQ_WARPS * 32, 2) NAME( \
        const unsigned char* __restrict__ gate_q, const unsigned char* __restrict__ up_q, \
        const signed char* __restrict__ xq, const float* __restrict__ xscale, \
        const float* __restrict__ xsum, const int* __restrict__ sorted_token_ids, \
        const int* __restrict__ expert_ids, const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, \
        signed char* __restrict__ iq, float* __restrict__ iq_scales, \
        float* __restrict__ iq_sums \
    ) { \
        kq_ffn_impl<FG, FU, M, M / 8>(gate_q, up_q, xq, xscale, xsum, sorted_token_ids, \
            expert_ids, valid_tokens, top_k, block_size, hidden, intermediate, \
            iq, iq_scales, iq_sums); \
    }

#define KQ_FFN_PAIR(NAME, FG, FU) \
    KQ_FFN(NAME##_m32, FG, FU, 32) \
    KQ_FFN(NAME##_m64, FG, FU, 64)

#define KQ_DOWN(NAME, F, M) \
    __global__ void __launch_bounds__(KQ_WARPS * 32, 2) NAME( \
        const unsigned char* __restrict__ down_q, const signed char* __restrict__ iq, \
        const float* __restrict__ iscale, const float* __restrict__ isum, \
        const float* __restrict__ topk_weights, const int* __restrict__ sorted_token_ids, \
        const int* __restrict__ expert_ids, const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, \
        float* __restrict__ partial \
    ) { \
        kq_down_impl<F, M, M / 8>(down_q, iq, iscale, isum, topk_weights, \
            sorted_token_ids, expert_ids, valid_tokens, top_k, block_size, hidden, \
            intermediate, partial); \
    }

KQ_FFN_PAIR(kq_ffn_q4k_q4k,     KQ_Q4K,   KQ_Q4K)
KQ_FFN_PAIR(kq_ffn_q4k_q5k,     KQ_Q4K,   KQ_Q5K)
KQ_FFN_PAIR(kq_ffn_q4k_q6k,     KQ_Q4K,   KQ_Q6K)
KQ_FFN_PAIR(kq_ffn_q4k_iq4xs,   KQ_Q4K,   KQ_IQ4XS)
KQ_FFN_PAIR(kq_ffn_q5k_q4k,     KQ_Q5K,   KQ_Q4K)
KQ_FFN_PAIR(kq_ffn_q5k_q5k,     KQ_Q5K,   KQ_Q5K)
KQ_FFN_PAIR(kq_ffn_q5k_q6k,     KQ_Q5K,   KQ_Q6K)
KQ_FFN_PAIR(kq_ffn_q5k_iq4xs,   KQ_Q5K,   KQ_IQ4XS)
KQ_FFN_PAIR(kq_ffn_q6k_q4k,     KQ_Q6K,   KQ_Q4K)
KQ_FFN_PAIR(kq_ffn_q6k_q5k,     KQ_Q6K,   KQ_Q5K)
KQ_FFN_PAIR(kq_ffn_q6k_q6k,     KQ_Q6K,   KQ_Q6K)
KQ_FFN_PAIR(kq_ffn_q6k_iq4xs,   KQ_Q6K,   KQ_IQ4XS)
KQ_FFN_PAIR(kq_ffn_iq4xs_q4k,   KQ_IQ4XS, KQ_Q4K)
KQ_FFN_PAIR(kq_ffn_iq4xs_q5k,   KQ_IQ4XS, KQ_Q5K)
KQ_FFN_PAIR(kq_ffn_iq4xs_q6k,   KQ_IQ4XS, KQ_Q6K)
KQ_FFN_PAIR(kq_ffn_iq4xs_iq4xs, KQ_IQ4XS, KQ_IQ4XS)

KQ_DOWN(kq_down_q4k_m32,   KQ_Q4K,   32)
KQ_DOWN(kq_down_q4k_m64,   KQ_Q4K,   64)
KQ_DOWN(kq_down_q5k_m32,   KQ_Q5K,   32)
KQ_DOWN(kq_down_q5k_m64,   KQ_Q5K,   64)
KQ_DOWN(kq_down_q6k_m32,   KQ_Q6K,   32)
KQ_DOWN(kq_down_q6k_m64,   KQ_Q6K,   64)
KQ_DOWN(kq_down_iq4xs_m32, KQ_IQ4XS, 32)
KQ_DOWN(kq_down_iq4xs_m64, KQ_IQ4XS, 64)

}  // extern "C"
