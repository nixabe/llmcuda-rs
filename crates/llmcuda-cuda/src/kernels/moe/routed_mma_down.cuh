// -------------------------------------------------------------------------
// 3c. The down projection on the integer tensor cores.
// -------------------------------------------------------------------------
//
// Same shape of argument as `moe_expert_ffn_mma`, one format down. A Q8_0
// block is 32 int8 with an fp16 scale, so the scale factors out of *two*
// consecutive `m8n8k16` contractions rather than one, and the quants need no
// bit-unpacking at all — the only thing standing between them and a tensor
// core is the 34-byte block stride, which puts every four-byte operand off a
// word boundary.
//
// `kernels::mma` solves that for the dense projections by repacking the tensor
// into split quant and scale arrays. That is not affordable here: `ffn_down_
// exps` is 10.7 G weights across the 40 layers, and a second copy would not
// fit beside the model. Staging through shared memory solves it for free —
// the kernel chooses the shared layout, so it can put the quants on a word
// boundary and the scales somewhere else entirely.
//
// grid: (ceil(hidden / MOE_MMA_ROWS), expert_block_capacity). The contraction
// runs over `intermediate` rather than `hidden`.


// Two compiled variants of the same body, for the same reason
// `moe_expert_ffn_mma_fused_iq`/`moe_expert_ffn_mma_narrow` above are two. See that
// pair's comment.
__global__ void __launch_bounds__(MOE_MMA_WARPS * 32, 4)
moe_expert_down_mma_narrow(
    const unsigned char* __restrict__ down_q,
    const signed char* __restrict__ iq,
    const float* __restrict__ iscale,
    const float* __restrict__ topk_weights,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    float* __restrict__ partial
) {
    moe_expert_down_mma_impl<32, 4>(
        down_q, iq, iscale, topk_weights, sorted_token_ids, expert_ids,
        valid_tokens, top_k, block_size, hidden, intermediate, partial);
}

__global__ void __launch_bounds__(MOE_MMA_WARPS * 32, MOE_DOWN_BLOCKS_PER_SM)
moe_expert_down_mma(
    const unsigned char* __restrict__ down_q,
    const signed char* __restrict__ iq,
    const float* __restrict__ iscale,
    const float* __restrict__ topk_weights,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    float* __restrict__ partial
) {
    moe_expert_down_mma_impl<MOE_MMA_M, MOE_MMA_MF>(
        down_q, iq, iscale, topk_weights, sorted_token_ids, expert_ids,
        valid_tokens, top_k, block_size, hidden, intermediate, partial);
}

// The gate/up half of the grouped GEMM when both stacks are Q8_0.
//
// `Qwen3.6-35B-A3B-UD-Q6_K_XL` stores `ffn_gate_exps` and `ffn_up_exps` as
// Q6_K on every block but **39**, where they are Q8_0. One layer in forty took
// the fp32 fallback for that, and it cost 5.8 ms of a 246 ms pass against
// 1.5 ms for a tensor-core layer -- 2.4% of prefill for 2.5% of the model.
//
// It is `moe_expert_ffn_mma`'s body with `moe_expert_down_mma`'s operand
// handling: the same tile shape, the same lane roles, the same SwiGLU
// epilogue, but a Q8_0 weight tile and an fp32 block scale where Q6_K needed a
// packed six-bit tile and an int8 sub-scale. The staged layout is
// `MOE_MMA_DSTRIDE` -- `MOE_MMA_KC` quant bytes then `MOE_MMA_KC / 32` fp32
// scales -- for both matrices.
//
// grid and block are `moe_expert_ffn_mma`'s exactly, so the two are
// interchangeable at the launch site.
__global__ void moe_expert_ffn_mma_q8(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const signed char* __restrict__ xq,
    const float* __restrict__ xscale,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    unsigned char* swg = (unsigned char*)llmcuda_shared;
    unsigned char* swu = swg + MOE_MMA_ROWS * MOE_MMA_DSTRIDE;
    signed char*   sa  = (signed char*)(swu + MOE_MMA_ROWS * MOE_MMA_DSTRIDE);
    float*         sas = (float*)(sa + MOE_MMA_M * MOE_MMA_ASTRIDE);
    long long*     rows = (long long*)(sas + MOE_MMA_M * (MOE_MMA_KC / 32));

    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    int numel = (*valid_tokens) * top_k;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int r0   = blockIdx.x * MOE_MMA_ROWS;

    if (tid < MOE_MMA_M) {
        int flat = tid < block_size
            ? sorted_token_ids[(long long)blk * block_size + tid]
            : numel;
        rows[tid] = flat < numel ? (long long)(flat / top_k) : -1;
    }
    __syncthreads();

    int nload = warp * MOE_MMA_N + (lane >> 2);
    int arow  = lane >> 2;
    int quad  = (lane & 3) * 4;
    int ccol  = warp * MOE_MMA_N + (lane & 3) * 2;

    long long ebase = (long long)e * intermediate * hidden;
    int kblocks = hidden >> 5;

    float accg[MOE_MMA_MF][2];
    float accu[MOE_MMA_MF][2];
    #pragma unroll
    for (int mf = 0; mf < MOE_MMA_MF; ++mf) {
        accg[mf][0] = 0.0f; accg[mf][1] = 0.0f;
        accu[mf][0] = 0.0f; accu[mf][1] = 0.0f;
    }

    for (int kc = 0; kc < hidden; kc += MOE_MMA_KC) {
        __syncthreads();

        // A warp stages whole rows of both matrices. The quants of a Q8_0
        // block start at byte 2 of a 34-byte block, so they are even-aligned
        // and never word-aligned; 16 bits is the widest legal load, and `t` is
        // even so a pair never straddles a block boundary.
        for (int r = warp; r < MOE_MMA_ROWS; r += MOE_MMA_WARPS) {
            int n = r0 + r;
            if (n < intermediate) {
                long long off = (ebase + (long long)n * hidden + kc) >> 5;
                const unsigned char* sg = gate_q + off * 34;
                const unsigned char* su = up_q   + off * 34;
                for (int t = lane * 2; t < MOE_MMA_KC; t += 64) {
                    int at = (t >> 5) * 34 + 2 + (t & 31);
                    *(unsigned short*)(swg + r * MOE_MMA_DSTRIDE + t) =
                        *(const unsigned short*)(sg + at);
                    *(unsigned short*)(swu + r * MOE_MMA_DSTRIDE + t) =
                        *(const unsigned short*)(su + at);
                }
                if (lane < (MOE_MMA_KC / 32)) {
                    *(float*)(swg + r * MOE_MMA_DSTRIDE + MOE_MMA_KC + lane * 4) =
                        half_bits_to_float(*(const unsigned short*)(sg + lane * 34));
                    *(float*)(swu + r * MOE_MMA_DSTRIDE + MOE_MMA_KC + lane * 4) =
                        half_bits_to_float(*(const unsigned short*)(su + lane * 34));
                }
            } else if (lane < (MOE_MMA_KC / 32)) {
                // A row past `intermediate` contributes nothing, and zeroing
                // the scale is enough to guarantee it: every product it feeds
                // is multiplied by it.
                *(float*)(swg + r * MOE_MMA_DSTRIDE + MOE_MMA_KC + lane * 4) = 0.0f;
                *(float*)(swu + r * MOE_MMA_DSTRIDE + MOE_MMA_KC + lane * 4) = 0.0f;
            }
        }

        for (int idx = tid; idx < MOE_MMA_M * (MOE_MMA_KC / 4); idx += blockDim.x) {
            int m  = idx / (MOE_MMA_KC / 4);
            int k4 = (idx % (MOE_MMA_KC / 4)) * 4;
            long long row = rows[m];
            unsigned int v = row >= 0
                ? *(const unsigned int*)(xq + row * hidden + kc + k4)
                : 0u;
            *(unsigned int*)(sa + m * MOE_MMA_ASTRIDE + k4) = v;
        }
        for (int idx = tid; idx < MOE_MMA_M * (MOE_MMA_KC / 32); idx += blockDim.x) {
            int m  = idx / (MOE_MMA_KC / 32);
            int kb = idx % (MOE_MMA_KC / 32);
            long long row = rows[m];
            sas[m * (MOE_MMA_KC / 32) + kb] =
                row >= 0 ? xscale[row * kblocks + (kc >> 5) + kb] : 0.0f;
        }
        __syncthreads();

        for (int kk = 0; kk < MOE_MMA_KC; kk += 16) {
            unsigned int bg = *(const unsigned int*)(
                swg + nload * MOE_MMA_DSTRIDE + kk + quad);
            unsigned int bu = *(const unsigned int*)(
                swu + nload * MOE_MMA_DSTRIDE + kk + quad);

            // One Q8_0 scale spans 32 contraction elements, so it is the same
            // for this k-step and the next.
            int sb = kk >> 5;
            float wg0 = *(const float*)(
                swg + ccol * MOE_MMA_DSTRIDE + MOE_MMA_KC + sb * 4);
            float wg1 = *(const float*)(
                swg + (ccol + 1) * MOE_MMA_DSTRIDE + MOE_MMA_KC + sb * 4);
            float wu0 = *(const float*)(
                swu + ccol * MOE_MMA_DSTRIDE + MOE_MMA_KC + sb * 4);
            float wu1 = *(const float*)(
                swu + (ccol + 1) * MOE_MMA_DSTRIDE + MOE_MMA_KC + sb * 4);

            #pragma unroll
            for (int mf = 0; mf < MOE_MMA_MF; ++mf) {
                float dx = sas[(mf * 8 + arow) * (MOE_MMA_KC / 32) + sb];
                unsigned int a = *(const unsigned int*)(
                    sa + (mf * 8 + arow) * MOE_MMA_ASTRIDE + kk + quad);
                int g0 = 0, g1 = 0, u0 = 0, u1 = 0;
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(g0), "+r"(g1) : "r"(a), "r"(bg));
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(u0), "+r"(u1) : "r"(a), "r"(bu));
                accg[mf][0] += (float)g0 * dx * wg0;
                accg[mf][1] += (float)g1 * dx * wg1;
                accu[mf][0] += (float)u0 * dx * wu0;
                accu[mf][1] += (float)u1 * dx * wu1;
            }
        }
    }

    // SwiGLU, written exactly as `llmcuda_kernels::norm::silu`, and padding slots
    // dropped rather than written -- both as `moe_expert_ffn_mma` has them.
    #pragma unroll
    for (int mf = 0; mf < MOE_MMA_MF; ++mf) {
        int m = mf * 8 + arow;
        if (m < block_size && rows[m] >= 0) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int n = r0 + ccol + j;
                if (n < intermediate) {
                    float g = (j == 0) ? accg[mf][0] : accg[mf][1];
                    float u = (j == 0) ? accu[mf][0] : accu[mf][1];
                    float act = g / (1.0f + expf(-g));
                    inter[((long long)blk * block_size + m) * intermediate + n] = act * u;
                }
            }
        }
    }
}


