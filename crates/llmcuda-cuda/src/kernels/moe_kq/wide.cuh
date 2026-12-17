// Gate and up over one dispatch block's slots, then `silu(gate) * up`
// quantized to int8 for the down projection, with its scales and sums.
//
// grid: (ceil(intermediate / KQ_ROWS), expert_block_capacity), 256 threads.
template<int FG, int FU, int M, int MF>
__device__ __forceinline__ void kq_ffn_impl(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const signed char* __restrict__ xq,
    const float* __restrict__ xscale,
    const float* __restrict__ xsum,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    signed char* __restrict__ iq,
    float* __restrict__ iq_scales,
    float* __restrict__ iq_sums
) {
    unsigned char* swg = kq_shared;
    unsigned char* swu = swg + KQ_ROWS * KQ_STRIDE;
    unsigned char* rg  = swu + KQ_ROWS * KQ_STRIDE;
    unsigned char* ru  = rg + KQ_ROWS * KQ_REC;
    signed char*   sa  = (signed char*)(ru + KQ_ROWS * KQ_REC);
    float*         sas = (float*)(sa + M * KQ_STRIDE);
    float*         sxs = sas + M * (KQ_KC / 32);
    int*           rows = (int*)(sxs + M * (KQ_KC / 32));

    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    int numel = (*valid_tokens) * top_k;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int r0   = blockIdx.x * KQ_ROWS;

    if (tid < M) {
        int flat = tid < block_size
            ? sorted_token_ids[(long long)blk * block_size + tid]
            : numel;
        rows[tid] = flat < numel ? flat / top_k : -1;
    }

    // The operand a lane loads and the accumulator columns it owns are
    // different rows: see `moe_expert_ffn_mma_impl`.
    int nload = warp * KQ_N + (lane >> 2);
    int arow  = lane >> 2;
    int quad  = (lane & 3) * 4;
    int ccol  = warp * KQ_N + (lane & 3) * 2;

    long long ebase = (long long)e * intermediate * hidden;

    float accg[MF][2];
    float accu[MF][2];
    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) {
        accg[mf][0] = 0.0f; accg[mf][1] = 0.0f;
        accu[mf][0] = 0.0f; accu[mf][1] = 0.0f;
    }

    for (int kc = 0; kc < hidden; kc += KQ_KC) {
        __syncthreads();
        {
            int jq = lane & 7;
            int c  = lane >> 3;
            int rq = warp * KQ_N + jq;
            int n  = r0 + rq;
            int live = n < intermediate;
            long long idx = ebase + (long long)n * hidden + kc;
            kq_stage<FG>(gate_q, idx, c, live, swg + rq * KQ_STRIDE + c * 32, rg + rq * KQ_REC);
            kq_stage<FU>(up_q,   idx, c, live, swu + rq * KQ_STRIDE + c * 32, ru + rq * KQ_REC);
        }
        kq_stage_activations<M>(xq, xscale, xsum, rows, hidden, kc, sa, sas, sxs,
                                tid, KQ_WARPS * 32);
        __syncthreads();

        kq_contract<FG, MF>(swg, rg, sa, sas, sxs, nload, arow, quad, ccol, accg);
        kq_contract<FU, MF>(swu, ru, sa, sas, sxs, nload, arow, quad, ccol, accu);
    }

    // The staging is dead from here; its allocation becomes one `[M][64]`
    // output tile, so each 32-column block reduces its absmax in a warp.
    __syncthreads();
    float* tile = (float*)kq_shared;
    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) {
        int m = mf * 8 + arow;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float g = accg[mf][j];
            float u = accu[mf][j];
            // `x / (1 + exp(-x))`, as `llmcuda_kernels::norm::silu` has it.
            float v = (g / (1.0f + expf(-g))) * u;
            tile[m * KQ_ROWS + ccol + j] = (r0 + ccol + j) < intermediate ? v : 0.0f;
        }
    }
    __syncthreads();

    for (int qb = warp; qb < M * 2; qb += KQ_WARPS) {
        int m = qb >> 1;
        if (m >= block_size || rows[m] < 0) continue;
        int qg = qb & 1;
        int n = r0 + qg * 32 + lane;
        if (r0 + qg * 32 >= intermediate) continue;
        float v = tile[m * KQ_ROWS + qg * 32 + lane];
        float a = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
        float d = a > 0.0f ? a / 127.0f : 1.0f;
        float inv = a > 0.0f ? 127.0f / a : 0.0f;
        int qv = (int)rintf(v * inv);
        qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
        long long slot = (long long)blk * block_size + m;
        if (n < intermediate) iq[slot * intermediate + n] = (signed char)qv;
        int total = n < intermediate ? qv : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            total += __shfl_xor_sync(0xffffffff, total, off);
        if (lane == 0) {
            long long at = slot * (intermediate / 32) + (n >> 5);
            iq_scales[at] = d;
            iq_sums[at] = d * (float)total;
        }
    }
}

// The down projection of one dispatch block's slots, each weighted into its
// row of `partial`.
//
// grid: (ceil(hidden / KQ_ROWS), expert_block_capacity), 256 threads.
template<int F, int M, int MF>
__device__ __forceinline__ void kq_down_impl(
    const unsigned char* __restrict__ down_q,
    const signed char* __restrict__ iq,
    const float* __restrict__ iscale,
    const float* __restrict__ isum,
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
    unsigned char* sw  = kq_shared;
    unsigned char* rw  = sw + KQ_ROWS * KQ_STRIDE;
    signed char*   sa  = (signed char*)(rw + KQ_ROWS * KQ_REC);
    float*         sas = (float*)(sa + M * KQ_STRIDE);
    float*         sxs = sas + M * (KQ_KC / 32);
    int*           rows = (int*)(sxs + M * (KQ_KC / 32));
    int*           slot_flat = rows + M;

    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    int numel = (*valid_tokens) * top_k;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int r0   = blockIdx.x * KQ_ROWS;

    if (tid < M) {
        int flat = tid < block_size
            ? sorted_token_ids[(long long)blk * block_size + tid]
            : numel;
        slot_flat[tid] = flat;
        // The slot, not the token: gate/up wrote one row a dispatch slot.
        rows[tid] = flat < numel ? blk * block_size + tid : -1;
    }

    int nload = warp * KQ_N + (lane >> 2);
    int arow  = lane >> 2;
    int quad  = (lane & 3) * 4;
    int ccol  = warp * KQ_N + (lane & 3) * 2;

    // `[hidden][intermediate]` an expert.
    long long ebase = (long long)e * hidden * intermediate;

    float acc[MF][2];
    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) { acc[mf][0] = 0.0f; acc[mf][1] = 0.0f; }

    for (int kc = 0; kc < intermediate; kc += KQ_KC) {
        __syncthreads();
        {
            int jq = lane & 7;
            int c  = lane >> 3;
            int rq = warp * KQ_N + jq;
            int n  = r0 + rq;
            long long idx = ebase + (long long)n * intermediate + kc;
            kq_stage<F>(down_q, idx, c, n < hidden, sw + rq * KQ_STRIDE + c * 32,
                        rw + rq * KQ_REC);
        }
        kq_stage_activations<M>(iq, iscale, isum, rows, intermediate, kc, sa, sas, sxs,
                                tid, KQ_WARPS * 32);
        __syncthreads();

        kq_contract<F, MF>(sw, rw, sa, sas, sxs, nload, arow, quad, ccol, acc);
    }

    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) {
        int m = mf * 8 + arow;
        if (m < block_size) {
            int flat = slot_flat[m];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int n = r0 + ccol + j;
                // Padding is `flat >= numel`: nothing is written for it.
                if (n < hidden && flat < numel) {
                    partial[(long long)flat * hidden + n] = topk_weights[flat] * acc[mf][j];
                }
            }
        }
    }
}

