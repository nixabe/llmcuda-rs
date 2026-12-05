// -------------------------------------------------------------------------
// 6. The community-quant path.
// -------------------------------------------------------------------------
//
// Four kernels covering what the eleven tuned fp32 families cover for Q6_K and
// Q8_0: routed gate/up, routed down, shared gate/up, shared down. They are
// selected whenever *any* of the three expert tensors is Q4_0, Q4_K or Q5_K,
// at every token count, instead of the gemv / narrow / flat / tiled family the
// shipped formats pick between.
//
// **They are deliberately plain.** No shared-memory staging, no hand-rolled
// double buffer, no prefetch, no row tile, no int8 tensor-core path -- each
// reads its weight tile straight from global and holds a MOE_TM-wide band of
// tokens in registers. That costs performance a community file was never going
// to have anyway (`MmaKernels::repack` takes Q8_0 only, so these formats have
// no route to the integer tensor cores at all) and buys the property that
// matters: a bug here cannot reach a shipped file, because nothing on the
// shipped path calls into this section.
//
// The alternative -- teaching the eleven tuned families three more formats --
// is what 2238d5d did and 40f7fc6 reverted at -5.05%. See
// `dequant_tile_community` above for the mechanism. Four plain kernels that
// nothing else links against is the shape that has no such failure mode.
//
// Accumulation order matches the tuned kernels': lane-major over the tile,
// `MOE_TN` products folded into one accumulator per token in index order.

extern "C" {

// Routed gate/up. grid: (ceil(intermediate / MOE_ROWS), expert_block_capacity).
__global__ void moe_expert_ffn_community(
    const unsigned char* __restrict__ gate_q, int gate_quant,
    const unsigned char* __restrict__ up_q,   int up_quant,
    const float* __restrict__ hidden_states,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;

    int numel = (*valid_tokens) * top_k;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int r = blockIdx.x * MOE_ROWS + warp;
    if (r >= intermediate) return;
    long long wrow = ((long long)e * intermediate + r) * hidden;

    for (int m0 = 0; m0 < block_size; m0 += MOE_TM) {
        // A padding slot's id is >= numel; it contributes nothing and must not
        // be dereferenced. -1 marks it, exactly as `live_tile_rows` expects of
        // the staged path.
        long long rows[MOE_TM];
        #pragma unroll
        for (int m = 0; m < MOE_TM; ++m) {
            int slot = m0 + m;
            long long src = -1;
            if (slot < block_size) {
                int flat = sorted_token_ids[(long long)blk * block_size + slot];
                if (flat < numel) src = (long long)(flat / top_k) * hidden;
            }
            rows[m] = src;
        }
        // Dispatch pads only the tail of each run. Empty token tiles need
        // no weight reads, particularly for one- and three-token decode.
        if (rows[0] < 0) break;

        float ag[MOE_TM];
        float au[MOE_TM];
        #pragma unroll
        for (int m = 0; m < MOE_TM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

        for (int j0 = 0; j0 < hidden; j0 += MOE_TK) {
            float wg[MOE_TN];
            float wu[MOE_TN];
            dequant_tile_community(gate_q, gate_quant, wrow + j0, lane, wg);
            dequant_tile_community(up_q,   up_quant,   wrow + j0, lane, wu);
            #pragma unroll
            for (int m = 0; m < MOE_TM; ++m) {
                if (rows[m] < 0) continue;
                // `hidden` is a multiple of MOE_TK and each row base a
                // multiple of `hidden`, so this 16-byte load is aligned by
                // construction -- the same argument the tuned kernels make.
                float4 xv = *(const float4*)(hidden_states + rows[m] + j0 + 4 * lane);
                ag[m] += wg[0] * xv.x;  au[m] += wu[0] * xv.x;
                ag[m] += wg[1] * xv.y;  au[m] += wu[1] * xv.y;
                ag[m] += wg[2] * xv.z;  au[m] += wu[2] * xv.z;
                ag[m] += wg[3] * xv.w;  au[m] += wu[3] * xv.w;
            }
        }

        warp_reduce_tile<MOE_TM>(ag);
        warp_reduce_tile<MOE_TM>(au);

        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < MOE_TM; ++m) {
                if (rows[m] < 0) continue;
                float act = ag[m] / (1.0f + expf(-ag[m]));
                inter[((long long)blk * block_size + m0 + m) * intermediate + r] =
                    act * au[m];
            }
        }
    }
}

// Routed down. grid: (ceil(hidden / MOE_ROWS), expert_block_capacity).
__global__ void moe_expert_down_community(
    const unsigned char* __restrict__ down_q, int down_quant,
    const float* __restrict__ inter,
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
    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;

    int numel = (*valid_tokens) * top_k;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int h = blockIdx.x * MOE_ROWS + warp;
    if (h >= hidden) return;
    long long wrow = ((long long)e * hidden + h) * intermediate;
    const float* xs = inter + (long long)blk * block_size * intermediate;

    for (int m0 = 0; m0 < block_size; m0 += MOE_TM) {
        int flats[MOE_TM];
        #pragma unroll
        for (int m = 0; m < MOE_TM; ++m) {
            int slot = m0 + m;
            flats[m] = slot < block_size
                ? sorted_token_ids[(long long)blk * block_size + slot]
                : numel;
        }
        if (flats[0] >= numel) break;

        float ad[MOE_TM];
        #pragma unroll
        for (int m = 0; m < MOE_TM; ++m) { ad[m] = 0.0f; }

        for (int j0 = 0; j0 < intermediate; j0 += MOE_TK) {
            float wd[MOE_TN];
            dequant_tile_community(down_q, down_quant, wrow + j0, lane, wd);
            #pragma unroll
            for (int m = 0; m < MOE_TM; ++m) {
                if (flats[m] >= numel) continue;
                const float* row = xs + (long long)(m0 + m) * intermediate;
                float4 xv = *(const float4*)(row + j0 + 4 * lane);
                ad[m] += wd[0] * xv.x;
                ad[m] += wd[1] * xv.y;
                ad[m] += wd[2] * xv.z;
                ad[m] += wd[3] * xv.w;
            }
        }

        warp_reduce_tile<MOE_TM>(ad);

        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < MOE_TM; ++m) {
                if (flats[m] >= numel) continue;
                store_slot_contribution(
                    partial, topk_weights, flats[m], numel, hidden, h, ad[m]);
            }
        }
    }
}

// Shared gate/up. No indirection: every token goes through the one expert.
// grid: (ceil(intermediate / MOE_ROWS), ceil(tokens / MOE_TM)).
__global__ void moe_shared_ffn_community(
    const unsigned char* __restrict__ gate_q, int gate_quant,
    const unsigned char* __restrict__ up_q,   int up_quant,
    const float* __restrict__ hidden_states,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ inter
) {
    int nvalid = *valid_tokens;
    int t0 = blockIdx.y * MOE_TM;
    if (t0 >= nvalid) return;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int r = blockIdx.x * MOE_ROWS + warp;
    if (r >= intermediate) return;
    long long wrow = (long long)r * hidden;

    float ag[MOE_TM];
    float au[MOE_TM];
    #pragma unroll
    for (int m = 0; m < MOE_TM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int j0 = 0; j0 < hidden; j0 += MOE_TK) {
        float wg[MOE_TN];
        float wu[MOE_TN];
        dequant_tile_community(gate_q, gate_quant, wrow + j0, lane, wg);
        dequant_tile_community(up_q,   up_quant,   wrow + j0, lane, wu);
        #pragma unroll
        for (int m = 0; m < MOE_TM; ++m) {
            if (t0 + m >= nvalid) continue;
            float4 xv = *(const float4*)(
                hidden_states + (long long)(t0 + m) * hidden + j0 + 4 * lane);
            ag[m] += wg[0] * xv.x;  au[m] += wu[0] * xv.x;
            ag[m] += wg[1] * xv.y;  au[m] += wu[1] * xv.y;
            ag[m] += wg[2] * xv.z;  au[m] += wu[2] * xv.z;
            ag[m] += wg[3] * xv.w;  au[m] += wu[3] * xv.w;
        }
    }

    warp_reduce_tile<MOE_TM>(ag);
    warp_reduce_tile<MOE_TM>(au);

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MOE_TM; ++m) {
            if (t0 + m >= nvalid) continue;
            float act = ag[m] / (1.0f + expf(-ag[m]));
            inter[(long long)(t0 + m) * intermediate + r] = act * au[m];
        }
    }
}

// Shared down. grid: (ceil(hidden / MOE_ROWS), ceil(tokens / MOE_TM)).
__global__ void moe_shared_down_community(
    const unsigned char* __restrict__ down_q, int down_quant,
    const float* __restrict__ inter,
    const int* __restrict__ valid_tokens,
    int hidden,
    int intermediate,
    float* __restrict__ out
) {
    int nvalid = *valid_tokens;
    int t0 = blockIdx.y * MOE_TM;
    if (t0 >= nvalid) return;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int h = blockIdx.x * MOE_ROWS + warp;
    if (h >= hidden) return;
    long long wrow = (long long)h * intermediate;

    float ad[MOE_TM];
    #pragma unroll
    for (int m = 0; m < MOE_TM; ++m) { ad[m] = 0.0f; }

    for (int j0 = 0; j0 < intermediate; j0 += MOE_TK) {
        float wd[MOE_TN];
        dequant_tile_community(down_q, down_quant, wrow + j0, lane, wd);
        #pragma unroll
        for (int m = 0; m < MOE_TM; ++m) {
            if (t0 + m >= nvalid) continue;
            float4 xv = *(const float4*)(
                inter + (long long)(t0 + m) * intermediate + j0 + 4 * lane);
            ad[m] += wd[0] * xv.x;
            ad[m] += wd[1] * xv.y;
            ad[m] += wd[2] * xv.z;
            ad[m] += wd[3] * xv.w;
        }
    }

    warp_reduce_tile<MOE_TM>(ad);

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MOE_TM; ++m) {
            if (t0 + m >= nvalid) continue;
            out[(long long)(t0 + m) * hidden + h] = ad[m];
        }
    }
}

}  // extern "C"

