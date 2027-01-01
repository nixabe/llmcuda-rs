// What a thread reads of one row of activations for a trip: four words of
// each plane, their blocks' scales (the K-quants span two blocks, IQ4_XS
// one), and those blocks' sums where the format has a minimum.
struct KqAct16 {
    unsigned int uh[4], um[4], ul[4];
    float d8[2], fs[2];
};

// A thread takes sixteen weights of a superblock in every format
// (`vec_dot_q4_K_q8_1`), so a warp covers two superblocks a trip, the first
// half of its lanes one and the second the next.
#define KQ16_TRIP 2

// `hi`, `lo`, `d` and `fsum` are one row's (`kq_quant16`); `sbi` is the
// superblock.
template<int F>
__device__ __forceinline__ KqAct16 kq_act16(
    const signed char* __restrict__ hi, const unsigned char* __restrict__ mid,
    const unsigned char* __restrict__ lo,
    const float* __restrict__ d, const float* __restrict__ fsum, int sbi, int lane
) {
    KqAct16 a;
    if constexpr (F == KQ_Q4K || F == KQ_Q5K) {
        // Sub-blocks `2 (iq / 4)` and the next; of each, bytes `4 (iq % 4)`
        // and sixteen on.
        int iq = lane & 15;
        int s0 = sbi * 8 + 2 * (iq >> 2);
        int at = s0 * 32 + 4 * (iq & 3);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            a.uh[2 * i]     = *(const unsigned int*)(hi + at + 32 * i);
            a.uh[2 * i + 1] = *(const unsigned int*)(hi + at + 32 * i + 16);
            a.um[2 * i]     = *(const unsigned int*)(mid + at + 32 * i);
            a.um[2 * i + 1] = *(const unsigned int*)(mid + at + 32 * i + 16);
            a.ul[2 * i]     = *(const unsigned int*)(lo + at + 32 * i);
            a.ul[2 * i + 1] = *(const unsigned int*)(lo + at + 32 * i + 16);
            a.d8[i] = d[s0 + i];
            // One thread of the four that share a sub-block carries its sum.
            a.fs[i] = (iq & 3) == 0 ? fsum[s0 + i] : 0.0f;
        }
    } else {
        // IQ4_XS index bytes `8 (iq % 2) ..` of sub-block `iq / 2`, two
        // elements a byte sixteen apart: elements `8 (iq % 2) ..` and the
        // eight sixteen on.
        int iq = lane & 15;
        int s0 = sbi * 8 + (iq >> 1);
        int at = s0 * 32 + 8 * (iq & 1);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint2 h = *(const uint2*)(hi + at + 16 * i);
            uint2 m = *(const uint2*)(mid + at + 16 * i);
            uint2 l = *(const uint2*)(lo + at + 16 * i);
            a.uh[2 * i] = h.x; a.uh[2 * i + 1] = h.y;
            a.um[2 * i] = m.x; a.um[2 * i + 1] = m.y;
            a.ul[2 * i] = l.x; a.ul[2 * i + 1] = l.y;
        }
        a.d8[0] = d[s0];
    }
    return a;
}

// One row's weights of the superblock at `p` for this thread, against `a`.
template<int F>
__device__ __forceinline__ float kq_dot16(const unsigned char* __restrict__ p, int lane, const KqAct16& a) {
    if constexpr (F == KQ_Q4K || F == KQ_Q5K) {
        const int QS = F == KQ_Q4K ? 16 : 48;
        int iq = lane & 15;
        int j4 = iq >> 2;
        int c = iq & 3;
        unsigned int v0 = *(const unsigned int*)(p + QS + 32 * j4 + 4 * c);
        unsigned int v1 = *(const unsigned int*)(p + QS + 32 * j4 + 4 * c + 16);
        unsigned int h0 = 0u, h1 = 0u;
        if constexpr (F == KQ_Q5K) {
            // Bit `2 j4` of high byte `i` is the fifth bit of element `i` of
            // the low sub-block, bit `2 j4 + 1` of the high one.
            h0 = *(const unsigned int*)(p + 16 + 4 * c) >> (2 * j4);
            h1 = *(const unsigned int*)(p + 16 + 4 * c + 16) >> (2 * j4);
        }
        // The sixteen header bytes in one load: `d`, `dmin`, twelve of
        // packed scales.
        uint4 hv = *(const uint4*)p;
        const unsigned int hw[4] = {hv.x, hv.y, hv.z, hv.w};
        // `get_scale_min_k4` for sub-blocks `2 j4` and `2 j4 + 1` at once:
        // their bytes of the three scale words are adjacent, so each pair
        // is one shift, and the six-bit fields of both come out of it
        // together (llama.cpp's `vec_dot_q4_K_q8_1`, `vecdotq.cuh`). The low
        // byte of `scp` and `mnp` is the first sub-block's scale and
        // minimum, the next the second's.
        int pair = 16 * (j4 & 1);
        unsigned int p0 = hw[1] >> pair, p1 = hw[2] >> pair, p2 = hw[3] >> pair;
        unsigned int scp = j4 < 2 ? (p0 & 0x3F3Fu) : ((p2 & 0x0F0Fu) | ((p0 & 0xC0C0u) >> 2));
        unsigned int mnp = j4 < 2 ? (p1 & 0x3F3Fu)
                                  : (((p2 >> 4) & 0x0F0Fu) | ((p1 & 0xC0C0u) >> 2));
        float sumd = 0.0f, summ = 0.0f;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            unsigned int w0 = (v0 >> (4 * i)) & 0x0F0F0F0Fu;
            unsigned int w1 = (v1 >> (4 * i)) & 0x0F0F0F0Fu;
            if constexpr (F == KQ_Q5K) {
                w0 |= ((h0 >> i) & 0x01010101u) << 4;
                w1 |= ((h1 >> i) & 0x01010101u) << 4;
            }
            KqSum dot = kq_dot4(w1, a.uh[2 * i + 1], a.um[2 * i + 1], a.ul[2 * i + 1],
                                kq_dot4(w0, a.uh[2 * i], a.um[2 * i], a.ul[2 * i], KqSum{0, 0, 0}));
            unsigned int sc = (scp >> (8 * i)) & 255u;
            unsigned int mn = (mnp >> (8 * i)) & 255u;
            sumd += a.d8[i] * (kq_value(dot) * kq_small(sc));
            summ += a.fs[i] * kq_small(mn);
        }
        return kq_half((unsigned short)(hw[0] & 0xFFFFu)) * sumd
             - kq_half((unsigned short)(hw[0] >> 16)) * summ;
    } else {
        // IQ4_XS: `d`, the scales' high bits, four bytes of their low
        // nibbles, then sixteen index bytes a sub-block. One scale serves a
        // thread's sixteen weights.
        int iq = lane & 15;
        int ib = iq >> 1;
        uint2 q = *(const uint2*)(p + 8 + 16 * ib + 8 * (iq & 1));
        uint2 hv = *(const uint2*)p;
        unsigned int w0, w1, w2, w3;
        kq_table16(q.x, &w0, &w2);
        kq_table16(q.y, &w1, &w3);
        KqSum dot = kq_dot4(w3, a.uh[3], a.um[3], a.ul[3],
                    kq_dot4(w2, a.uh[2], a.um[2], a.ul[2],
                    kq_dot4(w1, a.uh[1], a.um[1], a.ul[1],
                    kq_dot4(w0, a.uh[0], a.um[0], a.ul[0], KqSum{0, 0, 0}))));
        unsigned int ls = ((hv.y >> (4 * ib)) & 15u) | (((hv.x >> (16 + 2 * ib)) & 3u) << 4);
        return kq_half((unsigned short)(hv.x & 0xFFFFu))
             * (a.d8[0] * (kq_value_wide(dot) * (kq_small(ls) - 32.0f)));
    }
}

// Warps of a block, and the output rows a warp walks together: a row's
// loads of the activations serve the others. Measured for a layer's gate,
// up and down at three sequences (`bench_moe_mma`): 0.110-0.112 ms at four
// warps of two and four rows, 0.118 at eight, 0.133 at one warp.
#define KQ16_WARPS 4
#define KQ16_FFN_RPW 2
#define KQ16_DOWN_RPW 4
// Groups of `KQ16_DOWN_RPW` rows a warp of the down projection walks one
// after another on one read of its activations.
#define KQ16_DOWN_GROUPS 2

// Gate and up of one dispatch block, a slot at a time, into `inter`.
//
// grid: (ceil(intermediate / (KQ16_WARPS * KQ16_FFN_RPW)),
// expert_block_capacity). block: KQ16_WARPS warps. No shared memory.
template<int FG, int FU>
__device__ __forceinline__ void kq16_ffn_impl(
    const unsigned char* __restrict__ gate_q, const unsigned char* __restrict__ up_q,
    const signed char* __restrict__ xh, const unsigned char* __restrict__ xm,
    const unsigned char* __restrict__ xl,
    const float* __restrict__ xd, const float* __restrict__ xs,
    const int* __restrict__ sorted_token_ids, const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k, int block_size, int hidden, int intermediate, float* __restrict__ inter
) {
    const int SBG = FG == KQ_Q4K ? 144 : FG == KQ_Q5K ? 176 : 136;
    const int SBU = FU == KQ_Q4K ? 144 : FU == KQ_Q5K ? 176 : 136;
    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    int numel = (*valid_tokens) * top_k;
    int lane = threadIdx.x & 31;
    int r0 = (blockIdx.x * KQ16_WARPS + (threadIdx.x >> 5)) * KQ16_FFN_RPW;
    if (r0 >= intermediate) return;
    int sbs = hidden >> 8;
    // Dispatch pads only the tail of a run, so the first padding slot ends it.
    for (int m = 0; m < block_size; ++m) {
        int flat = sorted_token_ids[(long long)blk * block_size + m];
        if (flat >= numel) break;
        long long t = flat / top_k;
        const signed char* th = xh + t * hidden;
        const unsigned char* tm = xm + t * hidden;
        const unsigned char* tl = xl + t * hidden;
        const float* td = xd + t * (hidden >> 5);
        const float* ts = xs + t * (hidden >> 5);
        float g[KQ16_FFN_RPW], u[KQ16_FFN_RPW];
        #pragma unroll
        for (int q = 0; q < KQ16_FFN_RPW; ++q) { g[q] = 0.0f; u[q] = 0.0f; }
        if constexpr ((FG == KQ_IQ4XS) == (FU == KQ_IQ4XS)) {
            for (int sbi = lane >> 4; sbi < sbs; sbi += KQ16_TRIP) {
                KqAct16 a = kq_act16<FG>(th, tm, tl, td, ts, sbi, lane);
                #pragma unroll
                for (int q = 0; q < KQ16_FFN_RPW; ++q) {
                    if (r0 + q < intermediate) {
                        long long sb = ((long long)e * intermediate + r0 + q) * sbs + sbi;
                        g[q] += kq_dot16<FG>(gate_q + sb * SBG, lane, a);
                        u[q] += kq_dot16<FU>(up_q + sb * SBU, lane, a);
                    }
                }
            }
        } else {
            for (int sbi = lane >> 4; sbi < sbs; sbi += KQ16_TRIP) {
                KqAct16 a = kq_act16<FG>(th, tm, tl, td, ts, sbi, lane);
                #pragma unroll
                for (int q = 0; q < KQ16_FFN_RPW; ++q) {
                    if (r0 + q < intermediate) {
                        long long sb = ((long long)e * intermediate + r0 + q) * sbs + sbi;
                        g[q] += kq_dot16<FG>(gate_q + sb * SBG, lane, a);
                    }
                }
            }
            for (int sbi = lane >> 4; sbi < sbs; sbi += KQ16_TRIP) {
                KqAct16 a = kq_act16<FU>(th, tm, tl, td, ts, sbi, lane);
                #pragma unroll
                for (int q = 0; q < KQ16_FFN_RPW; ++q) {
                    if (r0 + q < intermediate) {
                        long long sb = ((long long)e * intermediate + r0 + q) * sbs + sbi;
                        u[q] += kq_dot16<FU>(up_q + sb * SBU, lane, a);
                    }
                }
            }
        }
        #pragma unroll
        for (int q = 0; q < KQ16_FFN_RPW; ++q) {
            float gs = kq_warp_sum(g[q]);
            float us = kq_warp_sum(u[q]);
            if (lane == 0 && r0 + q < intermediate) {
                inter[((long long)blk * block_size + m) * intermediate + r0 + q] =
                    (gs / (1.0f + expf(-gs))) * us;
            }
        }
    }
}

// The down projection of one dispatch block, a slot at a time, each
// weighted into its row of `partial`. The activations are the slots' rows
// of `inter`, quantized by slot.
//
// A slot's 512 activations are one trip, sixteen a thread: they stay in
// registers while the warp walks its groups of rows, where each group read
// them again. At one group a warp read 1.1 KB of weights behind the same
// chain of table, activation and weight loads.
//
// grid: (ceil(hidden / (KQ16_WARPS * KQ16_DOWN_RPW * KQ16_DOWN_GROUPS)),
// expert_block_capacity).
// `ONE` is whether a slot's row is one trip.
template<int F, bool ONE>
__device__ __forceinline__ void kq16_down_slots(
    const unsigned char* __restrict__ down_q,
    const signed char* __restrict__ xh, const unsigned char* __restrict__ xm,
    const unsigned char* __restrict__ xl,
    const float* __restrict__ xd, const float* __restrict__ xs,
    const float* __restrict__ topk_weights,
    const int* __restrict__ sorted_token_ids, const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k, int block_size, int hidden, int intermediate, float* __restrict__ partial
) {
    const int SB = F == KQ_Q4K ? 144 : F == KQ_Q5K ? 176 : 136;
    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    int numel = (*valid_tokens) * top_k;
    int lane = threadIdx.x & 31;
    int first = (blockIdx.x * KQ16_WARPS * KQ16_DOWN_GROUPS + (threadIdx.x >> 5)) * KQ16_DOWN_RPW;
    if (first >= hidden) return;
    int sbs = intermediate >> 8;
    for (int m = 0; m < block_size; ++m) {
        int flat = sorted_token_ids[(long long)blk * block_size + m];
        if (flat >= numel) break;
        long long slot = (long long)blk * block_size + m;
        const signed char* th = xh + slot * intermediate;
        const unsigned char* tm = xm + slot * intermediate;
        const unsigned char* tl = xl + slot * intermediate;
        const float* td = xd + slot * (intermediate >> 5);
        const float* ts = xs + slot * (intermediate >> 5);
        float weight = topk_weights[flat];
        KqAct16 a;
        if (ONE) a = kq_act16<F>(th, tm, tl, td, ts, lane >> 4, lane);
        #pragma unroll 1
        for (int group = 0; group < KQ16_DOWN_GROUPS; ++group) {
            int r0 = first + group * KQ16_WARPS * KQ16_DOWN_RPW;
            float d[KQ16_DOWN_RPW];
            #pragma unroll
            for (int q = 0; q < KQ16_DOWN_RPW; ++q) d[q] = 0.0f;
            for (int sbi = lane >> 4; sbi < (ONE ? KQ16_TRIP : sbs); sbi += KQ16_TRIP) {
                if (!ONE) a = kq_act16<F>(th, tm, tl, td, ts, sbi, lane);
                #pragma unroll
                for (int q = 0; q < KQ16_DOWN_RPW; ++q) {
                    if (r0 + q < hidden) {
                        long long sb = ((long long)e * hidden + r0 + q) * sbs + sbi;
                        d[q] += kq_dot16<F>(down_q + sb * SB, lane, a);
                    }
                }
            }
            #pragma unroll
            for (int q = 0; q < KQ16_DOWN_RPW; ++q) {
                float ds = kq_warp_sum(d[q]);
                if (lane == 0 && r0 + q < hidden) {
                    partial[(long long)flat * hidden + r0 + q] = weight * ds;
                }
            }
        }
    }
}

template<int F>
__device__ __forceinline__ void kq16_down_impl(
    const unsigned char* __restrict__ down_q,
    const signed char* __restrict__ xh, const unsigned char* __restrict__ xm,
    const unsigned char* __restrict__ xl,
    const float* __restrict__ xd, const float* __restrict__ xs,
    const float* __restrict__ topk_weights,
    const int* __restrict__ sorted_token_ids, const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k, int block_size, int hidden, int intermediate, float* __restrict__ partial
) {
    if (intermediate == KQ16_TRIP * 256) {
        kq16_down_slots<F, true>(down_q, xh, xm, xl, xd, xs, topk_weights, sorted_token_ids,
            expert_ids, valid_tokens, top_k, block_size, hidden, KQ16_TRIP * 256, partial);
    } else {
        kq16_down_slots<F, false>(down_q, xh, xm, xl, xd, xs, topk_weights, sorted_token_ids,
            expert_ids, valid_tokens, top_k, block_size, hidden, intermediate, partial);
    }
}

// Row `row` of `k` floats as 22-bit integers, a scale a block of 32:
// `x = d (65536 hi + 256 mid + lo)` with `d` the block's largest magnitude
// over 2^21 - 1, and `fsum` the block's sum as quantized, which a K-quant's
// minimum contracts against.
//
// grid: (_, k / 256). block: 8 warps, a warp a block of 32.
__device__ __forceinline__ void kq_quant16_row(
    const float* __restrict__ x, signed char* __restrict__ hi, unsigned char* __restrict__ mid,
    unsigned char* __restrict__ lo, float* __restrict__ d, float* __restrict__ fsum,
    long long row, int k
) {
    int lane = threadIdx.x & 31;
    int b = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (b >= (k >> 5)) return;
    long long at = row * k + b * 32 + lane;
    float v = x[at];
    float mx = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    float dd = mx * (1.0f / 2097151.0f);
    float id = dd > 0.0f ? 1.0f / dd : 0.0f;
    // The largest may round a step past the range.
    int xi = (int)rintf(v * id);
    xi = xi > 2097151 ? 2097151 : xi < -2097151 ? -2097151 : xi;
    hi[at] = (signed char)(xi >> 16);
    mid[at] = (unsigned char)((xi >> 8) & 255);
    lo[at] = (unsigned char)(xi & 255);
    int s = xi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        s += __shfl_xor_sync(0xffffffff, s, off);
    if (lane == 0) {
        d[row * (k >> 5) + b] = dd;
        fsum[row * (k >> 5) + b] = dd * (float)s;
    }
}

extern "C" {

// A row a token. grid: (tokens, k / 256).
__global__ void kq_quant16(
    const float* __restrict__ x, signed char* __restrict__ hi, unsigned char* __restrict__ mid,
    unsigned char* __restrict__ lo, float* __restrict__ d, float* __restrict__ fsum, int k
) {
    kq_quant16_row(x, hi, mid, lo, d, fsum, blockIdx.x, k);
}

// A row a live dispatch slot; a padding slot's is left as it was. A block
// walks one dispatch block's slots, of which a narrow pass fills one or two
// of 32: a block a slot launched 768 rows for three sequences' 24.
// grid: (expert_block_capacity, k / 256).
__global__ void kq_quant16_slots(
    const float* __restrict__ x, signed char* __restrict__ hi, unsigned char* __restrict__ mid,
    unsigned char* __restrict__ lo, float* __restrict__ d, float* __restrict__ fsum,
    const int* __restrict__ sorted_token_ids, const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens, int top_k, int block_size, int k
) {
    int blk = blockIdx.x;
    if (expert_ids[blk] < 0) return;
    int numel = (*valid_tokens) * top_k;
    for (int m = 0; m < block_size; ++m) {
        long long slot = (long long)blk * block_size + m;
        // Dispatch pads only the tail of a run.
        if (sorted_token_ids[slot] >= numel) break;
        kq_quant16_row(x, hi, mid, lo, d, fsum, slot, k);
    }
}

// `kq_quant16` over the token rows, and the dispatch table laid in pair
// order: pair `p` of `topk_ids` is block `p`'s, with the later tokens' pairs
// of the same expert in the block's next slots, whose own blocks are left
// empty.
//
// A narrow pass's kernels walk a block's slots one after another, each
// reading its expert whole, so the sorted table's other merit, full blocks,
// buys them nothing, and this one needs no count, no prefix sum and no launch
// of its own. What tokens share is worth joining: the second slot finds its
// rows of the weights where the first left them. Two blocks apart they were
// read from memory twice; of the pairs of three sequences' texts a twelfth
// name an expert an earlier one does.
//
// Every block's expert is written, and its slots up to a padding one, which
// ends the walk: a step may have left the other layout here.
//
// The grid's first block lays it. `max_tokens * top_k <= blocks <=
// KQ16_FLAT_BLOCKS`, and `max_tokens <= block_size`. A token's own experts
// are distinct and below `experts`, as the router leaves them whatever its
// logits. Ids that were not would lose pairs here, and neither overrun a
// block's slots nor name weights that are not there.
#define KQ16_FLAT_BLOCKS 512
__global__ void kq_quant16_flat(
    const float* __restrict__ x, signed char* __restrict__ hi, unsigned char* __restrict__ mid,
    unsigned char* __restrict__ lo, float* __restrict__ d, float* __restrict__ fsum,
    const int* __restrict__ topk_ids, const int* __restrict__ valid_tokens,
    int top_k, int k, int block_size, int blocks, int experts,
    int* __restrict__ sorted_token_ids, int* __restrict__ expert_ids
) {
    __shared__ int ids[KQ16_FLAT_BLOCKS];
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        int numel = (*valid_tokens) * top_k;
        for (int p = threadIdx.x; p < blocks; p += blockDim.x) {
            int e = p < numel ? topk_ids[p] : -1;
            ids[p] = e < experts ? e : -1;
        }
        __syncthreads();
        for (int p = threadIdx.x; p < blocks; p += blockDim.x) {
            int* slots = sorted_token_ids + (long long)p * block_size;
            int e = ids[p];
            int token = p / top_k * top_k;
            bool first = e >= 0;
            for (int q = 0; q < token; ++q) first = first && ids[q] != e;
            int n = 0;
            if (first) {
                slots[n++] = p;
                for (int q = token + top_k; q < numel && n < block_size; ++q) {
                    if (ids[q] == e) slots[n++] = q;
                }
            }
            if (n < block_size) slots[n] = 0x7fffffff;
            expert_ids[p] = first ? e : -1;
        }
    }
    kq_quant16_row(x, hi, mid, lo, d, fsum, blockIdx.x, k);
}

}  // extern "C"

extern "C" {

#define KQ16_FFN(NAME, FG, FU) \
    __global__ void NAME( \
        const unsigned char* __restrict__ gate_q, const unsigned char* __restrict__ up_q, \
        const signed char* __restrict__ xh, const unsigned char* __restrict__ xm, \
        const unsigned char* __restrict__ xl, \
        const float* __restrict__ xd, const float* __restrict__ xs, \
        const int* __restrict__ sorted_token_ids, const int* __restrict__ expert_ids, \
        const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, float* __restrict__ inter \
    ) { \
        kq16_ffn_impl<FG, FU>(gate_q, up_q, xh, xm, xl, xd, xs, sorted_token_ids, expert_ids, \
            valid_tokens, top_k, block_size, hidden, intermediate, inter); \
    }

#define KQ16_DOWN(NAME, F) \
    __global__ void NAME( \
        const unsigned char* __restrict__ down_q, \
        const signed char* __restrict__ xh, const unsigned char* __restrict__ xm, \
        const unsigned char* __restrict__ xl, \
        const float* __restrict__ xd, const float* __restrict__ xs, \
        const float* __restrict__ topk_weights, \
        const int* __restrict__ sorted_token_ids, const int* __restrict__ expert_ids, \
        const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, float* __restrict__ partial \
    ) { \
        kq16_down_impl<F>(down_q, xh, xm, xl, xd, xs, topk_weights, sorted_token_ids, expert_ids, \
            valid_tokens, top_k, block_size, hidden, intermediate, partial); \
    }

KQ16_FFN(kq16_ffn_q4k_q4k,     KQ_Q4K,   KQ_Q4K)
KQ16_FFN(kq16_ffn_q4k_q5k,     KQ_Q4K,   KQ_Q5K)
KQ16_FFN(kq16_ffn_q4k_iq4xs,   KQ_Q4K,   KQ_IQ4XS)
KQ16_FFN(kq16_ffn_q5k_q4k,     KQ_Q5K,   KQ_Q4K)
KQ16_FFN(kq16_ffn_q5k_q5k,     KQ_Q5K,   KQ_Q5K)
KQ16_FFN(kq16_ffn_q5k_iq4xs,   KQ_Q5K,   KQ_IQ4XS)
KQ16_FFN(kq16_ffn_iq4xs_q4k,   KQ_IQ4XS, KQ_Q4K)
KQ16_FFN(kq16_ffn_iq4xs_q5k,   KQ_IQ4XS, KQ_Q5K)
KQ16_FFN(kq16_ffn_iq4xs_iq4xs, KQ_IQ4XS, KQ_IQ4XS)
KQ16_DOWN(kq16_down_q4k,   KQ_Q4K)
KQ16_DOWN(kq16_down_q5k,   KQ_Q5K)
KQ16_DOWN(kq16_down_iq4xs, KQ_IQ4XS)

}  // extern "C"
