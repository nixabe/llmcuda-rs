// -------------------------------------------------------------------------
// The narrow pass on integer dot products, activations at 22 bits.
// -------------------------------------------------------------------------
//
// llama.cpp's decode shape (`ggml/src/ggml-cuda/mmvq.cu`,
// `mul_mat_vec_q_moe`, and `vecdotq.cuh`, `vec_dot_q4_K_q8_1`,
// `vec_dot_q5_K_q8_1` and `vec_dot_iq4_xs_q8_1`): a
// thread contracts its weights four an instruction against activations
// quantized a block of 32, and no shared memory or barrier is involved. Its
// activations are int8; these are 22-bit integers, a signed high byte of
// six bits and two unsigned bytes under it, so a contraction is three
// `dp4a` where it has one and an activation is rounded at 2^-21 of its
// block's largest where its is rounded at 2^-7. Twenty-two is the most at
// which the eight weights a thread sums at once stay inside an int for
// every format (8 * 127 * 2^21 < 2^31). At sixteen bits the kernels were a
// tenth faster and their error fifty times the fp32 kernels', enough to
// fail the gate's relative bound on an output near zero. The integer sums
// are exact; a row's value is their combination in fp32.
//
// Q4_K, Q5_K and IQ4_XS. Q6_K's down projection stays on `kq_row_dot`: a
// thread has eight of its weights for four loads, and in this form it
// measured 82 us a layer at three sequences against 72.
//
// `kq_row_dot`'s fp32 form spends about seven instructions a weight, most
// of them on turning an index into a float and on a trip's scales, and ran
// at 45% of the card's streaming rate; this spends about two, and is bound
// by its loads.

// Signed bytes against signed, signed against unsigned, unsigned against
// unsigned: `c + sum a[i] * b[i]`.
__device__ __forceinline__ int kq_dp4a_ss(unsigned int a, unsigned int b, int c) {
    int v;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c));
    return v;
}
__device__ __forceinline__ int kq_dp4a_su(unsigned int a, unsigned int b, int c) {
    int v;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c));
    return v;
}

// A sum of weights against activations, a part a byte plane: the value is
// `65536 h + 256 m + l`.
struct KqSum { int h, m, l; };

// Four more weights, as signed bytes, against four activations. (An index
// of at most 127 is its own signed byte.)
__device__ __forceinline__ KqSum kq_dot4(
    unsigned int w, unsigned int xh, unsigned int xm, unsigned int xl, KqSum c
) {
    c.h = kq_dp4a_ss(w, xh, c.h);
    c.m = kq_dp4a_su(w, xm, c.m);
    c.l = kq_dp4a_su(w, xl, c.l);
    return c;
}

// The sum's value as a float. It fits an int; the parts are combined
// unsigned because the high one alone need not.
__device__ __forceinline__ float kq_value(KqSum s) {
    return (float)(int)(((unsigned int)s.h << 16) + ((unsigned int)s.m << 8) + (unsigned int)s.l);
}

// A small non-negative integer as a float without an int-to-float
// conversion: it is the mantissa of 2^23.
__device__ __forceinline__ float kq_small(unsigned int v) {
    return __uint_as_float(0x4B000000u | v) - 8388608.0f;
}

// Sixteen table bytes selected by the eight nibbles of `q4`, in the
// nibbles' order: `__byte_perm` selects with three bits, so the fourth
// chooses between two selections. llama.cpp's `get_int_from_table_16`
// (`vecdotq.cuh`), without its final split into even and odd nibbles.
__device__ __forceinline__ void kq_table16(unsigned int q4, unsigned int* lo4, unsigned int* hi4) {
    // IQ4_XS's values, -127 .. 113, as bytes.
    const unsigned int T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;
    unsigned int sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    unsigned int t[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        unsigned int low = __byte_perm(T0, T1, q4 >> (16 * i));
        unsigned int high = __byte_perm(T2, T3, q4 >> (16 * i));
        t[i] = __byte_perm(low, high, sel >> (16 * i));
    }
    // Even nibbles are the bytes' low halves, odd their high.
    *lo4 = __byte_perm(t[0], t[1], 0x6420);
    *hi4 = __byte_perm(t[0], t[1], 0x7531);
}

// What a thread reads of one row of activations for a trip: two groups'
// words (two each for the K-quants with a minimum, one otherwise), their
// blocks' scales, and those blocks' sums where the format has a minimum.
struct KqAct16 {
    unsigned int uh[4], um[4], ul[4];
    float d8[2], fs[2];
};

// Superblocks a warp covers a trip, and a thread's place: Q4_K and Q5_K give
// a thread sixteen weights of a superblock (`vec_dot_q4_K_q8_1`), so a warp
// covers two; IQ4_XS gives it eight, four index bytes, and a warp covers
// one.
template<int F>
__device__ __forceinline__ int kq16_trip() { return (F == KQ_Q4K || F == KQ_Q5K) ? 2 : 1; }
template<int F>
__device__ __forceinline__ int kq16_first(int lane) {
    return (F == KQ_Q4K || F == KQ_Q5K) ? (lane >> 4) : 0;
}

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
        // IQ4_XS index bytes `4 lane ..` of sub-block `lane / 4`: elements
        // `4 (lane % 4) ..` and the four sixteen on.
        int b0 = sbi * 8 + (lane >> 2);
        int at = b0 * 32 + 4 * (lane & 3);
        a.uh[0] = *(const unsigned int*)(hi + at);
        a.uh[1] = *(const unsigned int*)(hi + at + 16);
        a.um[0] = *(const unsigned int*)(mid + at);
        a.um[1] = *(const unsigned int*)(mid + at + 16);
        a.ul[0] = *(const unsigned int*)(lo + at);
        a.ul[1] = *(const unsigned int*)(lo + at + 16);
        a.d8[0] = d[b0];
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
        // nibbles, then sixteen index bytes a sub-block.
        int ib = lane >> 2;
        unsigned int q = *(const unsigned int*)(p + 8 + 4 * lane);
        unsigned long long hv = *(const unsigned long long*)p;
        unsigned int dd = (unsigned int)hv, sl = (unsigned int)(hv >> 32);
        unsigned int w0, w1;
        kq_table16(q, &w0, &w1);
        KqSum dot = kq_dot4(w1, a.uh[1], a.um[1], a.ul[1],
                            kq_dot4(w0, a.uh[0], a.um[0], a.ul[0], KqSum{0, 0, 0}));
        unsigned int ls = ((sl >> (4 * ib)) & 15u) | ((((dd >> 16) >> (2 * ib)) & 3u) << 4);
        return kq_half((unsigned short)(dd & 0xFFFFu))
             * (a.d8[0] * (kq_value(dot) * (kq_small(ls) - 32.0f)));
    }
}

// Warps of a block, and the output rows a warp walks together: a row's
// loads of the activations serve the others. Measured for a layer's gate,
// up and down at three sequences (`bench_moe_mma`): 0.110-0.112 ms at four
// warps of two and four rows, 0.118 at eight, 0.133 at one warp.
#define KQ16_WARPS 4
#define KQ16_FFN_RPW 2
#define KQ16_DOWN_RPW 4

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
            for (int sbi = kq16_first<FG>(lane); sbi < sbs; sbi += kq16_trip<FG>()) {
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
            for (int sbi = kq16_first<FG>(lane); sbi < sbs; sbi += kq16_trip<FG>()) {
                KqAct16 a = kq_act16<FG>(th, tm, tl, td, ts, sbi, lane);
                #pragma unroll
                for (int q = 0; q < KQ16_FFN_RPW; ++q) {
                    if (r0 + q < intermediate) {
                        long long sb = ((long long)e * intermediate + r0 + q) * sbs + sbi;
                        g[q] += kq_dot16<FG>(gate_q + sb * SBG, lane, a);
                    }
                }
            }
            for (int sbi = kq16_first<FU>(lane); sbi < sbs; sbi += kq16_trip<FU>()) {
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
// grid: (ceil(hidden / (KQ16_WARPS * KQ16_DOWN_RPW)), expert_block_capacity).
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
    const int SB = F == KQ_Q4K ? 144 : F == KQ_Q5K ? 176 : 136;
    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    int numel = (*valid_tokens) * top_k;
    int lane = threadIdx.x & 31;
    int r0 = (blockIdx.x * KQ16_WARPS + (threadIdx.x >> 5)) * KQ16_DOWN_RPW;
    if (r0 >= hidden) return;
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
        float d[KQ16_DOWN_RPW];
        #pragma unroll
        for (int q = 0; q < KQ16_DOWN_RPW; ++q) d[q] = 0.0f;
        for (int sbi = kq16_first<F>(lane); sbi < sbs; sbi += kq16_trip<F>()) {
            KqAct16 a = kq_act16<F>(th, tm, tl, td, ts, sbi, lane);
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
                partial[(long long)flat * hidden + r0 + q] = topk_weights[flat] * ds;
            }
        }
    }
}

// Rows of `k` floats as 22-bit integers, a scale a block of 32:
// `x = d (65536 hi + 256 mid + lo)` with `d` the block's largest magnitude
// over 2^21 - 1, and `fsum` the block's sum as quantized, which a K-quant's
// minimum contracts against. A `by_slot` row is a dispatch slot, and a
// padding slot's is left as it was.
//
// grid: (rows, k / 256). block: 8 warps, a warp a block of 32.
__device__ __forceinline__ void kq_quant16_rows(
    const float* __restrict__ x, signed char* __restrict__ hi, unsigned char* __restrict__ mid,
    unsigned char* __restrict__ lo, float* __restrict__ d, float* __restrict__ fsum,
    const int* __restrict__ sorted_token_ids, const int* __restrict__ valid_tokens,
    int top_k, int k, int by_slot
) {
    long long row = blockIdx.x;
    if (by_slot && sorted_token_ids[row] >= (*valid_tokens) * top_k) return;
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

__global__ void kq_quant16(
    const float* __restrict__ x, signed char* __restrict__ hi, unsigned char* __restrict__ mid,
    unsigned char* __restrict__ lo, float* __restrict__ d, float* __restrict__ fsum,
    const int* __restrict__ sorted_token_ids, const int* __restrict__ valid_tokens,
    int top_k, int k, int by_slot
) {
    kq_quant16_rows(x, hi, mid, lo, d, fsum, sorted_token_ids, valid_tokens, top_k, k, by_slot);
}

// `kq_quant16` over the token rows, and the dispatch table laid flat: pair
// `p` of `topk_ids` is block `p`'s one slot, and its expert the block's.
//
// A narrow pass's kernels walk a block's slots one after another, each
// reading its expert whole, so sorting the pairs into an expert's blocks
// buys them nothing; laid in pair order the table needs no count, no prefix
// sum and no launch of its own. Every entry is written, a padding slot and
// a block past the live pairs as the sorted table marks them: a step may
// have left the other layout here.
//
// The grid's first block lays it. `blocks >= max_tokens * top_k`.
__global__ void kq_quant16_flat(
    const float* __restrict__ x, signed char* __restrict__ hi, unsigned char* __restrict__ mid,
    unsigned char* __restrict__ lo, float* __restrict__ d, float* __restrict__ fsum,
    const int* __restrict__ topk_ids, const int* __restrict__ valid_tokens,
    int top_k, int k, int block_size, int blocks,
    int* __restrict__ sorted_token_ids, int* __restrict__ expert_ids
) {
    if (blockIdx.x == 0 && blockIdx.y == 0) {
        int numel = (*valid_tokens) * top_k;
        for (int s = threadIdx.x; s < blocks * block_size; s += blockDim.x) {
            int p = s / block_size;
            sorted_token_ids[s] = (s == p * block_size && p < numel) ? p : 0x7fffffff;
        }
        for (int p = threadIdx.x; p < blocks; p += blockDim.x) {
            expert_ids[p] = p < numel ? topk_ids[p] : -1;
        }
    }
    kq_quant16_rows(x, hi, mid, lo, d, fsum, nullptr, valid_tokens, top_k, k, 0);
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
