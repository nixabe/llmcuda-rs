// -------------------------------------------------------------------------
// The narrow pass: a decode step, a batch of them, a prompt's last rows.
// -------------------------------------------------------------------------
//
// The fp32 form: what Q6_K's down projection takes, and every format when
// the integer kernels (`narrow_int.cuh`) are switched off. One warp an
// output row, and a
// lane owns a run of the row's index bytes — `K / 64` of them, 32 at the
// model's hidden width — rather than four elements of each 128: a run lies
// inside one scale group, so a lane reads its scales once a row where the
// `*_community` kernels decode them once per four elements, and loads its
// indices as words where they load bytes.
//
// The integers never pass through an int-to-float conversion, which on
// Turing issues at a quarter of the multiply-add rate: an index selects its
// value from a table in shared memory, 16 or 32 floats — one bank each, so
// no two lanes conflict whatever they select. The format's scale and
// minimum are applied to a group's sums, not to each weight:
//
//   sum_i (d sc q_i - dmin m) x_i  =  d sc sum_i q_i x_i  -  dmin m sum_i x_i
//
// which is the reference's arithmetic reassociated — the weight is never
// rounded on its own — and is held to it at the fp32 gate.

// Floats of the value table ahead of the staged activations: the indices'
// values, and for IQ4_XS its sub-block multipliers behind them.
#define KQ_LUT 96

// One row's two dot products against the staged activations `x`
// (`kq_stage_x`), for the lane that calls it; the caller sums the lanes.
// `row` is the element index of the row's first weight.
//
// A lane owns LB consecutive index bytes a trip, lane `l` the bytes at
// `l * LB`, so a trip is `32 * LB` bytes — 128 of them are a superblock's —
// and every lane's run lies in one scale group, whose scales it unpacks
// once a trip. At LB 4 a warp's load of a superblock's indices is one
// contiguous run. That, and the activations staged in shared memory, is
// what the kernel's time turned on: with a lane owning 32 bytes of its own
// and reading its activations from the cache, every load instruction
// touched 8 to 32 lines, and gate and up of a decode step took 74 us a
// layer with the arithmetic or 64 without it (`bench_moe_mma`, under nsys).
// Measured for gate and up at LB 4, 8 and 16: 42.7, 42.3 and 55.3 us.
//
// PAIR is whether a second matrix is contracted beside the first (gate and
// up); the down projection has one.
template<int F, bool PAIR, int LB, bool STAGED>
__device__ __forceinline__ void kq_row_dot(
    const unsigned char* __restrict__ wa, const unsigned char* __restrict__ wb,
    long long row, int k, const float* x, const float* lut, int lane,
    float* out_a, float* out_b
) {
    float ra = 0.0f, rb = 0.0f;
    long long sb0 = row >> 8;
    for (int base = 0; base < (k >> 1); base += 32 * LB) {
        int byte = base + lane * LB;
        int o = byte & 127;
        // Where the run's low-nibble elements start, and how far on the
        // high-nibble ones are: staged, the two halves of a superblock;
        // in the elements' own order, interleaved by sub-block.
        const int SUB = F == KQ_IQ4XS ? 16 : 32;
        const float* xs = x + (byte >> 7) * 256
            + (STAGED ? o : (o / SUB) * 2 * SUB + (o % SUB));
        const int XH = STAGED ? 128 : SUB;
        if constexpr (F == KQ_Q4K || F == KQ_Q5K) {
            // Byte `i` of pair `jp` holds element `64 jp + i` in its low
            // nibble and `64 jp + 32 + i` in its high one.
            const int SB = F == KQ_Q4K ? 144 : 176;
            const int QS = F == KQ_Q4K ? 16 : 48;
            const unsigned char* pa = wa + (sb0 + (byte >> 7)) * SB;
            const unsigned char* pb = wb + (sb0 + (byte >> 7)) * SB;
            int jp = o >> 5;
            float a0 = 0.0f, a1 = 0.0f, c0 = 0.0f, c1 = 0.0f;
            float s0 = 0.0f, s1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < LB; w += 4) {
                unsigned int qa = *(const unsigned int*)(pa + QS + o + w);
                unsigned int qb = PAIR ? *(const unsigned int*)(pb + QS + o + w) : 0u;
                unsigned int ha = 0u, hb = 0u;
                if constexpr (F == KQ_Q5K) {
                    // Bit `2 jp` of high byte `i` is the fifth bit of element
                    // `i` of the low sub-block, bit `2 jp + 1` of the high one.
                    ha = *(const unsigned int*)(pa + 16 + (o & 31) + w) >> (2 * jp);
                    if (PAIR) hb = *(const unsigned int*)(pb + 16 + (o & 31) + w) >> (2 * jp);
                }
                float4 vl = *(const float4*)(xs + w);
                float4 vh = *(const float4*)(xs + XH + w);
                const float xls[4] = {vl.x, vl.y, vl.z, vl.w};
                const float xhs[4] = {vh.x, vh.y, vh.z, vh.w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    unsigned int ba = (qa >> (8 * t)) & 0xFFu;
                    unsigned int la = ba & 15u, ua = ba >> 4;
                    if constexpr (F == KQ_Q5K) {
                        unsigned int h = (ha >> (8 * t)) & 3u;
                        la |= (h & 1u) << 4;
                        ua |= (h & 2u) << 3;
                    }
                    a0 += lut[la] * xls[t];
                    a1 += lut[ua] * xhs[t];
                    if (PAIR) {
                        unsigned int bb = (qb >> (8 * t)) & 0xFFu;
                        unsigned int lb = bb & 15u, ub = bb >> 4;
                        if constexpr (F == KQ_Q5K) {
                            unsigned int h = (hb >> (8 * t)) & 3u;
                            lb |= (h & 1u) << 4;
                            ub |= (h & 2u) << 3;
                        }
                        c0 += lut[lb] * xls[t];
                        c1 += lut[ub] * xhs[t];
                    }
                    s0 += xls[t];
                    s1 += xhs[t];
                }
            }
            // `get_scale_min_k4` for sub-blocks `2 jp` and `2 jp + 1`, out
            // of the header's words: a sub-block under four has its scale
            // and minimum whole in bytes `j` and `j + 4`; one over has them
            // as the nibbles of byte `j + 4` with two more bits each from
            // the tops of bytes `j - 4` and `j`.
            #pragma unroll
            for (int m = 0; m < (PAIR ? 2 : 1); ++m) {
                // The sixteen header bytes in one load: `d`, `dmin`, and the
                // twelve of packed scales.
                uint4 hv = *(const uint4*)(m ? pb : pa);
                const unsigned int hw[4] = {hv.x, hv.y, hv.z, hv.w};
                unsigned int dd = hw[0];
                float part = 0.0f, mins = 0.0f;
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    int sh = 8 * ((2 * jp + g) & 3);
                    unsigned int b0 = (hw[1] >> sh) & 255u;
                    unsigned int b1 = (hw[2] >> sh) & 255u;
                    unsigned int b2 = (hw[3] >> sh) & 255u;
                    unsigned int sc = jp < 2 ? (b0 & 63u) : ((b2 & 15u) | ((b0 >> 6) << 4));
                    unsigned int mn = jp < 2 ? (b1 & 63u) : ((b2 >> 4) | ((b1 >> 6) << 4));
                    part += lut[sc] * (m ? (g ? c1 : c0) : (g ? a1 : a0));
                    mins += lut[mn] * (g ? s1 : s0);
                }
                float v = kq_half((unsigned short)(dd & 0xFFFFu)) * part
                        - kq_half((unsigned short)(dd >> 16)) * mins;
                if (m) rb += v; else ra += v;
            }
        } else if constexpr (F == KQ_Q6K) {
            // The device layout (`moe::to_device_layout`): 128 bytes of
            // nibbles, 64 of bit pairs, sixteen int8 scales, `d`. A half is
            // 64 nibble bytes; byte `i` of its first 32 holds elements `i`
            // and `64 + i`, of its second 32 elements `32 + i` and `96 + i`,
            // and bit-pair byte `i` the top two bits of all four. A scale
            // spans sixteen elements, so a lane's run has two: one for its
            // low nibbles, one for its high. Not staged: only the down
            // projection reads this format here.
            const unsigned char* pa = wa + (sb0 + (byte >> 7)) * 224;
            const unsigned char* pb = wb + (sb0 + (byte >> 7)) * 224;
            int half = o >> 6;
            int second = (o >> 5) & 1;
            int lq = o & 31;
            const float* xq = x + (byte >> 7) * 256 + half * 128 + second * 32 + lq;
            float a0 = 0.0f, a1 = 0.0f, c0 = 0.0f, c1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < LB; w += 4) {
                unsigned int qa = *(const unsigned int*)(pa + o + w);
                unsigned int ha =
                    *(const unsigned int*)(pa + 128 + half * 32 + lq + w) >> (2 * second);
                unsigned int qb = 0u, hb = 0u;
                if (PAIR) {
                    qb = *(const unsigned int*)(pb + o + w);
                    hb = *(const unsigned int*)(pb + 128 + half * 32 + lq + w) >> (2 * second);
                }
                float4 vl = *(const float4*)(xq + w);
                float4 vh = *(const float4*)(xq + 64 + w);
                const float xls[4] = {vl.x, vl.y, vl.z, vl.w};
                const float xhs[4] = {vh.x, vh.y, vh.z, vh.w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    unsigned int ba = (qa >> (8 * t)) & 0xFFu;
                    unsigned int ta = ha >> (8 * t);
                    a0 += lut[(ba & 15u) | ((ta & 3u) << 4)] * xls[t];
                    a1 += lut[(ba >> 4) | (((ta >> 4) & 3u) << 4)] * xhs[t];
                    if (PAIR) {
                        unsigned int bb = (qb >> (8 * t)) & 0xFFu;
                        unsigned int tb = hb >> (8 * t);
                        c0 += lut[(bb & 15u) | ((tb & 3u) << 4)] * xls[t];
                        c1 += lut[(bb >> 4) | (((tb >> 4) & 3u) << 4)] * xhs[t];
                    }
                }
            }
            int is = half * 8 + (lq >> 4) + 2 * second;
            {
                const signed char* sc = (const signed char*)(pa + 192);
                ra += kq_half(*(const unsigned short*)(pa + 208))
                    * ((float)sc[is] * a0 + (float)sc[is + 4] * a1);
            }
            if (PAIR) {
                const signed char* sc = (const signed char*)(pb + 192);
                rb += kq_half(*(const unsigned short*)(pb + 208))
                    * ((float)sc[is] * c0 + (float)sc[is + 4] * c1);
            }
        } else {
            // IQ4_XS: sixteen index bytes a 32-element sub-block, byte `j`
            // holding elements `j` and `j + 16`; a lane's run is in
            // sub-block `o / 16`, which has one multiplier. (LB <= 16.)
            const unsigned char* pa = wa + (sb0 + (byte >> 7)) * 136;
            const unsigned char* pb = wb + (sb0 + (byte >> 7)) * 136;
            int ib = o >> 4;
            float ta = 0.0f, tb = 0.0f;
            #pragma unroll
            for (int w = 0; w < LB; w += 4) {
                unsigned int qa = *(const unsigned int*)(pa + 8 + o + w);
                unsigned int qb = PAIR ? *(const unsigned int*)(pb + 8 + o + w) : 0u;
                float4 vl = *(const float4*)(xs + w);
                float4 vh = *(const float4*)(xs + XH + w);
                const float xls[4] = {vl.x, vl.y, vl.z, vl.w};
                const float xhs[4] = {vh.x, vh.y, vh.z, vh.w};
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    unsigned int ba = (qa >> (8 * t)) & 0xFFu;
                    ta += lut[ba & 15u] * xls[t];
                    ta += lut[ba >> 4] * xhs[t];
                    if (PAIR) {
                        unsigned int bb = (qb >> (8 * t)) & 0xFFu;
                        tb += lut[bb & 15u] * xls[t];
                        tb += lut[bb >> 4] * xhs[t];
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < (PAIR ? 2 : 1); ++m) {
                unsigned long long hv = *(const unsigned long long*)(m ? pb : pa);
                const unsigned int hw[2] = {(unsigned int)hv, (unsigned int)(hv >> 32)};
                unsigned int dd = hw[0];
                unsigned int ls = ((hw[1] >> (4 * ib)) & 15u) | ((((dd >> 16) >> (2 * ib)) & 3u) << 4);
                float v = kq_half((unsigned short)(dd & 0xFFFFu)) * lut[16 + ls] * (m ? tb : ta);
                if (m) rb += v; else ra += v;
            }
        }
    }
    *out_a = ra;
    *out_b = rb;
}

// The value table, one bank an entry: an index's float, which for the
// K-quants also serves their 6-bit scales and minimums, and for IQ4_XS is
// followed by its multipliers `ls - 32`.
template<int F>
__device__ __forceinline__ void kq_fill_lut(float* lut) {
    if (threadIdx.x < KQ_LUT) {
        unsigned int i = threadIdx.x;
        if constexpr (F == KQ_IQ4XS) {
            const unsigned long long LO = 0xF6EADDCFBFAD9881ull;
            const unsigned long long HI = 0x7159453526190D01ull;
            lut[i] = i < 16 ? (float)(signed char)(((i & 8u) ? HI : LO) >> (8 * (i & 7u)))
                            : (float)((int)i - 48);
        } else if constexpr (F == KQ_Q6K) {
            // A 6-bit index is its value plus 32.
            lut[i] = (float)((int)i - 32);
        } else {
            lut[i] = (float)i;
        }
    }
}

// Stage `k` activations for `kq_row_dot`, a superblock's 256 as two halves:
// first the elements its index bytes' low nibbles hold, in byte order, then
// the high nibbles'. A warp's load of either half is then 128 contiguous
// floats, lane `l` taking words `4l .. 4l + 3` — one pass over the banks
// with no two lanes on one — where the elements in their own order put four
// lanes on every bank.
template<int F>
__device__ __forceinline__ void kq_stage_x(float* dst, const float* __restrict__ src, int k) {
    for (int i = threadIdx.x; i < k; i += blockDim.x) {
        int w = i & 255;
        int at;
        if constexpr (F == KQ_IQ4XS) {
            // Byte `j` of sub-block `ib`: elements `32 ib + j` and `+ 16`.
            at = ((w >> 4) & 1) * 128 + (w >> 5) * 16 + (w & 15);
        } else {
            // Byte `i` of pair `jp`: elements `64 jp + i` and `+ 32`.
            at = ((w >> 5) & 1) * 128 + (w >> 6) * 32 + (w & 31);
        }
        dst[(i & ~255) + at] = src[i];
    }
}

__device__ __forceinline__ float kq_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

// Gate and up of one dispatch block, a slot at a time, into `inter`. A
// slot's activations are staged in shared memory behind the table, where
// every warp of the block reads them without a request to the cache.
//
// grid: (ceil(intermediate / KQ_GEMV_ROWS), expert_block_capacity),
// KQ_GEMV_ROWS warps. shared: KQ_LUT + hidden floats.
#define KQ_GEMV_ROWS 8
// Output rows a warp walks, one after another. Measured to matter little
// either way (gate and up 43.0, 43.4 and 45.5 us at 1, 2 and 4).
// Index bytes a lane owns a trip (`kq_row_dot`'s LB). A trip is `32 * LB`
// bytes, so 4 is the one that fits every width the kernels take (a multiple
// of 256 elements): at 8 a 256-wide row would be half a trip.
#define KQ_FFN_LB 4
#define KQ_DOWN_LB 4
#define KQ_FFN_RPW 1
#define KQ_DOWN_RPW 4
template<int FG, int FU>
__device__ __forceinline__ void kq_ffn_gemv_impl(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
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
    int r0 = (blockIdx.x * KQ_GEMV_ROWS + (threadIdx.x >> 5)) * KQ_FFN_RPW;

    if constexpr (FG == FU) {
        float* lut = (float*)kq_shared;
        float* xs = lut + KQ_LUT;
        kq_fill_lut<FG>(lut);

        // Dispatch pads only the tail of a run, so the first padding slot ends it.
        for (int m = 0; m < block_size; ++m) {
            int flat = sorted_token_ids[(long long)blk * block_size + m];
            if (flat >= numel) break;
            const float* x = hidden_states + (long long)(flat / top_k) * hidden;
            kq_stage_x<FG>(xs, x, hidden);
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < KQ_FFN_RPW; ++q) {
                int r = r0 + q;
                if (r >= intermediate) break;
                long long row = ((long long)e * intermediate + r) * hidden;
                float g, u;
                kq_row_dot<FG, true, KQ_FFN_LB, true>(gate_q, up_q, row, hidden, xs, lut, lane, &g, &u);
                g = kq_warp_sum(g);
                u = kq_warp_sum(u);
                if (lane == 0) {
                    inter[((long long)blk * block_size + m) * intermediate + r] =
                        (g / (1.0f + expf(-g))) * u;
                }
            }
            __syncthreads();
        }
    } else {
        float* lut_g = (float*)kq_shared;
        float* lut_u = lut_g + KQ_LUT;
        kq_fill_lut<FG>(lut_g);
        kq_fill_lut<FU>(lut_u);
        __syncthreads();

        for (int m = 0; m < block_size; ++m) {
            int flat = sorted_token_ids[(long long)blk * block_size + m];
            if (flat >= numel) break;
            const float* x = hidden_states + (long long)(flat / top_k) * hidden;
            #pragma unroll
            for (int q = 0; q < KQ_FFN_RPW; ++q) {
                int r = r0 + q;
                if (r >= intermediate) break;
                long long row = ((long long)e * intermediate + r) * hidden;
                float g, u, unused;
                kq_row_dot<FG, false, KQ_FFN_LB, false>(gate_q, gate_q, row, hidden, x, lut_g, lane, &g, &unused);
                kq_row_dot<FU, false, KQ_FFN_LB, false>(up_q, up_q, row, hidden, x, lut_u, lane, &u, &unused);
                g = kq_warp_sum(g);
                u = kq_warp_sum(u);
                if (lane == 0) {
                    inter[((long long)blk * block_size + m) * intermediate + r] =
                        (g / (1.0f + expf(-g))) * u;
                }
            }
        }
    }
}

// The down projection of one dispatch block, a slot at a time, each
// weighted into its row of `partial`.
//
// Its activations are a slot's 512 intermediates, read in place: staging
// them a block measured no faster (31.4 us against 30.0).
//
// grid: (ceil(hidden / (KQ_GEMV_ROWS * KQ_DOWN_RPW)), expert_block_capacity).
// shared: KQ_LUT floats.
template<int F>
__device__ __forceinline__ void kq_down_gemv_impl(
    const unsigned char* __restrict__ down_q,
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
    float* lut = (float*)kq_shared;
    kq_fill_lut<F>(lut);
    __syncthreads();

    int numel = (*valid_tokens) * top_k;
    int lane = threadIdx.x & 31;
    int r0 = (blockIdx.x * KQ_GEMV_ROWS + (threadIdx.x >> 5)) * KQ_DOWN_RPW;

    for (int m = 0; m < block_size; ++m) {
        int flat = sorted_token_ids[(long long)blk * block_size + m];
        if (flat >= numel) break;
        const float* x = inter + ((long long)blk * block_size + m) * intermediate;
        #pragma unroll
        for (int q = 0; q < KQ_DOWN_RPW; ++q) {
            int r = r0 + q;
            if (r >= hidden) break;
            long long row = ((long long)e * hidden + r) * intermediate;
            float d, unused;
            kq_row_dot<F, false, KQ_DOWN_LB, false>(down_q, down_q, row, intermediate, x, lut,
                                                     lane, &d, &unused);
            d = kq_warp_sum(d);
            if (lane == 0) {
                partial[(long long)flat * hidden + r] = topk_weights[flat] * d;
            }
        }
    }
}

