// ---------------------------------------------------------------------------
// Flash decoding on the tensor cores, with Q split into a fp16 high half and
// a fp16 residual instead of the single fp16 rounding attn_flash_causal_mma
// accepts under MMA_GATE.
//
// grid: (splits, kv_heads), same as attn_flash_decode_warp/_split. block:
// WPO warps.
//
// ## Why Q needs the split and K/V do not
//
// `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` takes fp16 operands and
// accumulates fp32, so every operand it touches is rounded once. K and V are
// already binary16 in the cache -- `as_cached` rounds the differential test's
// host reference through the identical format before comparing, so that
// budget is spent by every decode kernel equally and is not new. Q is fp32
// end to end in every other kernel in this file; feeding it to `mma` the way
// attn_flash_causal_mma does for its 16-row query tile is what a prior
// attempt at this kernel did, and it broke the differential gate decode
// holds to -- 1.11e-5 against a 1e-5 tolerance, on the `n_keys = 61` case, see
// docs/BENCHMARKS.md. `Q K^T`'s fp32 dot product is a sum of 256 signed
// terms; halving it to 128 terms, each already close to cancelling before the
// rounding is even applied, is what pushed one element over the line.
//
// The fix costs no extra `mma` calls. `m16n8k8`'s A operand is 16 rows and
// this geometry only has `gqa` (8) real query heads to fill it with, so a
// prior attempt zero-padded the dead second half -- computed, then thrown
// away. Filling that second half with `q - f16(q)`'s own fp16 rounding
// instead reuses exactly those otherwise-wasted multiply-adds: row `g` of the
// A fragment carries `q_hi[g] = f16(q[g])`, row `g + 8` carries
// `q_lo[g] = f16(q[g] - f32(q_hi[g]))`, and `D[g] + D[g+8]` (the two halves of
// the same `mma` call's output, for the same real head `g`) is `Q K^T` at
// `q_hi + q_lo` precision -- `q`'s own value to within `q_lo`'s fp16 rounding
// of a residual already two orders of magnitude smaller than `q` itself,
// roughly `2^-22` relative rather than `2^-11`. `K` is unchanged; the residual
// trick only ever touches the operand that was rounding badly.
//
// ## Shape
//
// One block per (split, KV head), same as attn_flash_decode_warp/_split.
// `WPO` warps split `8 * WPO` keys per trip during `Q K^T` -- one key octet
// per warp, mirroring attn_flash_causal_mma's `MMA_WPH` -- and split the
// output head dimension the same way during `P V`. Unlike that kernel there
// is only one logical head-group per block (the 8 real heads all live in one
// `m16n8k8` M-dimension), so every warp of the block cooperates on the same
// score tile and the barriers below are `__syncthreads()`.
//
// `P V` pads the dead second half of *its* A operand with zero rather than
// reusing it for anything -- `P` and `V` are already accepted under
// `MMA_GATE` for the fully-tiled prefill kernel, and the calibration ladder
// in docs/BENCHMARKS.md already established `P V` was never the expensive
// half here. The `q_hi`/`q_lo` trick is `Q K^T`-only because `Q K^T`'s
// rounding was the one that broke the gate.
//
// Templated on `WPO` (`ATTN_DECODE_MMA` below) so the occupancy knob can be
// measured without a second hand-written copy of this kernel: `WPO = 4` was
// the value the original attempt built and measured 1.73x slower than
// attn_flash_decode_warp at a 131,072-key window, diagnosed as one resident
// block per SM against Turing's ~64 KiB shared-memory budget with nothing
// else to hide the K/V staging latency behind.
#define ATTN_DECODE_MMA(NAME, WPO, COMP_P, MAX_DIM, KQ8, VQ8, EXTRA_ARGS, SETUP)                                      \
__global__ void NAME(                                                            \
    const float* __restrict__ q,                                                \
    const unsigned short* __restrict__ k,                                       \
    const unsigned short* __restrict__ v,                                       \
    float* __restrict__ part_acc,                                               \
    float* __restrict__ part_m,                                                 \
    float* __restrict__ part_l,                                                 \
    int q_heads,                                                                \
    int kv_heads,                                                               \
    int head_dim,                                                               \
    const int* __restrict__ key_offset,                                        \
    float scale,                                                               \
    int n_splits EXTRA_ARGS                                                    \
) {                                                                            \
    if((MAX_DIM)==128)head_dim=128;                                              \
    SETUP                                                                      \
    extern __shared__ float smem_f[];                                          \
    unsigned* smem = (unsigned*)smem_f;                                        \
    int hd2 = head_dim >> 1;                                                   \
    int qstride = hd2 + 4;                                                     \
    int vstride = 4 + 8 * (((4 * (WPO) - 4) + 7) / 8);                         \
    int k_words = (8 * (WPO)) * qstride;                                      \
    int v_words = head_dim * vstride;                                         \
    int stage_words = k_words > v_words ? k_words : v_words;                  \
    unsigned* k_sh = smem;                                    /* KT*qstride */ \
    unsigned* v_sh = smem;                                    /* head_dim*vstride */ \
    float* s_sh    = (float*)(smem + stage_words);             /* 8*KT */      \
    float* m_sh    = s_sh + 8 * (8 * (WPO));                   /* 8 */         \
    float* l_sh    = m_sh + 8;                                 /* 8 */         \
    float* corr_sh = l_sh + 8;                                 /* 8 */         \
                                                                                \
    int gqa = q_heads / kv_heads;                                              \
    int tid = threadIdx.x;                                                     \
    int lane = tid & 31;                                                       \
    int warp = tid >> 5;                                                       \
    int nthr = (WPO) * 32;                                                     \
    int g = lane >> 2;                                                         \
    int tg = lane & 3;                                                         \
                                                                                \
    int kvh = blockIdx.y;                                                      \
                                                                                \
    /* This warp's own `Q K^T` fragment, held for the whole key loop -- see */ \
    /* the module comment for what a0/a1 carry. */                             \
    int steps = head_dim >> 3;                                                 \
    unsigned qa0[((MAX_DIM) / 8)], qa1[((MAX_DIM) / 8)];                               \
    {                                                                          \
        const float* qp = (g < gqa)                                           \
            ? q + (long long)(kvh * gqa + g) * (long long)head_dim : 0;        \
        _Pragma("unroll")                                                      \
        for (int s = 0; s < ((MAX_DIM) / 8); ++s) {                                \
            qa0[s] = 0u;                                                       \
            qa1[s] = 0u;                                                       \
            if (s < steps && qp) {                                             \
                int c = 4 * s + tg;                                            \
                float v0 = qp[2 * c];                                          \
                float v1 = qp[2 * c + 1];                                      \
                float hi0 = h2f(f2h(v0));                                      \
                float hi1 = h2f(f2h(v1));                                      \
                qa0[s] = pack_h2(v0, v1);                                      \
                qa1[s] = pack_h2(v0 - hi0, v1 - hi1);                          \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    float o[((MAX_DIM) / (8 * (WPO)))][2];                                             \
                                                                                \
    /* `n_splits` is the LOGICAL split count -- the slice boundaries, the */   \
    /* partial layout, and everything attn_flash_decode_combine merges. */    \
    /* `gridDim.x` is pure scheduling: a block grid-strides over its */       \
    /* splits, so launching fewer blocks than splits changes which SM */      \
    /* computes a slice and nothing else -- the partials are bit-identical */ \
    /* at any block count. What that buys: at 228 registers a block, four */  \
    /* blocks per SM are resident (288 slots on 72 SMs), and the N=3 */       \
    /* serving shape's three concurrent calls at 72 splits x 2 KV heads */    \
    /* are 432 blocks -- 1.5 waves, with the third call queueing ~0.22 ms */  \
    /* behind the first two in the trace. 36 blocks per call is 216 */        \
    /* resident together -- one wave -- at identical numerics, which the */   \
    /* 48-LOGICAL-split attempt could not claim (rejected: 2.278388e-5 */     \
    /* against the 1e-5 deep-window gate, docs/BENCHMARKS.md). */             \
    long long n_visible = (long long)(*key_offset) + 1;                       \
    long long per = (n_visible + n_splits - 1) / n_splits;                     \
                                                                                \
    int dpw = head_dim / (WPO);            /* output dims this warp owns */    \
    int dbase = warp * dpw;                                                    \
    int ntile = dpw >> 3;                                                      \
                                                                                \
    int kw4 = hd2 >> 2;                                                        \
    int dstripes = head_dim / nthr;                                            \
                                                                                \
    /* The loop body below keeps the original single-split indentation so */  \
    /* the per-tile code is diffable against its pre-loop history. The */     \
    /* leading barrier orders the previous split's partial writes (which */   \
    /* read m_sh/l_sh at tid == 0) before this split re-initializes them. */  \
    for (int split = blockIdx.x; split < n_splits; split += gridDim.x) {       \
    __syncthreads();                                                           \
    if (tid < 8) {                                                             \
        m_sh[tid] = neg_inf();                                                 \
        l_sh[tid] = 0.0f;                                                      \
    }                                                                          \
    _Pragma("unroll")                                                          \
    for (int t = 0; t < ((MAX_DIM) / (8 * (WPO))); ++t) {                              \
        o[t][0] = 0.0f; o[t][1] = 0.0f;                                       \
    }                                                                          \
    long long begin = (long long)split * per;                                  \
    long long end = begin + per;                                               \
    if (end > n_visible) end = n_visible;                                      \
                                                                                \
    /* Same-tile staging only, not the cross-tile register-held double */      \
    /* buffer attn_flash_causal_mma uses. Measured worse: at WPO=2 the */      \
    /* cross-tile prefetch held `kreg`/`vlo`/`vhi` live across the whole */     \
    /* `Q K^T` + softmax + `P V` body simultaneously with `o`/`qa0`/`qa1`, */   \
    /* forcing 255 registers with 16-56 B of spill; llama.cpp's own Turing */   \
    /* path (`fattn-mma-f16.cuh`, `use_cp_async = false` branch of */          \
    /* `flash_attn_ext_f16_load_tile`) does not hold K/V across a tile */       \
    /* boundary either -- it is a same-tile `memcpy_1<16>` batch straight */    \
    /* to shared, relying on the hardware's own outstanding-request */         \
    /* pipelining rather than a programmer-held prefetch register. This */     \
    /* kernel now does the same: `kreg`/`vlo`/`vhi` live only from this */      \
    /* tile's own load to its own store, scoped to a block so their */         \
    /* lifetime cannot leak into the compute phase below. 0 spill at both */    \
    /* WPO=4 (235 registers) and WPO=2 (252), against 255 with spill before.*/  \
    for (long long j0 = begin; j0 < end; j0 += (8 * (WPO))) {                  \
        __syncthreads();                                                       \
        {                                                                       \
            uint4 kreg[8];                                                      \
            uint2 kc8[8];                                                       \
            unsigned short kd8[8];                                              \
            _Pragma("unroll")                                                   \
            for (int i = 0; i < 8; ++i) {                                       \
                int t = tid + i * nthr;                                         \
                kreg[i] = make_uint4(0u, 0u, 0u, 0u);                           \
                kc8[i] = make_uint2(0u, 0u);                                    \
                kd8[i] = 0;                                                     \
                if (t < (8 * (WPO)) * kw4) {                                    \
                    int r = t / kw4;                                            \
                    long long key = j0 + r;                                     \
                    if (key < end) {                                            \
                        if (KQ8) {                                              \
                            /* q8_0: the uint4's eight dims as eight codes */   \
                            /* and their block scale, converted at the store */ \
                            const unsigned char* kr = (const unsigned char*)k   \
                                + key * kvq8_row_bytes(kv_heads * head_dim);    \
                            int c = t - r * kw4;                                \
                            kc8[i] = ((const uint2*)(kr + kvh * head_dim))[c];  \
                            kd8[i] = ((const unsigned short*)(kr + kv_heads * head_dim)) \
                                [kvh * (head_dim >> 5) + (c >> 2)];             \
                        } else {                                                \
                        const uint4* kp = (const uint4*)(                       \
                            k + (key * (long long)kv_heads + kvh)               \
                                    * (long long)head_dim);                     \
                        kreg[i] = kp[t - r * kw4];                              \
                        }                                                       \
                    }                                                           \
                }                                                               \
            }                                                                   \
            _Pragma("unroll")                                                   \
            for (int i = 0; i < 8; ++i) {                                       \
                int t = tid + i * nthr;                                         \
                if (t < (8 * (WPO)) * kw4) {                                    \
                    int r = t / kw4;                                            \
                    if (KQ8) {                                                  \
                        kvq8_dequant4(kc8[i].x, kd8[i], &kreg[i].x, &kreg[i].y); \
                        kvq8_dequant4(kc8[i].y, kd8[i], &kreg[i].z, &kreg[i].w); \
                    }                                                           \
                    *(uint4*)(k_sh + r * qstride + 4 * (t - r * kw4)) = kreg[i]; \
                }                                                               \
            }                                                                   \
        }                                                                       \
        __syncthreads();                                                       \
                                                                                \
        /* Q K^T. Warp `warp` takes key octet `warp` of the tile; the two */   \
        /* fragment halves are the hi/lo score for the SAME real head `g`, */  \
        /* not two different rows, so they are summed before being stored. */  \
        {                                                                       \
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;                  \
            _Pragma("unroll")                                                  \
            for (int s = 0; s < ((MAX_DIM) / 8); ++s) {                            \
                if (s < steps) {                                               \
                    unsigned b0 = k_sh[(8 * warp + g) * qstride + 4 * s + tg]; \
                    mma_m16n8k8(s0, s1, s2, s3, qa0[s], qa1[s], b0);           \
                }                                                              \
            }                                                                  \
            /* Natural-log scale, not the `exp2f`/ATTN_LOG2E fold prefill's */  \
            /* kernel uses: this kernel's (m, l) partials feed */              \
            /* attn_flash_decode_combine's cross-split merge, which reduces */ \
            /* with plain `expf` to match attn_flash_decode_warp's own */      \
            /* partials -- mixing that with a base-2-scaled m/l here would */  \
            /* cancel invisibly for a single real split (`f = exp(m - gm)` */  \
            /* is always 1 when there is only one) and corrupt the merge */    \
            /* the moment two real splits combine. */                          \
            if (g < gqa) {                                                    \
                s_sh[g * (8 * (WPO)) + 8 * warp + 2 * tg]     = (s0 + s2) * scale; \
                s_sh[g * (8 * (WPO)) + 8 * warp + 2 * tg + 1] = (s1 + s3) * scale; \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
                                                                                \
        /* The online softmax: one lane per key, as many of the 8 real rows */ \
        /* at a time as a warp has lanes to spare. */                          \
        {                                                                       \
            const int kt = 8 * (WPO);                                         \
            const int rpw = 8 / (WPO);           /* rows this warp owns */    \
            const int rat = 32 / kt;              /* rows covered at once */  \
            int krow = lane / kt;                                             \
            int kcol = lane % kt;                                             \
            int r0 = rpw * warp;                                               \
            _Pragma("unroll")                                                  \
            for (int rr = 0; rr < rpw / rat; ++rr) {                          \
                int row = r0 + rr * rat + krow;                                \
                /* The branch is on the warp's first row of this group, which */\
                /* every lane agrees on; `row < gqa` is not. At 8 * WPO = 16 a */\
                /* warp covers two rows, and with an odd `gqa` one is a real */\
                /* head and the other is not: half the warp then entered the */\
                /* full-mask shuffles below without the other half, which */   \
                /* never returns. A dead row's lanes take the shuffles on */   \
                /* -inf and store nothing. */                                  \
                if (r0 + rr * rat < gqa) {                                     \
                    bool real = row < gqa;                                     \
                    bool live = real && (j0 + kcol < end);                     \
                    float sv = live ? s_sh[row * kt + kcol] : neg_inf();       \
                    float tmax = sv;                                           \
                    for (int off = kt >> 1; off > 0; off >>= 1) {              \
                        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, off, kt)); \
                    }                                                          \
                    float m0 = m_sh[row];                                      \
                    float nm = fmaxf(m0, tmax);                                \
                    float corr = (m0 == neg_inf()) ? 0.0f : expf(m0 - nm);     \
                    float e = live ? expf(sv - nm) : 0.0f;                     \
                    float lsum = e;                                            \
                    for (int off = kt >> 1; off > 0; off >>= 1) {              \
                        lsum += __shfl_xor_sync(0xffffffff, lsum, off, kt);    \
                    }                                                          \
                    if (real) {                                                \
                        s_sh[row * kt + kcol] = e;                             \
                        if (kcol == 0) {                                       \
                            m_sh[row] = nm;                                    \
                            l_sh[row] = l_sh[row] * corr + lsum;               \
                            corr_sh[row] = corr;                               \
                        }                                                      \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
        __syncthreads();                                                       \
                                                                                \
        /* K is dead after Q K^T and softmax. Reuse its shared arena for V */   \
        /* so WPO=2 fits four resident blocks per SM instead of three. */       \
        {                                                                       \
            unsigned short vlo[256 / ((WPO) * 32)][4 * (WPO)];                  \
            unsigned short vhi[256 / ((WPO) * 32)][4 * (WPO)];                  \
            unsigned vq8c[256 / ((WPO) * 32)][4 * (WPO)];                     \
            unsigned vq8d[256 / ((WPO) * 32)][4 * (WPO)];                     \
            _Pragma("unroll")                                                   \
            for (int ds = 0; ds < 256 / ((WPO) * 32); ++ds) {                   \
                int vd_col = ds * nthr + tid;                                   \
                bool active = ds < dstripes;                                    \
                _Pragma("unroll")                                               \
                for (int i = 0; i < 4 * (WPO); ++i) {                           \
                    long long k0 = j0 + 2 * i;                                  \
                    if (VQ8) {                                                  \
                        /* q8_0: each key's code byte and block scale */        \
                        const unsigned char* vb = (const unsigned char*)v;      \
                        long long rb = kvq8_row_bytes(kv_heads * head_dim);     \
                        long long cat = (long long)kvh * head_dim + vd_col;     \
                        long long sat = (long long)kv_heads * head_dim          \
                            + 2LL * (kvh * (head_dim >> 5) + (vd_col >> 5));    \
                        bool lo = active && k0 < end, hi = active && k0 + 1 < end; \
                        /* Packed at the load, two keys to a word, so q8 */    \
                        /* staging holds as many registers as binary16's. */     \
                        unsigned c0 = lo ? vb[k0 * rb + cat] : 0u;              \
                        unsigned c1 = hi ? vb[(k0 + 1) * rb + cat] : 0u;        \
                        unsigned d0 = lo ? *(const unsigned short*)(vb + k0 * rb + sat) : 0u; \
                        unsigned d1 = hi ? *(const unsigned short*)(vb + (k0 + 1) * rb + sat) : 0u; \
                        vq8c[ds][i] = c0 | (c1 << 8);                           \
                        vq8d[ds][i] = d0 | (d1 << 16);                          \
                    } else {                                                    \
                    vlo[ds][i] = (active && k0 < end)                           \
                        ? v[(k0 * (long long)kv_heads + kvh) * (long long)head_dim + vd_col] \
                        : (unsigned short)0;                                    \
                    vhi[ds][i] = (active && k0 + 1 < end)                       \
                        ? v[((k0 + 1) * (long long)kv_heads + kvh) * (long long)head_dim + vd_col] \
                        : (unsigned short)0;                                    \
                    }                                                           \
                }                                                               \
            }                                                                   \
            _Pragma("unroll")                                                   \
            for (int ds = 0; ds < 256 / ((WPO) * 32); ++ds) {                   \
                int vd_col = ds * nthr + tid;                                   \
                if (ds < dstripes) {                                            \
                    _Pragma("unroll")                                           \
                    for (int i = 0; i < 4 * (WPO); ++i) {                       \
                        v_sh[vd_col * vstride + i] = (VQ8)                      \
                            ? kvq8_dequant2(vq8c[ds][i], (unsigned short)vq8d[ds][i], \
                                            (unsigned short)(vq8d[ds][i] >> 16)) \
                            : (unsigned)vlo[ds][i] | ((unsigned)vhi[ds][i] << 16); \
                    }                                                           \
                }                                                               \
            }                                                                   \
        }                                                                       \
        __syncthreads();                                                       \
                                                                                \
        /* P V. The dead second half of this operand is zero. */                \
        {                                                                       \
            float cg = (g < gqa) ? corr_sh[g] : 0.0f;                          \
            _Pragma("unroll")                                                  \
            for (int t = 0; t < ((MAX_DIM) / (8 * (WPO))); ++t) {                      \
                o[t][0] *= cg; o[t][1] *= cg;                                  \
            }                                                                  \
            for (int oc = 0; oc < (8 * (WPO)) / 8; ++oc) {                     \
                unsigned a0 = (g < gqa) ? pack_h2(                             \
                    s_sh[g * (8 * (WPO)) + 8 * oc + 2 * tg],                   \
                    s_sh[g * (8 * (WPO)) + 8 * oc + 2 * tg + 1]) : 0u;         \
                unsigned a1 = 0u;                                              \
                if(COMP_P && g<gqa){float p0=s_sh[g*(8*(WPO))+8*oc+2*tg],p1=s_sh[g*(8*(WPO))+8*oc+2*tg+1];a1=pack_h2(p0-h2f((unsigned short)a0),p1-h2f((unsigned short)(a0>>16)));} \
                _Pragma("unroll")                                              \
                for (int t = 0; t < ((MAX_DIM) / (8 * (WPO))); ++t) {                  \
                    if (t < ntile) {                                           \
                        unsigned b0 =                                          \
                            v_sh[(dbase + 8 * t + g) * vstride + 4 * oc + tg]; \
                        float dead0 = 0.0f, dead1 = 0.0f;                       \
                        mma_m16n8k8(o[t][0], o[t][1], dead0, dead1, a0, a1, b0); \
                        if(COMP_P){o[t][0]+=dead0;o[t][1]+=dead1;}              \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                                \
    /* Write the raw (unnormalized) partial: attn_flash_decode_combine */      \
    /* merges these across the splits with the same log-sum-exp */             \
    /* identity attn_flash_decode_warp's partials already use, unmodified. */  \
    _Pragma("unroll")                                                          \
    for (int t = 0; t < ((MAX_DIM) / (8 * (WPO))); ++t) {                              \
        if (t < ntile && g < gqa) {                                            \
            int d = dbase + 8 * t + 2 * tg;                                    \
            int h = kvh * gqa + g;                                             \
            float* pa =                                                       \
                part_acc + ((long long)split * q_heads + h) * (long long)head_dim; \
            pa[d]     = o[t][0];                                               \
            pa[d + 1] = o[t][1];                                               \
        }                                                                      \
    }                                                                          \
    if (tid == 0) {                                                            \
        _Pragma("unroll")                                                      \
        for (int gg = 0; gg < 8; ++gg) {                                       \
            if (gg < gqa) {                                                    \
                int h = kvh * gqa + gg;                                        \
                part_m[split * q_heads + h] = m_sh[gg];                        \
                part_l[split * q_heads + h] = l_sh[gg];                        \
            }                                                                  \
        }                                                                      \
    }                                                                          \
    }  /* split grid-stride loop */                                            \
}


ATTN_DECODE_MMA(attn_flash_decode_mma_wpo4, 4, false, 256, 0, 0, , )
ATTN_DECODE_MMA(attn_flash_decode_mma_wpo2, 2, false, 256, 0, 0, , )
ATTN_DECODE_MMA(attn_flash_decode_mma_k2_wpo2, 2, true, 256, 0, 0, , )
ATTN_DECODE_MMA(attn_flash_decode_mma_k2_wpo4, 4, true, 256, 0, 0, , )
ATTN_DECODE_MMA(attn_flash_decode_mma_k2_128_wpo2, 2, true, 128, KV_KQ8, KV_VQ8, , )
ATTN_DECODE_MMA(attn_flash_decode_mma_k2_128_wpo4, 4, true, 128, KV_KQ8, KV_VQ8, , )

