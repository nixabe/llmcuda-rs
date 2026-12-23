
// ---------------------------------------------------------------------------
// The narrow-batch MLP over the split int8 layout.
// ---------------------------------------------------------------------------
//
// `shared_expert_mma` is a GEMM: it stages a whole 64-token tile and at one
// token throws 63/64 of that away. Measured, that is the difference between
// 63.5 ms and 109.0 ms on a Qwen3.8-27B decode step — the weight bytes are
// the same either way, so what it loses is the shape it reads them in.
//
// The dense FFN's weights are resident *only* in the split layout
// (`DENSE_REPACK_INT8`), so the fp32 kernels are not available to fall back
// to. This is the GEMV that reads that layout instead, and it is the same
// body `GdnBlock` runs for its own split projections — the one this project
// already measured as the fastest form at these widths.
//
// **Copied rather than shared.** `block/gdn.rs` owns the original, it is on
// the measured path for the model this project's whole benchmark record is
// about, and moving its source into a shared translation unit would move its
// codegen for no reason. The same argument as `GDN_GATES_Q8`. The two copies'
// weight traversal is kept identical by
// `the_split_gemv_weight_traversal_matches_the_gdn_blocks`.
__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

// One weight scale, widened from the fp16 the split layout stores.
//
// NVRTC compiles from a string with no include path, so <cuda_fp16.h> is
// unreachable and the conversion is the same inline `cvt` every other kernel
// in this workspace uses.
__device__ __forceinline__ float dense_scale(const unsigned short* p, long long i) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(p[i]));
    return f;
}

// Two activation halves out of one packed word.
//
// One `mov.b32` and two `cvt`s, which is what the hardware does anyway; the
// alternative of masking and shifting into `h` constraints costs a `PRMT`
// per half for the same result.
__device__ __forceinline__ void dense_half2(unsigned int packed, float& a, float& b) {
    asm("{ .reg .f16 hl, hh;             \n"
        "  mov.b32 {hl, hh}, %2;         \n"
        "  cvt.f32.f16 %0, hl;           \n"
        "  cvt.f32.f16 %1, hh;         }"
        : "=f"(a), "=f"(b)
        : "r"(packed));
}

// `epilogue`, which is uniform across the whole grid and so costs a branch
// the warp scheduler predicts perfectly:
//
//   DENSE_EP_PLAIN   write `out` and nothing else                 (gate, up)
//   DENSE_EP_ADD     also write `summed = out + residual`, live t only (down)
//
// The extra epilogue exists to retire a launch. At one token a 20 KiB
// elementwise residual add costs about as much as it takes the card to start
// it, 64 times a step, and the projection that would feed it already has the
// value in a register: the reduction has happened and `lane == 0` holds the
// sum, so the only new traffic is the residual row itself.
//
// What does *not* belong here is anything transcendental -- see
// `dense_swiglu_narrow` for the SwiGLU that was tried in this epilogue and
// measured slower, because `lane == 0` is one lane in thirty-two.
//
// `DENSE_EP_ADD` keeps its `valid_tokens` gate. Writing `l_out` on a slot the
// pass never filled would put a plausible value where the caller left a zero,
// which `tests/forward_pass.rs` checks for, and AGENTS.md rule 5 says the
// bound comes from the device scalar rather than the host.
#define DENSE_EP_PLAIN  0
#define DENSE_EP_ADD    2

// Eight quants of block `U` of `CUR`, dequantized by `D` into `W[0..8]`.
//
// Low byte first: the split repack keeps quants in element order, and
// narrowing through `unsigned char` first makes the int8 sign-extend rather
// than taking an implementation-defined conversion from a value above 127 —
// the same idiom as `lm_head.rs`. `GdnBlock`'s copy of this GEMV writes the
// same eight lines out longhand.
#define DENSE_UNPACK_EIGHT(W, CUR, D, U)                                     \
    do {                                                                     \
        const unsigned int* q_ = (const unsigned int*)&(CUR);                \
        unsigned int lo_ = q_[2 * (U)];                                      \
        unsigned int hi_ = q_[2 * (U) + 1];                                  \
        float d_ = (D);                                                      \
        (W)[0] = (float)(signed char)(unsigned char)(lo_)       * d_;        \
        (W)[1] = (float)(signed char)(unsigned char)(lo_ >> 8)  * d_;        \
        (W)[2] = (float)(signed char)(unsigned char)(lo_ >> 16) * d_;        \
        (W)[3] = (float)(signed char)(unsigned char)(lo_ >> 24) * d_;        \
        (W)[4] = (float)(signed char)(unsigned char)(hi_)       * d_;        \
        (W)[5] = (float)(signed char)(unsigned char)(hi_ >> 8)  * d_;        \
        (W)[6] = (float)(signed char)(unsigned char)(hi_ >> 16) * d_;        \
        (W)[7] = (float)(signed char)(unsigned char)(hi_ >> 24) * d_;        \
    } while (0)

template <int TT, int RT>
__device__ __forceinline__ void dense_proj_split_rows(
    const signed char* __restrict__ wq,
    const unsigned short* __restrict__ ws,
    const unsigned short* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    float* __restrict__ summed,
    const int* __restrict__ valid_tokens,
    int epilogue,
    int k_dim,
    int n_rows,
    int n_tokens
) {
    int lane = threadIdx.x;
    int n0 = (blockIdx.x * blockDim.y + threadIdx.y) * RT;
    if (n0 >= n_rows) return;
    int t0 = blockIdx.y * TT;
    if (t0 >= n_tokens) return;
    int live_t = n_tokens - t0; if (live_t > TT) live_t = TT;

    const signed char* row[RT];
    const unsigned short* sc[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        row[r] = wq + (long long)(n0 + r) * k_dim;
        sc[r]  = ws + (long long)(n0 + r) * (k_dim >> 5);
    }

    float acc[RT][TT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int i = 0; i < TT; ++i) acc[r][i] = 0.0f;
    }

    int off = 16 * lane;
    uint4 cur[RT];
    float dcur[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        cur[r]  = *(const uint4*)(row[r] + off);
        dcur[r] = dense_scale(sc[r], off >> 5);
    }

    for (int c = 0; c < k_dim; c += 512) {
        int cn = c + 512;
        uint4 nxt[RT];
        float dnxt[RT];
        if (cn < k_dim) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                nxt[r]  = *(const uint4*)(row[r] + cn + off);
                dnxt[r] = dense_scale(sc[r], (cn + off) >> 5);
            }
        }
        // Two steps of eight elements rather than four of four: the lane's
        // sixteen contiguous activations are thirty-two bytes as halves, so
        // two `uint4` loads cover what four did. **The order of the `+=`
        // chain is unchanged** — element `off+0` through `off+15` in
        // sequence, then the next 512-element step — which is what keeps
        // this a change of activation *precision* and not of summation.
        //
        // Which operand is staged is chosen by `TT`, and both branches
        // accumulate in that same order, so they agree to the last bit.
        //
        //   TT <= 4   stage the tokens' activations, `TT * 8` live, and
        //             dequantize one row's weights at a time. This is the
        //             narrow decode shape, where `RT` is 8 and the other
        //             staging would hold 64 weights live.
        //   TT >  4   stage all `RT` rows' weights, `RT * 8` live, and take
        //             the tokens one at a time. `RT` is 4 here, so the live
        //             set stops growing with `TT` and a verify pass twelve
        //             wide fits where `TT * 8` activations would spill.
        //
        // Measured, not assumed: the wide staging costs 3% at three tokens
        // and 22% at four, which is why it is not simply used everywhere.
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            int e0 = c + off + 8 * u;
            if (TT <= 4) {
                float xv[TT][8];
                #pragma unroll
                for (int i = 0; i < TT; ++i) {
                    int t = t0 + i;
                    uint4 h = (t < n_tokens)
                        ? *(const uint4*)(x + (long long)t * k_dim + e0)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const unsigned int* hw = (const unsigned int*)&h;
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        dense_half2(hw[e], xv[i][2 * e], xv[i][2 * e + 1]);
                    }
                }
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    float w[8];
                    DENSE_UNPACK_EIGHT(w, cur[r], dcur[r], u);
                    #pragma unroll
                    for (int i = 0; i < TT; ++i) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) acc[r][i] += w[e] * xv[i][e];
                    }
                }
            } else {
                float ww[RT][8];
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    DENSE_UNPACK_EIGHT(ww[r], cur[r], dcur[r], u);
                }
                #pragma unroll
                for (int i = 0; i < TT; ++i) {
                    int t = t0 + i;
                    uint4 h = (t < n_tokens)
                        ? *(const uint4*)(x + (long long)t * k_dim + e0)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const unsigned int* hw = (const unsigned int*)&h;
                    float xv[8];
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        dense_half2(hw[e], xv[2 * e], xv[2 * e + 1]);
                    }
                    #pragma unroll
                    for (int r = 0; r < RT; ++r) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) acc[r][i] += ww[r][e] * xv[e];
                    }
                }
            }
        }
        if (cn < k_dim) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) { cur[r] = nxt[r]; dcur[r] = dnxt[r]; }
        }
    }

    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        for (int i = 0; i < live_t; ++i) {
            float sum = warp_reduce_sum(acc[r][i]);
            if (lane == 0) {
                long long o = (long long)(t0 + i) * n_rows + (n0 + r);
                out[o] = sum;
                if (epilogue == DENSE_EP_ADD && (t0 + i) < *valid_tokens) {
                    summed[o] = sum + residual[o];
                }
            }
        }
    }
}


#define DENSE_PROJ_SPLIT_ENTRY(NAME, TT, RT)                                 \
extern "C" __global__ void NAME(                                             \
    const signed char* __restrict__ wq,                                      \
    const unsigned short* __restrict__ ws,                                   \
    const unsigned short* __restrict__ x,                                    \
    float* __restrict__ out,                                                 \
    const float* __restrict__ residual,                                      \
    float* __restrict__ summed,                                              \
    const int* __restrict__ valid_tokens,                                    \
    int epilogue,                                                            \
    int k_dim,                                                               \
    int n_rows,                                                              \
    int n_tokens                                                             \
) {                                                                          \
    dense_proj_split_rows<TT, RT>(                                           \
        wq, ws, x, residual, out, summed, valid_tokens,                      \
        epilogue, k_dim, n_rows, n_tokens);                                  \
}

DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t1_r4, 1, 4)
DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t2_r4, 2, 4)
DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t3_r4, 3, 4)
DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t4_r4, 4, 4)
DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t1_r8, 1, 8)
DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t2_r8, 2, 8)
DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t3_r8, 3, 8)
DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t4_r8, 4, 8)
DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t6_r4,   6, 4)
DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t8_r4,   8, 4)
DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t12_r4, 12, 4)
DENSE_PROJ_SPLIT_ENTRY(dense_proj_split_t16_r4, 16, 4)
