// -------------------------------------------------------------------------
// Community-quant tiles: Q4_0, Q4_K, Q5_K.
// -------------------------------------------------------------------------
//
// `Q4_K_M` -- the most common community build of either architecture -- stores
// `ffn_*_exps` as a *mixture* of Q4_K, Q5_K and Q6_K depending on the layer,
// so an engine reading only Q6_K and Q8_0 cannot load one at all.
//
// **These are reached only from `dequant_tile_community` below, which only the
// `_community` kernels call.** That separation is the whole design and it was
// paid for: an attempt (2238d5d, reverted in 40f7fc6) added these three as
// arms of the tuned kernels' prologue. That function was `__forceinline__`
// with a *runtime* `quant`, so every arm it named was emitted at every one of
// its nine call sites -- five unpack bodies where two had been. It cost
// `moe_shared_ffn_gemv` +20 registers, `moe_expert_ffn_flat` +18,
// `moe_expert_ffn` +16, `moe_expert_ffn_gemv` +11, moved twenty kernels, and
// measured -5.05% on an Ornith N=3 2K decode step. `__noinline__` to contain
// it was worse (+44 and +38), because a device call spills live values across
// the ABI boundary. See BENCHMARKS.md's WHY NOT row.
//
// So the tuned kernels' prologue (`dequant_tile_ct` below) takes the format
// at compile time and the tuned kernels instantiate it at Q6_K and Q8_0 only:
// nothing on the shipped path can see this code.
//
// All three keep the tile contract the Q6_K prologue established: `i0` is a
// multiple of MOE_TK, a lane owns the four *consecutive* elements
// `4L .. 4L+3`, and because `4L % 32` is at most 28 those four never cross a
// 32-element group boundary. That is what lets each read its scale once per
// tile instead of once per element.

// The affine reconstruction, with its rounding pinned.
//
// Q4_K and Q5_K are `d*sc*q - dmin*m`, and nvcc will contract that subtraction
// into `fma(d1, q, -m1)`, which rounds once where `dequantize_row_q4_K` rounds
// twice. That is a divergence in the weight itself, so it is pinned with
// `mul.rn`/`sub.rn`. Both instructions were going to be issued anyway; the
// only thing given up is the compiler's freedom to be wrong. Q6_K and Q8_0
// need none of this because their reconstructions have no addition at all.
//
// Inline PTX rather than `__fmul_rn`/`__fsub_rn` because NVRTC compiles from a
// string with no include path.
__device__ __forceinline__ float moe_affine_value(float d1, int code, float m1) {
    float c = (float)code;
    float t, r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(d1), "f"(c));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(t), "f"(m1));
    return r;
}

// `get_scale_min_k4` from `ggml-quants.c`. Eight 6-bit scale/min pairs in
// twelve bytes; the `j >= 4` branch borrows its high bit-pair from a different
// byte than it takes its low nibble from, and reading it as if it were the
// `j < 4` branch yields scales up to 4x too small -- finite and plausible,
// which is why it gets a differential test rather than an eyeball.
__device__ __forceinline__ void moe_scale_min_k4(
    int j, const unsigned char* __restrict__ q, int* sc, int* m
) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// Q4_0: 32 elements per 18-byte block, codes centred by -8.
//
// Byte `k` of a block holds elements `k` and `k + 16` -- so a lane's four
// consecutive elements come from four *consecutive bytes*, all through the
// same nibble, because `r` is a multiple of 4 and `r .. r+3` therefore never
// straddle the halves.
__device__ __forceinline__ void dequant_tile_q4_0(
    const unsigned char* __restrict__ src, long long i0, int wlane, float* out
) {
    long long i = i0 + 4 * wlane;
    const unsigned char* blk = src + (i >> 5) * 18;
    int r = (int)(i & 31);
    float d = load_half_le(blk);
    const unsigned char* qp = blk + 2 + (r & 15);
    int high = r >> 4;

    #pragma unroll
    for (int t = 0; t < MOE_TN; ++t) {
        unsigned int q = qp[t];
        int code = high ? (int)(q >> 4) : (int)(q & 0xFu);
        // Operand order `q * d`, as in `dequantize_row_q4_0`.
        out[t] = (float)(code - 8) * d;
    }
}

// Q4_K (144 B) and Q5_K (176 B): 256 elements as four 64-element passes, each
// split into a low-nibble half under sub-scale `2g` and a high-nibble half
// under `2g+1`. `HIGH` selects Q5_K, whose fifth bit lives in a 32-byte plane
// that is *not* advanced between passes -- all four index `qh[l]` and it is
// the bit position `2g + sub` that moves.
template<bool HIGH>
__device__ __forceinline__ void dequant_tile_k_affine(
    const unsigned char* __restrict__ src, long long i0, int wlane, float* out
) {
    const int SB = HIGH ? 176 : 144;
    const int QS = HIGH ? 48 : 16;

    long long i = i0 + 4 * wlane;
    const unsigned char* base = src + (i >> 8) * SB;
    int r   = (int)(i & 255);
    int g   = r >> 6;
    int sub = (r >> 5) & 1;
    int l   = r & 31;
    int js  = 2 * g + sub;

    float d    = load_half_le(base);
    float dmin = load_half_le(base + 2);
    int sc, m;
    moe_scale_min_k4(js, base + 4, &sc, &m);
    // Hoisted: all four elements of the tile share one group, so they share
    // one scale and one min. Same lever as the Q6_K prologue's hoisted header.
    float d1 = d * (float)sc;
    float m1 = dmin * (float)m;

    const unsigned char* qs = base + QS + g * 32 + l;
    const unsigned char* qh = base + 16 + l;

    #pragma unroll
    for (int t = 0; t < MOE_TN; ++t) {
        unsigned int byte = qs[t];
        int code = (int)(sub ? (byte >> 4) : (byte & 0xFu));
        if (HIGH) code |= (int)((qh[t] >> js) & 1u) << 4;
        out[t] = moe_affine_value(d1, code, m1);
    }
}

// IQ4_XS: 256 elements per 136-byte superblock -- the fp16 scale `d`, sixteen
// bits of sub-block scale high bit-pairs, four bytes of their low nibbles,
// then eight 32-element sub-blocks of sixteen index bytes each. An element is
// `d * (ls - 32) * kvalues_iq4nl[index]`, with `ls` the sub-block's 6-bit
// multiplier (`dequantize_row_iq4_xs`, `ggml-quants.c`).
//
// Within a sub-block byte `k` holds elements `k` and `k + 16`, as Q4_0 does,
// so a lane's four consecutive elements are four consecutive bytes through
// one nibble. The sixteen table values ride in two 64-bit constants, a byte
// each: NVRTC compiles a string, and a constant array would be a global.
__device__ __forceinline__ void dequant_tile_iq4_xs(
    const unsigned char* __restrict__ src, long long i0, int wlane, float* out
) {
    // kvalues_iq4nl: -127 -104 -83 -65 -49 -35 -22 -10 | 1 13 25 38 53 69 89 113
    const unsigned long long LO = 0xF6EADDCFBFAD9881ull;
    const unsigned long long HI = 0x7159453526190D01ull;

    long long i = i0 + 4 * wlane;
    const unsigned char* base = src + (i >> 8) * 136;
    int r  = (int)(i & 255);
    int ib = r >> 5;
    int l  = r & 31;

    float d = load_half_le(base);
    unsigned int scales_h = (unsigned int)base[2] | ((unsigned int)base[3] << 8);
    int ls = (int)((base[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu)
           | (int)(((scales_h >> (2 * ib)) & 3u) << 4);
    // `d * (ls - 32)` first, then the table value, as the reference does.
    float dl = d * (float)(ls - 32);

    const unsigned char* qp = base + 8 + ib * 16 + (l & 15);
    int high = l >> 4;

    #pragma unroll
    for (int t = 0; t < MOE_TN; ++t) {
        unsigned int q = qp[t];
        unsigned int idx = high ? (q >> 4) : (q & 0xFu);
        signed char k = (signed char)(((idx & 8u) ? HI : LO) >> (8 * (idx & 7u)));
        out[t] = dl * (float)k;
    }
}

// The community ladder. All six formats, in its own function, called only
// from the `_community` kernels -- so the tuned kernels' `dequant_tile_ct`
// below pays nothing for any of this existing.
//
// It names Q6_K and Q8_0 as well as the three new ones because a *pair* can be
// mixed: `Q4_K_M` gives some layers a Q4_K `ffn_gate_exps` beside a Q6_K
// `ffn_up_exps`, and one kernel reads both. Five arms here cost nothing --
// this function has exactly four call sites, all inside kernels that are the
// slow path by construction -- where the same five arms behind a runtime
// `quant` in the tuned prologue cost 5.05% of a decode step.
//
// The codes are `ExpertQuant::code()`; a mismatch between the two lists reads
// every expert of the swapped formats as the other one, which is finite and
// wrongly scaled rather than a crash.
__device__ __forceinline__ void dequant_tile_community(
    const unsigned char* __restrict__ src, int quant, long long i0, int wlane, float* out
) {
    if      (quant == 0) dequant_tile_q6k(src, i0, wlane, out);
    else if (quant == 1) dequant_tile_q8_0_wide(src, i0, wlane, out);
    else if (quant == 2) dequant_tile_q4_0(src, i0, wlane, out);
    else if (quant == 3) dequant_tile_k_affine<false>(src, i0, wlane, out);
    else if (quant == 4) dequant_tile_k_affine<true>(src, i0, wlane, out);
    else                 dequant_tile_iq4_xs(src, i0, wlane, out);
}

// The GEMM prologue, with the format as a **compile-time** parameter.
//
// A runtime-`quant` form of this `__forceinline__` function, with the format
// in a register, emits every arm it names at every one of its call sites and
// the arms pay for each other -- three added formats cost the two already there
// up to +20 registers and 5.05% of a decode step. With `Q` a template
// parameter each instantiation contains exactly one unpacker and the branch
// is gone before ptxas sees it, so the cost of naming a format is borne only
// by the kernels instantiated at it.
//
// The codes match `ExpertQuant::code()`: a swap reads every expert of both
// formats as the other one -- finite, wrongly scaled weights rather than a
// crash.
template<int Q>
__device__ __forceinline__ void dequant_tile_ct(
    const unsigned char* __restrict__ src, long long i0, int wlane, float* out
) {
    if      (Q == 0) dequant_tile_q6k(src, i0, wlane, out);
    else if (Q == 1) dequant_tile_q8_0_wide(src, i0, wlane, out);
    else if (Q == 2) dequant_tile_q4_0(src, i0, wlane, out);
    else if (Q == 3) dequant_tile_k_affine<false>(src, i0, wlane, out);
    else             dequant_tile_k_affine<true>(src, i0, wlane, out);
}

