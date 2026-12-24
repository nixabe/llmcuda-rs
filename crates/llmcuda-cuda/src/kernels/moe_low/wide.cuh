// -------------------------------------------------------------------------
// Many tokens: an expert at a time, on the fp16 tensor cores.
// -------------------------------------------------------------------------
//
// `moe_kq`'s wide form (`fp16.cuh`): a dispatch block holds up to 64 of one
// expert's (token, expert) pairs; a launch's block stages 32 columns of 128
// weight rows as binary16 beside the same columns of its pairs' activations,
// and contracts them with `mma.m16n8k8`, the next 32 columns in flight. The
// products sum in fp32.
//
// Binary16 loses a weight under 6e-5 to subnormals, and squared activations
// can pass its top, so weights are staged times 64 and `relu(up)^2` is kept
// over 256; the sums are scaled back.

#define ML_M 64
#define ML_WSCALE 64.0f
#if ML_GATED
#define ML_ISCALE 1.0f
#else
#define ML_ISCALE 256.0f
#endif

// Sixteen weights as binary16 times `ML_WSCALE`, in order.
template<int F>
__device__ __forceinline__ void ml_half16(
    const MlUnit& w, int h, const unsigned* __restrict__ cb, uint4& a, uint4& b
) {
    unsigned q[4];
    ml_half_unit<F>(w, h, cb, q);
    const unsigned s2 = kq_pack_f16x2(w.step[h] * ML_WSCALE, w.step[h] * ML_WSCALE);
    if constexpr (F == ML_Q4K) {
        const unsigned m2 = kq_pack_f16x2(-w.low * ML_WSCALE, -w.low * ML_WSCALE);
        kq_dequant4_affine(q[0], s2, m2, a.x, a.y);
        kq_dequant4_affine(q[1], s2, m2, a.z, a.w);
        kq_dequant4_affine(q[2], s2, m2, b.x, b.y);
        kq_dequant4_affine(q[3], s2, m2, b.z, b.w);
    } else {
        kq_dequant4_s8(q[0], s2, a.x, a.y);
        kq_dequant4_s8(q[1], s2, a.z, a.w);
        kq_dequant4_s8(q[2], s2, b.x, b.y);
        kq_dequant4_s8(q[3], s2, b.z, b.w);
    }
}

// One dispatch block's pairs against 128 rows of weights: 64 rows of two
// matrices (PAIR: `wa`'s then `wb`'s, from output row `r0`) or 128 of one.
// `rows[m]` is the row of `act` pair `m` contracts, negative past the last.
//
// 256 threads, two warps along the pairs by four along the rows. Warp `w`
// leaves in `acc[mt][nt]` its 16 pairs `mt` against its 8 rows `nt`; of a
// PAIR, `nt` 0 and 1 are `wa`'s and 2 and 3 the same rows of `wb`.
template<int FA, int FB, bool PAIR, int OUT, int KD>
__device__ __forceinline__ void ml_contract_wide(
    const unsigned char* __restrict__ wa, const unsigned char* __restrict__ wb,
    int e, int r0, const unsigned short* __restrict__ act, const int* rows,
    const unsigned* __restrict__ cb, unsigned short (*As)[ML_M * 32], unsigned short (*Ws)[128 * 32],
    float acc[2][4][4]
) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    // Staging: sixteen bytes of activations, sixteen weights.
    const int arow = rows[tid >> 2];
    const int ach = tid & 3;
    const unsigned short* xa = act + (long long)arow * KD + ach * 8;
    const int ast = kq_sw(tid >> 2, ach);
    const int wrow = tid >> 1, wh = tid & 1;
    const bool second = PAIR && tid >= 128;
    const int n = r0 + (PAIR ? wrow & 63 : wrow);
    const bool live = n < OUT;
    const MlRow row = second ? ml_row<FB, OUT, KD>(wb, e, n) : ml_row<FA, OUT, KD>(wa, e, n);
    const int wst = kq_sw(wrow, wh * 2), wst1 = kq_sw(wrow, wh * 2 + 1);

    uint4 ra = make_uint4(0, 0, 0, 0);
    MlUnit rw;
    auto load = [&](int kt) {
        if (arow >= 0) ra = kq_ldg16(xa + kt * 32);
        if (live) rw = second ? ml_load<FB>(row, kt) : ml_load<FA>(row, kt);
    };
    auto store = [&](int s) {
        *(uint4*)(&As[s][ast]) = ra;
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (live) {
            if (second) ml_half16<FB>(rw, wh, cb, a, b);
            else ml_half16<FA>(rw, wh, cb, a, b);
        }
        *(uint4*)(&Ws[s][wst]) = a;
        *(uint4*)(&Ws[s][wst1]) = b;
    };

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

    const int wm = (warp >> 2) * 32;
    const int wn = (warp & 3) * (PAIR ? 16 : 32);
    constexpr int NEXT = PAIR ? 64 : 16;
    // Pairs fill a dispatch block from its first slot, so a warp's second
    // sixteen may all be padding, or both.
    const bool full[2] = {rows[wm] >= 0, rows[wm + 16] >= 0};
    const int lj = lane >> 3, lr = lane & 7, sw = (lr >> 1) & 3;
    const unsigned a_lane = (unsigned)((wm + (lj & 1) * 8 + lr) * 32) * 2;
    const unsigned b_lane = (unsigned)((wn + (lj >> 1) * 8 + lr) * 32) * 2;
    unsigned a_off[2], b_off[2];
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        a_off[kh] = (unsigned)(((kh * 2 + (lj >> 1)) ^ sw) << 4);
        b_off[kh] = (unsigned)(((kh * 2 + (lj & 1)) ^ sw) << 4);
    }

    load(0);
    store(0);
    __syncthreads();
    constexpr int UNITS = KD / 32;
    for (int kt = 0; kt < UNITS; ++kt) {
        const int s = kt & 1;
        const bool next = kt + 1 < UNITS;
        if (next) load(kt + 1);
        if (full[0]) {
            const unsigned a_base = kq_smem_addr(&As[s][0]) + a_lane;
            const unsigned b_base = kq_smem_addr(&Ws[s][0]) + b_lane;
            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                unsigned b[2][4];
                #pragma unroll
                for (int np = 0; np < 2; ++np)
                    kq_ldsm_x4(b_base + np * NEXT * 64 + b_off[kh], b[np][0], b[np][1], b[np][2], b[np][3]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    if (!full[mt]) continue;
                    unsigned a[4];
                    kq_ldsm_x4(a_base + mt * 16 * 64 + a_off[kh], a[0], a[1], a[2], a[3]);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        kq_mma_f16(acc[mt][nt], a[0], a[1], b[nt >> 1][(nt & 1) * 2]);
                        kq_mma_f16(acc[mt][nt], a[2], a[3], b[nt >> 1][(nt & 1) * 2 + 1]);
                    }
                }
            }
        }
        if (next) store(s ^ 1);
        __syncthreads();
    }
}

// Gate, up and the activation of one dispatch block's pairs, a binary16 row
// of `ih` a pair.
//
// grid: (ML_FF / (ML_GATED ? 64 : 128), dispatch blocks), 256 threads.
template<int FG, int FU>
__device__ __forceinline__ void ml_ffn_wide_impl(
    const unsigned char* __restrict__ gate, const unsigned char* __restrict__ up,
    const unsigned short* __restrict__ xh, const int* __restrict__ sorted,
    const int* __restrict__ expert_of, const unsigned* __restrict__ cb,
    unsigned short* __restrict__ ih
) {
    __shared__ __align__(16) unsigned short As[2][ML_M * 32];
    __shared__ __align__(16) unsigned short Ws[2][128 * 32];
    __shared__ int rows[ML_M], pairs[ML_M];
    const int blk = blockIdx.y, e = expert_of[blk];
    if (e < 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int ROWS = ML_GATED ? 64 : 128;
    const int r0 = blockIdx.x * ROWS;
    if (tid < ML_M) {
        const int p = sorted[(long long)blk * ML_M + tid];
        pairs[tid] = p;
        rows[tid] = p >= 0 ? p / ML_TOPK : -1;
    }
    __syncthreads();
    float acc[2][4][4];
#if ML_GATED
    ml_contract_wide<FG, FU, true, ML_FF, ML_K>(gate, up, e, r0, xh, rows, cb, As, Ws, acc);
#else
    ml_contract_wide<FU, FU, false, ML_FF, ML_K>(up, up, e, r0, xh, rows, cb, As, Ws, acc);
#endif
    constexpr int NT = ML_GATED ? 2 : 4;
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int p = pairs[(warp >> 2) * 32 + mt * 16 + g + half * 8];
            if (p < 0) continue;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int n = r0 + (warp & 3) * (ROWS / 4) + nt * 8 + t2;
                if (n >= ML_FF) continue;
                float v[2];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float a = acc[mt][nt][half * 2 + i] * (1.0f / ML_WSCALE);
                    const float b = ML_GATED ? acc[mt][nt + (ML_GATED ? 2 : 0)][half * 2 + i] * (1.0f / ML_WSCALE) : a;
                    v[i] = fminf(ml_activate(a, b) * (1.0f / ML_ISCALE), 65504.0f);
                }
                *(unsigned*)(ih + (long long)p * ML_FF + n) = kq_pack_f16x2(v[0], v[1]);
            }
        }
}

// The down projection of one dispatch block's pairs, each weighted into its
// row of `partial`.
//
// grid: (ML_OUT / 128, dispatch blocks), 256 threads.
template<int F>
__device__ __forceinline__ void ml_down_wide_impl(
    const unsigned char* __restrict__ down, const unsigned short* __restrict__ ih,
    const float* __restrict__ weights, int pair0, const int* __restrict__ sorted,
    const int* __restrict__ expert_of, const unsigned* __restrict__ cb,
    float* __restrict__ partial
) {
    __shared__ __align__(16) unsigned short As[2][ML_M * 32];
    __shared__ __align__(16) unsigned short Ws[2][128 * 32];
    __shared__ int pairs[ML_M];
    const int blk = blockIdx.y, e = expert_of[blk];
    if (e < 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r0 = blockIdx.x * 128;
    if (tid < ML_M) pairs[tid] = sorted[(long long)blk * ML_M + tid];
    __syncthreads();
    float acc[2][4][4];
    ml_contract_wide<F, F, false, ML_OUT, ML_FF>(down, down, e, r0, ih, pairs, cb, As, Ws, acc);
    const int g = lane >> 2, t2 = (lane & 3) * 2;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int p = pairs[(warp >> 2) * 32 + mt * 16 + g + half * 8];
            if (p < 0) continue;
            const float wt = weights[pair0 + p] * (ML_ISCALE / ML_WSCALE);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n = r0 + (warp & 3) * 32 + nt * 8 + t2;
                *(float2*)(partial + (long long)p * ML_OUT + n) =
                    make_float2(wt * acc[mt][nt][half * 2], wt * acc[mt][nt][half * 2 + 1]);
            }
        }
}

extern "C" {

// The layer's input from row `row0` as binary16. grid: (rows, ML_K / 256),
// 64 threads of four elements.
__global__ void ml_to_half(
    const float* __restrict__ x, int row0, unsigned short* __restrict__ xh
) {
    const int c = blockIdx.y * 64 + threadIdx.x;
    const float4 v = ((const float4*)(x + (long long)(row0 + blockIdx.x) * ML_K))[c];
    ((uint2*)(xh + (long long)blockIdx.x * ML_K))[c] =
        make_uint2(kq_pack_f16x2(v.x, v.y), kq_pack_f16x2(v.z, v.w));
}

// The pairs `pair0 ..` of `ids`, grouped by expert into blocks of `ML_M`:
// `expert_of[b]` the expert of block `b` and `sorted[b][..]` its pairs
// counted from `pair0`, -1 behind the last. Blocks past the last live one
// are -1. A negative id is a pair without an expert.
//
// Which slot of its expert's blocks a pair takes is a race. Nothing
// computed for a pair depends on its slot.
//
// grid: one block of 1024 threads.
__global__ void ml_dispatch(
    const int* __restrict__ ids, int pair0, int pairs, int capacity,
    int* __restrict__ sorted, int* __restrict__ expert_of
) {
    __shared__ int count[ML_EXPERTS], upto[ML_EXPERTS], taken[ML_EXPERTS];
    const int tid = threadIdx.x;
    if (tid < ML_EXPERTS) { count[tid] = 0; taken[tid] = 0; }
    __syncthreads();
    for (int p = tid; p < pairs; p += 1024) {
        const int e = ids[pair0 + p];
        if (e >= 0) atomicAdd(&count[e], 1);
    }
    __syncthreads();
    const int own = tid < ML_EXPERTS ? (count[tid] + ML_M - 1) / ML_M : 0;
    // Running totals of blocks, doubling the reach a round.
    int sum = own;
    if (tid < ML_EXPERTS) upto[tid] = sum;
    __syncthreads();
    for (int off = 1; off < ML_EXPERTS; off <<= 1) {
        if (tid < ML_EXPERTS && tid >= off) sum += upto[tid - off];
        __syncthreads();
        if (tid < ML_EXPERTS) upto[tid] = sum;
        __syncthreads();
    }
    if (tid < ML_EXPERTS) {
        for (int b = sum - own; b < sum; ++b) expert_of[b] = tid;
        for (int s = count[tid]; s < own * ML_M; ++s)
            sorted[(long long)(sum - own) * ML_M + s] = -1;
    }
    for (int b = upto[ML_EXPERTS - 1] + tid; b < capacity; b += 1024) expert_of[b] = -1;
    for (int p = tid; p < pairs; p += 1024) {
        const int e = ids[pair0 + p];
        if (e < 0) continue;
        const int first = e == 0 ? 0 : upto[e - 1];
        sorted[(long long)first * ML_M + atomicAdd(&taken[e], 1)] = p;
    }
}

// A token's experts summed, in the order the router gave them.
//
// grid: (tokens, ML_OUT / 256), 256 threads.
__global__ void ml_sum(
    const float* __restrict__ partial, const int* __restrict__ ids, int row0,
    float* __restrict__ out
) {
    const int t = blockIdx.x, n = blockIdx.y * 256 + threadIdx.x;
    float v = 0.0f;
    for (int k = 0; k < ML_TOPK; ++k)
        if (ids[(row0 + t) * ML_TOPK + k] >= 0)
            v += partial[((long long)t * ML_TOPK + k) * ML_OUT + n];
    out[(long long)(row0 + t) * ML_OUT + n] = v;
}

}  // extern "C"

#define ML_FFN_WIDE(NAME, FG, FU) \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME( \
        const unsigned char* __restrict__ gate, const unsigned char* __restrict__ up, \
        const unsigned short* __restrict__ xh, const int* __restrict__ sorted, \
        const int* __restrict__ expert_of, const unsigned* __restrict__ cb, \
        unsigned short* __restrict__ ih \
    ) { ml_ffn_wide_impl<FG, FU>(gate, up, xh, sorted, expert_of, cb, ih); }

#define ML_DOWN_WIDE(NAME, F) \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME( \
        const unsigned char* __restrict__ down, const unsigned short* __restrict__ ih, \
        const float* __restrict__ weights, int pair0, const int* __restrict__ sorted, \
        const int* __restrict__ expert_of, const unsigned* __restrict__ cb, \
        float* __restrict__ partial \
    ) { ml_down_wide_impl<F>(down, ih, weights, pair0, sorted, expert_of, cb, partial); }
