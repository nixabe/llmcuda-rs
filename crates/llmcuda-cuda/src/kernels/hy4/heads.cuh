// A matrix a head: `k_b` on the way into the latent, `v_b` on the way out.
//
// `[T][H][K] -> [T][H][M]`, head h of every row through its own `[M][K]` of
// Q8_0, split: the codes contiguous, one binary16 scale a 32-element block.
//
// A block is one head and NT consecutive pass rows. Their inputs are staged
// in shared memory as binary16 and stay; each warp walks bands of sixteen
// output rows, reading a band's weights once for all NT. A lane quarter t
// owns elements [16t, 16t + 16) of every 64 on both operands, so a weight
// row's share is one 16-byte load.
//
// The input is fp32 at a stride of SX a head, or binary16 packed; the output
// binary16 or fp32, packed.
//
// grid: (ceil(rows / NT), H, parts), so that the blocks beside each other
// read one head's weights. block: 256 threads.
#define HY_HEADS_WARPS 8
// Halves of padding a staged row: its lanes' 16-byte loads then fall on
// eight different bank groups.
#define HY_HEADS_PAD 8

template <int K, int M, int NT, int SX, bool X_HALF, bool OUT_HALF>
__device__ __forceinline__ void hy4_heads(
    const signed char* __restrict__ quants, const unsigned short* __restrict__ scales,
    const void* __restrict__ x, void* __restrict__ out, int heads, int rows,
    unsigned short* __restrict__ stage
) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int h = blockIdx.y, first = blockIdx.x * NT;
    const int stride = K + HY_HEADS_PAD;

    // Four elements a step, so the fp32 loads are 16 bytes.
    for (int i = tid; i < NT * (K / 4); i += HY_HEADS_WARPS * 32) {
        const int n = i / (K / 4), e = (i - n * (K / 4)) * 4;
        uint2 v = make_uint2(0u, 0u);
        if (first + n < rows) {
            const long long at = ((long long)(first + n) * heads + h) * SX + e;
            if (X_HALF) {
                v = *(const uint2*)((const unsigned short*)x + at);
            } else {
                const float4 f = *(const float4*)((const float*)x + at);
                v = make_uint2(hy_pack(f.x, f.y), hy_pack(f.z, f.w));
            }
        }
        *(uint2*)(stage + n * stride + e) = v;
    }
    __syncthreads();

    const int bands = M / 16 / gridDim.z;
    const signed char* wq = quants + (long long)h * M * K;
    const unsigned short* ws = scales + (long long)h * M * (K / 32);
    for (int b = warp; b < bands; b += HY_HEADS_WARPS) {
        const int m0 = (blockIdx.z * bands + b) * 16;
        const int ra = m0 + g, rb = m0 + 8 + g;
        float d[NT / 8][4];
#pragma unroll
        for (int n = 0; n < NT / 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) d[n][i] = 0.0f;
        for (int c = 0; c < K / 64; ++c) {
            const int e = c * 64 + 16 * t;
            const uint4 qa = *(const uint4*)(wq + ra * K + e);
            const uint4 qb = *(const uint4*)(wq + rb * K + e);
            unsigned sa = ws[ra * (K / 32) + (e >> 5)], sb = ws[rb * (K / 32) + (e >> 5)];
            sa |= sa << 16;
            sb |= sb << 16;
            unsigned a0[8], a1[8];
            hy_q8x4(qa.x, sa, a0[0], a0[1]);
            hy_q8x4(qa.y, sa, a0[2], a0[3]);
            hy_q8x4(qa.z, sa, a0[4], a0[5]);
            hy_q8x4(qa.w, sa, a0[6], a0[7]);
            hy_q8x4(qb.x, sb, a1[0], a1[1]);
            hy_q8x4(qb.y, sb, a1[2], a1[3]);
            hy_q8x4(qb.z, sb, a1[4], a1[5]);
            hy_q8x4(qb.w, sb, a1[6], a1[7]);
#pragma unroll
            for (int n = 0; n < NT / 8; ++n) {
                const uint4* xp = (const uint4*)(stage + (n * 8 + g) * stride + e);
                const uint4 u = xp[0], v = xp[1];
                const unsigned bw[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
                for (int s = 0; s < 8; ++s) hy_mma(d[n], a0[s], a1[s], bw[s]);
            }
        }
#pragma unroll
        for (int n = 0; n < NT / 8; ++n) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = first + n * 8 + 2 * t + i;
                if (row >= rows) continue;
                const long long at = ((long long)row * heads + h) * M;
                if (OUT_HALF) {
                    ((unsigned short*)out)[at + ra] = hy_f2h(d[n][i]);
                    ((unsigned short*)out)[at + rb] = hy_f2h(d[n][2 + i]);
                } else {
                    ((float*)out)[at + ra] = d[n][i];
                    ((float*)out)[at + rb] = d[n][2 + i];
                }
            }
        }
    }
}

// Two widths each: a wide pass's, as many rows as the staging leaves room
// for, and eight.
#define HY_HEADS_ENTRY(name, K, M, NT, SX, XH, OH)                                          \
    extern "C" __global__ void __launch_bounds__(HY_HEADS_WARPS * 32) name(                 \
        const signed char* quants, const unsigned short* scales, const void* x, void* out,  \
        int heads, int rows                                                                 \
    ) {                                                                                     \
        __shared__ uint4 stage[NT * (K + HY_HEADS_PAD) / 8];                                \
        hy4_heads<K, M, NT, SX, XH, OH>(quants, scales, x, out, heads, rows,                \
                                        (unsigned short*)stage);                            \
    }

HY_HEADS_ENTRY(hy4_absorb_n64, HY_NOPE, HY_LATENT, 64, HY_QUERY, false, true)
HY_HEADS_ENTRY(hy4_absorb_n8, HY_NOPE, HY_LATENT, 8, HY_QUERY, false, true)
HY_HEADS_ENTRY(hy4_expand_n32, HY_LATENT, HY_VALUE, 32, HY_LATENT, true, false)
HY_HEADS_ENTRY(hy4_expand_n8, HY_LATENT, HY_VALUE, 8, HY_LATENT, true, false)
