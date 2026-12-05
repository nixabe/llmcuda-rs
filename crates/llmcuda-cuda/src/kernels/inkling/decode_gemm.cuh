extern "C" {

__device__ __forceinline__ void dg_mma(float* d, unsigned a0, unsigned a1, unsigned b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Two int8 (the low half of `q`) to one fp16 pair times one fp16 scale (both
// halves of `s2`): each byte is biased to unsigned and spliced under 0x64,
// which is 1024 + (q + 128) exactly; subtracting 1152 leaves q, and the
// multiply is the one rounding. As hg_dequant4 in the fp16 GEMM.
__device__ __forceinline__ unsigned dg_q8x2(unsigned q, unsigned s2) {
    unsigned v;
    q ^= 0x8080u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(q), "r"(0x64646464u), "r"(0x5150u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(v) : "r"(s2));
    return v;
}

// Two bf16 weights to one fp16 pair, each times `scale` (a power of two).
__device__ __forceinline__ unsigned dg_bf16x2(unsigned v, float scale) {
    float lo = __uint_as_float(v << 16) * scale, hi = __uint_as_float(v & 0xffff0000u) * scale;
    unsigned short l, h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l) : "f"(lo));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(hi));
    return (unsigned)l | ((unsigned)h << 16);
}

// An unsigned E4M3 sub-block scale, halved, as fp16 bits in both halves.
__device__ __forceinline__ unsigned dg_ue4m3x2(unsigned b) {
    const unsigned e = (b >> 3) & 15u, man = b & 7u;
    unsigned short sub;
    const float f = (float)man * 0.0009765625f;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sub) : "f"(f));
    unsigned v = e ? (((e + 7u) << 10) | (man << 7)) : (unsigned)sub;
    v = (b == 0u || b == 0x7Fu) ? 0u : v;
    return v | (v << 16);
}

__device__ __forceinline__ unsigned dg_prmt(unsigned a, unsigned b, unsigned c) {
    unsigned v;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c));
    return v;
}

// Four NVFP4 bytes (eight E2M1 nibbles, sign in bit 3) to four fp16 pairs,
// each times the sub-block scale `sc`; pair i is byte i, low nibble in the
// low half. No table in memory: the launch is bound by its load pipeline,
// and a shared-memory table cost a load a byte (bench_inkling_dg: 272 to
// 362 GB/s of gate/up weights without it), where the arithmetic is free.
//
// prmt.b32 is an eight-entry byte table in two registers, indexed by the
// low three bits of each control nibble; a control nibble with its top bit
// set yields the *sign* of the selected byte replicated instead. Every
// entry here is under 0x80, so that is zero. One permute over the nibbles
// as stored therefore gives 64 + 2|v| for the positive elements and zero
// for the negative ones; a second over the nibbles with their sign bits
// flipped gives 64 - 2|v| for the negative ones and zero for the rest. The
// OR is 64 + 2v, an unsigned byte, and from there it is dg_q8x2's splice:
// under 0x64 the byte reads 1024 + 64 + 2v exactly, less 1088 is 2v, and
// the multiply by the (halved) scale is exact too, the product of a
// two-bit and a four-bit significand.
__device__ __forceinline__ void dg_nv4(unsigned* h, unsigned d, unsigned sc) {
    const unsigned dn = d ^ 0x88888888u;
    const unsigned u0 = dg_prmt(0x43424140u, 0x4C484644u, d & 0xFFFFu) |
                        dg_prmt(0x3D3E3F40u, 0x34383A3Cu, dn & 0xFFFFu);
    const unsigned u1 = dg_prmt(0x43424140u, 0x4C484644u, d >> 16) |
                        dg_prmt(0x3D3E3F40u, 0x34383A3Cu, dn >> 16);
    h[0] = dg_prmt(u0, 0x64646464u, 0x5150u);
    h[1] = dg_prmt(u0, 0x64646464u, 0x5352u);
    h[2] = dg_prmt(u1, 0x64646464u, 0x5150u);
    h[3] = dg_prmt(u1, 0x64646464u, 0x5352u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(h[i]) : "r"(0x64406440u));
        asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(h[i]) : "r"(sc));
    }
}

// Four sign bits to four byte masks, and four magnitudes negated under
// them; one byte of Q2_0 to four int8. As hg_signs4, hg_neg4 and hg_q2x4 in
// the fp16 GEMM.
__device__ __forceinline__ unsigned dg_signs4(unsigned s) {
    return (((s & 15u) * 0x00204081u) & 0x01010101u) * 0xFFu;
}
__device__ __forceinline__ unsigned dg_neg4(unsigned g, unsigned m) {
    return (g ^ m) + (m & 0x01010101u);
}
__device__ __forceinline__ unsigned dg_q2x4(unsigned b) {
    unsigned x = b & 0xFFu;
    x = (x | (x << 12)) & 0x000F000Fu;
    x = (x | (x << 6)) & 0x03030303u;
    return ((x | 0x80808080u) - 0x01010101u) ^ 0x80808080u;
}

// Sixteen int8 to eight fp16 pairs times one fp16 scale.
__device__ __forceinline__ void dg_q8x16(unsigned* h, uint4 q, unsigned sc) {
    sc |= sc << 16;
    h[0] = dg_q8x2(q.x, sc);
    h[1] = dg_q8x2(q.x >> 16, sc);
    h[2] = dg_q8x2(q.y, sc);
    h[3] = dg_q8x2(q.y >> 16, sc);
    h[4] = dg_q8x2(q.z, sc);
    h[5] = dg_q8x2(q.z >> 16, sc);
    h[6] = dg_q8x2(q.w, sc);
    h[7] = dg_q8x2(q.w >> 16, sc);
}

__device__ __forceinline__ float dg_situ(float gate, float up, float beta, float lb) {
    const float act = beta * tanhf(gate / beta) / (1.0f + expf(-gate));
    return act * (lb > 0.0f ? lb * tanhf(up / lb) : up);
}

}  // extern "C"

// A weight-only GEMM for at most eight token columns, the decode shape:
// out[col][row] = alpha * sum_k half(x[col][k]) * half(w[row][k]), fp32
// accumulate.
//
// No shared-memory staging. A block owns sixteen weight rows; each of its
// warps (blockDim.x / 32 of them, at most eight) contracts an equal share
// of K for them with one m16n8k8 fragment
// set, and the partial sums are added in warp order at the end. A lane
// builds its two A registers (rows g and g + 8, k pair t) straight from the
// stored weights and reads its B register (token g, k pair t) straight from
// the binary16 activations: per k8 step, one activation load, two weight
// loads and one MMA for 128 weights against all eight columns.
//
// Eight warps a tile rather than one because a warp walking its rows' whole
// K is bound by the latency of its own loads, and a 8,608-row launch then
// keeps under eight warps on an SM: measured 242 GB/s of weights for that
// pack with one warp a tile (bench_inkling_dg).
//
// FMT 0: split Q8_0 (`w` int8 [rows][K], `ws` fp16 [rows][K/32]).
// FMT 1: bf16 [rows][K], staged at `wscale`.
// FMT 2: NVFP4, tile-major (nv4_tile_major; whole tiles, so every row of
//   a block exists). A byte holds elements b and b + 8 of its
//   sub-block, so the contraction walks k in *byte order*: the activations
//   must be laid out the same way (pair p of a sub-block holds elements p
//   and p + 8), which the kernels that write them do when asked. dg_nv4
//   turns four bytes into four fp16 pairs in registers.
// FMT 3: IQ2_S, tile-major (iq2s_tile_major), `ws` the codebook. A lane's
//   sixteen elements of a row are two codebook entries, signed, times the
//   sub-block's fp16 step: the Q8_0 arithmetic from there, in natural k
//   order.
// FMT 4: Q2_0, tile-major (q2_0_tile_major): four code bytes a lane and
//   row, spread to int8, times the block's fp16 scale.
//
// MODE 0, dense: columns are rows 0..ntok of the activation plane that
//   weight rows [0, b1), [b1, b2), [b2, ..) read (planes 0, 1, 2, `K`
//   apart per row, `plane` elements apart per plane). Output stride `ldo`.
// MODE 1, gate/up: one (token, expert) pair a block row. The warp's rows g
//   are gate rows and g + 8 the matching up rows; the epilogue is SiTU and
//   the result is binary16, in byte order when `nv_out`.
// MODE 2, down: one pair a block row; the result is scaled by the pair's
//   router weight and written fp32.
template <int FMT, int MODE>
__device__ __forceinline__ void dg_gemm(
    const unsigned char* __restrict__ w, const unsigned short* __restrict__ ws,
    const unsigned short* __restrict__ x, void* __restrict__ out,
    const int* __restrict__ ids, const float* __restrict__ escale,
    const float* __restrict__ pair_w,
    int rows, int K, int ntok, int ldo, long long plane, int b1, int b2,
    long long wstride, long long wsstride, int topk, int nv_out,
    float alpha, float wscale, float beta, float lb
) {
    __shared__ float part[8][32][4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const unsigned short* xcol = nullptr;
    int row_a, row_b;
    if (MODE == 0) {
        const int r0 = blockIdx.x * 16;
        row_a = r0 + g;
        row_b = r0 + 8 + g;
        const int p = (r0 >= b1) + (r0 >= b2);
        if (g < ntok) xcol = x + p * plane + (long long)g * K;
    } else {
        const int pair = blockIdx.y;
        const int e = ids[pair];
        w += (long long)e * wstride;
        if (FMT == 0) ws += (long long)e * wsstride;
        if (escale) alpha *= escale[e];
        if (g == 0) xcol = x + (long long)(pair / topk) * K;
        if (MODE == 1) {
            const int i0 = blockIdx.x * 8;
            row_a = i0 + g;
            row_b = rows / 2 + i0 + g;
        } else {
            const int r0 = blockIdx.x * 16;
            row_a = r0 + g;
            row_b = r0 + 8 + g;
        }
    }
    const bool ok_a = row_a < rows, ok_b = row_b < rows;
    const int kblocks = K >> 5;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // A warp's share of K, in 64-element chunks. The contraction is taken
    // in a permuted k order: within a chunk, lane quarter t owns elements
    // [16t, 16t + 16), and MMA step s contracts its pair 2s, 2s + 1. Weights
    // and activations are permuted alike, so the sum is the same set of
    // products, and a lane's whole chunk is one or two wide loads a row
    // instead of eight narrow ones. Loading a pair at a time put sixteen
    // cache lines through the load pipeline every step and held the launch
    // near 250 GB/s of weights; staging the wide loads through shared
    // memory to keep the natural order was slower still (bench_inkling_dg).
    const int chunks = K >> 6;
    const int nw = blockDim.x >> 5;
    const int share = (chunks + nw - 1) / nw;
    const int ch0 = warp * share, ch1 = min(ch0 + share, chunks);
    for (int ch = ch0; ch < ch1; ++ch) {
        unsigned a[2][8];
        if (FMT == 2) {
            // Tile-major (nv4_tile_major): this lane's sub-block t of rows
            // g and its partner is one record, and its two scale bytes
            // another, both in the tile's 576 bytes for this chunk.
            const unsigned char* tb = w + ((long long)blockIdx.x * chunks + ch) * 576;
            const uint4 tv = *(const uint4*)(tb + lane * 16);
            const unsigned ts = *(const unsigned short*)(tb + 512 + lane * 2);
            const unsigned sa = dg_ue4m3x2(ts & 0xFFu), sb = dg_ue4m3x2(ts >> 8);
            dg_nv4(a[0], tv.x, sa);
            dg_nv4(a[0] + 4, tv.y, sa);
            dg_nv4(a[1], tv.z, sb);
            dg_nv4(a[1] + 4, tv.w, sb);
        } else {
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const int row = hb ? row_b : row_a;
            const bool ok = hb ? ok_b : ok_a;
            unsigned* h = a[hb];
#pragma unroll
            for (int i = 0; i < 8; ++i) h[i] = 0u;
            if (FMT == 3) {
                // Whole tiles, so both rows exist.
                const unsigned char* sp =
                    w + ((long long)blockIdx.x * (K >> 8) + (ch >> 2)) * 1312;
                const int cin = ch & 3;
                const unsigned v = *(const unsigned*)(sp + cin * 256 + lane * 8 + hb * 4);
                const unsigned meta = sp[1024 + cin * 64 + lane * 2 + hb];
                const unsigned short d = *(const unsigned short*)(sp + 1280 + (g * 2 + hb) * 2);
                const unsigned long long* grid = (const unsigned long long*)ws;
                const unsigned long long g0 = grid[(v & 0xFFu) | ((meta & 0x30u) << 4)];
                const unsigned long long g1 = grid[((v >> 8) & 0xFFu) | ((meta & 0xC0u) << 2)];
                uint4 q;
                q.x = dg_neg4((unsigned)g0, dg_signs4(v >> 16));
                q.y = dg_neg4((unsigned)(g0 >> 32), dg_signs4(v >> 20));
                q.z = dg_neg4((unsigned)g1, dg_signs4(v >> 24));
                q.w = dg_neg4((unsigned)(g1 >> 32), dg_signs4(v >> 28));
                float df;
                asm("cvt.f32.f16 %0, %1;" : "=f"(df) : "h"(d));
                const float step = df * (float)(2u * (meta & 15u) + 1u) * 0.125f;
                unsigned short sh;
                asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh) : "f"(step));
                dg_q8x16(h, q, sh);
            } else if (FMT == 4) {
                const unsigned char* tb = w + ((long long)blockIdx.x * chunks + ch) * 288;
                const unsigned v = *(const unsigned*)(tb + lane * 8 + hb * 4);
                uint4 q;
                q.x = dg_q2x4(v);
                q.y = dg_q2x4(v >> 8);
                q.z = dg_q2x4(v >> 16);
                q.w = dg_q2x4(v >> 24);
                dg_q8x16(h, q, *(const unsigned short*)(tb + 256 + (g * 2 + hb) * 2));
            } else if (ok) {
                if (FMT == 0) {
                    const uint4 q = *(const uint4*)(w + (long long)row * K + ch * 64 + t * 16);
                    dg_q8x16(h, q, ws[(long long)row * kblocks + ch * 2 + (t >> 1)]);
                } else {
                    const uint4* p = (const uint4*)(w + ((long long)row * K + ch * 64 + t * 16) * 2);
                    const uint4 v0 = p[0], v1 = p[1];
                    h[0] = dg_bf16x2(v0.x, wscale);
                    h[1] = dg_bf16x2(v0.y, wscale);
                    h[2] = dg_bf16x2(v0.z, wscale);
                    h[3] = dg_bf16x2(v0.w, wscale);
                    h[4] = dg_bf16x2(v1.x, wscale);
                    h[5] = dg_bf16x2(v1.y, wscale);
                    h[6] = dg_bf16x2(v1.z, wscale);
                    h[7] = dg_bf16x2(v1.w, wscale);
                }
            }
        }
        }
        uint4 x0 = make_uint4(0, 0, 0, 0), x1 = x0;
        if (xcol) {
            const uint4* xp = (const uint4*)(xcol + ch * 64 + t * 16);
            x0 = xp[0];
            x1 = xp[1];
        }
        dg_mma(c, a[0][0], a[1][0], x0.x);
        dg_mma(c, a[0][1], a[1][1], x0.y);
        dg_mma(c, a[0][2], a[1][2], x0.z);
        dg_mma(c, a[0][3], a[1][3], x0.w);
        dg_mma(c, a[0][4], a[1][4], x1.x);
        dg_mma(c, a[0][5], a[1][5], x1.y);
        dg_mma(c, a[0][6], a[1][6], x1.z);
        dg_mma(c, a[0][7], a[1][7], x1.w);
    }

    // Partials, summed by the first warp in warp order.
#pragma unroll
    for (int i = 0; i < 4; ++i) part[warp][lane][i] = c[i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int wv = 1; wv < 8; ++wv)
        if (wv < nw) {
#pragma unroll
            for (int i = 0; i < 4; ++i) c[i] += part[wv][lane][i];
        }

    // c[0], c[1]: row_a at token columns 2t, 2t + 1; c[2], c[3]: row_b.
    if (MODE == 0) {
        float* o = (float*)out;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = 2 * t + j;
            if (col >= ntok) continue;
            if (ok_a) o[(long long)col * ldo + row_a] = c[j] * alpha;
            if (ok_b) o[(long long)col * ldo + row_b] = c[2 + j] * alpha;
        }
    } else if (t == 0) {
        const int pair = blockIdx.y;
        if (MODE == 1) {
            if (ok_b) {
                const int half_rows = rows / 2;
                const float v = dg_situ(c[0] * alpha, c[2] * alpha, beta, lb);
                unsigned short h;
                asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
                // Byte order: element e of a 16-element sub-block sits at
                // pair (e & 7), half (e >> 3).
                const int e16 = row_a & 15;
                const int at = nv_out ? (row_a & ~15) + ((e16 & 7) << 1) + (e16 >> 3) : row_a;
                ((unsigned short*)out)[(long long)pair * half_rows + at] = h;
            }
        } else {
            float* o = (float*)out + (long long)pair * rows;
            const float s = alpha * pair_w[pair];
            if (ok_a) o[row_a] = c[0] * s;
            if (ok_b) o[row_b] = c[2] * s;
        }
    }
}

#define DG_ENTRY(NAME, FMT, MODE)                                                        \
    extern "C" __global__ void __launch_bounds__(256) NAME(                               \
        const unsigned char* __restrict__ w, const unsigned short* __restrict__ ws,      \
        const unsigned short* __restrict__ x, void* __restrict__ out,                    \
        const int* __restrict__ ids, const float* __restrict__ escale,                   \
        const float* __restrict__ pair_w, int rows, int K, int ntok, int ldo,            \
        long long plane, int b1, int b2, long long wstride, long long wsstride,          \
        int topk, int nv_out, float alpha, float wscale, float beta, float lb) {         \
        dg_gemm<FMT, MODE>(w, ws, x, out, ids, escale, pair_w, rows, K, ntok, ldo,       \
                           plane, b1, b2, wstride, wsstride, topk, nv_out, alpha,        \
                           wscale, beta, lb);                                            \
    }

DG_ENTRY(dg_q8_dense, 0, 0)
DG_ENTRY(dg_bf16_dense, 1, 0)
DG_ENTRY(dg_q8_gate_up, 0, 1)
DG_ENTRY(dg_bf16_gate_up, 1, 1)
DG_ENTRY(dg_nv_gate_up, 2, 1)
DG_ENTRY(dg_q8_down, 0, 2)
DG_ENTRY(dg_bf16_down, 1, 2)
DG_ENTRY(dg_nv_down, 2, 2)
DG_ENTRY(dg_iq2s_gate_up, 3, 1)
DG_ENTRY(dg_q2_gate_up, 4, 1)
DG_ENTRY(dg_iq2s_down, 3, 2)
DG_ENTRY(dg_q2_down, 4, 2)
