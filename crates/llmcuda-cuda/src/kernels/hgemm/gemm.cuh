// out[m][n] (+)= alpha * sum_k x[m][k] * w[n][k]; see the module
// documentation. FMT 0 is the split Q8_0 layout (`w` int8 [N][K], `ws` fp16
// [N][K/32]); FMT 1 is bf16 [N][K], converted as `w * wscale`; FMT 2 is NVFP4
// as ggml stores it, rows of K/64 36-byte blocks (K a multiple of 64), with
// any per-matrix scale left to `alpha`. FMT 3 is IQ2_S and FMT 4 Q2_0, both
// tile-major (`iq2s_tile_major`, `q2_0_tile_major`): each becomes sixteen
// int8 and one fp16 scale a thread and is staged as Q8_0 is. For IQ2_S `ws`
// is the codebook, 1,024 entries of eight magnitude bytes. FMT 5 is raw GGUF
// Q6_K (210 B / 256), FMT 6 is raw GGUF Q5_K (176 B / 256), FMT 7 is raw GGUF
// Q4_K (144 B / 256), each K a multiple of 256; FMT 8 is IQ4_XS (136 B /
// 256) with its indices in sequence order (`iq4.cuh`), staged as Q8_0 is
// from its table values and an fp16 step a sub-block; FMT 9..12 are the
// low-bit codebook formats by field (`low_bit.cuh`), `ws` their codebooks,
// and FMT 13 is Q6_K by field, staged as FMT 5 is but for a factor of 64.
// WN is the warp
// tile's weight rows (64 or 32); a block is 2 x 4 warps, 128 tokens by 4 * WN
// rows. K must be a multiple of 32; M and N are masked.
//
// Split-K: with gridDim.z > 1, block z contracts k-blocks [z * kps, (z + 1) *
// kps) only and writes alpha times its sum to `part[z][m][n]` (row stride N),
// which `hg_splitk_reduce` adds up in z order. `kps` is a multiple of 8, so a
// split starts on a scale8 boundary.
//
// Grouped (G): the weight operand is a stack of matrices and each 128-token
// tile contracts with the one `owners[tile]` names, `wstride` bytes (and
// `wsstride` scales) into the stack, its result further scaled by
// `escale[owner]` when that is given. A tile whose owner is negative is
// skipped. This is how expert-sorted activations meet their experts: the
// grid is fixed by the tile capacity and the routing stays on the device.
template <int FMT, int WN, bool G>
__device__ __forceinline__ void hg_gemm(
    const unsigned char* __restrict__ w,
    const unsigned short* __restrict__ ws,
    const unsigned short* __restrict__ x,
    float* __restrict__ out,
    float* __restrict__ part,
    int M, int N, int K, int ldo, int accumulate, float alpha, float wscale, int kps,
    const int* __restrict__ owners = nullptr, const float* __restrict__ escale = nullptr,
    long long wstride = 0, long long wsstride = 0
) {
    constexpr int BN = 4 * WN;
    constexpr int NT = WN / 8;            // n8 tiles a warp owns
    __shared__ __align__(16) unsigned short As[2][HG_BM * HG_BK];
    __shared__ __align__(16) unsigned short Ws[2][BN * HG_BK];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // Grouped rasterization: blocks are issued in launch order, and walking N
    // fastest makes every token tile re-stream the whole weight matrix from
    // DRAM — 32 bytes a row at a time. Walking HG_GROUP token tiles fastest
    // within each column of weight tiles lets those blocks share each weight
    // stage through L2 instead. At 2,048 tokens of the 27B's FFN gate this
    // was 35.6 -> 57.5 TFLOP/s.
    int m0, n0;
    {
        const int nt = gridDim.x, mt = gridDim.y;
        const int lin = blockIdx.y * nt + blockIdx.x;
        const int per = HG_GROUP * nt;
        const int first = (lin / per) * HG_GROUP;
        const int gs = min(HG_GROUP, mt - first);
        const int r = lin % per;
        m0 = (first + r % gs) * HG_BM;
        n0 = (r / gs) * BN;
    }
    if (G) {
        const int owner = owners[m0 / HG_BM];
        if (owner < 0) return;
        w += (long long)owner * wstride;
        if (FMT == 0) ws += (long long)owner * wsstride;
        if (escale) alpha *= escale[owner];
    }
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * WN;
    const int kblocks = K >> 5;
    const int kb0 = blockIdx.z * kps, kb1 = min(kb0 + kps, kblocks);

    // A: rows tid >> 2 and + 64, chunk tid & 3 (eight halves each).
    const int a_row = tid >> 2, a_ch = tid & 3;
    const bool a_ok0 = m0 + a_row < M, a_ok1 = m0 + a_row + 64 < M;
    const unsigned short* xa0 = x + (long long)(m0 + a_row) * K + a_ch * 8;
    const unsigned short* xa1 = xa0 + 64LL * K;
    const int a_st0 = hg_sw(a_row, a_ch), a_st1 = hg_sw(a_row + 64, a_ch);

    // W. Q8_0: rows tid >> 1 (+ 128 when BN is 256), sixteen int8 at
    // (tid & 1) * 16, plus the row's scale. bf16: rows tid >> 2 (+ 64, ...),
    // chunk tid & 3, eight values a chunk.
    // NVFP4: as Q8_0, sixteen elements a thread -- one sub-block, with its
    // scale byte.
    constexpr int WREP = FMT != 1 ? BN / 128 : BN / 64;
    constexpr int WSTEP = FMT != 1 ? 128 : 64;
    const int w_row = FMT != 1 ? tid >> 1 : tid >> 2;
    const int w_sub = FMT != 1 ? tid & 1 : tid & 3;

    uint4 ra0 = make_uint4(0, 0, 0, 0), ra1 = ra0;
    uint4 rw[WREP];
    unsigned rs[WREP];
    // Q8_0 scales, eight k-blocks of them a row: one 16-byte load every
    // eighth stage instead of a 2-byte load every stage, which touched as
    // many cache lines per warp instruction as the weights themselves for a
    // sixteenth of the bytes. Needs K / 32 to be a multiple of 8 (16-byte
    // alignment, and no read past the row); otherwise one scale a stage.
    uint4 rsv[WREP];
    const bool scale8 = (kblocks & 7) == 0;
#pragma unroll
    for (int i = 0; i < WREP; ++i) { rw[i] = ra0; rs[i] = 0; rsv[i] = ra0; }

    auto load = [&](int k0) {
        if (a_ok0) ra0 = hg_ldg16(xa0 + k0);
        if (a_ok1) ra1 = hg_ldg16(xa1 + k0);
#pragma unroll
        for (int i = 0; i < WREP; ++i) {
            const int n = n0 + w_row + i * WSTEP;
            if (n < N) {
                if (FMT == 0) {
                    rw[i] = hg_ldg16(w + (long long)n * K + k0 + w_sub * 16);
                    const int kb = k0 >> 5;
                    if (!scale8) {
                        rs[i] = hg_ldg2(ws + (long long)n * kblocks + kb);
                    } else if ((kb & 7) == 0) {
                        rsv[i] = hg_ldg16(ws + (long long)n * kblocks + kb);
                    }
                } else if (FMT == 2) {
                    const int sb = ((k0 >> 4) & 3) + w_sub;
                    // For NVFP4 `wsstride` is not a stride: it is the row
                    // distance between tile partners of a tile-major stack
                    // (nv4_tile_major), zero for rows as ggml stores them.
                    const int nvp = (int)wsstride;
                    if (nvp == 0) {
                        const unsigned char* blk = w + ((long long)n * (K >> 6) + (k0 >> 6)) * 36;
                        const uint2 q = hg_ldg8(blk + 4 + sb * 8);
                        rw[i].x = q.x;
                        rw[i].y = q.y;
                        rs[i] = blk[sb];
                    } else {
                        const int hb = nvp == 8 ? (n >> 3) & 1 : (n >= nvp);
                        const int r = nvp == 8 ? n : n - hb * nvp;
                        const int tile = nvp == 8 ? n >> 4 : r >> 3;
                        const int rec = (r & 7) * 4 + sb;
                        const unsigned char* tb =
                            w + ((long long)tile * (K >> 6) + (k0 >> 6)) * 576;
                        const uint2 q = hg_ldg8(tb + rec * 16 + hb * 8);
                        rw[i].x = q.x;
                        rw[i].y = q.y;
                        rs[i] = tb[512 + rec * 2 + hb];
                    }
                } else if (FMT == 3 || FMT == 4) {
                    // Tile-major, as NVFP4 above: `wsstride` is the row
                    // distance between tile partners.
                    const int sb = ((k0 >> 4) & 3) + w_sub;
                    const int nvp = (int)wsstride;
                    const int hb = nvp == 8 ? (n >> 3) & 1 : (n >= nvp);
                    const int r = nvp == 8 ? n : n - hb * nvp;
                    const int tile = nvp == 8 ? n >> 4 : r >> 3;
                    const int rec = (r & 7) * 4 + sb;
                    if (FMT == 3) {
                        const unsigned char* sp =
                            w + ((long long)tile * (K >> 8) + (k0 >> 8)) * 1312;
                        const int cin = (k0 >> 6) & 3;
                        const unsigned v = *(const unsigned*)(sp + cin * 256 + rec * 8 + hb * 4);
                        const unsigned meta = sp[1024 + cin * 64 + rec * 2 + hb];
                        const unsigned d =
                            *(const unsigned short*)(sp + 1280 + ((r & 7) * 2 + hb) * 2);
                        const unsigned long long* grid = (const unsigned long long*)ws;
                        const unsigned long long g0 = grid[(v & 0xFFu) | ((meta & 0x30u) << 4)];
                        const unsigned long long g1 =
                            grid[((v >> 8) & 0xFFu) | ((meta & 0xC0u) << 2)];
                        rw[i].x = hg_neg4((unsigned)g0, hg_signs4(v >> 16));
                        rw[i].y = hg_neg4((unsigned)(g0 >> 32), hg_signs4(v >> 20));
                        rw[i].z = hg_neg4((unsigned)g1, hg_signs4(v >> 24));
                        rw[i].w = hg_neg4((unsigned)(g1 >> 32), hg_signs4(v >> 28));
                        // d * (2 ls + 1) / 8 is exact in fp32; its fp16 is
                        // the first of the format's two roundings.
                        const float step =
                            hg_half_to_float(d) * (float)(2u * (meta & 15u) + 1u) * 0.125f;
                        unsigned short sh;
                        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh) : "f"(step));
                        rs[i] = sh;
                    } else {
                        const unsigned char* tb =
                            w + ((long long)tile * (K >> 6) + (k0 >> 6)) * 288;
                        const unsigned v = *(const unsigned*)(tb + rec * 8 + hb * 4);
                        rw[i].x = hg_q2x4(v);
                        rw[i].y = hg_q2x4(v >> 8);
                        rw[i].z = hg_q2x4(v >> 16);
                        rw[i].w = hg_q2x4(v >> 24);
                        rs[i] = *(const unsigned short*)(tb + 256 + ((r & 7) * 2 + hb) * 2);
                    }
                } else if (FMT == 5) {
                    // Q6_K: 210 bytes per 256 elements. Each 32-element stage
                    // is one (half, grp); `w_sub` 0/1 owns elements 0..15 /
                    // 16..31. The outer loop walks each half's groups in order
                    // 0, 2, 1, 3 so `grp` 2 reuses `rw[i]` (`ql_0`) from `grp`
                    // 0 and `grp` 3 reuses `rw[i]` (`ql_1`) from `grp` 1,
                    // halving `ql` loads without extra registers. Cache `qh`
                    // in `rsv[i]` across all four groups of a half and `d` in
                    // the low 16 bits of `rs[i]` across all eight stages of a
                    // superblock (`kb0` is a multiple of 8).
                    const int kb = k0 >> 5;
                    const int sb = kb >> 3;
                    const int half = (kb >> 2) & 1;
                    const int grp = kb & 3;
                    const unsigned char* p = w + ((long long)n * (K >> 8) + sb) * 210;
                    if (grp < 2) {
                        rw[i] = hg_ldg16_u2(p + half * 64 + grp * 32 + w_sub * 16);
                    }
                    if (grp == 0) {
                        rsv[i] = hg_ldg16_u2(p + 128 + half * 32 + w_sub * 16);
                    }
                    const unsigned d_bits = (kb & 7) == 0
                        ? hg_ldg2((const unsigned short*)(p + 208))
                        : (rs[i] & 0xFFFFu);
                    const unsigned sc_byte = hg_ldg1(p + 192 + half * 8 + grp * 2 + w_sub);
                    rs[i] = d_bits | (sc_byte << 16);
                } else if (FMT == 6 || FMT == 7) {
                    // Q5_K (176 B) and Q4_K (144 B): both 16-byte aligned per
                    // 256-element superblock. Cache `qs` across the pair of
                    // 32-element sub-blocks (`kb & 1`), cache `qh` in `rsv[i]`
                    // across the whole superblock (`kb & 7`), and read the
                    // 16-byte `(d, dmin, scales[12])` header in one load;
                    // defer nibble/high-bit unpacking into `store()`.
                    const int kb = k0 >> 5;
                    const int sb = kb >> 3;
                    const int js = kb & 7;
                    const int g = js >> 1;
                    const unsigned char* p = w + ((long long)n * (K >> 8) + sb) * (FMT == 6 ? 176 : 144);
                    if ((js & 1) == 0) {
                        rw[i] = hg_ldg16(p + (FMT == 6 ? 48 : 16) + g * 32 + w_sub * 16);
                    }
                    if (FMT == 6 && js == 0) {
                        rsv[i] = hg_ldg16(p + 16 + w_sub * 16);
                    }
                    const uint4 hdr = hg_ldg16(p);
                    unsigned sc, mn;
                    if (js < 4) {
                        const int sh8 = js * 8;
                        sc = (hdr.y >> sh8) & 63u;
                        mn = (hdr.z >> sh8) & 63u;
                    } else {
                        const int sh8 = (js - 4) * 8;
                        const unsigned q8 = (hdr.w >> sh8) & 0xFFu;
                        const unsigned q0 = (hdr.y >> sh8) & 0xFFu;
                        const unsigned q4 = (hdr.z >> sh8) & 0xFFu;
                        sc = (q8 & 0x0Fu) | ((q0 >> 6) << 4);
                        mn = (q8 >> 4) | ((q4 >> 6) << 4);
                    }
                    const float sc_f = __uint_as_float(0x4B000000u | sc) - 8388608.0f;
                    const float mn_f = __uint_as_float(0x4B000000u | mn) - 8388608.0f;
                    const float d1 = hg_half_to_float((unsigned short)(hdr.x & 0xFFFFu)) * sc_f;
                    const float m1 = -hg_half_to_float((unsigned short)(hdr.x >> 16)) * mn_f;
                    unsigned short sh_d, sh_m;
                    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh_d) : "f"(d1));
                    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh_m) : "f"(m1));
                    rs[i] = (unsigned)sh_d | ((unsigned)sh_m << 16);
                } else if (FMT >= 9) {
                    // The low-bit codebook formats by field (`low_bit.cuh`).
                    // Looked up in `store()`, when the indices are here.
                    const LbRaw r = lb_load<FMT - 9>(w, N, K, n, k0 >> 5, w_sub);
                    rw[i] = make_uint4(r.idx, r.sgn, r.meta, r.d);
                } else if (FMT == 8) {
                    // IQ4_XS in sequence order (`iq4.cuh`): a thread's
                    // sixteen adjacent weights are eight bytes of indices;
                    // the superblock's first eight bytes carry the step.
                    // Looked up in `store()`, after the stage's arithmetic.
                    const int kb = k0 >> 5;
                    const unsigned char* p = w + ((long long)n * (K >> 8) + (kb >> 3)) * 136;
                    const uint2 q = hg_ldg8(p + 8 + 16 * (kb & 7) + 8 * w_sub);
                    const uint2 hd = hg_ldg8(p);
                    rw[i].x = q.x;
                    rw[i].y = q.y;
                    rsv[i].x = hd.x;
                    rsv[i].y = hd.y;
                } else {
                    rw[i] = hg_ldg16(w + ((long long)n * K + k0 + w_sub * 8) * 2);
                }
            }
        }
    };
    auto store = [&](int s, int kb) {
        *(uint4*)(&As[s][a_st0]) = ra0;
        *(uint4*)(&As[s][a_st1]) = ra1;
#pragma unroll
        for (int i = 0; i < WREP; ++i) {
            const int r = w_row + i * WSTEP;
            if (FMT == 0 || FMT == 3 || FMT == 4) {
                unsigned sc = rs[i];
                if (FMT == 0 && scale8) {
                    const int q = (kb >> 1) & 3;
                    const unsigned wd = q == 0 ? rsv[i].x : q == 1 ? rsv[i].y : q == 2 ? rsv[i].z : rsv[i].w;
                    sc = (wd >> ((kb & 1) * 16)) & 0xffffu;
                }
                const unsigned s2 = sc | (sc << 16);
                uint4 h0, h1;
                hg_dequant4(rw[i].x, s2, h0.x, h0.y);
                hg_dequant4(rw[i].y, s2, h0.z, h0.w);
                hg_dequant4(rw[i].z, s2, h1.x, h1.y);
                hg_dequant4(rw[i].w, s2, h1.z, h1.w);
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2)]) = h0;
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2 + 1)]) = h1;
            } else if (FMT == 5) {
                const int grp = kb & 3;
                const int ls = (grp & 2) * 2;
                const int hs = grp * 2;
                auto pack6 = [&](unsigned v, unsigned h) -> unsigned {
                    return ((v >> ls) & 0x0F0F0F0Fu) | (((h >> hs) & 0x03030303u) << 4);
                };
                const float sc_f =
                    __uint_as_float(0x4B000000u | (((rs[i] >> 16) & 0xFFu) ^ 0x80u)) - 8388736.0f;
                const float step = hg_half_to_float((unsigned short)(rs[i] & 0xFFFFu)) * sc_f;
                unsigned short sh;
                asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh) : "f"(step));
                const unsigned s2 = (unsigned)sh | ((unsigned)sh << 16);
                uint4 h0, h1;
                hg_dequant4_u6(pack6(rw[i].x, rsv[i].x), s2, h0.x, h0.y);
                hg_dequant4_u6(pack6(rw[i].y, rsv[i].y), s2, h0.z, h0.w);
                hg_dequant4_u6(pack6(rw[i].z, rsv[i].z), s2, h1.x, h1.y);
                hg_dequant4_u6(pack6(rw[i].w, rsv[i].w), s2, h1.z, h1.w);
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2)]) = h0;
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2 + 1)]) = h1;
            } else if (FMT == 6 || FMT == 7) {
                const int js = kb & 7;
                const int sh = (js & 1) * 4;
                auto unpack_k = [&](unsigned qs, unsigned qh) -> unsigned {
                    unsigned q = (qs >> sh) & 0x0F0F0F0Fu;
                    if (FMT == 6) q |= ((qh >> js) & 0x01010101u) << 4;
                    return q;
                };
                const unsigned sd = rs[i] & 0xFFFFu, sm = rs[i] >> 16;
                const unsigned d2 = sd | (sd << 16), m2 = sm | (sm << 16);
                uint4 h0, h1;
                hg_dequant4_affine(unpack_k(rw[i].x, rsv[i].x), d2, m2, h0.x, h0.y);
                hg_dequant4_affine(unpack_k(rw[i].y, rsv[i].y), d2, m2, h0.z, h0.w);
                hg_dequant4_affine(unpack_k(rw[i].z, rsv[i].z), d2, m2, h1.x, h1.y);
                hg_dequant4_affine(unpack_k(rw[i].w, rsv[i].w), d2, m2, h1.z, h1.w);
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2)]) = h0;
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2 + 1)]) = h1;
            } else if (FMT == 13) {
                // The step rounded to fp16, then each weight: 4 q * 16 step.
                const LbRaw raw = {rw[i].x, rw[i].y, rw[i].z, rw[i].w};
                unsigned c[4];
                lb_q6_codes(raw, c);
                const float step = lb_q6_step(raw, hg_half_to_float((unsigned short)raw.d) * 16.0f);
                unsigned short sh;
                asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh) : "f"(step));
                const unsigned s2 = (unsigned)sh | ((unsigned)sh << 16);
                uint4 h0, h1;
                hg_dequant4(c[0], s2, h0.x, h0.y);
                hg_dequant4(c[1], s2, h0.z, h0.w);
                hg_dequant4(c[2], s2, h1.x, h1.y);
                hg_dequant4(c[3], s2, h1.z, h1.w);
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2)]) = h0;
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2 + 1)]) = h1;
            } else if (FMT >= 9) {
                // A magnitude times its odd multiplier is an integer below
                // 2,048, exact in fp16; the product with `d` is the one
                // rounding. The format's power of two is in `alpha`.
                const LbRaw raw = {rw[i].x, rw[i].y, rw[i].z, rw[i].w};
                unsigned c[4], mult;
                lb_decode<FMT - 9>(raw, w_sub, (const unsigned char*)ws, c, mult);
                unsigned short mh;
                const float mf = (float)mult;
                asm("cvt.rn.f16.f32 %0, %1;" : "=h"(mh) : "f"(mf));
                const unsigned m2 = (unsigned)mh | ((unsigned)mh << 16);
                const unsigned d2 = raw.d | (raw.d << 16);
                uint4 h0, h1;
                hg_dequant4(c[0], m2, h0.x, h0.y);
                hg_dequant4(c[1], m2, h0.z, h0.w);
                hg_dequant4(c[2], m2, h1.x, h1.y);
                hg_dequant4(c[3], m2, h1.z, h1.w);
                hg_scale4(h0, d2);
                hg_scale4(h1, d2);
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2)]) = h0;
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2 + 1)]) = h1;
            } else if (FMT == 8) {
                // `d * (ls - 32)`, exact in fp32, rounded to fp16; then each
                // table value times it, the second rounding.
                const float dl = hg_half_to_float(rsv[i].x & 0xFFFFu) *
                                 (float)iq4_scale(rsv[i].x, rsv[i].y, kb & 7);
                unsigned short sh;
                asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh) : "f"(dl));
                const unsigned s2 = (unsigned)sh | ((unsigned)sh << 16);
                unsigned c0, c1, c2, c3;
                iq4_lookup8(rw[i].x, c0, c1);
                iq4_lookup8(rw[i].y, c2, c3);
                uint4 h0, h1;
                hg_dequant4(c0, s2, h0.x, h0.y);
                hg_dequant4(c1, s2, h0.z, h0.w);
                hg_dequant4(c2, s2, h1.x, h1.y);
                hg_dequant4(c3, s2, h1.z, h1.w);
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2)]) = h0;
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2 + 1)]) = h1;
            } else if (FMT == 2) {
                const unsigned sc = hg_ue4m3(rs[i]);
                const unsigned s2 = sc | (sc << 16);
                uint4 h0, h1;
                hg_fp4x4(rw[i].x, s2, h0.x, h0.y, h1.x, h1.y);
                hg_fp4x4(rw[i].y, s2, h0.z, h0.w, h1.z, h1.w);
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2)]) = h0;
                *(uint4*)(&Ws[s][hg_sw(r, w_sub * 2 + 1)]) = h1;
            } else {
                uint4 h;
                h.x = hg_bf16x2(rw[i].x, wscale);
                h.y = hg_bf16x2(rw[i].y, wscale);
                h.z = hg_bf16x2(rw[i].z, wscale);
                h.w = hg_bf16x2(rw[i].w, wscale);
                *(uint4*)(&Ws[s][hg_sw(r, w_sub)]) = h;
            }
        }
    };

    float acc[4][NT][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // Per-lane ldmatrix addresses. Rows advance in multiples of eight from a
    // lane's base, which leaves bits 1..2 of the row -- the swizzle -- equal
    // to the lane's own `lr`'s, so one chunk offset per k16 serves every tile.
    // A matrix j: rows (j & 1) * 8, chunk j >> 1 (a0/a1 then a2/a3 per k8).
    // B matrix j: rows (j >> 1) * 8 (the second n8 tile), chunk j & 1.
    const int lj = lane >> 3, lr = lane & 7, sw = (lr >> 1) & 3;
    const unsigned a_lane = (unsigned)((wm + (lj & 1) * 8 + lr) * HG_BK) * 2;
    const unsigned b_lane = (unsigned)((wn + (lj >> 1) * 8 + lr) * HG_BK) * 2;
    unsigned a_off[2], b_off[2];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        a_off[kh] = (unsigned)(((kh * 2 + (lj >> 1)) ^ sw) << 4);
        b_off[kh] = (unsigned)(((kh * 2 + (lj & 1)) ^ sw) << 4);
    }

    auto kb_of = [&](int kt) -> int {
        if (FMT == 5) {
            return (kt & ~3) | ((kt & 1) << 1) | ((kt >> 1) & 1);
        }
        return kt;
    };

    const int kb_first = kb_of(kb0);
    load(kb_first * HG_BK);
    store(0, kb_first);
    __syncthreads();

    for (int kt = kb0; kt < kb1; ++kt) {
        const int s = (kt - kb0) & 1;
        const bool next = kt + 1 < kb1;
        const int kb_next = next ? kb_of(kt + 1) : 0;
        if (next) load(kb_next * HG_BK);

        const unsigned a_base = hg_smem_addr(&As[s][0]) + a_lane;
        const unsigned b_base = hg_smem_addr(&Ws[s][0]) + b_lane;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned a[4][4], b[NT / 2][4];
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
                hg_ldsm_x4(a_base + mt * 16 * HG_BK * 2 + a_off[kh], a[mt][0], a[mt][1], a[mt][2], a[mt][3]);
#pragma unroll
            for (int np = 0; np < NT / 2; ++np)
                hg_ldsm_x4(b_base + np * 16 * HG_BK * 2 + b_off[kh], b[np][0], b[np][1], b[np][2], b[np][3]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    hg_mma(acc[mt][nt], a[mt][0], a[mt][1], b[nt >> 1][(nt & 1) * 2]);
                    hg_mma(acc[mt][nt], a[mt][2], a[mt][3], b[nt >> 1][(nt & 1) * 2 + 1]);
                }
        }
        if (next) store(s ^ 1, kb_next);
        __syncthreads();
    }

    const int g = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int m = m0 + wm + mt * 16 + g + half * 8;
            if (m >= M) continue;
            const bool split = gridDim.z > 1;
            float* row = split ? part + ((long long)blockIdx.z * M + m) * N : out + (long long)m * ldo;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int n = n0 + wn + nt * 8 + t2;
                float v0 = acc[mt][nt][half * 2] * alpha, v1 = acc[mt][nt][half * 2 + 1] * alpha;
                if (split) {
                    // N is even (checked on the host), so a pair never straddles it.
                    if (n < N) *(float2*)(row + n) = make_float2(v0, v1);
                } else if (n + 1 < N) {
                    float2* p = (float2*)(row + n);
                    if (accumulate) { float2 o = *p; v0 += o.x; v1 += o.y; }
                    *p = make_float2(v0, v1);
                } else if (n < N) {
                    row[n] = accumulate ? row[n] + v0 : v0;
                }
            }
        }
    }
}

#define HG_ENTRY(NAME, FMT, WN, MINB)                                                   \
    extern "C" __global__ void __launch_bounds__(256, MINB) NAME(                       \
        const unsigned char* __restrict__ w, const unsigned short* __restrict__ ws,     \
        const unsigned short* __restrict__ x, float* __restrict__ out,                  \
        float* __restrict__ part, int M, int N, int K, int ldo, int accumulate,         \
        float alpha, float wscale, int kps) {                                           \
        hg_gemm<FMT, WN, false>(w, ws, x, out, part, M, N, K, ldo, accumulate, alpha, wscale, kps); \
    }

#define HG_ENTRY_G(NAME, FMT, WN, MINB)                                                 \
    extern "C" __global__ void __launch_bounds__(256, MINB) NAME(                       \
        const unsigned char* __restrict__ w, const unsigned short* __restrict__ ws,     \
        const unsigned short* __restrict__ x, float* __restrict__ out,                  \
        const int* __restrict__ owners, const float* __restrict__ escale,               \
        long long wstride, long long wsstride, int M, int N, int K,                     \
        float alpha, float wscale) {                                                    \
        hg_gemm<FMT, WN, true>(w, ws, x, out, out, M, N, K, N, 0, alpha, wscale, K >> 5, \
                               owners, escale, wstride, wsstride);                      \
    }

// The low-bit formats are a module of their own: most models have none.
#ifdef HG_LOW_BIT
HG_ENTRY(hg_iq2xxs_256, 9, 64, 1)
HG_ENTRY(hg_iq2xxs_128, 9, 32, 2)
HG_ENTRY(hg_iq2s_256, 10, 64, 1)
HG_ENTRY(hg_iq2s_128, 10, 32, 2)
HG_ENTRY(hg_iq3xxs_256, 11, 64, 1)
HG_ENTRY(hg_iq3xxs_128, 11, 32, 2)
HG_ENTRY(hg_iq3s_256, 12, 64, 1)
HG_ENTRY(hg_iq3s_128, 12, 32, 2)
HG_ENTRY(hg_q6k_field_256, 13, 64, 1)
HG_ENTRY(hg_q6k_field_128, 13, 32, 2)
#else
HG_ENTRY(hg_q8_256, 0, 64, 1)
HG_ENTRY(hg_q8_128, 0, 32, 2)
HG_ENTRY(hg_bf16_256, 1, 64, 1)
HG_ENTRY(hg_bf16_128, 1, 32, 2)
HG_ENTRY(hg_nv_256, 2, 64, 1)
HG_ENTRY(hg_nv_128, 2, 32, 2)
HG_ENTRY(hg_q6k_256, 5, 64, 1)
HG_ENTRY(hg_q6k_128, 5, 32, 2)
HG_ENTRY(hg_q5k_256, 6, 64, 1)
HG_ENTRY(hg_q5k_128, 6, 32, 2)
HG_ENTRY(hg_q4k_256, 7, 64, 1)
HG_ENTRY(hg_q4k_128, 7, 32, 2)
HG_ENTRY(hg_iq4xs_256, 8, 64, 1)
HG_ENTRY(hg_iq4xs_128, 8, 32, 2)
HG_ENTRY_G(hg_q8_g256, 0, 64, 1)
HG_ENTRY_G(hg_q8_g128, 0, 32, 2)
HG_ENTRY_G(hg_bf16_g256, 1, 64, 1)
HG_ENTRY_G(hg_bf16_g128, 1, 32, 2)
HG_ENTRY_G(hg_nv_g256, 2, 64, 1)
HG_ENTRY_G(hg_nv_g128, 2, 32, 2)
HG_ENTRY_G(hg_iq2s_g256, 3, 64, 1)
HG_ENTRY_G(hg_iq2s_g128, 3, 32, 2)
HG_ENTRY_G(hg_q2_g256, 4, 64, 1)
HG_ENTRY_G(hg_q2_g128, 4, 32, 2)
#endif
