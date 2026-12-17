// ---------------------------------------------------------------------------
// Wide routed-expert kernels on Turing's fp16 tensor cores (`mma.m16n8k8`).
// ---------------------------------------------------------------------------
//
// `wide.cuh` feeds int8 `mma.m8n8k16` after staging K-quant integers into
// shared memory, which pays two `I2F` conversions, two scale multiplies and
// (for Q4_K / Q5_K) two minimum FMAs per 32 contraction elements per warp
// accumulator, and spills 56-72 bytes of registers at M = 64.
//
// These kernels stage the weights dequantized directly to fp16 in XOR-swizzled
// double-buffered shared memory (the same primitives as `kernels::hgemm`),
// read fp16 activations, and run pure `ldmatrix.x4` + `mma.m16n8k8` over the
// whole K dimension with zero per-block scaling in the inner loop.
//
// Supported formats: Q4_K (raw 144 B), Q5_K (raw 176 B), Q6_K (device-padded
// 224 B), and IQ4_XS (raw 136 B). Matched gate/up formats take specialized
// zero-branch instantiations; mismatched (gate, up) pairs take the uniform-warp
// dynamic instantiation (warps 0..3 stage gate, warps 4..7 stage up).

#define KQ_FP16_BK 32
#define KQ_FP16_FFN_BN 64
#define KQ_FP16_DOWN_BN 128

__device__ __forceinline__ unsigned kq_smem_addr(const void* p) {
    unsigned a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

__device__ __forceinline__ void kq_ldsm_x4(
    unsigned addr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3
) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void kq_mma_f16(float* d, unsigned a0, unsigned a1, unsigned b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ uint4 kq_ldg16(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 kq_ldg8_a8(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L2::128B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ unsigned kq_ldg2(const unsigned short* p) {
    unsigned short v;
    asm volatile("ld.global.nc.L2::128B.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ int kq_sw(int r, int c) {
    return r * KQ_FP16_BK + ((c ^ ((r >> 1) & 3)) << 3);
}

__device__ __forceinline__ unsigned kq_pack_f16x2(float a, float b) {
    unsigned short ha, hb;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(ha) : "f"(a));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hb) : "f"(b));
    return (unsigned)ha | ((unsigned)hb << 16);
}

// Small unsigned integer (0..255) to float without `I2F`.
__device__ __forceinline__ float kq_u8_f32(unsigned v) {
    return __uint_as_float(0x4B000000u | v) - 8388608.0f;
}

// Signed int8 byte (in low 8 bits) to float without `I2F`.
__device__ __forceinline__ float kq_s8_f32(unsigned v) {
    return __uint_as_float(0x4B000000u | ((v & 0xFFu) ^ 0x80u)) - 8388736.0f;
}

// Four signed int8 weights -> two fp16x2 words scaled by fp16x2 `s2`.
__device__ __forceinline__ void kq_dequant4_s8(
    unsigned q, unsigned s2, unsigned& lo, unsigned& hi
) {
    q ^= 0x80808080u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(q), "r"(0x64646464u), "r"(0x5150u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(q), "r"(0x64646464u), "r"(0x5352u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64806480u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(s2));
}

// Four unsigned codes in 0..31 -> two fp16x2 words: `code * d2 + m2`.
__device__ __forceinline__ void kq_dequant4_affine(
    unsigned q, unsigned d2, unsigned m2, unsigned& lo, unsigned& hi
) {
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(q), "r"(0x64646464u), "r"(0x5150u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(q), "r"(0x64646464u), "r"(0x5352u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64006400u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64006400u));
    asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(lo) : "r"(d2), "r"(m2));
    asm("fma.rn.f16x2 %0, %0, %1, %2;" : "+r"(hi) : "r"(d2), "r"(m2));
}

// Four IQ4_XS index bytes (eight nibbles) -> `lo4` (low nibbles of the four
// bytes) and `hi4` (high nibbles of the four bytes) mapped through
// `kvalues_iq4nl` to signed int8 bytes.
__device__ __forceinline__ void kq_iq4_table8(unsigned q4, unsigned& lo4, unsigned& hi4) {
    const unsigned T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu;
    const unsigned T2 = 0x26190D01u, T3 = 0x71594535u;
    unsigned q0 = q4 & 0xFFFFu;
    unsigned q1 = q4 >> 16;
    unsigned t0 = __byte_perm(
        __byte_perm(T0, T1, q0 & 0x7777u),
        __byte_perm(T2, T3, q0 & 0x7777u),
        0x3210u | ((q0 & 0x8888u) >> 1)
    );
    unsigned t1 = __byte_perm(
        __byte_perm(T0, T1, q1 & 0x7777u),
        __byte_perm(T2, T3, q1 & 0x7777u),
        0x3210u | ((q1 & 0x8888u) >> 1)
    );
    lo4 = __byte_perm(t0, t1, 0x6420u);
    hi4 = __byte_perm(t0, t1, 0x7531u);
}

// Per-thread cached weight state across stages of one 256-element superblock.
struct KqWState {
    uint4 rw;
    uint4 rsv;
    uint4 rhdr;
    float fd;
    float fdmin;
};

template <int F>
__device__ __forceinline__ void kq_fp16_load_w(
    const unsigned char* __restrict__ w_row_base, int kt, int w_sub, KqWState& st
) {
    const int sb = kt >> 3;
    const int js = kt & 7;
    if constexpr (F == KQ_Q4K) {
        const unsigned char* p = w_row_base + (long long)sb * 144;
        if (js == 0) {
            st.rhdr = kq_ldg16(p);
            st.fd = kq_half((unsigned short)(st.rhdr.x & 0xFFFFu));
            st.fdmin = -kq_half((unsigned short)(st.rhdr.x >> 16));
        }
        if ((js & 1) == 0) st.rw = kq_ldg16(p + 16 + (js >> 1) * 32 + w_sub * 16);
    } else if constexpr (F == KQ_Q5K) {
        const unsigned char* p = w_row_base + (long long)sb * 176;
        if (js == 0) {
            st.rhdr = kq_ldg16(p);
            st.fd = kq_half((unsigned short)(st.rhdr.x & 0xFFFFu));
            st.fdmin = -kq_half((unsigned short)(st.rhdr.x >> 16));
            st.rsv = kq_ldg16(p + 16 + w_sub * 16);
        }
        if ((js & 1) == 0) st.rw = kq_ldg16(p + 48 + (js >> 1) * 32 + w_sub * 16);
    } else if constexpr (F == KQ_Q6K) {
        // Device-padded 224-byte superblock (`moe::to_device_layout`).
        const unsigned char* p = w_row_base + (long long)sb * 224;
        const int half = (js >> 2) & 1;
        const int grp = js & 3;
        if (js == 0) {
            st.rhdr = kq_ldg16(p + 192);
            st.fd = kq_half((unsigned short)kq_ldg2((const unsigned short*)(p + 208)));
        }
        if (grp == 0) st.rsv = kq_ldg16(p + 128 + half * 32 + w_sub * 16);
        st.rw = kq_ldg16(p + half * 64 + (grp & 1) * 32 + w_sub * 16);
    } else {
        // IQ4_XS: 136 bytes per superblock (8-byte aligned). Each thread loads
        // only its own 8 bytes of the 16-byte sub-block (`w_sub * 8`) and
        // produces both the low-nibble chunk (`w_sub`) and high-nibble chunk
        // (`w_sub + 2`) with zero duplicate loads.
        const unsigned char* p = w_row_base + (long long)sb * 136;
        if (js == 0) {
            uint2 h = kq_ldg8_a8(p);
            st.rhdr.x = h.x;
            st.rhdr.y = h.y;
            st.fd = kq_half((unsigned short)(h.x & 0xFFFFu));
        }
        uint2 q = kq_ldg8_a8(p + 8 + js * 16 + w_sub * 8);
        st.rw.x = q.x;
        st.rw.y = q.y;
    }
}

template <int F>
__device__ __forceinline__ void kq_fp16_store_w(
    unsigned short* dst_stage, int w_row, int w_sub, int kt, bool live, const KqWState& st
) {
    uint4 h0 = make_uint4(0, 0, 0, 0), h1 = h0;
    if (live) {
        const int js = kt & 7;
        if constexpr (F == KQ_Q4K || F == KQ_Q5K) {
            unsigned sc, mn;
            if (js < 4) {
                const int sh8 = js * 8;
                sc = (st.rhdr.y >> sh8) & 63u;
                mn = (st.rhdr.z >> sh8) & 63u;
            } else {
                const int sh8 = (js - 4) * 8;
                const unsigned q8 = (st.rhdr.w >> sh8) & 0xFFu;
                const unsigned q0 = (st.rhdr.y >> sh8) & 0xFFu;
                const unsigned q4 = (st.rhdr.z >> sh8) & 0xFFu;
                sc = (q8 & 0x0Fu) | ((q0 >> 6) << 4);
                mn = (q8 >> 4) | ((q4 >> 6) << 4);
            }
            const float d1 = st.fd * kq_u8_f32(sc);
            const float m1 = st.fdmin * kq_u8_f32(mn);
            unsigned short sh_d, sh_m;
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh_d) : "f"(d1));
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh_m) : "f"(m1));
            const unsigned d2 = (unsigned)sh_d | ((unsigned)sh_d << 16);
            const unsigned m2 = (unsigned)sh_m | ((unsigned)sh_m << 16);
            const int sh = (js & 1) * 4;
            auto unpack_k = [&](unsigned qs, unsigned qh) -> unsigned {
                unsigned q = (qs >> sh) & 0x0F0F0F0Fu;
                if constexpr (F == KQ_Q5K) q |= ((qh >> js) & 0x01010101u) << 4;
                return q;
            };
            kq_dequant4_affine(unpack_k(st.rw.x, st.rsv.x), d2, m2, h0.x, h0.y);
            kq_dequant4_affine(unpack_k(st.rw.y, st.rsv.y), d2, m2, h0.z, h0.w);
            kq_dequant4_affine(unpack_k(st.rw.z, st.rsv.z), d2, m2, h1.x, h1.y);
            kq_dequant4_affine(unpack_k(st.rw.w, st.rsv.w), d2, m2, h1.z, h1.w);
            *(uint4*)(&dst_stage[kq_sw(w_row, w_sub * 2)]) = h0;
            *(uint4*)(&dst_stage[kq_sw(w_row, w_sub * 2 + 1)]) = h1;
            return;
        } else if constexpr (F == KQ_Q6K) {
            const int half = (js >> 2) & 1;
            const int grp = js & 3;
            const int ls = (grp & 2) * 2;
            const int hs = grp * 2;
            const int sc_idx = half * 8 + grp * 2 + w_sub;
            const unsigned swd = (sc_idx < 4) ? st.rhdr.x
                               : (sc_idx < 8) ? st.rhdr.y
                               : (sc_idx < 12) ? st.rhdr.z : st.rhdr.w;
            const float step = st.fd * kq_s8_f32(swd >> ((sc_idx & 3) * 8));
            unsigned short sh;
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh) : "f"(step));
            const unsigned s2 = (unsigned)sh | ((unsigned)sh << 16);
            auto pack6 = [&](unsigned v, unsigned h) -> unsigned {
                const unsigned u = ((v >> ls) & 0x0F0F0F0Fu)
                                 | (((h >> hs) & 0x03030303u) << 4);
                return (u + 0x60606060u) ^ 0x80808080u;
            };
            kq_dequant4_s8(pack6(st.rw.x, st.rsv.x), s2, h0.x, h0.y);
            kq_dequant4_s8(pack6(st.rw.y, st.rsv.y), s2, h0.z, h0.w);
            kq_dequant4_s8(pack6(st.rw.z, st.rsv.z), s2, h1.x, h1.y);
            kq_dequant4_s8(pack6(st.rw.w, st.rsv.w), s2, h1.z, h1.w);
            *(uint4*)(&dst_stage[kq_sw(w_row, w_sub * 2)]) = h0;
            *(uint4*)(&dst_stage[kq_sw(w_row, w_sub * 2 + 1)]) = h1;
            return;
        } else {
            const unsigned dd = st.rhdr.x, sl = st.rhdr.y;
            const unsigned ls = ((sl >> (4 * js)) & 15u)
                              | (((dd >> (16 + 2 * js)) & 3u) << 4);
            const float step = st.fd * (kq_u8_f32(ls) - 32.0f);
            unsigned short sh;
            asm("cvt.rn.f16.f32 %0, %1;" : "=h"(sh) : "f"(step));
            const unsigned s2 = (unsigned)sh | ((unsigned)sh << 16);
            unsigned l0, l1, u0, u1;
            kq_iq4_table8(st.rw.x, l0, u0);
            kq_iq4_table8(st.rw.y, l1, u1);
            kq_dequant4_s8(l0, s2, h0.x, h0.y);
            kq_dequant4_s8(l1, s2, h0.z, h0.w);
            kq_dequant4_s8(u0, s2, h1.x, h1.y);
            kq_dequant4_s8(u1, s2, h1.z, h1.w);
            *(uint4*)(&dst_stage[kq_sw(w_row, w_sub)]) = h0;
            *(uint4*)(&dst_stage[kq_sw(w_row, w_sub + 2)]) = h1;
            return;
        }
    }
    if constexpr (F == KQ_IQ4XS) {
        *(uint4*)(&dst_stage[kq_sw(w_row, w_sub)]) = h0;
        *(uint4*)(&dst_stage[kq_sw(w_row, w_sub + 2)]) = h1;
    } else {
        *(uint4*)(&dst_stage[kq_sw(w_row, w_sub * 2)]) = h0;
        *(uint4*)(&dst_stage[kq_sw(w_row, w_sub * 2 + 1)]) = h1;
    }
}

__device__ __forceinline__ int kq_sb_bytes(int f) {
    return f == KQ_Q4K ? 144 : f == KQ_Q5K ? 176 : f == KQ_Q6K ? 224 : 136;
}

__device__ __forceinline__ void kq_fp16_load_w_dyn(
    int f, const unsigned char* __restrict__ w_row_base, int kt, int w_sub, KqWState& st
) {
    if (f == KQ_Q4K) kq_fp16_load_w<KQ_Q4K>(w_row_base, kt, w_sub, st);
    else if (f == KQ_Q5K) kq_fp16_load_w<KQ_Q5K>(w_row_base, kt, w_sub, st);
    else if (f == KQ_Q6K) kq_fp16_load_w<KQ_Q6K>(w_row_base, kt, w_sub, st);
    else kq_fp16_load_w<KQ_IQ4XS>(w_row_base, kt, w_sub, st);
}

__device__ __forceinline__ void kq_fp16_store_w_dyn(
    int f, unsigned short* dst_stage, int w_row, int w_sub, int kt, bool live, const KqWState& st
) {
    if (f == KQ_Q4K) kq_fp16_store_w<KQ_Q4K>(dst_stage, w_row, w_sub, kt, live, st);
    else if (f == KQ_Q5K) kq_fp16_store_w<KQ_Q5K>(dst_stage, w_row, w_sub, kt, live, st);
    else if (f == KQ_Q6K) kq_fp16_store_w<KQ_Q6K>(dst_stage, w_row, w_sub, kt, live, st);
    else kq_fp16_store_w<KQ_IQ4XS>(dst_stage, w_row, w_sub, kt, live, st);
}

// Fused gate + up + SwiGLU -> fp16 intermediate (`ih`), M = 32 or 64 slots,
// BN = 64 output rows, 2x4 warps (each warp owns M/2 x 16).
// `F_FIXED >= 0` specializes both gate and up to that format with zero runtime
// branches; `F_FIXED == -1` dispatches dynamically per warp on `(fg, fu)`.
//
// grid: (ceil(intermediate / 64), expert_block_capacity), 256 threads.
template <int F_FIXED, int M>
__device__ __forceinline__ void kq_ffn_fp16_impl(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    int fg,
    int fu,
    const unsigned short* __restrict__ xh,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    unsigned short* __restrict__ ih
) {
    constexpr int WM = M / 2;
    constexpr int MT = WM / 16;
    constexpr int WN = 16;
    constexpr int NT = WN / 8;

    __shared__ __align__(16) unsigned short As[2][M * KQ_FP16_BK];
    __shared__ __align__(16) unsigned short Wg[2][KQ_FP16_FFN_BN * KQ_FP16_BK];
    __shared__ __align__(16) unsigned short Wu[2][KQ_FP16_FFN_BN * KQ_FP16_BK];
    __shared__ int rows[M];

    const int blk = blockIdx.y;
    const int e = expert_ids[blk];
    if (e < 0) return;
    const int numel = (*valid_tokens) * top_k;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = blockIdx.x * KQ_FP16_FFN_BN;

    if (tid < M) {
        int flat = tid < block_size
            ? sorted_token_ids[(long long)blk * block_size + tid]
            : numel;
        rows[tid] = flat < numel ? flat / top_k : -1;
    }
    __syncthreads();

    // Activation load role: 8 halves (16 B) per thread.
    const int a_row = tid >> 2;
    const int a_ch = tid & 3;
    const bool a_in = a_row < M;
    const int a_src_row = a_in ? rows[a_row] : -1;
    const unsigned short* xa = a_src_row >= 0
        ? (xh + (long long)a_src_row * hidden + a_ch * 8)
        : nullptr;
    const int a_st = a_in ? kq_sw(a_row, a_ch) : 0;

    // Weight load role: warps 0..3 stage gate, warps 4..7 stage up.
    const bool is_up = tid >= 128;
    const int w_fmt = F_FIXED >= 0 ? F_FIXED : (is_up ? fu : fg);
    const int w_row = (tid & 127) >> 1;
    const int w_sub = tid & 1;
    const int n_row = r0 + w_row;
    const bool w_live = n_row < intermediate;
    const long long sbs_per_row = hidden >> 8;
    const long long row_sb = ((long long)e * intermediate + n_row) * sbs_per_row;
    const unsigned char* w_base = (is_up ? up_q : gate_q) + row_sb * kq_sb_bytes(w_fmt);

    uint4 ra = make_uint4(0, 0, 0, 0);
    KqWState wst;
    wst.rw = ra; wst.rsv = ra; wst.rhdr = ra; wst.fd = 0.0f; wst.fdmin = 0.0f;

    const int kblocks = hidden >> 5;

    auto load = [&](int kt) {
        if (xa) ra = kq_ldg16(xa + kt * KQ_FP16_BK);
        if (w_live) {
            if constexpr (F_FIXED >= 0) kq_fp16_load_w<F_FIXED>(w_base, kt, w_sub, wst);
            else kq_fp16_load_w_dyn(w_fmt, w_base, kt, w_sub, wst);
        }
    };
    auto store = [&](int s, int kt) {
        if (a_in) *(uint4*)(&As[s][a_st]) = ra;
        unsigned short* ws = is_up ? &Wu[s][0] : &Wg[s][0];
        if constexpr (F_FIXED >= 0) kq_fp16_store_w<F_FIXED>(ws, w_row, w_sub, kt, w_live, wst);
        else kq_fp16_store_w_dyn(w_fmt, ws, w_row, w_sub, kt, w_live, wst);
    };

    float accg[MT][NT][4];
    float accu[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                accg[mt][nt][i] = 0.0f;
                accu[mt][nt][i] = 0.0f;
            }

    const int wm = (warp >> 2) * WM;
    const int wn = (warp & 3) * WN;
    const int lj = lane >> 3, lr = lane & 7, sw = (lr >> 1) & 3;
    const unsigned a_lane = (unsigned)((wm + (lj & 1) * 8 + lr) * KQ_FP16_BK) * 2;
    const unsigned b_lane = (unsigned)((wn + (lj >> 1) * 8 + lr) * KQ_FP16_BK) * 2;
    unsigned a_off[2], b_off[2];
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        a_off[kh] = (unsigned)(((kh * 2 + (lj >> 1)) ^ sw) << 4);
        b_off[kh] = (unsigned)(((kh * 2 + (lj & 1)) ^ sw) << 4);
    }

    load(0);
    store(0, 0);
    __syncthreads();

    for (int kt = 0; kt < kblocks; ++kt) {
        const int s = kt & 1;
        const bool next = kt + 1 < kblocks;
        if (next) load(kt + 1);

        const unsigned a_base = kq_smem_addr(&As[s][0]) + a_lane;
        const unsigned bg_base = kq_smem_addr(&Wg[s][0]) + b_lane;
        const unsigned bu_base = kq_smem_addr(&Wu[s][0]) + b_lane;
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned a[MT][4], bg[4], bu[4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                kq_ldsm_x4(a_base + mt * 16 * KQ_FP16_BK * 2 + a_off[kh],
                           a[mt][0], a[mt][1], a[mt][2], a[mt][3]);
            kq_ldsm_x4(bg_base + b_off[kh], bg[0], bg[1], bg[2], bg[3]);
            kq_ldsm_x4(bu_base + b_off[kh], bu[0], bu[1], bu[2], bu[3]);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    kq_mma_f16(accg[mt][nt], a[mt][0], a[mt][1], bg[nt * 2]);
                    kq_mma_f16(accg[mt][nt], a[mt][2], a[mt][3], bg[nt * 2 + 1]);
                    kq_mma_f16(accu[mt][nt], a[mt][0], a[mt][1], bu[nt * 2]);
                    kq_mma_f16(accu[mt][nt], a[mt][2], a[mt][3], bu[nt * 2 + 1]);
                }
            }
        }
        if (next) store(s ^ 1, kt + 1);
        __syncthreads();
    }

    const int g = lane >> 2, t2 = (lane & 3) * 2;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int m = wm + mt * 16 + g + half * 8;
            if (m >= block_size || rows[m] < 0) continue;
            const long long slot = (long long)blk * block_size + m;
            unsigned short* dst_row = ih + slot * intermediate;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int n = r0 + wn + nt * 8 + t2;
                if (n < intermediate) {
                    float g0 = accg[mt][nt][half * 2];
                    float g1 = accg[mt][nt][half * 2 + 1];
                    float u0 = accu[mt][nt][half * 2];
                    float u1 = accu[mt][nt][half * 2 + 1];
                    float v0 = (g0 / (1.0f + expf(-g0))) * u0;
                    float v1 = (g1 / (1.0f + expf(-g1))) * u1;
                    *(unsigned*)(dst_row + n) = kq_pack_f16x2(v0, v1);
                }
            }
        }
    }
}

// Down projection from fp16 intermediate (`ih`) -> weighted fp32 `partial`,
// M = 32 or 64 slots, BN = 128 output rows, 2x4 warps (each warp owns M/2 x 32).
//
// grid: (ceil(hidden / 128), expert_block_capacity), 256 threads.
template <int F, int M>
__device__ __forceinline__ void kq_down_fp16_impl(
    const unsigned char* __restrict__ down_q,
    const unsigned short* __restrict__ ih,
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
    constexpr int WM = M / 2;
    constexpr int MT = WM / 16;
    constexpr int WN = 32;
    constexpr int NT = WN / 8;

    __shared__ __align__(16) unsigned short As[2][M * KQ_FP16_BK];
    __shared__ __align__(16) unsigned short Wd[2][KQ_FP16_DOWN_BN * KQ_FP16_BK];
    __shared__ int rows[M];
    __shared__ int slot_flat[M];

    const int blk = blockIdx.y;
    const int e = expert_ids[blk];
    if (e < 0) return;
    const int numel = (*valid_tokens) * top_k;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = blockIdx.x * KQ_FP16_DOWN_BN;

    if (tid < M) {
        int flat = tid < block_size
            ? sorted_token_ids[(long long)blk * block_size + tid]
            : numel;
        slot_flat[tid] = flat;
        rows[tid] = flat < numel ? blk * block_size + tid : -1;
    }
    __syncthreads();

    const int a_row = tid >> 2;
    const int a_ch = tid & 3;
    const bool a_in = a_row < M;
    const int a_src_slot = a_in ? rows[a_row] : -1;
    const unsigned short* xa = a_src_slot >= 0
        ? (ih + (long long)a_src_slot * intermediate + a_ch * 8)
        : nullptr;
    const int a_st = a_in ? kq_sw(a_row, a_ch) : 0;

    // 128 output rows x 2 threads/row = 256 threads (WREP = 1).
    const int w_row = tid >> 1;
    const int w_sub = tid & 1;
    const int n_row = r0 + w_row;
    const bool w_live = n_row < hidden;
    const long long sbs_per_row = intermediate >> 8;
    const long long row_sb = ((long long)e * hidden + n_row) * sbs_per_row;
    const unsigned char* w_base = down_q + row_sb * kq_sb_bytes(F);

    uint4 ra = make_uint4(0, 0, 0, 0);
    KqWState wst;
    wst.rw = ra; wst.rsv = ra; wst.rhdr = ra; wst.fd = 0.0f; wst.fdmin = 0.0f;

    const int kblocks = intermediate >> 5;

    auto load = [&](int kt) {
        if (xa) ra = kq_ldg16(xa + kt * KQ_FP16_BK);
        if (w_live) kq_fp16_load_w<F>(w_base, kt, w_sub, wst);
    };
    auto store = [&](int s, int kt) {
        if (a_in) *(uint4*)(&As[s][a_st]) = ra;
        kq_fp16_store_w<F>(&Wd[s][0], w_row, w_sub, kt, w_live, wst);
    };

    float acc[MT][NT][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;

    const int wm = (warp >> 2) * WM;
    const int wn = (warp & 3) * WN;
    const int lj = lane >> 3, lr = lane & 7, sw = (lr >> 1) & 3;
    const unsigned a_lane = (unsigned)((wm + (lj & 1) * 8 + lr) * KQ_FP16_BK) * 2;
    const unsigned b_lane = (unsigned)((wn + (lj >> 1) * 8 + lr) * KQ_FP16_BK) * 2;
    unsigned a_off[2], b_off[2];
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        a_off[kh] = (unsigned)(((kh * 2 + (lj >> 1)) ^ sw) << 4);
        b_off[kh] = (unsigned)(((kh * 2 + (lj & 1)) ^ sw) << 4);
    }

    load(0);
    store(0, 0);
    __syncthreads();

    for (int kt = 0; kt < kblocks; ++kt) {
        const int s = kt & 1;
        const bool next = kt + 1 < kblocks;
        if (next) load(kt + 1);

        const unsigned a_base = kq_smem_addr(&As[s][0]) + a_lane;
        const unsigned b_base = kq_smem_addr(&Wd[s][0]) + b_lane;
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            unsigned a[MT][4], b[NT / 2][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                kq_ldsm_x4(a_base + mt * 16 * KQ_FP16_BK * 2 + a_off[kh],
                           a[mt][0], a[mt][1], a[mt][2], a[mt][3]);
            #pragma unroll
            for (int np = 0; np < NT / 2; ++np)
                kq_ldsm_x4(b_base + np * 16 * KQ_FP16_BK * 2 + b_off[kh],
                           b[np][0], b[np][1], b[np][2], b[np][3]);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    kq_mma_f16(acc[mt][nt], a[mt][0], a[mt][1], b[nt >> 1][(nt & 1) * 2]);
                    kq_mma_f16(acc[mt][nt], a[mt][2], a[mt][3], b[nt >> 1][(nt & 1) * 2 + 1]);
                }
        }
        if (next) store(s ^ 1, kt + 1);
        __syncthreads();
    }

    const int g = lane >> 2, t2 = (lane & 3) * 2;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int m = wm + mt * 16 + g + half * 8;
            if (m >= block_size) continue;
            const int flat = slot_flat[m];
            if (flat >= numel) continue;
            const float wt = topk_weights[flat];
            float* dst_row = partial + (long long)flat * hidden;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int n = r0 + wn + nt * 8 + t2;
                if (n < hidden) {
                    *(float2*)(dst_row + n) = make_float2(
                        wt * acc[mt][nt][half * 2],
                        wt * acc[mt][nt][half * 2 + 1]
                    );
                }
            }
        }
    }
}

extern "C" {

// Vectorized fp32 -> fp16 conversion for `n` elements (`n` multiple of 4).
__global__ void kq_f32_to_f16(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    long long n4
) {
    long long stride = (long long)gridDim.x * blockDim.x;
    const float4* s4 = (const float4*)src;
    uint2* d4 = (uint2*)dst;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        float4 v = s4[i];
        d4[i] = make_uint2(kq_pack_f16x2(v.x, v.y), kq_pack_f16x2(v.z, v.w));
    }
}

#define KQ_FFN_FP16(NAME, F_FIXED, M) \
    __global__ void __launch_bounds__(256, 2) NAME( \
        const unsigned char* __restrict__ gate_q, \
        const unsigned char* __restrict__ up_q, \
        int fg, \
        int fu, \
        const unsigned short* __restrict__ xh, \
        const int* __restrict__ sorted_token_ids, \
        const int* __restrict__ expert_ids, \
        const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, \
        unsigned short* __restrict__ ih \
    ) { \
        kq_ffn_fp16_impl<F_FIXED, M>(gate_q, up_q, fg, fu, xh, sorted_token_ids, expert_ids, \
                                     valid_tokens, top_k, block_size, hidden, intermediate, ih); \
    }

KQ_FFN_FP16(kq_ffn_fp16_q4k_m32,   KQ_Q4K,   32)
KQ_FFN_FP16(kq_ffn_fp16_q4k_m64,   KQ_Q4K,   64)
KQ_FFN_FP16(kq_ffn_fp16_q5k_m32,   KQ_Q5K,   32)
KQ_FFN_FP16(kq_ffn_fp16_q5k_m64,   KQ_Q5K,   64)
KQ_FFN_FP16(kq_ffn_fp16_q6k_m32,   KQ_Q6K,   32)
KQ_FFN_FP16(kq_ffn_fp16_q6k_m64,   KQ_Q6K,   64)
KQ_FFN_FP16(kq_ffn_fp16_iq4xs_m32, KQ_IQ4XS, 32)
KQ_FFN_FP16(kq_ffn_fp16_iq4xs_m64, KQ_IQ4XS, 64)
KQ_FFN_FP16(kq_ffn_fp16_dyn_m32,   -1,       32)
KQ_FFN_FP16(kq_ffn_fp16_dyn_m64,   -1,       64)

#define KQ_DOWN_FP16(NAME, F, M) \
    __global__ void __launch_bounds__(256, 2) NAME( \
        const unsigned char* __restrict__ down_q, \
        const unsigned short* __restrict__ ih, \
        const float* __restrict__ topk_weights, \
        const int* __restrict__ sorted_token_ids, \
        const int* __restrict__ expert_ids, \
        const int* __restrict__ valid_tokens, \
        int top_k, int block_size, int hidden, int intermediate, \
        float* __restrict__ partial \
    ) { \
        kq_down_fp16_impl<F, M>(down_q, ih, topk_weights, sorted_token_ids, expert_ids, \
                                valid_tokens, top_k, block_size, hidden, intermediate, partial); \
    }

KQ_DOWN_FP16(kq_down_fp16_q4k_m32,   KQ_Q4K,   32)
KQ_DOWN_FP16(kq_down_fp16_q4k_m64,   KQ_Q4K,   64)
KQ_DOWN_FP16(kq_down_fp16_q5k_m32,   KQ_Q5K,   32)
KQ_DOWN_FP16(kq_down_fp16_q5k_m64,   KQ_Q5K,   64)
KQ_DOWN_FP16(kq_down_fp16_q6k_m32,   KQ_Q6K,   32)
KQ_DOWN_FP16(kq_down_fp16_q6k_m64,   KQ_Q6K,   64)
KQ_DOWN_FP16(kq_down_fp16_iq4xs_m32, KQ_IQ4XS, 32)
KQ_DOWN_FP16(kq_down_fp16_iq4xs_m64, KQ_IQ4XS, 64)

}  // extern "C"
