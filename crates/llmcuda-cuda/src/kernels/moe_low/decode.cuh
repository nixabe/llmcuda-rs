// -------------------------------------------------------------------------
// Weights out of a packed stack (`pack.rs`, which has the layout's reasons).
// -------------------------------------------------------------------------
//
// An expert is tiles of 32 rows; a tile is its superblocks in turn; a
// superblock of a tile is planes, and all but a row's own header are split
// by quarter: record `(q, row)` has elements `64 q ..` of the row's 256, two
// sub-blocks of 32, and is what one thread loads. A weight of every IQ
// format is `d * step * v` with `v` a signed codebook value, and of Q4_K
// `d * step * v - dmin * m`; of MXFP4 a power of two times `v`; of Q6_K
// `d * step * v` with a `v` of six bits and a signed step for every sixteen.

#define ML_TILE 32

__host__ __device__ constexpr int ml_superblock(int f) {
    return f == ML_IQ2XXS ? 66 : f == ML_IQ2S ? 82 : f == ML_IQ3XXS ? 98
         : f == ML_IQ3S ? 110 : f == ML_Q4K ? 144 : f == ML_Q6K ? 210 : 136;
}

// Whether a format's weights come out of a codebook, by sign and magnitude.
__host__ __device__ constexpr bool ml_coded(int f) { return f < ML_IQ4XS; }
// Whether the halves of a sub-block have a scale each.
__host__ __device__ constexpr bool ml_halved(int f) { return f == ML_IQ2S || f == ML_Q6K; }

// A record as loaded: the codebook indices end to end (`ml_code`) or the
// nibbles, a sign word a sub-block, scales, and `d`; `h` is the header of a
// four-bit format, or Q6_K's high bits.
struct MlRec {
    unsigned c[8];
    unsigned s[2];
    unsigned scales;
    uint4 h;
    unsigned half;
    float d;
};

// The tile of row `r` of expert `e`, in a stack of `ROWS` by `COLS` experts.
template<int F, int ROWS, int COLS>
__device__ __forceinline__ const unsigned char* ml_tile(
    const unsigned char* __restrict__ stack, int e, int r
) {
    constexpr long long TILE = (long long)(COLS / 256) * ML_TILE * ml_superblock(F);
    return stack + (long long)(e * (ROWS / ML_TILE) + (r >> 5)) * TILE;
}

__device__ __forceinline__ unsigned ml_ldg1(const unsigned char* p) {
    unsigned v;
    asm volatile("ld.global.nc.L2::128B.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// Record `(q, row)` of superblock `sb` of a tile.
template<int F>
__device__ __forceinline__ void ml_rec(
    const unsigned char* __restrict__ tile, int sb, int q, int row, MlRec& w
) {
    constexpr int PLANE = 4 * ML_TILE;
    const unsigned char* x = tile + sb * (ML_TILE * ml_superblock(F));
    const int at = q * ML_TILE + row;
    const uint4 v = kq_ldg16(x + at * 16);
    w.c[0] = v.x; w.c[1] = v.y;
    if constexpr (F == ML_IQ2XXS || F == ML_IQ2S) {
        w.s[0] = v.z; w.s[1] = v.w;
    } else {
        w.c[2] = v.z; w.c[3] = v.w;
    }
    x += PLANE * 16;
    if constexpr (F == ML_IQ2S) {
        w.c[2] = *(const unsigned*)(x + at * 4);
        x += PLANE * 4;
    } else if constexpr (F == ML_IQ3XXS || F == ML_IQ3S) {
        const uint2 s = kq_ldg8_a8(x + at * 8);
        w.s[0] = s.x; w.s[1] = s.y;
        x += PLANE * 8;
        if constexpr (F == ML_IQ3S) {
            w.c[4] = kq_ldg2((const unsigned short*)(x + at * 2));
            x += PLANE * 2;
            w.scales = ml_ldg1(x + at);
            x += PLANE;
        }
    } else if constexpr (!ml_coded(F)) {
        const uint4 u = kq_ldg16(x + at * 16);
        w.c[4] = u.x; w.c[5] = u.y; w.c[6] = u.z; w.c[7] = u.w;
        x += PLANE * 16;
    }
    if constexpr (F == ML_IQ4XS || F == ML_MXFP4) {
        const uint2 h = kq_ldg8_a8(x + row * 8);
        w.h = make_uint4(h.x, h.y, 0, 0);
    } else if constexpr (F == ML_Q4K) {
        w.h = kq_ldg16(x + row * 16);
    } else if constexpr (F == ML_Q6K) {
        w.h = kq_ldg16(x + at * 16);
        x += PLANE * 16;
        w.scales = *(const unsigned*)(x + at * 4);
        w.half = kq_ldg2((const unsigned short*)(x + PLANE * 4 + row * 2));
    } else {
        w.half = kq_ldg2((const unsigned short*)(x + row * 2));
    }
}

// Half `i` of a record without a codebook, a sub-block: its codes to
// `w.c[0..4]`, and Q6_K's high bits to `w.h.x` and `w.h.y`. What is of both
// halves comes with the first: the scales and the row's header, which of
// MXFP4 are the two bytes in `scales`.
template<int F>
__device__ __forceinline__ void ml_half_rec(
    const unsigned char* __restrict__ tile, int sb, int q, int row, int i, MlRec& w
) {
    static_assert(!ml_coded(F), "indices of a codebook cross the middle");
    constexpr int PLANE = 4 * ML_TILE, PAST = 2 * PLANE * 16;
    const unsigned char* x = tile + sb * (ML_TILE * ml_superblock(F));
    const int at = q * ML_TILE + row;
    const uint4 v = kq_ldg16(x + (i * PLANE + at) * 16);
    w.c[0] = v.x; w.c[1] = v.y; w.c[2] = v.z; w.c[3] = v.w;
    if constexpr (F == ML_Q6K) {
        const uint2 h = kq_ldg8_a8(x + PAST + at * 16 + i * 8);
        w.h = make_uint4(h.x, h.y, 0, 0);
    }
    if (i > 0) return;
    if constexpr (F == ML_Q4K) {
        w.h = kq_ldg16(x + PAST + row * 16);
    } else if constexpr (F == ML_MXFP4) {
        w.scales = kq_ldg2((const unsigned short*)(x + PAST + row * 8 + 2 * q));
    } else if constexpr (F == ML_IQ4XS) {
        const uint2 h = kq_ldg8_a8(x + PAST + row * 8);
        w.h = make_uint4(h.x, h.y, 0, 0);
    } else {
        w.scales = *(const unsigned*)(x + PAST + PLANE * 16 + at * 4);
        w.half = kq_ldg2((const unsigned short*)(x + PAST + PLANE * 20 + row * 2));
    }
}

// What of a record is not as it was loaded. Apart from the loading, because
// a record is loaded a step before its use and the first instruction to read
// it waits for it.
template<int F>
__device__ __forceinline__ void ml_settle(MlRec& w) {
    if constexpr (F == ML_IQ2S) w.scales = w.c[2] >> 16;
    if constexpr (ml_coded(F) || F == ML_Q6K) w.d = ml_half((unsigned short)w.half);
}

// Index `n` of a record as a byte offset into a table of `1 << SHIFT` bytes
// an entry: one shift, over two words where the index crosses them, and one
// mask.
template<int F, int SHIFT = F == ML_IQ2XXS || F == ML_IQ2S ? 3 : 2>
__device__ __forceinline__ unsigned ml_code(const MlRec& w, int n) {
    constexpr int BITS = F == ML_IQ2S ? 10 : F == ML_IQ3S ? 9 : 8;
    const int at = n * BITS, i = at >> 5, b = at & 31;
    const unsigned mask = ((1u << BITS) - 1u) << SHIFT;
    if (b < SHIFT) return (w.c[i] << (SHIFT - b)) & mask;
    if (b + BITS <= 32) return (w.c[i] >> (b - SHIFT)) & mask;
    return __funnelshift_r(w.c[i], w.c[i + 1], b - SHIFT) & mask;
}

// IQ2's codebooks have three magnitudes, 8, 25 and 43.
__host__ __device__ constexpr bool ml_iq2(int f) { return f == ML_IQ2XXS || f == ML_IQ2S; }

// The sign word of sub-block `i`: IQ2's element `8 m + b` at bit `4 b + m`,
// IQ3's `4 k + b` at bit `8 b + 7 - k`. A format of seven signs in eight
// keeps its scale in the eighth's places, which the others' parity fills.
template<int F>
__device__ __forceinline__ unsigned ml_signs(const MlRec& w, int i) {
    const unsigned s = w.s[i];
    if constexpr (F == ML_IQ2XXS) {
        const unsigned kept = s & 0x0FFFFFFFu;
        unsigned x = kept ^ (kept >> 16);
        x ^= x >> 8;
        return kept | ((x ^ (x >> 4)) << 28);
    } else if constexpr (F == ML_IQ3XXS) {
        const unsigned kept = s & 0xAAFFFFFFu;
        unsigned x = kept ^ (kept >> 16);
        x ^= x >> 8;
        return kept | (((x ^ (x << 1)) & 0xAAu) << 23);
    } else {
        return s;
    }
}

// Twice the scale of half `n` of sub-block `i`, of the formats with a
// codebook; the step is one more. IQ2_S has a scale a half.
template<int F>
__device__ __forceinline__ unsigned ml_scale2(const MlRec& w, int i, int n) {
    if constexpr (F == ML_IQ2XXS) {
        return (w.s[i] >> 27) & 30u;
    } else if constexpr (F == ML_IQ3XXS) {
        // Bits 0, 2, 1 and 3 of it stand two apart: nine times them has the
        // four together.
        return ((((w.s[i] >> 24) & 0x55u) * 9u) >> 2) & 30u;
    } else {
        const int at = F == ML_IQ2S ? 8 * i + 4 * n : 4 * i;
        return (at == 0 ? w.scales << 1 : w.scales >> (at - 1)) & 30u;
    }
}

// What the halves of sub-block `i` (the `j`-th of the row's eight) multiply
// their weights by, over `d`'s; and Q4_K's `dmin * m`.
template<int F>
__device__ __forceinline__ void ml_steps(
    const MlRec& w, int i, int j, float scale, float step[2], float& low
) {
    low = 0.0f;
    if constexpr (F == ML_IQ4XS) {
        const unsigned ls = ((w.h.y >> (4 * j)) & 15u) | (((w.h.x >> (16 + 2 * j)) & 3u) << 4);
        step[0] = step[1] = ml_half((unsigned short)w.h.x) * scale * (kq_small(ls) - 32.0f);
    } else if constexpr (F == ML_MXFP4) {
        // `GGML_E8M0_TO_FP32_HALF` (`ggml-impl.h`): the table's values are
        // twice the format's.
        const int e = ((j < 4 ? w.h.x : w.h.y) >> (8 * (j & 3))) & 255;
        step[0] = step[1] = __int_as_float(e < 2 ? 0x00200000 << e : (e - 1) << 23) * scale;
    } else if constexpr (F == ML_Q4K) {
        // `get_scale_min_k4` (`ggml-quants.c`).
        const int sh = 8 * (j & 3);
        const unsigned b0 = (w.h.y >> sh) & 255u, b1 = (w.h.z >> sh) & 255u, b2 = (w.h.w >> sh) & 255u;
        const unsigned sc = j < 4 ? (b0 & 63u) : ((b2 & 15u) | ((b0 >> 6) << 4));
        const unsigned mn = j < 4 ? (b1 & 63u) : ((b2 >> 4) | ((b1 >> 6) << 4));
        step[0] = step[1] = ml_half((unsigned short)w.h.x) * scale * kq_small(sc);
        low = ml_half((unsigned short)(w.h.x >> 16)) * scale * kq_small(mn);
    } else if constexpr (F == ML_Q6K) {
        // `ml_values` has four times the weight's code.
        const float d = w.d * (scale * 0.25f);
        #pragma unroll
        for (int n = 0; n < 2; ++n)
            step[n] = d * (float)(int)(signed char)(w.scales >> (16 * i + 8 * n));
    } else {
        constexpr float UNIT = F == ML_IQ2XXS || F == ML_IQ2S ? 0.125f : F == ML_IQ3XXS ? 0.25f : 1.0f;
        const float d = w.d * (scale * UNIT);
        step[0] = d * kq_small(ml_scale2<F>(w, i, 0) | 1u);
        step[1] = F == ML_IQ2S ? d * kq_small(ml_scale2<F>(w, i, 1) | 1u) : step[0];
    }
}

// First byte of each codebook. Mirror `codebooks.rs`.
__host__ __device__ constexpr int ml_book(int f) {
    return 4 * (f == ML_IQ2XXS ? 0 : f == ML_IQ2S ? 512 : f == ML_IQ3XXS ? 2560 : 2816);
}

// Eight codes of a format without a codebook as two words of a byte each:
// the signed table values of IQ4_XS and MXFP4, Q4_K's codes, or Q6_K's less
// 32 times four, signed: six bits of two's complement in the top of their
// byte. `c` has their nibbles, and `h` the high bits of Q6_K's, whose eight
// is the `m`-th of its sub-block.
template<int F>
__device__ __forceinline__ void ml_codes(unsigned c, unsigned h, int m, unsigned g[2]) {
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        if constexpr (F == ML_Q6K) {
            const int up = 6 - 2 * (2 * (m & 1) + n);
            g[n] = ((n == 0 ? c << 2 : c >> 2) & 0x3C3C3C3Cu) | ((h << up) & 0xC0C0C0C0u);
        } else if constexpr (F == ML_Q4K) {
            g[n] = (c >> (4 * n)) & 0x0F0F0F0Fu;
        } else {
            constexpr bool MX = F == ML_MXFP4;
            const unsigned T0 = MX ? 0x03020100u : 0xBFAD9881u, T1 = MX ? 0x0C080604u : 0xF6EADDCFu;
            const unsigned T2 = MX ? 0xFDFEFF00u : 0x26190D01u, T3 = MX ? 0xF4F8FAFCu : 0x71594535u;
            const unsigned x = (c >> (16 * n)) & 0xFFFFu;
            g[n] = __byte_perm(__byte_perm(T0, T1, x & 0x7777u), __byte_perm(T2, T3, x & 0x7777u),
                               0x3210u | ((x & 0x8888u) >> 1));
        }
    }
}

// Words `2 m` and `2 m + 1` of sub-block `i`, eight weights before their
// signs, a byte each: codebook magnitudes out of `book`, or as `ml_codes`.
template<int F>
__device__ __forceinline__ void ml_values(
    const MlRec& w, int i, int m, const unsigned char* book, unsigned g[2]
) {
    if constexpr (F == ML_IQ2XXS || F == ML_IQ2S) {
        const uint2 e = *(const uint2*)(book + ml_code<F>(w, 4 * i + m));
        g[0] = e.x;
        g[1] = e.y;
    } else if constexpr (ml_coded(F)) {
        g[0] = *(const unsigned*)(book + ml_code<F>(w, 8 * i + 2 * m));
        g[1] = *(const unsigned*)(book + ml_code<F>(w, 8 * i + 2 * m + 1));
    } else {
        const unsigned h = i == 0 ? (m < 2 ? w.h.x : w.h.y) : (m < 2 ? w.h.z : w.h.w);
        ml_codes<F>(w.c[4 * i + m], h, m, g);
    }
}

// Word `k` of a sub-block's magnitudes with its signs, as signed bytes. The
// shift puts the four signs at the tops of the bytes and `prmt` spreads
// them; a magnitude is never zero, so the ones two's complement adds cannot
// carry out of their bytes, and the ones are the mask over 255.
__device__ __forceinline__ unsigned ml_signed4(unsigned g, unsigned signs, int k) {
    unsigned m;
    asm("prmt.b32 %0, %1, %1, 47768;" : "=r"(m) : "r"(signs << k));
    return m * 0xFEFEFEFFu + (g ^ m);
}

// Codebooks in a block's shared memory, one format's, then another's: the
// device's bytes; or, as `codes`, an IQ2 entry in a word of eight of four
// bits. Its magnitudes are 0, 1 and 2 over their fourth bit, and half the
// bytes to read are half to collide in the banks.
__host__ __device__ constexpr int ml_book_bytes(int f) {
    return f == ML_IQ2XXS ? 2048 : f == ML_IQ2S ? 8192 : f == ML_IQ3XXS ? 1024 : f == ML_IQ3S ? 2048 : 0;
}
__host__ __device__ constexpr int ml_held_bytes(int f, bool codes) {
    return ml_book_bytes(f) / (codes && ml_iq2(f) ? 2 : 1);
}
__host__ __device__ constexpr int ml_shared_book(int a, int b, bool codes) {
    const int bytes = ml_held_bytes(a, codes) + (a == b ? 0 : ml_held_bytes(b, codes));
    return bytes == 0 ? 16 : bytes;
}

// Four bytes of an IQ2 entry as codes.
__device__ __forceinline__ unsigned ml_codes4(unsigned g) {
    g = (g >> 4) & 0x03030303u;
    g = (g | (g >> 4)) & 0x00FF00FFu;
    return (g | (g >> 8)) & 0xFFFFu;
}

template<int F, bool CODES>
__device__ __forceinline__ void ml_fill_book(const unsigned char* __restrict__ cb, unsigned char* book) {
    for (int at = threadIdx.x; at < ml_book_bytes(F) / 16; at += blockDim.x) {
        const uint4 g = kq_ldg16(cb + ml_book(F) + 16 * at);
        if constexpr (CODES && ml_iq2(F)) {
            ((uint2*)book)[at] = make_uint2(ml_codes4(g.x) | ml_codes4(g.y) << 16,
                                            ml_codes4(g.z) | ml_codes4(g.w) << 16);
        } else {
            ((uint4*)book)[at] = g;
        }
    }
}

// Fills them, all of a block's threads calling. Returns the second's.
template<int FA, int FB, bool CODES>
__device__ __forceinline__ unsigned char* ml_fill_books(
    const unsigned char* __restrict__ cb, unsigned char* book
) {
    unsigned char* const second = book + (FA == FB ? 0 : ml_held_bytes(FA, CODES));
    ml_fill_book<FA, CODES>(cb, book);
    if (FA != FB) ml_fill_book<FB, CODES>(cb, second);
    if (ml_coded(FA) || ml_coded(FB)) __syncthreads();
    return second;
}

// A thread's part of two formats' books, asked for before it is known what
// they are needed for, and put in shared memory once something else has been
// asked for as well.
template<int FA, int FB, int THREADS>
struct MlBooks {
    __host__ __device__ static constexpr int per(int f) { return (ml_book_bytes(f) / 16 + THREADS - 1) / THREADS; }
    static constexpr int NA = per(FA), NB = FA == FB ? 0 : per(FB);
    // Whether there is any: the block synchronizes behind `store` then.
    static constexpr bool HELD = NA + NB > 0;
    uint4 a[NA + 1], b[NB + 1];

    __device__ __forceinline__ void load(const unsigned char* __restrict__ cb) {
        #pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int at = threadIdx.x + i * THREADS;
            if (at < ml_book_bytes(FA) / 16) a[i] = kq_ldg16(cb + ml_book(FA) + 16 * at);
        }
        #pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int at = threadIdx.x + i * THREADS;
            if (at < ml_book_bytes(FB) / 16) b[i] = kq_ldg16(cb + ml_book(FB) + 16 * at);
        }
    }
    template<int F>
    __device__ __forceinline__ void put(const uint4& g, int at, unsigned char* book) const {
        if (at >= ml_book_bytes(F) / 16) return;
        if constexpr (ml_iq2(F)) {
            ((uint2*)book)[at] = make_uint2(ml_codes4(g.x) | ml_codes4(g.y) << 16,
                                            ml_codes4(g.z) | ml_codes4(g.w) << 16);
        } else {
            ((uint4*)book)[at] = g;
        }
    }
    __device__ __forceinline__ void store(unsigned char* book) const {
        #pragma unroll
        for (int i = 0; i < NA; ++i) put<FA>(a[i], threadIdx.x + i * THREADS, book);
        #pragma unroll
        for (int i = 0; i < NB; ++i) put<FB>(b[i], threadIdx.x + i * THREADS, second(book));
    }
    __device__ __forceinline__ static unsigned char* second(unsigned char* book) {
        return book + (FA == FB ? 0 : ml_held_bytes(FA, true));
    }
};
