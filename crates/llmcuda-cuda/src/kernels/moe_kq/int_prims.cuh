// -------------------------------------------------------------------------
// The narrow pass on integer dot products, activations at 22 bits.
// -------------------------------------------------------------------------
//
// llama.cpp's decode shape (`ggml/src/ggml-cuda/mmvq.cu`,
// `mul_mat_vec_q_moe`, and `vecdotq.cuh`, `vec_dot_q4_K_q8_1`,
// `vec_dot_q5_K_q8_1` and `vec_dot_iq4_xs_q8_1`): a
// thread contracts its weights four an instruction against activations
// quantized a block of 32, and no shared memory or barrier is involved. Its
// activations are int8; these are 22-bit integers, a signed high byte of
// six bits and two unsigned bytes under it, so a contraction is three
// `dp4a` where it has one and an activation is rounded at 2^-21 of its
// block's largest where its is rounded at 2^-7. Twenty-two is the most at
// which the eight weights a thread sums at once stay inside an int for
// every format (8 * 127 * 2^21 < 2^31; IQ4_XS sums sixteen, whose planes are
// combined in fp32, `kq_value_wide`). At sixteen bits the kernels were a
// tenth faster and their error fifty times the fp32 kernels', enough to
// fail the gate's relative bound on an output near zero. The integer sums
// are exact; a row's value is their combination in fp32.
//
// Q4_K, Q5_K and IQ4_XS. Q6_K's down projection stays on `kq_row_dot`: a
// thread has eight of its weights for four loads, and in this form it
// measured 82 us a layer at three sequences against 72.
//
// `kq_row_dot`'s fp32 form spends about seven instructions a weight, most
// of them on turning an index into a float and on a trip's scales, and ran
// at 45% of the card's streaming rate; this spends about two, and is bound
// by its loads.

// Signed bytes against signed, signed against unsigned, unsigned against
// unsigned: `c + sum a[i] * b[i]`.
__device__ __forceinline__ int kq_dp4a_ss(unsigned int a, unsigned int b, int c) {
    int v;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c));
    return v;
}
__device__ __forceinline__ int kq_dp4a_su(unsigned int a, unsigned int b, int c) {
    int v;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(v) : "r"(a), "r"(b), "r"(c));
    return v;
}

// A sum of weights against activations, a part a byte plane: the value is
// `65536 h + 256 m + l`.
struct KqSum { int h, m, l; };

// Four more weights, as signed bytes, against four activations. (An index
// of at most 127 is its own signed byte.)
__device__ __forceinline__ KqSum kq_dot4(
    unsigned int w, unsigned int xh, unsigned int xm, unsigned int xl, KqSum c
) {
    c.h = kq_dp4a_ss(w, xh, c.h);
    c.m = kq_dp4a_su(w, xm, c.m);
    c.l = kq_dp4a_su(w, xl, c.l);
    return c;
}

// The sum's value as a float. It fits an int; the parts are combined
// unsigned because the high one alone need not.
__device__ __forceinline__ float kq_value(KqSum s) {
    return (float)(int)(((unsigned int)s.h << 16) + ((unsigned int)s.m << 8) + (unsigned int)s.l);
}

// The same of twice the weights, whose value can pass 2^31: its high plane's
// part and its lower two's, each exact as an int, combined in fp32.
__device__ __forceinline__ float kq_value_wide(KqSum s) {
    return __fmaf_rn((float)s.h, 65536.0f, (float)(s.m * 256 + s.l));
}

// A small non-negative integer as a float without an int-to-float
// conversion: it is the mantissa of 2^23.
__device__ __forceinline__ float kq_small(unsigned int v) {
    return __uint_as_float(0x4B000000u | v) - 8388608.0f;
}

// Sixteen table bytes selected by the eight nibbles of `q4`, in the
// nibbles' order: `__byte_perm` selects with three bits, so the fourth
// chooses between two selections. llama.cpp's `get_int_from_table_16`
// (`vecdotq.cuh`), without its final split into even and odd nibbles.
__device__ __forceinline__ void kq_table16(unsigned int q4, unsigned int* lo4, unsigned int* hi4) {
    // IQ4_XS's values, -127 .. 113, as bytes.
    const unsigned int T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;
    unsigned int sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    unsigned int t[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        unsigned int low = __byte_perm(T0, T1, q4 >> (16 * i));
        unsigned int high = __byte_perm(T2, T3, q4 >> (16 * i));
        t[i] = __byte_perm(low, high, sel >> (16 * i));
    }
    // Even nibbles are the bytes' low halves, odd their high.
    *lo4 = __byte_perm(t[0], t[1], 0x6420);
    *hi4 = __byte_perm(t[0], t[1], 0x7531);
}

