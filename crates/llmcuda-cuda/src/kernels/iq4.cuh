// ---- IQ4_XS: the table and the engine's layout -----------------------------
//
// An IQ4_XS superblock (136 bytes, 256 weights) is the file's: the fp16
// scale `d`, 16 bits of the sub-blocks' high scale bits, four bytes of
// their low nibbles, then 16 bytes of 4-bit indices a sub-block of 32. The
// file puts element `e` and `e + 16` of a sub-block in one byte; the engine
// holds the indices in sequence order instead (`hgemm::iq4xs_sequential`,
// at load): byte `b` of a sub-block holds elements `2 b` (low nibble) and
// `2 b + 1`. A word is then eight adjacent weights, so its table values are
// two words of int8 that meet four adjacent activations each, with no
// shuffle between the lookup and the product.
//
// Shared by `hgemm` and `muse` (both concatenate it into their source).

// `kvalues_iq4nl` (llama.cpp's `ggml-common.h`), four int8 a word.
#define IQ4_T0 0xBFAD9881u  // -127 -104  -83  -65
#define IQ4_T1 0xF6EADDCFu  //  -49  -35  -22  -10
#define IQ4_T2 0x26190D01u  //    1   13   25   38
#define IQ4_T3 0x71594535u  //   53   69   89  113

__device__ __forceinline__ unsigned iq4_prmt(unsigned a, unsigned b, unsigned s) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// Eight indices (nibble `n` of `q` is weight `n`) to their table values:
// weights 0..3 in `lo`, 4..7 in `hi`, a byte each. A `prmt` selects from
// eight bytes by a selector's low three bits -- its fourth asks for the
// sign to be replicated, so the indices are masked to three -- once from
// each half of the table; a third picks between them by the index's top
// bit (llama.cpp's `get_int_from_table_16`, `ggml-cuda/vecdotq.cuh`).
__device__ __forceinline__ void iq4_lookup8(unsigned q, unsigned& lo, unsigned& hi) {
    const unsigned q7 = q & 0x77777777u;
    const unsigned sel = ((q >> 1) & 0x44444444u) | 0x32103210u;
    const unsigned q7h = q7 >> 16, selh = sel >> 16;
    lo = iq4_prmt(iq4_prmt(IQ4_T0, IQ4_T1, q7), iq4_prmt(IQ4_T2, IQ4_T3, q7), sel);
    hi = iq4_prmt(iq4_prmt(IQ4_T0, IQ4_T1, q7h), iq4_prmt(IQ4_T2, IQ4_T3, q7h), selh);
}

// Sub-block `j`'s six-bit multiplier less 32, from the superblock's first
// eight bytes as two words: `h0` = d | scales_h << 16, `h1` = scales_l.
__device__ __forceinline__ int iq4_scale(unsigned h0, unsigned h1, int j) {
    const unsigned low = (h1 >> (4 * j)) & 15u;
    const unsigned high = (h0 >> (16 + 2 * j)) & 3u;
    return (int)(low | (high << 4)) - 32;
}
