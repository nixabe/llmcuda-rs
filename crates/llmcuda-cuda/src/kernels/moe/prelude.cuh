// Tile shape. Mirrored by `TILE_M` / `TILE_K` / `TILE_ROWS` on the Rust side,
// which size the shared memory and the grid.
// Experts one lane of the routing warp can hold in registers. 16 covers 512
// experts; the launch path rejects anything wider.
#define Q6K_SB 224
#define MOE_SHARED_WARPS 4
#define MOE_ROUTE_LANE_EXPERTS 16
#define MOE_TM   16
#define MOE_TK   128
#define MOE_TN   4
#define MOE_ROWS 8
#define GEMM_THREADS_CU (MOE_ROWS * 32)
// Contraction passes a decode GEMV issues before consuming any of them.
//
// The loops are bounded by runtime `hidden` / `intermediate`, so ptxas cannot
// unroll them: without this each thread keeps one weight tile in flight, a
// memory-parallelism bound that held these kernels at a third of the
// streaming roofline while the LM head's GEMV reached 89%.
//
// The gate/up kernels keep their own literal 2: they dequantize two matrices
// a pass, so already have two streams, and four measured worse there.
#define MOE_DOWN_UNROLL 4

// Derived: activation floats each thread stages per pass, and the tile-row
// stride between the rows one thread owns. Compile-time so the staging loops
// unroll and hold their prefetch in registers.
#define MOE_MSTEP ((MOE_ROWS * 32) / MOE_TK)
#define MOE_STAGE (MOE_TM / MOE_MSTEP)

// The device helpers below are templates, so they sit outside the kernels'
// `extern "C"` block.

// Two little-endian bytes as an IEEE half, widened to float.
//
// Copied from `kernels/dequant.rs`. NVRTC has no include path, so
// `__half2float` is unavailable; `cvt.f32.f16` is the conversion it lowers
// to, which keeps the widening bit-identical to the host's.
__device__ __forceinline__ float load_half_le(const unsigned char* p) {
    unsigned short bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

// The same conversion for a half already in a register: the staging loop
// fetches a Q6_K superblock's delta in the same warp instruction as its `qh`
// and sub-scales (one lane's two bytes of a twenty-one-lane load).
__device__ __forceinline__ float half_bits_to_float(unsigned short bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

// The Q6_K reconstruction. The multiply order `(d * scale) * q` is
// load-bearing and matches the scalar reference operand for operand;
// `d * (scale * q)` rounds differently and would cost bit-identical weights.
//
// Pre-folding `d * (float)sc[si]` by hand was tried for
// `moe_expert_ffn_gemv`: `cuobjdump -sass` showed byte-identical code, since
// ptxas already hoists it (see "The MoE decode GEMV, re-measured" in
// `docs/BENCHMARKS.md`). This form stays for legibility.
__device__ __forceinline__ float q6k_value(float d, const signed char* sc, int si, int raw) {
    return d * (float)sc[si] * (float)(raw - 32);
}

// The Q8_0 reconstruction, same reasoning.
__device__ __forceinline__ float q8_0_value(signed char q, float d) {
    return (float)q * d;
}

// Unpack the MOE_TK consecutive Q6_K elements starting at `i0`. Warp lane L
// owns the **four consecutive** elements 4L .. 4L+3.
//
// Two things ride on "consecutive" rather than the stride-32 assignment the
// standalone dequant kernel uses:
//
// 1. The superblock header is hoisted. Per-element flat indexing re-reads
//    the fp16 delta and scale pointer every element, 2,048 redundant header
//    loads per weight row per token. `i0` is a multiple of 128, so the tile
//    lies in one 128-element half of one superblock: `half`, `sc` and `d`
//    are read once, and four consecutive `l` never cross a 16-element scale
//    boundary, so `si` is constant across all four.
// 2. The lane's four activations are contiguous in shared memory, so the
//    inner product loads them as one `LDS.128` instead of four `LDS.32`.
//    Shared-load issue was the measured limiter of the stride-32 form.
//
// Mapping (`kernels/dequant.rs`, inverted): flat index r in a superblock is
// half = r/128, group = (r%128)/32, l = r%32. Over this tile half is fixed,
// group is `lane / 8`, and l runs 4*(lane%8) .. +3.
template<bool ALIGNED_DELTA>
__device__ __forceinline__ void dequant_tile_q6k_impl(
    const unsigned char* __restrict__ src, long long i0, int wlane, float* out
) {
    const unsigned char* base = src + (i0 >> 8) * Q6K_SB;
    int half = (int)((i0 >> 7) & 1);
    const unsigned char* ql = base + half * 64;
    const unsigned char* qh = base + 128 + half * 32;
    const signed char*   sc = (const signed char*)(base + 192 + half * 8);
    float d = ALIGNED_DELTA
        ? half_bits_to_float(*(const unsigned short*)(base + 208))
        : load_half_le(base + 208);

    int grp = wlane >> 3;
    int l   = (wlane * 4) & 31;
    int si  = (l >> 4) + 2 * grp;
    // Groups 1 and 3 live in the second 32 bytes of the half's `ql`; groups
    // 2 and 3 take the high nibble rather than the low one.
    const unsigned char* qlp = ql + ((grp & 1) ? l + 32 : l);
    int shift = 2 * grp;

    // One 32-bit load each, legal because of the *device* superblock stride:
    // the file's 210-byte stride is word-aligned only for even superblocks,
    // but `Q6K_SB` is 224, a multiple of 16, so every superblock base and
    // every field in one is word-aligned (`l` is a multiple of 4, as are
    // `half * 64` and `128 + half * 32`). Halves the load instructions of the
    // one-token expert GEMV's inner loop, which is 17% of a decode step.
    unsigned int qlw = *(const unsigned int*)(qlp);
    unsigned int qhw = *(const unsigned int*)(qh + l);

    // Unpack all four codes at word width: a lane's four elements take the
    // same nibble of `ql` and the same bit pair of `qh` in four bytes, so one
    // mask over the word serves all four.
    //
    // Both shifts are safe across byte lanes: `(qlw >> 4) & 0x0F0F0F0F`
    // takes bits 4..7 of each byte, and `shift` is 0, 2, 4 or 6 so
    // `(qhw >> shift) & 0x03030303` takes bits `shift..shift+1`; neither
    // pulls a bit in from the byte above.
    //
    // The decode-shape callers are bound by the integer pipe, not DRAM:
    // `moe_expert_ffn_gemv` moved its weights at 43% of the card's streaming
    // roofline while the LM head's GEMV reached 82%, because Q6_K costs
    // about nine integer instructions per element to unpack where Q8_0 costs
    // none. `raw` is the same integer, so every weight is bit-identical.
    unsigned int lo4 = (grp < 2) ? (qlw & 0x0F0F0F0Fu) : ((qlw >> 4) & 0x0F0F0F0Fu);
    unsigned int raw4 = lo4 | (((qhw >> shift) & 0x03030303u) << 4);

    #pragma unroll
    for (int t = 0; t < MOE_TN; ++t) {
        int raw = (int)((raw4 >> (8 * t)) & 0xFFu);
        out[t] = q6k_value(d, sc, si, raw);
    }
}

__device__ __forceinline__ void dequant_tile_q6k(
    const unsigned char* __restrict__ src, long long i0, int wlane, float* out
) {
    dequant_tile_q6k_impl<false>(src, i0, wlane, out);
}

// The same tile in Q8_0. A Q8_0 block *is* 32 elements, so a lane's four
// consecutive elements always share one block and its fp16 delta is read
// once for all four.
//
// Reading the code as `signed char` is load-bearing: the quants are int8 on
// disk, and reading them unsigned flips the sign of roughly half of every
// tensor while leaving magnitudes plausible.
__device__ __forceinline__ void dequant_tile_q8_0_wide(
    const unsigned char* __restrict__ src, long long i0, int wlane, float* out
) {
    const unsigned char* base = src + ((i0 >> 5) + (wlane >> 3)) * 34;
    float d = load_half_le(base);
    int first = (wlane * 4) & 31;

    // The 34-byte block stride is only two-byte aligned, so a uint load here
    // would be misaligned every other block: two aligned 16-bit loads.
    const unsigned char* qp = base + 2 + first;
    unsigned int q4 = (unsigned int)(*(const unsigned short*)qp)
        | ((unsigned int)(*(const unsigned short*)(qp + 2)) << 16);

    #pragma unroll
    for (int t = 0; t < MOE_TN; ++t) {
        signed char q = (signed char)(q4 >> (8 * t));
        out[t] = q8_0_value(q, d);
    }
}


