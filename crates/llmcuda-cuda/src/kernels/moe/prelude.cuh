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
// These loops are bounded by `hidden` or `intermediate`, both runtime values,
// so ptxas cannot unroll them on its own: the next pass's dequantization
// cannot issue until this pass's arithmetic has freed its registers, and each
// thread keeps one weight tile in flight. That is a memory-parallelism bound
// rather than a bandwidth one, and it is why these kernels sat at a third of
// the streaming roofline while the LM head's own GEMV reached 89%.
//
// The gate/up kernels keep their own literal 2 -- they dequantize two matrices
// a pass, so they already had two independent streams before any unrolling,
// and four measured worse there. The down projections have one stream and need
// this.
#define MOE_DOWN_UNROLL 4

// Derived: activation floats each thread stages per pass, and the tile-row
// stride between the rows one thread owns. Both are compile-time so the
// staging loops unroll and hold their prefetch in registers.
#define MOE_MSTEP ((MOE_ROWS * 32) / MOE_TK)
#define MOE_STAGE (MOE_TM / MOE_MSTEP)

// The device helpers below are C++ templates, so they cannot live inside the
// `extern "C"` block the kernels need — a template cannot have C linkage.
// The `__global__` entry points start further down.

// Reinterpret two little-endian bytes as an IEEE half and widen to float.
//
// Copied verbatim from `kernels/dequant.rs`. NVRTC compiles from a string
// with no include path, so <cuda_fp16.h> is unreachable and `__half2float`
// is not available; `cvt.f32.f16` is the same hardware conversion it lowers
// to, which is what makes the widening bit-identical to the host's.
__device__ __forceinline__ float load_half_le(const unsigned char* p) {
    unsigned short bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

// The same conversion for a half already in a register.
//
// The staging loop below fetches a Q6_K superblock's delta in the same warp
// instruction as its `qh` and its sub-scales -- one lane's two bytes of a
// twenty-one-lane load -- so by the time it is converted it is no longer
// addressable.
__device__ __forceinline__ float half_bits_to_float(unsigned short bits) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

// The Q6_K reconstruction, written once so there is one place to get it
// wrong. The multiply order `(d * scale) * q` is load-bearing and matches
// the scalar reference operand for operand; reassociating to
// `d * (scale * q)` is mathematically equal, rounds differently, and would
// cost bit-identical weights.
//
// `d`, `sc` and `si` are taken apart rather than pre-folded into `d *
// (float)sc[si]`: tried by hand for `moe_expert_ffn_gemv` and confirmed by
// `cuobjdump -sass` to produce byte-identical code (see "The MoE decode
// GEMV, re-measured" in `docs/BENCHMARKS.md`) — `sc[si]` not depending on
// the tile's loop variable is provable from the source as written, and
// `ptxas` already proves it. This form stays because it is the more legible
// one, not because it is faster.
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
// 1. **The superblock header is hoisted.** Addressing an element by its flat
//    index alone re-reads
//    the fp16 delta and re-derives the scale pointer for *every* element,
//    2,048 redundant header loads per weight row per token. `i0` is a
//    multiple of 128, so the tile lies inside one 128-element half of one
//    superblock: `half`, `sc` and `d` are read once, and because four
//    consecutive `l` values never cross a 16-element scale boundary, the
//    group index `si` is constant across all four too.
// 2. **The four activations the lane needs are then contiguous in shared
//    memory**, which is what lets the inner product load them as one
//    `LDS.128` instead of four `LDS.32`. Shared-load issue, not arithmetic,
//    was the measured limiter of the stride-32 form.
//
// The mapping is `kernels/dequant.rs`'s, read backwards: a flat index r
// within a superblock decomposes as half = r/128, group = (r%128)/32 and
// l = r%32. Over this tile half is fixed, group is `lane / 8`, and l runs
// 4*(lane%8) .. +3.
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

    // One 32-bit load each, which the *device* superblock stride is what makes
    // legal. The file's 210 bytes are even and nothing more, so `210 * s` is
    // 4-byte aligned only for even `s` and this had to be two 16-bit loads
    // assembled with a shift. `Q6K_SB` is 224, a multiple of 16, so every
    // superblock base is word-aligned and so is every field inside one --
    // `l` is a multiple of 4 and `half * 64` and `128 + half * 32` both are.
    //
    // This is the decode side of the same padding that lets the grouped GEMM
    // stage eight rows in one `int4`. It halves the load instructions of the
    // one-token expert GEMV's inner loop, which is 17% of a decode step.
    unsigned int qlw = *(const unsigned int*)(qlp);
    unsigned int qhw = *(const unsigned int*)(qh + l);

    // Unpack all four codes at word width rather than one byte at a time.
    //
    // The four elements a lane owns take the *same* field of four different
    // bytes: the same nibble of `ql`, the same bit pair of `qh`. So one mask
    // over the whole word does what four shift-and-mask pairs did, and the
    // per-element work drops to a shift, a mask and the subtraction.
    //
    // Both shifts are safe across byte lanes because the field never reaches
    // the top of its byte: `(qlw >> 4) & 0x0F0F0F0F` takes bits 4..7 of each
    // byte, and `shift` is 0, 2, 4 or 6 so `(qhw >> shift) & 0x03030303`
    // takes bits `shift..shift+1` — neither can pull a bit in from the byte
    // above.
    //
    // This is worth doing because the decode-shape kernels that call it are
    // bound by the **integer pipe**, not by DRAM. `moe_expert_ffn_gemv` moved
    // its weights at 43% of the card's streaming roofline while the LM head's
    // own GEMV reached 82% on the same card, and the difference is that Q6_K
    // costs about nine integer instructions per element to unpack where Q8_0
    // costs none. Fewer instructions per byte, identical bytes: `raw` is the
    // same integer, so every reconstructed weight is bit-for-bit what it was.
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

    // The serialized block is only two-byte aligned (34-byte stride), so a
    // uint load at `base + 2 + first` would be misaligned every other block.
    // Two aligned 16-bit loads still replace four scalar byte loads and keep
    // exactly the same signed codes in registers.
    const unsigned char* qp = base + 2 + first;
    unsigned int q4 = (unsigned int)(*(const unsigned short*)qp)
        | ((unsigned int)(*(const unsigned short*)(qp + 2)) << 16);

    #pragma unroll
    for (int t = 0; t < MOE_TN; ++t) {
        signed char q = (signed char)(q4 >> (8 * t));
        out[t] = q8_0_value(q, d);
    }
}


