extern "C" {

// NVRTC compiles from a string with no include path, so <math.h>'s INFINITY
// macro is not reachable. `__int_as_float` is a builtin and always is.
__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }

// binary16 <-> fp32, by hand because NVRTC has no cuda_fp16.h here. The KV
// cache stores binary16: it halves the cache (5.06 -> 2.53 GiB at 131,072
// positions), halves the DRAM traffic attention spends most of its time on,
// and lets the tensor-core kernel stage K with no conversion at all, since two
// adjacent dimensions are already the packed operand it wants.
__device__ __forceinline__ float h2f(unsigned short h) {
    float f;
    asm("{ .reg .f16 a; mov.b16 a, %1; cvt.f32.f16 %0, a; }" : "=f"(f) : "h"(h));
    return f;
}
// Both halves of a packed word at once. One 32-bit load feeds two dimensions,
// which is what keeps a binary16 cache from costing twice the load count it
// saves in bytes.
__device__ __forceinline__ void h2f2(unsigned w, float* lo, float* hi) {
    asm("{ .reg .f16 a, b;\n"
        "  mov.b32 {a, b}, %2;\n"
        "  cvt.f32.f16 %0, a;\n"
        "  cvt.f32.f16 %1, b; }\n"
        : "=f"(*lo), "=f"(*hi) : "r"(w));
}

__device__ __forceinline__ unsigned short f2h(float f) {
    unsigned short h;
    asm("{ .reg .f16 a; cvt.rn.f16.f32 a, %1; mov.b16 %0, a; }" : "=h"(h) : "f"(f));
    return h;
}
// q8_0 KV cache (KV_KQ8 / KV_VQ8, set per half by the K2 kernel set).
// One position's row of n = kv_heads * head_dim elements is n int8 codes
// followed by n / 32 binary16 scales; block b covers elements
// [32b, 32b + 32). That is llama.cpp's block_q8_0 arithmetic in a layout
// whose codes stay 16-byte aligned per head. Every reader sees the binary16
// rounding of q * d, so the tensor-core and scalar kernels read the same
// number, and the CPU reference can build it exactly.
#ifndef KV_KQ8
#define KV_KQ8 0
#endif
#ifndef KV_VQ8
#define KV_VQ8 0
#endif
__device__ __forceinline__ long long kvq8_row_bytes(int n) { return (long long)n + (n >> 4); }
// Four codes (one little-endian word) times one scale, as two packed binary16
// pairs. Exact up to one rounding: 0x64XX is 1024 + XX in binary16, so
// (q ^ 0x80) under that exponent is 1152 + q, subtracting 1152 is exact, and
// mul.rn rounds the exact product q * d once -- f16(q * d), no I2F.
__device__ __forceinline__ void kvq8_dequant4(unsigned codes, unsigned short d, unsigned* lo, unsigned* hi) {
    unsigned x = codes ^ 0x80808080u;
    unsigned a = __byte_perm(x, 0x64646464u, 0x4140);
    unsigned b = __byte_perm(x, 0x64646464u, 0x4342);
    unsigned dd = (unsigned)d | ((unsigned)d << 16);
    asm("{ sub.rn.f16x2 %0, %2, %4; mul.rn.f16x2 %0, %0, %5;\n"
        "  sub.rn.f16x2 %1, %3, %4; mul.rn.f16x2 %1, %1, %5; }"
        : "=&r"(*lo), "=&r"(*hi) : "r"(a), "r"(b), "r"(0x64806480u), "r"(dd));
}
// Codes in bytes 0 and 1 of `codes`, each with its own scale: the packed
// binary16 key pair a tensor-core V operand wants.
__device__ __forceinline__ unsigned kvq8_dequant2(unsigned codes, unsigned short d0, unsigned short d1) {
    unsigned a = __byte_perm(codes ^ 0x8080u, 0x64646464u, 0x4140);
    unsigned dd = (unsigned)d0 | ((unsigned)d1 << 16);
    unsigned r;
    asm("{ sub.rn.f16x2 %0, %1, %2; mul.rn.f16x2 %0, %0, %3; }"
        : "=&r"(r) : "r"(a), "r"(0x64806480u), "r"(dd));
    return r;
}

// Causal GQA attention, online-softmax streaming form.
//
// grid: (n_query, q_heads) — one block per (query row, query head).
// block: head_dim threads = head_dim/32 warps.
//
// Per iteration each warp scores one key, so a tile is head_dim/32 keys (8 at
// head_dim 256). Thread `tid` owns output dimension `tid` of the running
// accumulator for the whole kernel, so the value accumulation never leaves
// registers and never needs a reduction.
//
// The online update follows `causal_attention_streaming` in llmcuda-kernels: a
// running max, a correction factor that rescales the accumulator and the
// normalizer into the new max's frame, then the new contributions. The one
// deliberate difference is that the update is applied per *tile* of keys
// rather than per key — mathematically identical, and it cuts the number of
// expf evaluations by the tile width, because otherwise all head_dim threads
// redundantly evaluate the same two exponentials for every key.
// Keys one warp scores per trip, and query rows one block carries.
//
// Their product is pinned to 32, which is what makes the block width exactly
// `ATTN_QT * tile`: the per-tile softmax bookkeeping then has one thread per
// (query row, key slot) and needs no loop at all. See the phases below.
#define ATTN_KT 4
#define ATTN_QT 8
// Head dimensions one lane reduces over, `head_dim / 32`. Bounded because the
// query tile lives in registers and `qr[ATTN_QT][ATTN_MAXD]` must be indexed
// by constants after unrolling — a runtime bound spills it to local memory,
// which is the whole win thrown away. 8 covers head_dim 256.
#define ATTN_MAXD 8

// `exp2f` is one `MUFU.EX2`; `expf` is that plus the range reduction around
// it. Folding `log2(e)` into the score scale makes the swap an identity and
// not an approximation: with `s = x * log2(e)`, `exp2(s_i - max_j s_j)` equals
// `exp(x_i - max_j x_j)` for every i, so weights, normalizers and rescale
// factors are unchanged and only the units of the running maximum differ. The
// multiply it rides on was already being paid.
//
// Applied only where it was measured to help, which is not everywhere: on
// `attn_flash_decode_warp` it measured 3.4% *slower* (1.227 vs 1.188 ms over
// interleaved pairs) despite emitting 80 fewer instructions for the same 16
// `MUFU.EX2` and the same occupancy -- so decode keeps `expf`. A standalone
// cost ladder had predicted a 15% gain there; it omitted the `part_acc`
// writeback and was not a faithful model of the kernel.
//
// It is also not the `__expf` substitution, which *is* an approximation: that
// one measured 1.075x on prefill and was rejected for flipping a rank-4
// ordering against llama.cpp's logits. See docs/BENCHMARKS.md.
#define ATTN_LOG2E 1.4426950408889634f

