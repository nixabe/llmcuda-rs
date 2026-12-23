
#define MOE_GATE_LANES 256
extern "C" {

extern __shared__ float llmcuda_moe_block_shared[];

// logits[t][e] = dot(ffn_gate_inp row e, normed[t]).
//
// `w` is the GGUF tensor `[hidden, num_experts]` with ne[0] fastest-varying,
// so expert e's row is `hidden` *contiguous* floats at `e * hidden`. Reading
// it the other way round would gather at stride `num_experts` and produce a
// router that is wrong on every token while still summing to one.
//
// # Why this is tiled and the obvious version is not viable
//
// This is the smallest matmul in the layer — 2048x256 against 256 experts of
// 3x2048x512 — and the first version, one block per (expert, token) pair
// reducing a 2048-term dot product, was **7.6% of the whole forward pass**.
// The arithmetic was never the problem. At 512 tokens that grid is 131,072
// blocks, and each one re-read a full 2048-float weight row *and* a full
// 2048-float activation row: 2.1 GB of loads per layer to cover 6 MB of
// distinct data.
//
// A block now covers ROUTER_ET experts and ROUTER_TT tokens at once. The
// weight row is read once per token tile instead of once per token, the
// activation rows once per expert *group* instead of once per expert, and the
// traffic falls about fivefold. Both reads stay fully coalesced.
//
// # Why the summation order is preserved exactly
//
// A first attempt gave each warp its own expert and reduced with a plain warp
// shuffle. It was faster and it was wrong: the per-thread partition of the
// contraction changed, the logits moved in their last bits, and `tests/
// forward_pass.rs` caught block 31's error jumping 5.26x. The router's output
// is not consumed as a number — it is consumed by a top-8 argmax over 256
// experts. A last-bit disagreement between two adjacent logits does not
// perturb an answer slightly; it runs a different expert.
//
// So `ROUTER_JC` equals the block width and the staging loop hands thread
// `tid` the indices `tid, tid + 256, tid + 512, ...` in that order — the
// sequence the untiled `for (j = threadIdx.x; j < hidden; j += blockDim.x)`
// produced — and the reduction repeats `block_reduce_sum`'s shuffle-down and
// ascending warp sum. The logits are bit-identical; only the traffic changed.
//
// That constraint is also why the activation tile is *not* vectorized. A
// `float4` load would hand thread `tid` the indices `4*tid .. 4*tid + 3`, a
// different partition of the contraction, and the note above is what happens
// then: the logits move in their last bits and a different expert runs.
//
// # Why the activation tile is registers and not shared memory
//
// It was shared, and it never needed to be. The staging loop wrote
// `sx[u * ROUTER_JC + tid]` and the inner loop read `sx[u * ROUTER_JC + tid]`
// — the same index, so every thread was the only reader of every slot it
// wrote. `ROUTER_JC == THREADS` is exactly the condition that makes the tile
// private, and it is required for the summation order anyway.
//
// The round trip cost a store, `ROUTER_ET` reloads per token, and two
// barriers, every trip: 88 memory instructions per trip to do 64 multiply-
// adds. As `TT` registers it is 16, the barriers go away, and the block's
// shared footprint drops from 10 KiB to 2 KiB, which is four resident blocks
// per SM instead of one. Bit-identical — the same values in the same order,
// read from a register instead of from shared.
//
// grid: (num_experts / ROUTER_ET, ceil(max_tokens / ROUTER_TT)) — never the
// live token count.

// Tokens one block carries, and experts it covers. The product is the 32
// accumulators each thread holds. `ROUTER_JC` is the contraction staged per
// trip and **must equal the block width**, which is what keeps each thread's
// summation order identical to the untiled kernel's.
#define ROUTER_ET 8
#define ROUTER_JC 256

// Instantiated at two token tile widths. `ROUTER_JC` equals the block width in
// both, which is what keeps each thread's summation order identical to the
// untiled kernel's — and identical *between* the two instantiations, so a
// decode step and a prefill step agree bit for bit on the logits of any token
// they share.
#define ROUTER_LOGITS(NAME, TT)                                                \
__global__ void NAME(                                                          \
    const float* __restrict__ w,                                               \
    const float* __restrict__ x,                                               \
    const int* __restrict__ valid_tokens,                                      \
    int hidden,                                                                \
    int num_experts,                                                           \
    int max_tokens,                                                            \
    float* __restrict__ logits                                                 \
) {                                                                            \
    float* scratch = llmcuda_moe_block_shared;                                    \
                                                                               \
    int tid  = threadIdx.x;                                                    \
    int lane = tid & 31;                                                       \
    int warp = tid >> 5;                                                       \
    int n_warps = (int)(blockDim.x >> 5);                                      \
    int e0 = blockIdx.x * ROUTER_ET;                                           \
    int t0 = blockIdx.y * TT;                                                  \
                                                                               \
    float acc[ROUTER_ET][TT];                                                  \
    _Pragma("unroll")                                                          \
    for (int el = 0; el < ROUTER_ET; ++el)                                     \
        _Pragma("unroll")                                                      \
        for (int u = 0; u < TT; ++u) acc[el][u] = 0.0f;                        \
                                                                               \
    for (int jc = 0; jc < hidden; jc += ROUTER_JC) {                           \
        int j = jc + tid;                                                      \
        float xv[TT];                                                          \
        _Pragma("unroll")                                                      \
        for (int u = 0; u < TT; ++u) {                                         \
            int t = (t0 + u < max_tokens) ? t0 + u : max_tokens - 1;           \
            xv[u] = j < hidden ? x[(long long)t * hidden + j] : 0.0f;          \
        }                                                                      \
        if (j < hidden) {                                                      \
            _Pragma("unroll")                                                  \
            for (int el = 0; el < ROUTER_ET; ++el) {                           \
                int e = e0 + el;                                               \
                float wj = e < num_experts ? w[(long long)e * hidden + j] : 0.0f; \
                _Pragma("unroll")                                              \
                for (int u = 0; u < TT; ++u) {                                 \
                    acc[el][u] += wj * xv[u];                                  \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
                                                                               \
    _Pragma("unroll")                                                          \
    for (int el = 0; el < ROUTER_ET; ++el) {                                   \
        _Pragma("unroll")                                                      \
        for (int u = 0; u < TT; ++u) {                                         \
            float v = acc[el][u];                                              \
            _Pragma("unroll")                                                  \
            for (int offset = 16; offset > 0; offset >>= 1) {                  \
                v += __shfl_down_sync(0xffffffff, v, offset);                  \
            }                                                                  \
            if (lane == 0) scratch[warp * (ROUTER_ET * TT) + el * TT + u] = v; \
        }                                                                      \
    }                                                                          \
    __syncthreads();                                                           \
                                                                               \
    int live = *valid_tokens;                                                  \
    if (tid < ROUTER_ET * TT) {                                                \
        int el = tid / TT;                                                     \
        int u  = tid % TT;                                                     \
        float total = 0.0f;                                                    \
        for (int wv = 0; wv < n_warps; ++wv) {                                 \
            total += scratch[wv * (ROUTER_ET * TT) + el * TT + u];             \
        }                                                                      \
        int e = e0 + el;                                                       \
        int t = t0 + u;                                                        \
        if (e < num_experts && t < live) {                                     \
            logits[(long long)t * num_experts + e] = total;                    \
        }                                                                      \
    }                                                                          \
}

// Eight tokens for prefill. One for decode, where seven of the eight
// accumulators would be a token clamped to the same row — 7/8 of the
// arithmetic and 7/8 of the staged tile spent recomputing one answer.
ROUTER_LOGITS(moe_block_router_logits,    8)
ROUTER_LOGITS(moe_block_router_logits_t3, 3)
ROUTER_LOGITS(moe_block_router_logits_t1, 1)

// The same logits for a prefill-width pass, as a tiled GEMM.
//
// The kernels above keep one accumulator per (expert, token, thread), which
// is what fixes their summation order and also what bounds them: a thread
// has room for about 64 accumulators, so a block can share one pass over the
// contraction between 8 experts and 8 tokens and no more. It moves
// `(8 + 8) * hidden` floats to do `8 * 8 * hidden` multiply-adds, a byte of
// traffic per multiply-add, and at prefill width that is what it is bound
// by: 3.1 GB a layer through L2 for 6,138 tokens.
//
// This one keeps one accumulator per (expert, token) and nothing else, so a
// thread's 64 accumulators are an 8x8 patch of the output and a warp covers
// 64 tokens by 32 experts. The contraction is staged through shared memory
// `ROUTER_WIDE_KC` at a time, each staged value is read by eight threads,
// and the block moves `(64 + 32) * hidden` floats for `64 * 32 * hidden`
// multiply-adds: a fifth of the traffic.
//
// # The summation order, which is not the narrow kernels'
//
// `logits[t][e]` is a single chain over `j` ascending from zero,
// `acc = fma(w[e][j], x[t][j], acc)`. That is a different association from
// the narrow kernels' 256 chains of eight, so the two families do not agree
// to the last bit and are not meant to. What this kernel keeps is that the
// order is the same for every token at every width and every tile position,
// so a token's logits do not depend on what else is in the pass, and the
// host reproduces it exactly with `f32::mul_add`.
//
// It is selected only where the routed experts already run their integer
// tensor-core path, which is not bit-identical with decode either. A
// decode step and a speculative verify window never reach it.
//
// # Layout
//
// One warp per block and no barrier: lane `l` owns tokens `8 * (l / 4)` to
// `+ 7` and experts `8 * (l % 4)` to `+ 7` of the block's tile.
//
// Both staged tiles are row-major with a row stride of `ROUTER_WIDE_KC + 1`
// floats, and both hold their rows in a permuted order. Each choice removes
// a specific cost, and the first one was measured: staging the same tiles
// contraction-major, each lane loading its own row sixteen bytes at a time,
// spent 0.55 ms of a 1.25 ms launch at 6,138 tokens on loads that touched 32
// cache lines an instruction.
//
// - **Row-major**, so a staging load is half a warp reading sixteen
//   consecutive floats of one row and the other half sixteen of another: two
//   coalesced 64-byte reads an instruction.
// - **Stride 17**, so the eight lanes that read eight different rows at the
//   same `kk` in the arithmetic land on eight different banks: `17 * i mod
//   32` is distinct for `i < 32`. At stride 16 they would all share one.
// - **Experts at `q = 4 * (e % 8) + e / 8`** and **tokens at
//   `p = 8 * (t % 8) + t / 8`**, so those eight (or four) rows are
//   consecutive positions `q + (l % 4)` and `p + (l / 4)`.
// - The two rows one staging instruction stores are 16 positions apart,
//   which is 16 banks apart at this stride, so the store is conflict-free
//   as well.
//
// grid: (num_experts / ROUTER_WIDE_ET, ceil(max_tokens / ROUTER_WIDE_TT)) —
// never the live token count. block: one warp.
#define ROUTER_WIDE_TT 64
#define ROUTER_WIDE_ET 32
#define ROUTER_WIDE_KC 16
#define ROUTER_WIDE_STRIDE (ROUTER_WIDE_KC + 1)

} // extern "C"

// `EW` warps, each with its own 32 experts, over one staged 64-token tile.
// The tile and each warp's arithmetic are the same at any `EW`, so the two
// instantiations below agree bit for bit.
template<int EW>
__device__ __forceinline__ void router_logits_wide_impl(
    const float* __restrict__ w,
    const float* __restrict__ x,
    const int* __restrict__ valid_tokens,
    int hidden,
    int num_experts,
    int max_tokens,
    float* __restrict__ logits
) {
    int lane = threadIdx.x & 31;
    int wi   = threadIdx.x >> 5;
    float* sw = llmcuda_moe_block_shared + wi * (ROUTER_WIDE_ET * ROUTER_WIDE_STRIDE);
    float* sx = llmcuda_moe_block_shared + EW * (ROUTER_WIDE_ET * ROUTER_WIDE_STRIDE);

    int live = *valid_tokens;
    int t0 = blockIdx.y * ROUTER_WIDE_TT;
    if (t0 >= live) return;
    int e0 = (blockIdx.x * EW + wi) * ROUTER_WIDE_ET;

    int ti = lane >> 2;
    int ei = lane & 3;
    // Staging: which of an instruction's two rows this lane loads, and which
    // of its sixteen floats.
    int half = lane >> 4;
    int col  = lane & 15;

    // A lane whose eight tokens are all past the live count stages its share
    // (other lanes read it) and skips the arithmetic.
    bool compute = t0 + ti * 8 < live;

    float acc[8][8];
    #pragma unroll
    for (int u = 0; u < 8; ++u)
        #pragma unroll
        for (int v = 0; v < 8; ++v) acc[u][v] = 0.0f;

    for (int k0 = 0; k0 < hidden; k0 += ROUTER_WIDE_KC) {
        if (EW == 4) {
            int row_in_w = lane >> 2;
            int col4     = (lane & 3) * 4;
            #pragma unroll
            for (int s = 0; s < ROUTER_WIDE_ET / 8; ++s) {
                int q = s * 8 + row_in_w;
                int e = e0 + (q & 3) * 8 + (q >> 2);
                float4 v = *(const float4*)(w + (long long)e * hidden + k0 + col4);
                float* dst = sw + q * ROUTER_WIDE_STRIDE + col4;
                dst[0] = v.x;
                dst[1] = v.y;
                dst[2] = v.z;
                dst[3] = v.w;
            }
            #pragma unroll
            for (int i = 0; i < ROUTER_WIDE_TT / 8 / EW; ++i) {
                int p = (wi + i * EW) * 8 + row_in_w;
                int t = t0 + (p & 7) * 8 + (p >> 3);
                if (t >= max_tokens) t = max_tokens - 1;
                float4 v = *(const float4*)(x + (long long)t * hidden + k0 + col4);
                float* dst = sx + p * ROUTER_WIDE_STRIDE + col4;
                dst[0] = v.x;
                dst[1] = v.y;
                dst[2] = v.z;
                dst[3] = v.w;
            }
        } else {
            // This warp's own expert tile.
            #pragma unroll
            for (int s = 0; s < ROUTER_WIDE_ET / 2; ++s) {
                int q = s + 16 * half;
                int e = e0 + (q & 3) * 8 + (q >> 2);
                sw[q * ROUTER_WIDE_STRIDE + col] = w[(long long)e * hidden + k0 + col];
            }
            // The token tile, its 32 row pairs dealt round the block's warps.
            #pragma unroll
            for (int i = 0; i < ROUTER_WIDE_TT / 2 / EW; ++i) {
                int s = wi + i * EW;
                int p = (s < 16 ? s : s + 16) + 16 * half;
                int t = t0 + (p & 7) * 8 + (p >> 3);
                if (t >= max_tokens) t = max_tokens - 1;
                sx[p * ROUTER_WIDE_STRIDE + col] = x[(long long)t * hidden + k0 + col];
            }
        }
        if (EW == 1) __syncwarp(); else __syncthreads();

        if (compute) {
            #pragma unroll
            for (int kk = 0; kk < ROUTER_WIDE_KC; ++kk) {
                float wv[8];
                #pragma unroll
                for (int v = 0; v < 8; ++v) {
                    wv[v] = sw[(v * 4 + ei) * ROUTER_WIDE_STRIDE + kk];
                }
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    float xv = sx[(u * 8 + ti) * ROUTER_WIDE_STRIDE + kk];
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        acc[u][v] = fmaf(wv[v], xv, acc[u][v]);
                    }
                }
            }
        }
        if (EW == 1) __syncwarp(); else __syncthreads();
    }

    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        int t = t0 + ti * 8 + u;
        if (t < live) {
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                logits[(long long)t * num_experts + e0 + ei * 8 + v] = acc[u][v];
            }
        }
    }
}

extern "C" {

#define ROUTER_LOGITS_WIDE(NAME, EW)                                           \
__global__ void __launch_bounds__(32 * EW) NAME(                               \
    const float* __restrict__ w,                                               \
    const float* __restrict__ x,                                               \
    const int* __restrict__ valid_tokens,                                      \
    int hidden,                                                                \
    int num_experts,                                                           \
    int max_tokens,                                                            \
    float* __restrict__ logits                                                 \
) {                                                                            \
    router_logits_wide_impl<EW>(w, x, valid_tokens, hidden, num_experts,       \
                                max_tokens, logits);                           \
}

// One warp a block from 1,024 tokens: 32 experts a block, eight blocks a
// token tile, which is what spreads a mid-width pass over the card. Eight
// warps a block from 2,560: every expert in one block, so each activation
// row is read from global memory once a launch instead of eight times, which
// is what the one-warp shape is bound by at depth.
ROUTER_LOGITS_WIDE(moe_block_router_logits_wide,    1)
ROUTER_LOGITS_WIDE(moe_block_router_logits_wide_w4, 4)
ROUTER_LOGITS_WIDE(moe_block_router_logits_wide_w8, 8)

}
