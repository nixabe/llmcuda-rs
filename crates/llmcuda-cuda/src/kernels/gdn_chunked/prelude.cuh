extern "C" {

// Everything between the q/k/v projection and the scan, in one launch.
//
// The unfused form is three launches: the causal convolution
// (`conv1d_causal_depthwise`, once a sequence), the SiLU with the q/k/v split
// (`gdn_silu_split_qkv`) and `gdn_chunk_normalize_qk`. Each walks the
// same `[tokens][conv_dim]` stream -- 201 MB at 6,138 tokens -- and between
// them they read it three times and wrote it four, counting the convolved and
// the activated copies that only a trace reads. Here a block owns one value
// head over `PRELUDE_TT` consecutive tokens: its threads convolve their
// channels, apply the SiLU to their own accumulators, reduce the squares and
// write the normalized q and k and the activated v. The stream is read once
// and what the scan reads is written once.
//
// **Tokens are tiled because the launch is priced in memory instructions.**
// One block a token re-loads the convolution's whole window and its weights
// for every output: `conv_kernel` activations and as many weights a channel,
// 25 loads and stores an element at this geometry, and that form measured
// 1.5 ms a layer where the bytes it moves are worth 0.7. A thread that keeps
// its channel's window in registers and slides it reads one new activation a
// token and its weights once a tile.
//
// The arithmetic is each of the three kernels', operand for operand: the
// convolution's `__fadd_rn(__fmul_rn)` chain in ascending tap order with the
// carried cache standing in for negative positions, the SiLU as
// `x / (1 + expf(-x))`, and `block_reduce_sum`'s reduction -- the
// `__shfl_down_sync` tree inside a warp, then the warps' partials added in
// ascending order from zero -- into the same `1/sqrt(sum + eps)`. So the
// outputs are bit-identical to the three-launch form
// (`gdn_prelude_differential`). The reductions of a tile share one barrier:
// lane 0 of each warp stores its partial for every (token, q-or-k), and after
// the barrier lane `i` adds up the warps' partials for reduction `i` and the
// rest of its warp takes the total by shuffle.
//
// It also writes `exp(log_decay)` for its (token, head), which is
// `gdn_scan_decay`'s whole job.
//
// The conv caches are read, not advanced: the caller still launches
// `conv1d_update_state` a sequence afterwards, which needs the old cache and
// the tail of `x` and nothing from here.
//
// grid: (value_heads, n_seq * ceil(seq_len / PRELUDE_TT)); a tile never
// straddles two sequences. block: head_dim. shared: `2 * PRELUDE_TT` floats a
// warp. `x` is `[n_seq][seq_len][conv_dim]`; the caches ride in as pointer
// slots, a sequence each, like the scan's states.
#define PRELUDE_MAX_CONV_KERNEL 8
#define PRELUDE_TT 8

// One channel's convolution window and weights, in registers.
struct prelude_channel {
    float win[PRELUDE_MAX_CONV_KERNEL];
    float w[PRELUDE_MAX_CONV_KERNEL];
};

// Load a channel's weights and the `conv_kernel - 1` activations before
// token `t0`, from the sequence or, at negative positions, its cache.
__device__ __forceinline__ void prelude_open(
    prelude_channel& c,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ cache,
    int ch,
    int t0,
    int channels,
    int conv_kernel
) {
    int carry = conv_kernel - 1;
    #pragma unroll
    for (int i = 0; i < PRELUDE_MAX_CONV_KERNEL; ++i) {
        c.w[i] = 0.0f;
        c.win[i] = 0.0f;
        if (i < conv_kernel) c.w[i] = weight[(long long)ch * conv_kernel + i];
        if (i < carry) {
            int u = t0 - carry + i;
            c.win[i] = (u >= 0)
                ? x[(long long)u * channels + ch]
                : cache[(long long)ch * carry + (u + carry)];
        }
    }
}

// Convolve token `t` and apply the SiLU, then slide the window one token.
__device__ __forceinline__ float prelude_step(
    prelude_channel& c,
    const float* __restrict__ x,
    int ch,
    int t,
    int channels,
    int conv_kernel
) {
    int carry = conv_kernel - 1;
    float xv = x[(long long)t * channels + ch];
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < PRELUDE_MAX_CONV_KERNEL; ++i) {
        // A select rather than `c.win[carry] = xv`: a runtime index would
        // send the window to local memory.
        if (i == carry) c.win[i] = xv;
        if (i < conv_kernel) acc = __fadd_rn(acc, __fmul_rn(c.win[i], c.w[i]));
    }
    #pragma unroll
    for (int i = 0; i + 1 < PRELUDE_MAX_CONV_KERNEL; ++i) c.win[i] = c.win[i + 1];
    return acc / (1.0f + expf(-acc));
}

__global__ void gdn_scan_prelude(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    unsigned long long c0, unsigned long long c1,
    unsigned long long c2, unsigned long long c3,
    unsigned long long c4, unsigned long long c5,
    unsigned long long c6, unsigned long long c7,
    const float* __restrict__ log_decay,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ decay_out,
    int head_dim,
    int qk_heads,
    int value_heads,
    int seq_len,
    int conv_kernel,
    float eps,
    float scale
) {
    extern __shared__ float scratch[];
    int h = blockIdx.x;
    int tiles = (seq_len + PRELUDE_TT - 1) / PRELUDE_TT;
    int z = blockIdx.y / tiles;
    int t0 = (blockIdx.y - z * tiles) * PRELUDE_TT;
    int d = threadIdx.x;
    int lane = d & 31;
    int warp = d >> 5;
    int n_warps = (blockDim.x + 31) >> 5;

    const float* cache;
    switch (z) {
        case 0: cache = (const float*)c0; break;
        case 1: cache = (const float*)c1; break;
        case 2: cache = (const float*)c2; break;
        case 3: cache = (const float*)c3; break;
        case 4: cache = (const float*)c4; break;
        case 5: cache = (const float*)c5; break;
        case 6: cache = (const float*)c6; break;
        default: cache = (const float*)c7; break;
    }

    int key_dim  = qk_heads * head_dim;
    int conv_dim = 2 * key_dim + value_heads * head_dim;
    const float* xs = x + (long long)z * seq_len * conv_dim;
    // This tile's first token in the flattened `[n_seq][seq_len]` order.
    long long tok0 = (long long)z * seq_len + t0;

    if (d < PRELUDE_TT && t0 + d < seq_len) {
        long long ht = (tok0 + d) * value_heads + h;
        decay_out[ht] = expf(log_decay[ht]);
    }

    // Uniform across the block, so no thread waits at the barrier alone.
    bool qk = h < qk_heads;
    int chv = 2 * key_dim + h * head_dim + d;
    int chq = h * head_dim + d;
    int chk = key_dim + h * head_dim + d;

    prelude_channel cv, cq, ck;
    prelude_open(cv, xs, weight, cache, chv, t0, conv_dim, conv_kernel);
    if (qk) {
        prelude_open(cq, xs, weight, cache, chq, t0, conv_dim, conv_kernel);
        prelude_open(ck, xs, weight, cache, chk, t0, conv_dim, conv_kernel);
    }

    float qv[PRELUDE_TT], kv[PRELUDE_TT];
    #pragma unroll
    for (int u = 0; u < PRELUDE_TT; ++u) {
        qv[u] = 0.0f;
        kv[u] = 0.0f;
        int t = t0 + u;
        if (t < seq_len) {
            v_out[((tok0 + u) * value_heads + h) * head_dim + d] =
                prelude_step(cv, xs, chv, t, conv_dim, conv_kernel);
            if (qk) {
                qv[u] = prelude_step(cq, xs, chq, t, conv_dim, conv_kernel);
                kv[u] = prelude_step(ck, xs, chk, t, conv_dim, conv_kernel);
            }
        }
    }
    if (!qk) return;

    // `block_reduce_sum`'s first half, for every reduction of the tile.
    #pragma unroll
    for (int u = 0; u < PRELUDE_TT; ++u) {
        float qs = qv[u] * qv[u];
        float ks = kv[u] * kv[u];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            qs += __shfl_down_sync(0xffffffff, qs, offset);
            ks += __shfl_down_sync(0xffffffff, ks, offset);
        }
        if (lane == 0) {
            scratch[(2 * u) * n_warps + warp] = qs;
            scratch[(2 * u + 1) * n_warps + warp] = ks;
        }
    }
    __syncthreads();

    // Its second half: the warps' partials in ascending order from zero.
    // Lane `i` sums reduction `i`; `2 * PRELUDE_TT` of them fit a warp.
    float total = 0.0f;
    if (lane < 2 * PRELUDE_TT) {
        for (int w = 0; w < n_warps; ++w) total += scratch[lane * n_warps + w];
    }

    #pragma unroll
    for (int u = 0; u < PRELUDE_TT; ++u) {
        float q_sq = __shfl_sync(0xffffffff, total, 2 * u);
        float k_sq = __shfl_sync(0xffffffff, total, 2 * u + 1);
        if (t0 + u < seq_len) {
            long long base = ((tok0 + u) * qk_heads + h) * head_dim;
            float qn = qv[u];
            float kn = kv[u];
            q_out[base + d] = qn * (1.0f / sqrtf(q_sq + eps)) * scale;
            k_out[base + d] = kn * (1.0f / sqrtf(k_sq + eps));
        }
    }
}

// The whole sequence as a sequential scan, with the state in registers.
//
// This is the prefill path. The chunked kernels below it are the reference
// implementation and stay gated by their own differential tests, but they are
// not what a forward pass runs, and the reason is arithmetic rather than
// engineering.
//
// At head_dim 128 and chunk 64 the chunked form does about 42.3 M multiply-adds
// per head per 512 tokens against the scan's `4 * D^2` per token, which is
// 33.5 M -- **26% more work**. Chunking is not a FLOP reduction here; it is a
// reshaping that turns the recurrence into matmuls, and it pays only when the
// matmul shape buys tensor cores. Turing has no fp32 tensor cores, so on this
// card in fp32 the chunked form is pure overhead. llama.cpp reached the same
// conclusion: its CUDA gated-delta op is a scan, and the chunked form survives
// only as the slower ggml-graph fallback.
//
// grid: (value_heads, head_dim / (SCAN_WARPS * SCAN_COLS)).
// block: (32, SCAN_WARPS).
//
// **One warp owns adjacent (value head, value index) pairs for the whole
// sequence.** Lane `l` holds `S[vi][l], S[vi][l + 32], ...` for each pair --
// `head_dim / 32` floats per column, four at this geometry -- and never writes
// them out until the last token. The
// contraction of both `S k` and `S q` is over `j`, which is exactly the axis
// the lanes span, so both reductions are warp shuffles: no shared memory, no
// `__syncthreads`, and no global round trip for the state at any point in the
// sequence. The chunked path wrote and re-read the whole state eight times per
// layer to achieve the same thing.
//
// Every warp of a head still re-reads `q` and `k`, but adjacent value columns
// share one register load and one decay/beta calculation. Sharing across
// warps through shared memory would reintroduce the barriers this shape exists
// to avoid.
#define SCAN_WARPS 4
#define SCAN_COLS 4
// Head dimensions one lane carries. `head_dim / 32`, bounded so the state is a
// register array indexed by constants after unrolling -- a runtime bound
// spills it to local memory and the whole design with it.
#define SCAN_MAXR 4

