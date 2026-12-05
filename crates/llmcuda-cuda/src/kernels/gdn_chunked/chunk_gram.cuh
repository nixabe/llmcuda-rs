// The two intra-chunk Gram matrices, per query/key head:
//
//   kk[hq][t][i] = k_i . k_t      (the delta rule's key interference)
//   kq[hq][t][i] = k_i . q_t      (the intra-chunk causal attention)
//
// Both are computed over the full C x C square even though only the lower
// triangle is read. Branching to skip the upper half saves half the work of a
// kernel that is not the bottleneck, and costs a divergent warp plus an
// uninitialised-memory hazard if a later reader's bounds ever slip.
//
// beta_t is deliberately *not* folded into kk here: it is per value head, and
// two value heads share each qk head, so folding it in would double the work
// this kernel exists to halve.
//
// grid: (C, qk_heads). block: C threads, one per source token i.
__global__ void gdn_chunk_gram(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ kk,
    float* __restrict__ kq,
    int head_dim,
    int qk_heads,
    int chunk_start,
    int c
) {
    // k_t and q_t, staged once so the C threads broadcast from shared rather
    // than each re-reading the same 512 bytes from global.
    extern __shared__ float staged[];
    float* sk = staged;
    float* sq = staged + head_dim;

    int t = blockIdx.x;
    int hq = blockIdx.y;
    long long base_t = ((long long)(chunk_start + t) * qk_heads + hq) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        sk[d] = k_norm[base_t + d];
        sq[d] = q_norm[base_t + d];
    }
    __syncthreads();

    int i = threadIdx.x;
    long long base_i = ((long long)(chunk_start + i) * qk_heads + hq) * head_dim;
    float dot_kk = 0.0f;
    float dot_kq = 0.0f;
    // Sequential ascending accumulation over the head dimension, which is the
    // reference's order too — these two dot products are the one part of the
    // chunked form where the device and the host agree operand for operand.
    // The `float4` below is a **load** widening and nothing else: the four
    // components are consumed x, y, z, w, so the additions happen in the same
    // sequence they did one scalar at a time.
    //
    // It is worth widening because thread `i` owns a whole row and consecutive
    // threads are `qk_heads * head_dim` floats apart, so this read cannot be
    // coalesced across the warp however it is written. What it can be is
    // wider: 16 bytes of every 32-byte sector used instead of 4, and a quarter
    // of the load instructions. `head_dim` is validated to be a multiple of
    // 32 and every base offset is a multiple of it, so the alignment holds by
    // construction.
    const float4* ki4 = (const float4*)(k_norm + base_i);
    int nd4 = head_dim >> 2;
    for (int d4 = 0; d4 < nd4; ++d4) {
        float4 kv = ki4[d4];
        int d = d4 << 2;
        dot_kk += kv.x * sk[d];
        dot_kq += kv.x * sq[d];
        dot_kk += kv.y * sk[d + 1];
        dot_kq += kv.y * sq[d + 1];
        dot_kk += kv.z * sk[d + 2];
        dot_kq += kv.z * sq[d + 2];
        dot_kk += kv.w * sk[d + 3];
        dot_kq += kv.w * sq[d + 3];
    }

    long long o = ((long long)hq * c + t) * c + i;
    kk[o] = dot_kk;
    kq[o] = dot_kq;
}

// The two products against the state carried into this chunk:
//
//   sik[h][t][vi]  = sum_j S_in[h][vi][j] k_t[j]     (what the state predicts)
//   oint[h][t][vi] = sum_j S_in[h][vi][j] q_t[j]     (the inter-chunk output)
//
// Must run before gdn_chunk_solve_and_apply overwrites the state. Splitting it
// out rather than fusing it is what lets the fused kernel spend its whole
// shared-memory budget on U.
//
// grid: (ceil(C / INTER_TT), value_heads). block: head_dim threads, one per
// value index.
// Tokens one block carries. The state row this kernel contracts against does
// not depend on `t`, so a block per token would re-read the whole `head_dim x
// head_dim` state matrix `c` times per chunk — 134 MB per chunk at Qwen3.6's
// geometry, for 2 MB of distinct state. Carrying INTER_TT tokens divides both
// that traffic and the load instructions that fetch it by INTER_TT.
#define INTER_TT 16

__global__ void gdn_chunk_inter(
    const float* __restrict__ state,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float* __restrict__ sik,
    float* __restrict__ oint,
    int head_dim,
    int qk_heads,
    int chunk_start,
    int c
) {
    extern __shared__ float staged[];
    float* sk = staged;                             // [INTER_TT][head_dim]
    float* sq = staged + INTER_TT * head_dim;       // [INTER_TT][head_dim]

    int t0 = blockIdx.x * INTER_TT;
    int h = blockIdx.y;
    int vi = threadIdx.x;
    // Modulo, not division: llama.cpp tiles the query/key heads across the
    // value heads. See `super::gdn`'s module docs.
    int hq = h % qk_heads;

    #pragma unroll
    for (int u = 0; u < INTER_TT; ++u) {
        int t = t0 + u;
        if (t < c) {
            long long base_t = ((long long)(chunk_start + t) * qk_heads + hq) * head_dim;
            sk[u * head_dim + vi] = k_norm[base_t + vi];
            sq[u * head_dim + vi] = q_norm[base_t + vi];
        } else {
            // Multiplied into accumulators that are never stored, so the
            // value only has to be finite.
            sk[u * head_dim + vi] = 0.0f;
            sq[u * head_dim + vi] = 0.0f;
        }
    }
    __syncthreads();

    const float* row = state + ((long long)h * head_dim + vi) * head_dim;
    float acc_k[INTER_TT];
    float acc_q[INTER_TT];
    #pragma unroll
    for (int u = 0; u < INTER_TT; ++u) { acc_k[u] = 0.0f; acc_q[u] = 0.0f; }

    // `s` is loaded once and multiplied into every carried token, which is the
    // whole point: the inner loop is INTER_TT multiply-adds per state
    // element instead of one. The `float4` widens the load only — the four
    // components are consumed x, y, z, w, so each accumulator still sums over
    // `j` ascending.
    const float4* row4 = (const float4*)row;
    int nj4 = head_dim >> 2;
    for (int j4 = 0; j4 < nj4; ++j4) {
        float4 sv = row4[j4];
        int j = j4 << 2;
        // The staged reads are `float4` for the same reason the state read
        // is: eight scalar shared loads per eight multiply-adds is one memory
        // instruction per unit of arithmetic. Widening them is a load
        // widening only — the components are still consumed x, y, z, w, so
        // each accumulator sums over `j` ascending.
        #pragma unroll
        for (int u = 0; u < INTER_TT; ++u) {
            float4 kv = *(const float4*)(sk + u * head_dim + j);
            float4 qv = *(const float4*)(sq + u * head_dim + j);
            acc_k[u] += sv.x * kv.x;
            acc_q[u] += sv.x * qv.x;
            acc_k[u] += sv.y * kv.y;
            acc_q[u] += sv.y * qv.y;
            acc_k[u] += sv.z * kv.z;
            acc_q[u] += sv.z * qv.z;
            acc_k[u] += sv.w * kv.w;
            acc_q[u] += sv.w * qv.w;
        }
    }

    #pragma unroll
    for (int u = 0; u < INTER_TT; ++u) {
        int t = t0 + u;
        if (t < c) {
            long long o = ((long long)h * c + t) * head_dim + vi;
            sik[o] = acc_k[u];
            oint[o] = acc_q[u];
        }
    }
}

// The chunk: solve for U', emit every token's output, publish U' for the
// state update.
//
// grid: (value_heads, head_dim / VB). block: VB * SOLVE_TT threads.
// shared: U'[c][VB], then gcum[c], then decay[SOLVE_TT][c].
//
// The unknown is u'_t = lambda_t u_t, not u_t. See the module docs for the
// substitution and for why the textbook `u_t` form is unusable in fp32 on this
// model: it needs 1/lambda_t, and lambda_t reaches 2.5e-42 by the second token
// of block 0. Here `gcum[t] = sum_{i<=t} log_decay_i` is kept in log space and
// every decay factor is `expf` of a non-positive argument, so nothing can
// overflow and an underflow to +0 is the correct limit.
//
// The order of operations is load-bearing in exactly the way the recurrent
// form's is, restated for a whole chunk at once:
//
//   1. The carried-in state is multiplied by lambda_t before the correction is
//      formed against it. That is the chunked form's "decay the state first",
//      written in the frame where the unknown is u'_t rather than u_t: the
//      value stays put and the state is brought forward to meet it. Dropping
//      it leaves a finite, fluent, different model.
//   2. The substitution sums over i < t, strictly. Token t's correction is
//      formed against the state as it stood *before* token t updated it, and
//      each earlier u'_i is carried forward by exp(gcum[t] - gcum[i]) — the
//      decay accumulated strictly between token i and token t.
//   3. The output sums over i <= t, inclusively. Token t's output is read from
//      the state *after* token t's own update. Making the two triangles agree
//      — the obvious "simplification" — is precisely the recurrent kernel's
//      read-before-update bug, transposed.
// Value indices one solve block owns. Mirrors `SOLVE_VB` on the Rust side.
//
// `vi` is a pure spectator in the forward substitution — thread `vi` reads
// only its own column of U' and never another's — so the axis splits freely
// across blocks. Splitting it four ways turns 32 blocks into 128, which is
// what puts the kernel on most of the 72 SMs instead of fewer than half.
// `gcum` is recomputed per block; that is 64 sequential adds against a kernel
// whose shortest section is 2,016 iterations.
#define VB 32

// Token positions the block's *output* section works on at once.
//
// Sections 1 and 2 are a forward substitution and are sequential in `t`, so
// they run on one VB-wide row of threads and the rest of the block waits at
// the barriers. Section 3 is not: every token's output reads a U' that is
// already final, so `SOLVE_TT` of them can be computed side by side. The block
// is `VB * SOLVE_TT` threads and the launch grid is unchanged, which takes the
// kernel from 128 warps -- about 5% of what 72 SMs hold -- to 1,024 for the
// section that is nearly half its arithmetic.
#define SOLVE_TT 8

