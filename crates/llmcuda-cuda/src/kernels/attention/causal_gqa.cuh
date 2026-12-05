// ---------------------------------------------------------------------------
// The same attention, with the KV head — not the query head — on the grid.
//
// grid: (n_query / GQA_QT, kv_heads) — one block per (query tile, KV head).
// block: (q_heads / kv_heads) warps — one warp per query head of that KV head.
//
// ## Why this kernel exists
//
// `attn_flash_causal` above puts the *query* head on grid.y, so at Qwen3.6's
// 16:2 grouping the eight query heads sharing a KV head are eight separate
// blocks, and each one streams the whole K and V window for itself. The work
// needs one pass over K/V per KV head; the kernel paid one per query head.
// Measured at the sixteenth chunk of an 8,192-token chunked prefill, that was
// 16.4 GB moved in 31.65 ms — 77% of this card's 672 GB/s — against a 2.05 GB
// lower bound. Eight times the traffic, and the kernel was bandwidth-bound, so
// it was eight times the time.
//
// Two cheaper fixes were measured first and both lost; see docs/BENCHMARKS.md.
// Widening ATTN_QT to 16 halves the block count but doubles `qr` to 128
// registers and halves resident blocks: 8K prefill 6,004 -> 6,647 ms. Merely
// swapping the grid axes so the eight siblings are *co-resident* and hit in L2
// lost 1.7% across three interleaved pairs — sibling blocks start together but
// drift apart faster than 6 MB of L2 can span, so nothing but an explicit
// staging barrier actually makes them share.
//
// ## The shape, and why GQA_QT is 4 and not 8
//
// DRAM traffic here is `(blocks) * (visible K/V)`, and blocks is
// `n_query/GQA_QT * kv_heads` against the old `n_query/ATTN_QT * q_heads`. The
// gqa ratio and ATTN_QT are both 8, so the reduction is exactly GQA_QT: four
// query rows, four times less traffic. Eight would give eight, and cannot be
// had — a warp now owns a whole head, so a lane carries `head_dim/32`
// accumulator dimensions per row rather than one, and `qr` plus `acc` is
// `2 * GQA_QT * ATTN_MAXD` registers. At GQA_QT 4 that is 64 and ptxas keeps
// two blocks resident; at 8 it is 128, which is the wall the ATTN_QT 16
// experiment already hit from the other side.
//
// ## What moved into shared, and what that costs
//
// K and V for GQA_KT keys are staged once per trip and read by all eight
// warps. The score loop then reads K from shared instead of global, one read
// feeding GQA_QT multiply-adds. Turing does 128 B/clk of shared against 64
// fp32 lanes — two warp-FMAs per warp-load — so a 4:1 ratio is still short of
// the load/store bound, which is why this does not simply move the stall.
//
// Consecutive lanes read consecutive words in both `k_sh` and `v_sh`
// (`lane + 32 * i` with a `head_dim` row stride), so no padding is needed:
// every access is one conflict-free 128 B phase.
//
// ## Softmax
//
// A warp owns a head outright, so the per-tile bookkeeping is warp-local and
// needs `__syncwarp` rather than `__syncthreads` — the only block-wide
// barriers left are the two that fence the staged tile. The running max and
// the normalizer stay serial and ascending over the tile, matching
// `causal_attention_streaming` and the kernel above; only the tile *width*
// differs (GQA_KT rather than `n_warps * ATTN_KT`), which changes where the
// rescales land and so is a floating-point difference, not an algebraic one.
#define GQA_QT 4
#define GQA_KT 8

__global__ void attn_flash_causal_gqa(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    float* __restrict__ out,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* __restrict__ key_offset,
    float scale,
    int n_query
) {
    extern __shared__ float smem[];
    int gqa = q_heads / kv_heads;
    int dpt = head_dim >> 5;
    float* k_sh = smem;                            // GQA_KT * head_dim
    float* v_sh = k_sh + GQA_KT * head_dim;        // GQA_KT * head_dim
    float* w_sh = v_sh + GQA_KT * head_dim;        // gqa * GQA_QT * GQA_KT

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nthr = blockDim.x;

    long long qi0 = (long long)blockIdx.x * GQA_QT;
    int kvh = blockIdx.y;
    int h   = kvh * gqa + warp;      // this warp's query head
    float* my_w = w_sh + warp * (GQA_QT * GQA_KT);

    // This warp's query tile in registers. Lane `lane` owns dimensions
    // `lane, lane + 32, ...` of every row, so the dot product below reduces
    // over exactly the partition the untiled kernel used.
    float qr[GQA_QT][ATTN_MAXD];
    #pragma unroll
    for (int u = 0; u < GQA_QT; ++u) {
        long long qrow = qi0 + u;
        const float* qp = q + (qrow * (long long)q_heads + h) * (long long)head_dim;
        #pragma unroll
        for (int i = 0; i < ATTN_MAXD; ++i) {
            qr[u][i] = (i < dpt && qrow < (long long)n_query) ? qp[lane + 32 * i] : 0.0f;
        }
    }

    float acc[GQA_QT][ATTN_MAXD];
    float m[GQA_QT], ln[GQA_QT];
    #pragma unroll
    for (int u = 0; u < GQA_QT; ++u) {
        m[u] = neg_inf();
        ln[u] = 0.0f;
        #pragma unroll
        for (int i = 0; i < ATTN_MAXD; ++i) acc[u][i] = 0.0f;
    }

    int qt_live = (int)((long long)n_query - qi0);
    if (qt_live > GQA_QT) qt_live = GQA_QT;
    long long n_visible = (long long)(*key_offset) + qi0 + qt_live;

    for (long long j0 = 0; j0 < n_visible; j0 += GQA_KT) {
        // Stage the tile. `n_visible` is block-uniform, so every warp runs the
        // same trip count and the barriers below are reached by all of them.
        __syncthreads();
        // Every load for the tile is issued before any of it is stored; see
        // the same loop in `attn_flash_decode_split` for why. Costs
        // `2 * GQA_KT` registers, which is the reason it is measured here
        // rather than assumed: this kernel is already at the two-block
        // boundary where the decode one has room to spare.
        for (int d = tid; d < head_dim; d += nthr) {
            float kreg[GQA_KT];
            float vreg[GQA_KT];
            #pragma unroll
            for (int jj = 0; jj < GQA_KT; ++jj) {
                long long key = j0 + jj;
                bool live = key < n_visible;
                long long at = (key * (long long)kv_heads + kvh) * (long long)head_dim + d;
                kreg[jj] = live ? h2f(k[at]) : 0.0f;
                vreg[jj] = live ? h2f(v[at]) : 0.0f;
            }
            #pragma unroll
            for (int jj = 0; jj < GQA_KT; ++jj) {
                k_sh[jj * head_dim + d] = kreg[jj];
                v_sh[jj * head_dim + d] = vreg[jj];
            }
        }
        __syncthreads();

        // Scores. One shared read of a key dimension feeds GQA_QT multiply-adds.
        #pragma unroll
        for (int jj = 0; jj < GQA_KT; ++jj) {
            float part[GQA_QT];
            #pragma unroll
            for (int u = 0; u < GQA_QT; ++u) part[u] = 0.0f;
            #pragma unroll
            for (int i = 0; i < ATTN_MAXD; ++i) {
                if (i < dpt) {
                    float kd = k_sh[jj * head_dim + lane + 32 * i];
                    #pragma unroll
                    for (int u = 0; u < GQA_QT; ++u) part[u] += qr[u][i] * kd;
                }
            }
            #pragma unroll
            for (int u = 0; u < GQA_QT; ++u) {
                float p = part[u];
                for (int off = 16; off > 0; off >>= 1) {
                    p += __shfl_xor_sync(0xffffffff, p, off);
                }
                if (lane == 0) my_w[u * GQA_KT + jj] = p * scale;
            }
        }
        __syncwarp();

        // The running max, serial and ascending over the tile. Every lane
        // sweeps it redundantly: that is GQA_KT conflict-free shared
        // broadcasts, cheaper than serializing onto one lane and broadcasting
        // the result back. `corr` matches the reference's first-tile guard,
        // where there is no accumulator to rescale and expf(-inf - -inf) is NaN.
        float corr[GQA_QT];
        #pragma unroll
        for (int u = 0; u < GQA_QT; ++u) {
            long long limit = (long long)(*key_offset) + qi0 + u;
            float tmax = neg_inf();
            for (int w = 0; w < GQA_KT; ++w) {
                if (j0 + w <= limit) tmax = fmaxf(tmax, my_w[u * GQA_KT + w]);
            }
            float m0 = m[u];
            float nm = fmaxf(m0, tmax);
            corr[u] = (m0 == neg_inf()) ? 0.0f : expf(m0 - nm);
            m[u] = nm;
        }

        // One exponential per slot. Masked slots store a literal zero, which is
        // what lets a row whose causal bound ended earlier contribute exactly
        // nothing to the tiles past it: `a += 0.0f * v` and `l += 0.0f` are
        // both exact. Every read of `my_w` happens before any write to it.
        float wl[GQA_QT];
        #pragma unroll
        for (int u = 0; u < GQA_QT; ++u) {
            long long limit = (long long)(*key_offset) + qi0 + u;
            float s = (lane < GQA_KT) ? my_w[u * GQA_KT + lane] : 0.0f;
            wl[u] = (lane < GQA_KT && j0 + lane <= limit) ? expf(s - m[u]) : 0.0f;
        }
        __syncwarp();
        #pragma unroll
        for (int u = 0; u < GQA_QT; ++u) {
            if (lane < GQA_KT) my_w[u * GQA_KT + lane] = wl[u];
        }
        __syncwarp();

        // The normalizer, serial and ascending like the max above.
        #pragma unroll
        for (int u = 0; u < GQA_QT; ++u) {
            float lsum = 0.0f;
            for (int w = 0; w < GQA_KT; ++w) lsum += my_w[u * GQA_KT + w];
            ln[u] = ln[u] * corr[u] + lsum;
        }

        // The values. One shared read of a value dimension serves GQA_QT rows.
        #pragma unroll
        for (int u = 0; u < GQA_QT; ++u) {
            #pragma unroll
            for (int i = 0; i < ATTN_MAXD; ++i) acc[u][i] *= corr[u];
        }
        for (int w = 0; w < GQA_KT; ++w) {
            if (j0 + w >= n_visible) break;
            float wu[GQA_QT];
            #pragma unroll
            for (int u = 0; u < GQA_QT; ++u) wu[u] = my_w[u * GQA_KT + w];
            #pragma unroll
            for (int i = 0; i < ATTN_MAXD; ++i) {
                if (i < dpt) {
                    float vv = v_sh[w * head_dim + lane + 32 * i];
                    #pragma unroll
                    for (int u = 0; u < GQA_QT; ++u) acc[u][i] += wu[u] * vv;
                }
            }
        }
    }

    #pragma unroll
    for (int u = 0; u < GQA_QT; ++u) {
        long long qrow = qi0 + u;
        if (qrow < (long long)n_query) {
            float* op = out + (qrow * (long long)q_heads + h) * (long long)head_dim;
            #pragma unroll
            for (int i = 0; i < ATTN_MAXD; ++i) {
                if (i < dpt) op[lane + 32 * i] = acc[u][i] / ln[u];
            }
        }
    }
}

