// A batched decode step's per-sequence work in one launch a kernel.
//
// A step of several sequences reads the weights once, but what belongs to a
// sequence — its indexer's block keys, its selection, its cache — was read
// a sequence at a time: a pool, a query rotation, a scoring, a pick, two
// gathers and a split decode read and its merge, launched for each. None of
// them is short of multiprocessors on its own (a pick is one block, a
// decode read 192 warps on 72), so three in a row waited on each other for
// nothing. Here a sequence is a plane of the grid, and its buffers arrive
// as pointer slots, as `attn_decode_rope_append_batch`'s do.
//
// Every kernel is the one-sequence kernel's arithmetic in its order: the
// same keys, selection and attention output to the bit
// (`qwen4_cuda_kernels_differential.rs`).

// Sequences one launch carries. Mirrors `attention::STEP_SLOTS`.
#define Q4S_SLOTS 8

__device__ __forceinline__ unsigned long long q4s_slot(
    int z,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long s4, unsigned long long s5, unsigned long long s6, unsigned long long s7
) {
    switch (z) {
        case 0: return s0; case 1: return s1; case 2: return s2; case 3: return s3;
        case 4: return s4; case 5: return s5; case 6: return s6; default: return s7;
    }
}

#define Q4S_SLOT_PARAMS(n) \
    unsigned long long n##0, unsigned long long n##1, unsigned long long n##2, \
    unsigned long long n##3, unsigned long long n##4, unsigned long long n##5, \
    unsigned long long n##6, unsigned long long n##7
#define Q4S_SLOT(z, n) q4s_slot((z), n##0, n##1, n##2, n##3, n##4, n##5, n##6, n##7)

// binary16 pairs as `attention/prelude.cuh` unpacks them: that source is
// another module's.
__device__ __forceinline__ float q4s_neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ void q4s_h2f2(unsigned w, float* lo, float* hi) {
    asm("{ .reg .f16 a, b;\n"
        "  mov.b32 {a, b}, %2;\n"
        "  cvt.f32.f16 %0, a;\n"
        "  cvt.f32.f16 %1, b; }\n"
        : "=f"(*lo), "=f"(*hi) : "r"(w));
}

// Mirrors `ATTN_MAXD` and `DEC_MAXG`.
#define Q4S_MAXD 8
#define Q4S_MAXG 8

extern "C" {

// `q4s_index_pool` for one position of each of `gridDim.x` sequences: block
// `s` folds row `s` of `raw` into sequence `s`'s carry, and into a block key
// when the position completes one.
//
// grid: (sequences,).
__global__ void q4s_index_pool_seqs(
    const float* __restrict__ raw, const float* __restrict__ weight,
    int d, int block, float eps, int rotated, float theta,
    Q4S_SLOT_PARAMS(partial_), Q4S_SLOT_PARAMS(pooled_), Q4S_SLOT_PARAMS(pos_)
) {
    int s = blockIdx.x;
    raw += (long long)s * d;
    float* partial = (float*)Q4S_SLOT(s, partial_);
    float* pooled = (float*)Q4S_SLOT(s, pooled_);
    int p0 = *(const int*)Q4S_SLOT(s, pos_);
    const int t = 1;
    int first_block = p0 / block;
    int complete = (p0 + t) / block - first_block;
    for (int i = 0; i < complete; ++i) {
        int b = first_block + i;
        float* key = pooled + (long long)b * d;
        for (int j = threadIdx.x; j < d; j += blockDim.x) {
            float sum = i == 0 ? partial[j] : 0.0f;
            for (int m = 0; m < block; ++m) {
                int row = b * block + m - p0;
                if (row >= 0) sum += raw[(long long)row * d + j];
            }
            key[j] = sum / (float)block;
        }
        __syncthreads();
        q4s_normalize(key, weight, d, eps);
        q4s_rotate(key, rotated / 2, (double)(b * block), theta);
        __syncthreads();
    }
    int open = (first_block + complete) * block;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float sum = complete == 0 ? partial[j] : 0.0f;
        for (int row = open > p0 ? open - p0 : 0; row < t; ++row)
            sum += raw[(long long)row * d + j];
        partial[j] = sum;
    }
}

// `q4s_index_query` for one row of each of `gridDim.x` sequences, each
// rotated to its own sequence's position.
//
// grid: (sequences, heads).
__global__ void q4s_index_query_seqs(
    float* q, const float* __restrict__ weight,
    int d, float eps, int rotated, float theta,
    Q4S_SLOT_PARAMS(pos_)
) {
    int s = blockIdx.x;
    float* v = q + ((long long)s * gridDim.y + blockIdx.y) * d;
    int p0 = *(const int*)Q4S_SLOT(s, pos_);
    q4s_normalize(v, weight, d, eps);
    q4s_rotate(v, rotated / 2, (double)p0, theta);
}

// `q4s_index_score_r1` for one row of each of `gridDim.y` sequences against
// its own sequence's block keys: row `s` of `queries` and of `scores`.
//
// grid: (ceil(most blocks any sequence sees / blockDim.x), sequences).
__global__ void q4s_index_score_seqs(
    const float* __restrict__ queries, float* __restrict__ scores,
    int heads, int d, int block, int keep, int stride,
    Q4S_SLOT_PARAMS(pooled_), Q4S_SLOT_PARAMS(pos_)
) {
    int s = blockIdx.y;
    const float* pooled = (const float*)Q4S_SLOT(s, pooled_);
    int p0 = *(const int*)Q4S_SLOT(s, pos_);
    int visible = (p0 + 1) / block;
    if (visible <= keep) return;
    if ((int)(blockIdx.x * blockDim.x) >= visible) return;
    const float* q = queries + (long long)s * heads * d;
    for (int i = threadIdx.x; i < heads * d; i += blockDim.x) q4s_shared[i] = q[i];
    __syncthreads();
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b_warp = blockIdx.x * blockDim.x + warp * 32;
    float* warp_k = q4s_shared + heads * d + warp * (32 * (Q4S_SCORE_TRIP + 1));
    int k_in_w = lane >> 2;
    int c4 = (lane & 3) * 4;
    float dot[Q4S_SCORE_HEADS];
    #pragma unroll
    for (int h = 0; h < Q4S_SCORE_HEADS; ++h) dot[h] = 0.0f;
    int j = 0;
    for (; j + Q4S_SCORE_TRIP <= d; j += Q4S_SCORE_TRIP) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            int k = st * 8 + k_in_w;
            int bk = b_warp + k;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (bk < visible) {
                const float* p = pooled + (long long)bk * d + j + c4;
                asm volatile("ld.global.nc.L2::128B.v4.f32 {%0,%1,%2,%3}, [%4];"
                             : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
            }
            float* dst = warp_k + k * (Q4S_SCORE_TRIP + 1) + c4;
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        __syncwarp();
        if (b < visible) {
            const float* kp = warp_k + lane * (Q4S_SCORE_TRIP + 1);
            #pragma unroll
            for (int i = 0; i < Q4S_SCORE_TRIP; ++i) {
                float kv = kp[i];
                #pragma unroll
                for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
                    if (h < heads) dot[h] = Q4S_MAC(dot[h], q4s_shared[h * d + j + i], kv);
                }
            }
        }
        __syncwarp();
    }
    if (b >= visible) return;
    const float* key = pooled + (long long)b * d;
    for (; j < d; ++j) {
        float kv = key[j];
        #pragma unroll
        for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
            if (h < heads) dot[h] = Q4S_MAC(dot[h], q4s_shared[h * d + j], kv);
        }
    }
    float scale = 1.0f / sqrtf((float)d);
    float score = 0.0f;
    #pragma unroll
    for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
        if (h < heads && dot[h] > 0.0f) score = Q4S_MAC(score, dot[h], scale);
    }
    scores[(long long)s * stride + b] = score;
}

// `q4s_index_pick` for one row of each of `gridDim.x` sequences, each at its
// own sequence's position: row `s` of `scores` into row `s` of `out`.
//
// grid: (sequences,). block: 512 threads. shared: as `q4s_index_pick`.
__global__ void q4s_index_pick_seqs(
    const float* __restrict__ scores, int* __restrict__ out,
    int block, int keep, int stride,
    Q4S_SLOT_PARAMS(pos_)
) {
    int row = blockIdx.x;
    int visible = (*(const int*)Q4S_SLOT(row, pos_) + 1) / block;
    q4s_pick_row((const unsigned*)(scores + (long long)row * stride),
                 out + (long long)row * keep, visible, keep);
}

// `attn_flash_decode_warp` (`attention/decode.cuh`) for one query row of
// each of `gridDim.z` sequences, over the rows of its own cache that the
// sequence's block list names — the gather and the read in one, a sequence
// a plane. Key `j` of a sequence's run is cache row
// `chosen[j >> shift] << shift | j & mask` while `j` is below the rows its
// list names, and `tail + j - listed` after: the run `q4_gather_rows` lays
// out, read where it lies. A sequence that reads densely names no rows and
// starts its tail at zero.
//
// Splits, loads and sums are that kernel's, so a sequence's partials are
// what it writes for the gathered run; `attn_flash_decode_combine_k2_batch`
// merges them, a sequence a plane as well.
//
// `shape` is `[sequences][3]`: rows the list names, the tail's first cache
// row, rows read.
//
// grid: (n_splits, kv_heads, sequences). block: one warp.
__global__ void q4s_decode_rows_seqs(
    const float* __restrict__ q,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int q_heads,
    int kv_heads,
    int head_dim,
    float scale,
    int n_splits,
    const int* __restrict__ blocks,
    const int* __restrict__ shape,
    int shift,
    int keep,
    Q4S_SLOT_PARAMS(k_), Q4S_SLOT_PARAMS(v_)
) {
    int seq = blockIdx.z;
    q += (long long)seq * q_heads * head_dim;
    part_acc += (long long)seq * n_splits * q_heads * head_dim;
    part_m += (long long)seq * n_splits * q_heads;
    part_l += (long long)seq * n_splits * q_heads;
    const unsigned short* k = (const unsigned short*)Q4S_SLOT(seq, k_);
    const unsigned short* v = (const unsigned short*)Q4S_SLOT(seq, v_);
    const int* chosen = blocks + (long long)seq * keep;
    long long listed = shape[3 * seq];
    long long tail = shape[3 * seq + 1];
    int mask = (1 << shift) - 1;

    int gqa = q_heads / kv_heads;
    int dpl = head_dim >> 5;          // dimensions this lane owns
    int wpl = dpl >> 1;               // packed 32-bit words behind them
    int lane = threadIdx.x;
    int split = blockIdx.x;
    int kvh = blockIdx.y;

    long long n_visible = (long long)shape[3 * seq + 2];
    long long per = (n_visible + n_splits - 1) / n_splits;
    long long begin = (long long)split * per;
    long long end = begin + per;
    if (end > n_visible) end = n_visible;

    float qr[Q4S_MAXG][Q4S_MAXD];
    float acc[Q4S_MAXG][Q4S_MAXD];
    float m[Q4S_MAXG], l[Q4S_MAXG];
    #pragma unroll
    for (int hh = 0; hh < Q4S_MAXG; ++hh) {
        m[hh] = q4s_neg_inf();
        l[hh] = 0.0f;
        #pragma unroll
        for (int i = 0; i < Q4S_MAXD; ++i) { qr[hh][i] = 0.0f; acc[hh][i] = 0.0f; }
        if (hh < gqa) {
            const float* qp =
                q + (long long)(kvh * gqa + hh) * (long long)head_dim;
            #pragma unroll
            for (int i = 0; i < Q4S_MAXD; ++i) {
                if (i < dpl) qr[hh][i] = qp[dpl * lane + i];
            }
        }
    }

    // A key's words are asked for a key ahead of the sums that read them:
    // its cache row is wherever its block list says, and found only a load
    // after the list is read, so a warp that asked as it went waited two
    // loads a key with nothing else to do.
#define Q4S_READ_KEY(key_, kw_, vw_)                                           \
    do {                                                                       \
        long long key = (key_);                                                \
        long long row = key < listed                                           \
            ? ((long long)chosen[key >> shift] << shift) | (key & mask)        \
            : tail + (key - listed);                                           \
        long long at = (row * (long long)kv_heads + kvh) * (long long)head_dim; \
        const unsigned* kp = (const unsigned*)(k + at);                        \
        const unsigned* vp = (const unsigned*)(v + at);                        \
        if (wpl == 4) {                                                        \
            uint4 kq = ((const uint4*)kp)[lane];                               \
            uint4 vq = ((const uint4*)vp)[lane];                               \
            kw_[0] = kq.x; kw_[1] = kq.y; kw_[2] = kq.z; kw_[3] = kq.w;        \
            vw_[0] = vq.x; vw_[1] = vq.y; vw_[2] = vq.z; vw_[3] = vq.w;        \
        } else {                                                               \
            _Pragma("unroll")                                                  \
            for (int p = 0; p < (Q4S_MAXD >> 1); ++p) {                        \
                kw_[p] = p < wpl ? kp[wpl * lane + p] : 0u;                    \
                vw_[p] = p < wpl ? vp[wpl * lane + p] : 0u;                    \
            }                                                                  \
        }                                                                      \
    } while (0)

    unsigned kn[Q4S_MAXD / 2], vn[Q4S_MAXD / 2];
    #pragma unroll
    for (int p = 0; p < (Q4S_MAXD >> 1); ++p) { kn[p] = 0u; vn[p] = 0u; }
    if (begin < end) Q4S_READ_KEY(begin, kn, vn);
    for (long long j0 = begin; j0 < end; ++j0) {
        unsigned kw[Q4S_MAXD / 2], vw[Q4S_MAXD / 2];
        #pragma unroll
        for (int p = 0; p < (Q4S_MAXD >> 1); ++p) { kw[p] = kn[p]; vw[p] = vn[p]; }
        if (j0 + 1 < end) Q4S_READ_KEY(j0 + 1, kn, vn);
        float kk[Q4S_MAXD], vv[Q4S_MAXD];
        #pragma unroll
        for (int p = 0; p < (Q4S_MAXD >> 1); ++p) {
            if (p < wpl) {
                q4s_h2f2(kw[p], &kk[2 * p], &kk[2 * p + 1]);
                q4s_h2f2(vw[p], &vv[2 * p], &vv[2 * p + 1]);
            }
        }
        #pragma unroll
        for (int hh = 0; hh < Q4S_MAXG; ++hh) {
            if (hh < gqa) {
                float part = 0.0f;
                #pragma unroll
                for (int i = 0; i < Q4S_MAXD; ++i) {
                    if (i < dpl) part += qr[hh][i] * kk[i];
                }
                for (int off = 16; off > 0; off >>= 1) {
                    part += __shfl_xor_sync(0xffffffff, part, off);
                }
                float s = part * scale;
                float nm = fmaxf(m[hh], s);
                if (nm != m[hh]) {
                    float corr = (m[hh] == q4s_neg_inf()) ? 0.0f : expf(m[hh] - nm);
                    l[hh] *= corr;
                    #pragma unroll
                    for (int i = 0; i < Q4S_MAXD; ++i) acc[hh][i] *= corr;
                    m[hh] = nm;
                }
                float e = expf(s - nm);
                l[hh] += e;
                #pragma unroll
                for (int i = 0; i < Q4S_MAXD; ++i) {
                    if (i < dpl) acc[hh][i] += e * vv[i];
                }
            }
        }
    }

    #pragma unroll
    for (int hh = 0; hh < Q4S_MAXG; ++hh) {
        if (hh < gqa) {
            int h = kvh * gqa + hh;
            float* pa =
                part_acc + ((long long)split * q_heads + h) * (long long)head_dim;
            #pragma unroll
            for (int i = 0; i < Q4S_MAXD; ++i) {
                if (i < dpl) pa[dpl * lane + i] = acc[hh][i];
            }
            if (lane == 0) {
                part_m[split * q_heads + h] = m[hh];
                part_l[split * q_heads + h] = l[hh];
            }
        }
    }
}

// The greedy choice of every row of `[rows][n]` logits, in two launches: a
// plane of blocks a row, each leaving its best value and that value's index
// in its slot of `[rows][Q4S_ARGMAX_BLOCKS]`, then a block a row over the
// slots. The lower index wins a tie at every level. Every thread starts from
// index 0 at -inf, as the host's argmax does (`TokenPicker`), and not from
// the row's first value, as the one-row pair of `device-kernels/src/
// sampling.rs` does: a NaN there would compare false with every number and
// be chosen over them. A row of nothing above -inf answers 0.
#define Q4S_ARGMAX_THREADS 256

__device__ __forceinline__ void q4s_argmax_keep(float& bv, int& bi, float v, int i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

#define Q4S_ARGMAX_NONE __int_as_float(0xff800000)

// A block's best of its threads', in thread 0.
__device__ __forceinline__ void q4s_argmax_block(float& bv, int& bi) {
    __shared__ float sv[Q4S_ARGMAX_THREADS / 32];
    __shared__ int si[Q4S_ARGMAX_THREADS / 32];
    const int lane = threadIdx.x & 31;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffff, bv, off);
        const int oi = __shfl_down_sync(0xffffffff, bi, off);
        q4s_argmax_keep(bv, bi, ov, oi);
    }
    if (lane == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < Q4S_ARGMAX_THREADS / 32; ++w) q4s_argmax_keep(bv, bi, sv[w], si[w]);
    }
}

__global__ void __launch_bounds__(Q4S_ARGMAX_THREADS)
q4s_argmax_parts(const float* __restrict__ logits, int n, int slots,
                 float* __restrict__ values, int* __restrict__ indices) {
    const float* x = logits + (long long)blockIdx.y * n;
    float bv = Q4S_ARGMAX_NONE;
    int bi = 0;
    // `n` is any int, and the last step goes past it.
    for (long long i = blockIdx.x * Q4S_ARGMAX_THREADS + threadIdx.x; i < n;
         i += gridDim.x * Q4S_ARGMAX_THREADS) {
        q4s_argmax_keep(bv, bi, x[i], (int)i);
    }
    q4s_argmax_block(bv, bi);
    if (threadIdx.x == 0) {
        values[blockIdx.y * slots + blockIdx.x] = bv;
        indices[blockIdx.y * slots + blockIdx.x] = bi;
    }
}

__global__ void __launch_bounds__(Q4S_ARGMAX_THREADS)
q4s_argmax_rows(const float* __restrict__ values, const int* __restrict__ indices,
                int parts, int slots, int* __restrict__ out) {
    const float* pv = values + blockIdx.x * slots;
    const int* pi = indices + blockIdx.x * slots;
    float bv = Q4S_ARGMAX_NONE;
    int bi = 0;
    for (int i = threadIdx.x; i < parts; i += Q4S_ARGMAX_THREADS) {
        q4s_argmax_keep(bv, bi, pv[i], pi[i]);
    }
    q4s_argmax_block(bv, bi);
    if (threadIdx.x == 0) out[blockIdx.x] = bi;
}

}  // extern "C"
