#define ATTN_FLASH(NAME, QT)                                                  \
__global__ void NAME(                                                           \
    const float* __restrict__ q,                                                \
    const unsigned short* __restrict__ k,                                       \
    const unsigned short* __restrict__ v,                                       \
    float* __restrict__ out,                                                    \
    int q_heads,                                                                \
    int kv_heads,                                                               \
    int head_dim,                                                               \
    const int* __restrict__ key_offset,                                         \
    float scale,                                                                \
    int n_query                                                                 \
) {                                                                             \
    extern __shared__ float smem[];                                             \
    int n_warps = blockDim.x >> 5;                                              \
    int tile = n_warps * ATTN_KT;  /* keys per barrier pair */                  \
    float* score_sh = smem;  /* QT * tile */                                    \
    float* w_sh     = score_sh + QT * tile;                                     \
    float* m_sh     = w_sh + QT * tile;  /* QT, the running maxima */           \
    float* l_sh     = m_sh + QT;  /* QT, the normalizers */                     \
    float* corr_sh  = l_sh + QT;  /* QT, this tile's rescale */                 \
                                                                                \
    long long qi0 = (long long)blockIdx.x * QT;                                 \
    int h = blockIdx.y;                                                         \
    int kvh = h / (q_heads / kv_heads);  /* GQA: never assume 1:1 */            \
    int tid = threadIdx.x;                                                      \
    int lane = tid & 31;                                                        \
    int warp = tid >> 5;                                                        \
    int dpt = head_dim >> 5;                                                    \
                                                                                \
    /* The query tile in registers rather than shared. */                       \
    /* */                                                                       \
    /* Lane `lane` owns dimensions `lane, lane + 32, ...` of *every* row in the */ \
    /* tile — the same partition of the contraction the untiled kernel gave one */ \
    /* block, so the dot product below sums in the same order. Holding it in */ \
    /* registers is what turns the score loop from one shared read per */       \
    /* multiply-add into none: a key element is loaded once and multiplied */   \
    /* QT times. */                                                             \
    float qr[QT][ATTN_MAXD];                                                    \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < QT; ++u) {                                              \
        long long qrow = qi0 + u;                                               \
        const float* qp = q + (qrow * (long long)q_heads + h) * (long long)head_dim; \
        _Pragma("unroll")                                                       \
        for (int i = 0; i < ATTN_MAXD; ++i) {                                   \
            qr[u][i] = (i < dpt && qrow < (long long)n_query) ? qp[lane + 32 * i] : 0.0f; \
        }                                                                       \
    }                                                                           \
                                                                                \
    if (tid < QT) {                                                             \
        m_sh[tid] = neg_inf();                                                  \
        l_sh[tid] = 0.0f;                                                       \
    }                                                                           \
    float acc[QT];                                                              \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < QT; ++u) acc[u] = 0.0f;                                 \
                                                                                \
    /* Rows of the tile that exist, and the deepest key any of them sees. The */ \
    /* causal bound is per row — row `qi0 + u` sees keys `[0, key_offset + qi0 */ \
    /* + u]` inclusive — so the loop runs to the *last* row's bound and the */  \
    /* earlier rows mask the tail off. See the mask in phase 1. */              \
    int qt_live = (int)((long long)n_query - qi0);                              \
    if (qt_live > QT) qt_live = QT;                                             \
    long long n_visible = (long long)(*key_offset) + qi0 + qt_live;             \
                                                                                \
    /* One thread per (query row, key slot) for the softmax phases. */          \
    int su = tid / tile;                                                        \
    int sw = tid - su * tile;                                                   \
                                                                                \
    __syncthreads();                                                            \
                                                                                \
    for (long long j0 = 0; j0 < n_visible; j0 += tile) {                        \
        /* ATTN_KT keys per warp per trip, not one. */                          \
        /* */                                                                   \
        /* `key = j0 + warp * ATTN_KT + r` stored at `score_sh[u * tile + warp */ \
        /* * ATTN_KT + r]` keeps slot `w` holding key `j0 + w`, which is what */ \
        /* lets the value accumulation below stay a single ascending sweep. */  \
        _Pragma("unroll")                                                       \
        for (int r = 0; r < ATTN_KT; ++r) {                                     \
            long long key = j0 + (long long)warp * ATTN_KT + r;                 \
            float part[QT];                                                     \
            _Pragma("unroll")                                                   \
            for (int u = 0; u < QT; ++u) part[u] = 0.0f;                        \
            if (key < n_visible) {                                              \
                const unsigned short* krow =                                    \
                    k + (key * (long long)kv_heads + kvh) * (long long)head_dim; \
                /* Lane l takes dimensions l, l+32, l+64, ...: consecutive lanes */ \
                /* read consecutive floats, so every load is a full 128 B */    \
                /* transaction, and one such load feeds QT multiply-adds. */    \
                _Pragma("unroll")                                               \
                for (int i = 0; i < ATTN_MAXD; ++i) {                           \
                    if (i < dpt) {                                              \
                        float kd = h2f(krow[lane + 32 * i]);                    \
                        _Pragma("unroll")                                       \
                        for (int u = 0; u < QT; ++u) part[u] += qr[u][i] * kd;  \
                    }                                                           \
                }                                                               \
            }                                                                   \
            _Pragma("unroll")                                                   \
            for (int u = 0; u < QT; ++u) {                                      \
                float p = part[u];                                              \
                for (int off = 16; off > 0; off >>= 1) {                        \
                    p += __shfl_xor_sync(0xffffffff, p, off);                   \
                }                                                               \
                if (lane == 0) score_sh[u * tile + warp * ATTN_KT + r] = p * scale; \
            }                                                                   \
        }                                                                       \
        __syncthreads();                                                        \
                                                                                \
        /* Phase 1: the running max, one thread per query row. */               \
        /* */                                                                   \
        /* Serial and ascending over the tile, which is the order the untiled */ \
        /* kernel folded it in. A warp butterfly would be faster and would also */ \
        /* be a different reduction; `fmaxf` happens to be associative in */    \
        /* floating point, but the normalizer in phase 3 is not, so the two are */ \
        /* kept the same shape rather than one being quietly special. */        \
        if (tid < QT) {                                                         \
            long long limit = (long long)(*key_offset) + qi0 + tid;             \
            float tmax = neg_inf();                                             \
            for (int w = 0; w < tile; ++w) {                                    \
                if (j0 + w <= limit) tmax = fmaxf(tmax, score_sh[tid * tile + w]); \
            }                                                                   \
            float m0 = m_sh[tid];                                               \
            float new_m = fmaxf(m0, tmax);                                      \
            /* Matches the reference's guard exactly: on the first tile there is */ \
            /* no accumulator to rescale and expf(-inf - -inf) would be NaN. */ \
            corr_sh[tid] = (m0 == neg_inf()) ? 0.0f : expf(m0 - new_m);         \
            m_sh[tid] = new_m;                                                  \
        }                                                                       \
        __syncthreads();                                                        \
                                                                                \
        /* Phase 2: one exponential per slot, all in parallel. Masked slots */  \
        /* write a literal zero, which is what makes a row whose causal bound */ \
        /* ended earlier contribute exactly nothing to the tiles past it — */   \
        /* `a += 0.0f * v` and `lsum += 0.0f` are both exact. */                \
        if (tid < QT * tile) {                                                  \
            long long limit = (long long)(*key_offset) + qi0 + su;              \
            w_sh[su * tile + sw] = (j0 + sw <= limit)                           \
                ? expf(score_sh[su * tile + sw] - m_sh[su])                     \
                : 0.0f;                                                         \
        }                                                                       \
        __syncthreads();                                                        \
                                                                                \
        /* Phase 3: the normalizer, serial and ascending. Independent of phase */ \
        /* 4, so the two run without a barrier between them. */                 \
        if (tid < QT) {                                                         \
            float lsum = 0.0f;                                                  \
            for (int w = 0; w < tile; ++w) lsum += w_sh[tid * tile + w];        \
            l_sh[tid] = l_sh[tid] * corr_sh[tid] + lsum;                        \
        }                                                                       \
                                                                                \
        /* Phase 4: the values. One global load per key now serves QT */        \
        /* rows instead of one, which is the whole point of the query tile. */  \
        _Pragma("unroll")                                                       \
        for (int u = 0; u < QT; ++u) acc[u] = acc[u] * corr_sh[u];              \
        for (int w = 0; w < tile; ++w) {                                        \
            if (j0 + w >= n_visible) break;                                     \
            float vv = h2f(                                                     \
                v[((j0 + w) * (long long)kv_heads + kvh) * (long long)head_dim + tid]); \
            _Pragma("unroll")                                                   \
            for (int u = 0; u < QT; ++u) acc[u] += w_sh[u * tile + w] * vv;     \
        }                                                                       \
                                                                                \
        /* Before the next iteration overwrites score_sh and w_sh. */           \
        __syncthreads();                                                        \
    }                                                                           \
                                                                                \
    _Pragma("unroll")                                                           \
    for (int u = 0; u < QT; ++u) {                                              \
        long long qrow = qi0 + u;                                               \
        if (qrow < (long long)n_query) {                                        \
            out[(qrow * (long long)q_heads + h) * (long long)head_dim + tid] =  \
                acc[u] / l_sh[u];                                               \
        }                                                                       \
    }                                                                           \
}

// Eight query rows for prefill. One for decode, where seven of the eight
// register rows would be a masked-off row past `n_query`: the score loop would
// still run eight multiply-adds and eight shuffle reductions per key to throw
// seven of them away, and attention is 8% of a decode step. Measured 104.1 ->
// 99.7 tok/s before this instantiation existed.
//
// They are separate kernels rather than one macro at two widths because the
// two shapes want different softmax bookkeeping. At eight rows the per-tile
// max and normalizer are one thread per row, because every thread sweeping
// `QT * tile` shared floats would cost more than the value loop it amortizes.
// At one row there is nothing to amortize: the redundant sweep is 32 shared
// broadcasts, and paying it in every thread is cheaper than serializing it
// onto one and adding a barrier. `attn_flash_causal_t1` is therefore the
// pre-tiling kernel, unchanged.
ATTN_FLASH(attn_flash_causal, ATTN_QT)

