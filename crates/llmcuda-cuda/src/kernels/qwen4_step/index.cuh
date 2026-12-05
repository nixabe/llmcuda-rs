// One key's rotary pairs, dealt to the block's threads. NEOX pairing (`j`
// with `j + half`), the frequency from the pair index, in double precision
// as `q4_index_pool` has it. Each pair is one thread's from start to end.
__device__ __forceinline__ void q4s_rotate(float* v, int half, double position, float theta) {
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        double freq = pow((double)theta, -2.0 * (double)j / (double)(2 * half));
        double angle = position * freq;
        float sin_a = (float)sin(angle);
        float cos_a = (float)cos(angle);
        float x0 = v[j];
        float x1 = v[j + half];
        v[j] = __fsub_rn(__fmul_rn(x0, cos_a), __fmul_rn(x1, sin_a));
        v[j + half] = __fadd_rn(__fmul_rn(x0, sin_a), __fmul_rn(x1, cos_a));
    }
}

// `x * w / sqrt(mean(x^2) + eps)` over a `d`-wide row in place. The sum of
// squares is one thread's, in index order, as the reference sums it.
__device__ __forceinline__ void q4s_normalize(float* v, const float* weight, int d, float eps) {
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int j = 0; j < d; ++j) sum = __fadd_rn(sum, __fmul_rn(v[j], v[j]));
        q4s_shared[0] = 1.0f / sqrtf(sum / (float)d + eps);
    }
    __syncthreads();
    float scale = q4s_shared[0];
    for (int j = threadIdx.x; j < d; j += blockDim.x)
        v[j] = __fmul_rn(__fmul_rn(v[j], scale), weight[j]);
    __syncthreads();
}

extern "C" {

// `q4_index_pool` for a pass of a few positions: the blocks it completes
// one after another, each across the block's threads, then the carry.
//
// grid: 1.
__global__ void q4s_index_pool(
    const float* __restrict__ raw, float* partial, float* pooled,
    const float* __restrict__ weight, const int* __restrict__ first_position,
    int t, int d, int block, float eps, int rotated, float theta
) {
    int p0 = *first_position;
    int first_block = p0 / block;
    int complete = (p0 + t) / block - first_block;
    for (int i = 0; i < complete; ++i) {
        int b = first_block + i;
        float* key = pooled + (long long)b * d;
        for (int j = threadIdx.x; j < d; j += blockDim.x) {
            // Members before the pass are in the carry, and only the first
            // block has any.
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

// `q4_index_query`: each head's row RMS-normalized and rotated to its
// position, in place.
//
// grid: (positions, heads).
__global__ void q4s_index_query(
    float* q, const float* __restrict__ weight, const int* __restrict__ first_position,
    int d, float eps, int rotated, float theta
) {
    int row = blockIdx.x;
    float* v = q + ((long long)row * gridDim.y + blockIdx.y) * d;
    q4s_normalize(v, weight, d, eps);
    q4s_rotate(v, rotated / 2, (double)(*first_position + row), theta);
}

// The indexer's rotation at an image sequence's positions, on rows the
// normalization left unrotated: pair `j` of each of a row's `gridDim.y`
// vectors goes to the component of the row's `(t, h, w)` that
// `llmcuda_kernels::mrope::apply_imrope` gives it — `h` for `j % 3 == 1`
// below `3 * s1`, `w` for `j % 3 == 2` below `3 * s2`, `t` otherwise —
// with `q4s_rotate`'s arithmetic. For a text row the three are equal and
// this is `q4s_rotate` at that position.
//
// grid: (rows, vectors a row). Row `r` is `x`'s row `first_row + r`, its
// triple `triples[3 r ..]`.
__global__ void q4s_mrope_rotate(
    float* x, const int* __restrict__ triples, int first_row, int d, int rotated,
    float theta, int s1, int s2
) {
    int row = blockIdx.x;
    float* v = x + ((long long)(first_row + row) * gridDim.y + blockIdx.y) * d;
    const int* triple = triples + 3 * row;
    int half = rotated / 2;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        int p = triple[0];
        if (j % 3 == 1 && j < 3 * s1) p = triple[1];
        else if (j % 3 == 2 && j < 3 * s2) p = triple[2];
        double freq = pow((double)theta, -2.0 * (double)j / (double)(2 * half));
        double angle = (double)p * freq;
        float sin_a = (float)sin(angle);
        float cos_a = (float)cos(angle);
        float x0 = v[j];
        float x1 = v[j + half];
        v[j] = __fsub_rn(__fmul_rn(x0, cos_a), __fmul_rn(x1, sin_a));
        v[j + half] = __fadd_rn(__fmul_rn(x0, sin_a), __fmul_rn(x1, cos_a));
    }
}

// The MTP block's input before its projection, one (position, stream) row
// a block: the position's token embedding RMS-normalized with `enorm` over
// `hidden`, then the stream's `hidden` of the position's trunk residual `h`,
// RMS-normalized with `hnorm` over the whole of its `streams * hidden`
// (llama.cpp qwen4exp.cpp `graph_mtp`: `e_norm` repeated a stream,
// concatenated with `h_norm`). `out` is `[positions][streams][2 * hidden]`.
// grid: `positions * streams`. block: a whole number of warps, at most 1,024.
__global__ void q4s_mtp_input(const float* __restrict__ e, const float* __restrict__ h,
                              const float* __restrict__ enorm, const float* __restrict__ hnorm,
                              float* __restrict__ out, int hidden, int streams, float eps) {
    __shared__ float red[2][32];
    const int row = blockIdx.x, tid = threadIdx.x;
    const int t = row / streams, s = row % streams;
    const long long wide = (long long)hidden * streams;
    const float* er = e + (long long)t * hidden;
    const float* hr = h + (long long)t * wide;
    float pe = 0.0f, ph = 0.0f;
    for (int j = tid; j < hidden; j += blockDim.x) pe = fmaf(er[j], er[j], pe);
    for (long long j = tid; j < wide; j += blockDim.x) ph = fmaf(hr[j], hr[j], ph);
    for (int off = 16; off > 0; off >>= 1) {
        pe += __shfl_xor_sync(0xffffffff, pe, off);
        ph += __shfl_xor_sync(0xffffffff, ph, off);
    }
    const int warp = tid / 32, lane = tid % 32, warps = blockDim.x / 32;
    if (lane == 0) { red[0][warp] = pe; red[1][warp] = ph; }
    __syncthreads();
    if (warp == 0) {
        pe = lane < warps ? red[0][lane] : 0.0f;
        ph = lane < warps ? red[1][lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            pe += __shfl_xor_sync(0xffffffff, pe, off);
            ph += __shfl_xor_sync(0xffffffff, ph, off);
        }
        if (lane == 0) { red[0][0] = pe; red[1][0] = ph; }
    }
    __syncthreads();
    const float inv_e = 1.0f / sqrtf(red[0][0] / (float)hidden + eps);
    const float inv_h = 1.0f / sqrtf(red[1][0] / (float)wide + eps);
    float* o = out + (long long)row * 2 * hidden;
    const float* hs = hr + (long long)s * hidden;
    const float* gain = hnorm + (long long)s * hidden;
    for (int j = tid; j < hidden; j += blockDim.x) {
        o[j] = er[j] * inv_e * enorm[j];
        o[hidden + j] = hs[j] * inv_h * gain[j];
    }
}

}  // extern "C"

// `q4_index_select`'s scores: block `b` of row `r` scores
// `sum over heads of max(q_h . key_b, 0) / sqrt(d)`, each dot summed in index
// order and the heads in theirs, as that kernel and the reference sum them.
//
// grid: (ceil(blocks any row sees / blockDim.x), ceil(rows / R)). A thread
// owns one block key and carries the sums of every head of R query rows
// down it, so a key element is loaded once for all of them: scored a row at
// a time, a pass of 2,048 rows walked the sequence's block keys 2,048 times
// over, and that traffic, not the arithmetic, was its cost. The rows'
// queries are staged in shared memory.
template<int R>
__device__ __forceinline__ void q4s_index_score_impl(
    const float* __restrict__ queries, const float* __restrict__ pooled,
    float* __restrict__ scores, const int* __restrict__ first_position,
    int heads, int d, int block, int keep, int stride, int rows
) {
    int r0 = blockIdx.y * R;
    int nr = rows - r0 < R ? rows - r0 : R;
    int p0 = *first_position;
    // The most blocks any row of the group sees: its last row's.
    int visible = (p0 + r0 + nr) / block;
    if (visible <= keep) return;
    if ((int)(blockIdx.x * blockDim.x) >= visible) return;
    const float* q = queries + (long long)r0 * heads * d;
    for (int i = threadIdx.x; i < nr * heads * d; i += blockDim.x) q4s_shared[i] = q[i];
    __syncthreads();
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= visible) return;
    const float* key = pooled + (long long)b * d;
    float dot[R][Q4S_SCORE_HEADS];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int h = 0; h < Q4S_SCORE_HEADS; ++h) dot[r][h] = 0.0f;
    }
    for (int j = 0; j < d; ++j) {
        float kv = key[j];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
                if (r < nr && h < heads)
                    dot[r][h] = Q4S_MAC(dot[r][h], q4s_shared[(r * heads + h) * d + j], kv);
            }
        }
    }
    float scale = 1.0f / sqrtf((float)d);
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r >= nr) break;
        int row = r0 + r;
        int row_visible = (p0 + row + 1) / block;
        if (row_visible <= keep || b >= row_visible) continue;
        float score = 0.0f;
        #pragma unroll
        for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
            if (h < heads && dot[r][h] > 0.0f) score = Q4S_MAC(score, dot[r][h], scale);
        }
        scores[(long long)row * stride + b] = score;
    }
}

extern "C" {

__global__ void q4s_index_score_r1(
    const float* __restrict__ queries, const float* __restrict__ pooled,
    float* __restrict__ scores, const int* __restrict__ first_position,
    int heads, int d, int block, int keep, int stride, int rows
) {
    q4s_index_score_impl<1>(queries, pooled, scores, first_position, heads, d, block, keep,
                            stride, rows);
}

__global__ void q4s_index_score_r8(
    const float* __restrict__ queries, const float* __restrict__ pooled,
    float* __restrict__ scores, const int* __restrict__ first_position,
    int heads, int d, int block, int keep, int stride, int rows
) {
    q4s_index_score_impl<8>(queries, pooled, scores, first_position, heads, d, block, keep,
                            stride, rows);
}

// `q4_index_select`'s selection over the scores `q4s_index_score` wrote: the
// `keep` best of a row's visible blocks, ascending, ties to the earlier.
//
// The threshold is bisected on the score's bit pattern (no score is
// negative). A thread counts its own contiguous chunk, a warp sums its
// lanes, and every thread adds the warps' counts for itself from one of two
// arrays that alternate by pass, so a pass is one barrier.
//
// grid: (rows,). block: 512 threads. shared: 2 * 16 + 2 * 512 + 1 words.
__global__ void q4s_index_pick(
    const float* __restrict__ scores, int* __restrict__ out,
    const int* __restrict__ first_position,
    int block, int keep, int stride
) {
    unsigned* warp_count = (unsigned*)q4s_shared;          // [2][16]
    unsigned* count_a = warp_count + 32;                    // [512]
    unsigned* count_b = count_a + 512;                      // [512]
    unsigned* shared_ties = count_b + 512;
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int threads = blockDim.x;
    int warps = threads >> 5;
    int visible = (*first_position + row + 1) / block;
    int* o = out + (long long)row * keep;
    if (visible <= keep) {
        for (int b = tid; b < visible; b += threads) o[b] = b;
        return;
    }
    // Contiguous chunks, so that each thread's selected blocks are a run of
    // the ascending output.
    int chunk = (visible + threads - 1) / threads;
    int lo = tid * chunk;
    int hi = lo + chunk < visible ? lo + chunk : visible;
    const unsigned* keys = (const unsigned*)(scores + (long long)row * stride);

    unsigned threshold = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        unsigned candidate = threshold | (1u << bit);
        unsigned n = 0u;
        for (int b = lo; b < hi; ++b) n += keys[b] >= candidate ? 1u : 0u;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) n += __shfl_xor_sync(0xffffffff, n, off);
        unsigned* mine = warp_count + (bit & 1) * 16;
        if ((tid & 31) == 0) mine[tid >> 5] = n;
        __syncthreads();
        unsigned total = 0u;
        for (int w = 0; w < warps; ++w) total += mine[w];
        if (total >= (unsigned)keep) threshold = candidate;
    }
    // Everything above the threshold is kept, and the earliest of those at
    // it until `keep` are.
    unsigned above = 0u, at = 0u;
    for (int b = lo; b < hi; ++b) {
        unsigned key = keys[b];
        above += key > threshold ? 1u : 0u;
        at += key == threshold ? 1u : 0u;
    }
    count_a[tid] = above;
    count_b[tid] = at;
    __syncthreads();
    if (tid == 0) {
        unsigned all_above = 0u;
        for (int c = 0; c < threads; ++c) all_above += count_a[c];
        unsigned ties = (unsigned)keep - all_above;
        unsigned offset = 0u, before = 0u;
        for (int c = 0; c < threads; ++c) {
            unsigned a = count_a[c], e = count_b[c];
            unsigned after = before + e;
            unsigned taken = (after < ties ? after : ties) - (before < ties ? before : ties);
            count_a[c] = offset;
            count_b[c] = before;
            offset += a + taken;
            before = after;
        }
        *shared_ties = ties;
    }
    __syncthreads();
    unsigned ties = *shared_ties;
    unsigned offset = count_a[tid];
    unsigned before = count_b[tid];
    for (int b = lo; b < hi; ++b) {
        unsigned key = keys[b];
        if (key > threshold || (key == threshold && before < ties)) o[offset++] = b;
        if (key == threshold) ++before;
    }
}

}  // extern "C"
