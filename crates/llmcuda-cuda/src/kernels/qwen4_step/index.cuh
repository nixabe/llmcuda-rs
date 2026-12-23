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

// `q4s_index_pool` for a pass of any width: a block of the grid a block of
// positions the pass completes, where `q4_index_pool` and the kernel above
// walk them one after another on one multiprocessor — 1.15 ms a launch for
// the 512 a 2,048-row pass completes. The same sums in the same order, so
// the same keys and carry.
//
// Block 0 also leaves the carry, after its own key: that key is the one
// that reads the carry as it was, and a thread reads its element before it
// writes it.
//
// grid: `t / block + 1`, which no alignment of the pass completes more than.
__global__ void q4s_index_pool_wide(
    const float* __restrict__ raw, float* partial, float* pooled,
    const float* __restrict__ weight, const int* __restrict__ first_position,
    int t, int d, int block, float eps, int rotated, float theta
) {
    int p0 = *first_position;
    int first_block = p0 / block;
    int complete = (p0 + t) / block - first_block;
    int i = blockIdx.x;
    if (i < complete) {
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
    }
    if (i != 0) return;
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
#define Q4S_SCORE_TRIP 16
// Sixteen floats from a 16-byte-aligned address, as four loads.
__device__ __forceinline__ void q4s_load_trip(const float* __restrict__ from, float* to) {
    const float4* p = (const float4*)from;
    float4 a = p[0], b = p[1], c = p[2], e = p[3];
    to[0] = a.x; to[1] = a.y; to[2] = a.z; to[3] = a.w;
    to[4] = b.x; to[5] = b.y; to[6] = b.z; to[7] = b.w;
    to[8] = c.x; to[9] = c.y; to[10] = c.z; to[11] = c.w;
    to[12] = e.x; to[13] = e.y; to[14] = e.z; to[15] = e.w;
}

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
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b_warp = blockIdx.x * blockDim.x + warp * 32;
    float dot[R][Q4S_SCORE_HEADS];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int h = 0; h < Q4S_SCORE_HEADS; ++h) dot[r][h] = 0.0f;
    }
    int j = 0;
    if (R == 1) {
        // Coalesced per-warp key staging: 4 lanes read 16 contiguous floats
        // (64 bytes = 2 full 32B sectors) of one key per float4 load into
        // stride-17 shared memory, then each lane walks its own key in exact
        // ascending index order.
        float* warp_k = q4s_shared + heads * d + warp * (32 * (Q4S_SCORE_TRIP + 1));
        int k_in_w = lane >> 2;
        int c4 = (lane & 3) * 4;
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
                        if (h < heads)
                            dot[0][h] = Q4S_MAC(dot[0][h], q4s_shared[h * d + j + i], kv);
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
                if (h < heads)
                    dot[0][h] = Q4S_MAC(dot[0][h], q4s_shared[h * d + j], kv);
            }
        }
    } else {
        if (b >= visible) return;
        const float* key = pooled + (long long)b * d;
        // Sixteen of the key's dimensions a trip, their four loads issued
        // together: a load a dimension, each waited for before the sums it
        // feeds, was most of a deep step's scoring. The sums keep their order.
        for (; j + Q4S_SCORE_TRIP <= d; j += Q4S_SCORE_TRIP) {
            float kv[Q4S_SCORE_TRIP];
            q4s_load_trip(key + j, kv);
            #pragma unroll
            for (int i = 0; i < Q4S_SCORE_TRIP; ++i) {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    #pragma unroll
                    for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
                        if (r < nr && h < heads)
                            dot[r][h] = Q4S_MAC(
                                dot[r][h], q4s_shared[(r * heads + h) * d + j + i], kv[i]);
                    }
                }
            }
        }
        for (; j < d; ++j) {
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

}  // extern "C"

