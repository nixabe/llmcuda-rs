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

// A thread's contiguous chunk of a row's keys, held in `HELD` registers
// while the selection bisects: read from memory every pass, the keys were
// what a deep step's selection waited for — 95 us a launch at 30,720
// positions against 23 at 3,072. `HELD` zero reads them from memory, for a
// chunk no register file holds.
//
// A slot past the chunk holds zero, and no candidate is zero.
template<int HELD>
struct Q4sChunk {
    const unsigned* keys;
    int lo, hi;
    unsigned held[HELD > 0 ? HELD : 1];

    __device__ __forceinline__ void load() {
        #pragma unroll
        for (int i = 0; i < HELD; ++i) held[i] = lo + i < hi ? keys[lo + i] : 0u;
    }
};

// How many of a thread's keys are at or above each of three candidates, the
// counts packed 21 bits each.
template<int HELD>
__device__ __forceinline__ unsigned long long q4s_pick_count(
    const Q4sChunk<HELD>& chunk, unsigned c1, unsigned c2, unsigned c3
) {
    unsigned n1 = 0u, n2 = 0u, n3 = 0u;
    if (HELD > 0) {
        #pragma unroll
        for (int i = 0; i < HELD; ++i) {
            unsigned key = chunk.held[i];
            n1 += key >= c1 ? 1u : 0u;
            n2 += key >= c2 ? 1u : 0u;
            n3 += key >= c3 ? 1u : 0u;
        }
    } else {
        for (int b = chunk.lo; b < chunk.hi; ++b) {
            unsigned key = chunk.keys[b];
            n1 += key >= c1 ? 1u : 0u;
            n2 += key >= c2 ? 1u : 0u;
            n3 += key >= c3 ? 1u : 0u;
        }
    }
    return (unsigned long long)n1 | ((unsigned long long)n2 << 21)
        | ((unsigned long long)n3 << 42);
}

// A bit pattern that the `keep` best of a thread block's keys reach and no
// more than its ties do: the selection's threshold — the largest such, or
// one that exactly `keep` keys reach, whichever the bisection meets first.
// No score is negative, so a score's order is its bits'.
//
// Bisected two bits a pass: a thread counts its own chunk against the three
// candidates those bits allow, a warp sums its lanes, and every warp adds
// the warps' counts for itself from one of two arrays that alternate by
// pass, so a pass is one barrier. The largest candidate that `keep` keys
// reach is what two passes of one bit would have chosen.
//
// shared: the first 2 * 16 * 2 words.
template<int HELD>
__device__ __forceinline__ unsigned q4s_pick_threshold(
    const Q4sChunk<HELD>& chunk, int visible, int keep
) {
    unsigned long long* warp_count = (unsigned long long*)q4s_shared;   // [2][16]
    int warps = blockDim.x >> 5;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    const unsigned long long field = (1ull << 21) - 1ull;
    unsigned threshold = 0u;
    for (int bit = 30; bit >= 0; bit -= 2) {
        unsigned c1 = threshold | (1u << bit);
        unsigned c2 = threshold | (2u << bit);
        unsigned c3 = threshold | (3u << bit);
        unsigned long long n = q4s_pick_count(chunk, c1, c2, c3);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) n += __shfl_xor_sync(0xffffffff, n, off);
        unsigned long long* mine = warp_count + ((bit >> 1) & 1) * 16;
        if (lane == 0) mine[warp] = n;
        __syncthreads();
        // A lane a warp's count, summed across the lanes: sixteen loads a
        // warp where a loop is sixteen a thread. A field holds any count of
        // fewer than 2^21 blocks.
        unsigned long long c = lane < warps ? mine[lane] : 0ull;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) c += __shfl_xor_sync(0xffffffff, c, off);
        unsigned t1 = (unsigned)(c & field);
        unsigned t2 = (unsigned)((c >> 21) & field);
        unsigned t3 = (unsigned)(c >> 42);
        unsigned reached = (unsigned)visible;
        if (t3 >= (unsigned)keep) { threshold = c3; reached = t3; }
        else if (t2 >= (unsigned)keep) { threshold = c2; reached = t2; }
        else if (t1 >= (unsigned)keep) { threshold = c1; reached = t1; }
        // Exactly `keep` keys at or above it: they are the selection, and
        // the bits below cannot change which they are.
        if (reached == (unsigned)keep) break;
    }
    return threshold;
}

// What the threads before this one counted, and what the whole block did:
// `mine` summed over the earlier threads into `*before`, over all of them
// into `*all`. Its warp's by a scan, the warps before it from their totals
// in `totals`, sixteen words of shared memory. One barrier.
__device__ __forceinline__ void q4s_pick_scan(
    unsigned mine, unsigned* totals, unsigned* before, unsigned* all
) {
    int warps = blockDim.x >> 5;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    unsigned scan = mine;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned a = __shfl_up_sync(0xffffffff, scan, off);
        if (lane >= off) scan += a;
    }
    if (lane == 31) totals[warp] = scan;
    __syncthreads();
    unsigned sum = 0u, earlier = scan - mine;
    for (int w = 0; w < warps; ++w) {
        unsigned a = totals[w];
        sum += a;
        if (w < warp) earlier += a;
    }
    *before = earlier;
    *all = sum;
}

// The selection a threshold names, written ascending: everything above it,
// and the earliest of those at it until `keep` are.
//
// Each thread's place in the output is a prefix sum over the threads
// before it; one thread walking all 512 was most of what a shallow
// selection cost.
//
// shared: words 64 to 96.
//
// `map`, when a row was screened, is the block each of the chunk's slots
// stands for.
template<int HELD>
__device__ __forceinline__ void q4s_pick_write(
    const Q4sChunk<HELD>& chunk, unsigned threshold, int keep, int* __restrict__ o,
    const unsigned short* __restrict__ map = 0
) {
    unsigned* warp_above = (unsigned*)q4s_shared + 64;                   // [16]
    unsigned* warp_at = warp_above + 16;                                 // [16]
    int lo = chunk.lo, hi = chunk.hi;
    unsigned above = 0u, at = 0u;
    if (HELD > 0) {
        #pragma unroll
        for (int i = 0; i < HELD; ++i) {
            unsigned key = chunk.held[i];
            above += key > threshold ? 1u : 0u;
            at += (lo + i < hi && key == threshold) ? 1u : 0u;
        }
    } else {
        for (int b = lo; b < hi; ++b) {
            unsigned key = chunk.keys[b];
            above += key > threshold ? 1u : 0u;
            at += key == threshold ? 1u : 0u;
        }
    }
    unsigned offset, all_above, before, all_at;
    q4s_pick_scan(above, warp_above, &offset, &all_above);
    q4s_pick_scan(at, warp_at, &before, &all_at);
    // A thread's ties are taken until `ties` of them are: those the threads
    // before it took are the ties before it, up to that many.
    unsigned ties = (unsigned)keep - all_above;
    offset += before < ties ? before : ties;
    if (HELD > 0) {
        #pragma unroll
        for (int i = 0; i < HELD; ++i) {
            if (lo + i < hi) {
                unsigned key = chunk.held[i];
                if (key > threshold || (key == threshold && before < ties))
                    o[offset++] = map ? (int)map[lo + i] : lo + i;
                if (key == threshold) ++before;
            }
        }
    } else {
        for (int b = lo; b < hi; ++b) {
            unsigned key = chunk.keys[b];
            if (key > threshold || (key == threshold && before < ties))
                o[offset++] = map ? (int)map[b] : b;
            if (key == threshold) ++before;
        }
    }
}

template<int HELD>
__device__ __forceinline__ void q4s_pick_chunk(
    const unsigned* keys, int* __restrict__ o, int lo, int hi, int visible, int keep
) {
    Q4sChunk<HELD> chunk;
    chunk.keys = keys;
    chunk.lo = lo;
    chunk.hi = hi;
    chunk.load();
    unsigned threshold = q4s_pick_threshold(chunk, visible, keep);
    q4s_pick_write(chunk, threshold, keep, o);
}

// Keys a thread holds: sixteen while a row has at most 8,192 blocks
// (32,768 positions). Past that a row is screened, and one the screen turns
// away is held sixty-four a thread to four times that, and walked in memory
// beyond.
#define Q4S_PICK_HELD 16
#define Q4S_PICK_HELD_WIDE 64

// A row too long for its threads' registers, screened: the keys that can
// still be among the `keep` best, staged in shared memory with the block
// each stands for, ascending as the row has them.
//
// Any level that `keep` of the row's keys reach is a floor: nothing under
// it is selected — nor, where the caller's keys are only within `slack` of
// what it selects by, anything under it by more than `slack`. A level is
// guessed from a sample, every `step`th key of the row with at most
// `Q4S_SCREEN_SAMPLE` a thread: the sample's key that half as many again as
// its share of `keep` reach. One read of the row counts what reaches the
// level and what is to be staged, and so says whether the guess was a
// floor; a second writes. Both go down the row a warp a stretch
// (`q4s_screen_walk`). A guess `keep` keys do not reach is made again
// three times as deep, once.
//
// A row bisected where it lies is read once a pass, seventeen times, and
// one whose threads hold it compares every key it has every pass: at 50,000
// blocks a row, 282 us a launch of a decode step's pick and 35 ms of a
// 2,048-row pass's.
//
// Returns how many were staged, or -1 with nothing staged where no level
// was found or more than `Q4S_SCREEN_CAP` keys are over it; the row is then
// the caller's to walk. A block's number is staged in sixteen bits.
//
// block: 512 threads. shared: the first 80 words, and `vals` and `idx`.
#define Q4S_SCREEN_SAMPLE 8
#define Q4S_SCREEN_CAP 5632
#define Q4S_SCREEN_BLOCKS 65536
// A warp's stretch of a row, a lane a key: the row dealt to the warps in
// order, and a warp's lanes reading thirty-two consecutive keys a step,
// eight steps asked for together. A thread walking a chunk of its own has
// its warp's lanes on thirty-two cache lines a load, and each load waited
// for before the next: 30 us a read of a 50,000-block row.
//
// `each(key, block, valid)` is called a step with a lane's key, in step
// order, the same steps in every lane.
template<class Each>
__device__ __forceinline__ void q4s_screen_walk(
    const unsigned* __restrict__ keys, int visible, Each each
) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int steps = (visible + (int)blockDim.x - 1) / (int)blockDim.x;
    int base = warp * steps * 32 + lane;
    int j = 0;
    for (; j + 8 <= steps; j += 8) {
        unsigned k[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int b = base + (j + i) * 32;
            k[i] = b < visible ? keys[b] : 0u;
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int b = base + (j + i) * 32;
            each(k[i], b, b < visible);
        }
    }
    for (; j < steps; ++j) {
        int b = base + j * 32;
        each(b < visible ? keys[b] : 0u, b, b < visible);
    }
}
__device__ __forceinline__ int q4s_screen(
    const unsigned* __restrict__ keys, int visible, int keep, float slack,
    unsigned* __restrict__ vals, unsigned short* __restrict__ idx
) {
    unsigned* totals = (unsigned*)q4s_shared + 64;                       // [16]
    int threads = blockDim.x;
    int warps = threads >> 5;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int step = (visible + threads * Q4S_SCREEN_SAMPLE - 1) / (threads * Q4S_SCREEN_SAMPLE);
    int sampled = (visible + step - 1) / step;
    int share = (sampled + threads - 1) / threads;
    Q4sChunk<Q4S_SCREEN_SAMPLE> sample;
    sample.keys = keys;
    sample.lo = 0;
    sample.hi = Q4S_SCREEN_SAMPLE;
    #pragma unroll
    for (int i = 0; i < Q4S_SCREEN_SAMPLE; ++i) {
        int at = (int)threadIdx.x * share + i;
        sample.held[i] = (i < share && at < sampled) ? keys[(long long)at * step] : 0u;
    }
    int rank = (keep + keep / 2 + step - 1) / step + 4;
    unsigned place = 0u, all = 0u, level = 0u;
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (rank > sampled) rank = sampled;
        unsigned guess = q4s_pick_threshold(sample, sampled, rank);
        float under = __uint_as_float(guess) - slack;
        level = under > 0.0f ? __float_as_uint(under) : 0u;
        if (guess == 0u || level == 0u) return -1;
        // What reaches the level in the low seventeen bits, and the guess
        // above them: a row has at most 65,536 blocks, and a count of the
        // second that passes its fifteen bits is of a first past the cap.
        unsigned mine = 0u;
        q4s_screen_walk(keys, visible, [&](unsigned key, int, bool valid) {
            mine += (valid && key >= level ? 1u : 0u) + (valid && key >= guess ? 1u << 17 : 0u);
        });
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mine += __shfl_xor_sync(0xffffffff, mine, off);
        if (lane == 0) totals[warp] = mine;
        __syncthreads();
        unsigned sum = 0u, before = 0u;
        for (int w = 0; w < warps; ++w) {
            unsigned a = totals[w];
            sum += a;
            if (w < warp) before += a;
        }
        place = before & 0x1ffffu;
        all = sum & 0x1ffffu;
        // The totals are read by every thread before any is written again.
        __syncthreads();
        if (all > Q4S_SCREEN_CAP) return -1;
        if ((sum >> 17) >= (unsigned)keep) break;
        if (attempt == 1 || rank == sampled) return -1;
        rank *= 3;
    }
    // A step's lanes are consecutive blocks, and the steps before it the
    // blocks before those: a key's place is its warp's, the steps' so far,
    // and the lanes' before its own.
    q4s_screen_walk(keys, visible, [&](unsigned key, int at, bool valid) {
        bool staged = valid && key >= level;
        unsigned lanes = __ballot_sync(0xffffffff, staged);
        if (staged) {
            unsigned to = place + __popc(lanes & ((1u << lane) - 1u));
            vals[to] = key;
            idx[to] = (unsigned short)at;
        }
        place += __popc(lanes);
    });
    __syncthreads();
    return (int)all;
}

// A thread's share of a screened row: `staged` keys dealt in order.
__device__ __forceinline__ void q4s_screened_share(int staged, int* lo, int* hi) {
    int share = (staged + (int)blockDim.x - 1) / (int)blockDim.x;
    int from = (int)threadIdx.x * share;
    *lo = from;
    *hi = from + share < staged ? from + share : staged;
}

// `q4s_pick_chunk` over what a screen staged, `HELD` of it a thread.
template<int HELD>
__device__ __forceinline__ void q4s_pick_staged(
    const unsigned* vals, const unsigned short* idx, int* __restrict__ o, int staged, int keep
) {
    Q4sChunk<HELD> chunk;
    chunk.keys = vals;
    q4s_screened_share(staged, &chunk.lo, &chunk.hi);
    chunk.load();
    unsigned threshold = q4s_pick_threshold(chunk, staged, keep);
    q4s_pick_write(chunk, threshold, keep, o, idx);
}

// `q4s_pick_chunk` for a row past what its threads hold of it cheaply.
//
// shared: 96 + Q4S_SCREEN_CAP * 3 / 2 words.
__device__ __forceinline__ void q4s_pick_screened(
    const unsigned* keys, int* __restrict__ o, int lo, int hi, int visible, int keep
) {
    unsigned* vals = (unsigned*)q4s_shared + 96;
    unsigned short* idx = (unsigned short*)(vals + Q4S_SCREEN_CAP);
    int threads = blockDim.x;
    int staged = visible <= Q4S_SCREEN_BLOCKS
        ? q4s_screen(keys, visible, keep, 0.0f, vals, idx) : -1;
    if (staged < 0) {
        if ((visible + threads - 1) / threads <= Q4S_PICK_HELD_WIDE)
            q4s_pick_chunk<Q4S_PICK_HELD_WIDE>(keys, o, lo, hi, visible, keep);
        else q4s_pick_chunk<0>(keys, o, lo, hi, visible, keep);
    } else if (staged <= threads * 4) q4s_pick_staged<4>(vals, idx, o, staged, keep);
    else if (staged <= threads * 8) q4s_pick_staged<8>(vals, idx, o, staged, keep);
    else q4s_pick_staged<16>(vals, idx, o, staged, keep);
}

// `q4_index_select`'s selection for one row over the scores
// `q4s_index_score` wrote: the `keep` best of its `visible` blocks,
// ascending, ties to the earlier. One block of 512 threads.
//
// shared: 96 + Q4S_SCREEN_CAP * 3 / 2 words.
__device__ __forceinline__ void q4s_pick_row(
    const unsigned* keys, int* __restrict__ o, int visible, int keep
) {
    int tid = threadIdx.x;
    int threads = blockDim.x;
    if (visible <= keep) {
        for (int b = tid; b < visible; b += threads) o[b] = b;
        return;
    }
    // Contiguous chunks, so that each thread's selected blocks are a run of
    // the ascending output.
    int chunk = (visible + threads - 1) / threads;
    int lo = tid * chunk;
    int hi = lo + chunk < visible ? lo + chunk : visible;
    if (chunk <= Q4S_PICK_HELD) q4s_pick_chunk<Q4S_PICK_HELD>(keys, o, lo, hi, visible, keep);
    else q4s_pick_screened(keys, o, lo, hi, visible, keep);
}

extern "C" {

// `q4s_pick_row` for each row of a pass.
//
// grid: (rows,). block: 512 threads.
__global__ void q4s_index_pick(
    const float* __restrict__ scores, int* __restrict__ out,
    const int* __restrict__ first_position,
    int block, int keep, int stride
) {
    int row = blockIdx.x;
    int visible = (*first_position + row + 1) / block;
    q4s_pick_row((const unsigned*)(scores + (long long)row * stride),
                 out + (long long)row * keep, visible, keep);
}

}  // extern "C"
