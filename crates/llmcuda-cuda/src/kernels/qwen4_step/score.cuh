// The indexer's selection for a wide pass: scored on the tensor cores, and
// settled in fp32 where that could not decide.
//
// A pass of 2,048 rows scores each against every block key of its sequence,
// four heads of 128: 7.2e9 products a layer at 27,648 positions, which in
// fp32, summed in index order, is 8 ms of the multiprocessors' arithmetic
// and grows with the context. The same products from binary16 operands are
// under a millisecond, and are not the same scores — but a score that is
// off by at most `e` moves the 512th best by at most `e`, so a block whose
// rounded score clears the rounded threshold by `2e` is kept whatever its
// exact score, one that misses it by `2e` is not, and only the blocks
// between need the fp32 sum. The selection is `q4s_index_pick`'s over the
// fp32 scores, block for block.

__device__ __forceinline__ unsigned q4s_pack_h2(float lo, float hi) {
    unsigned r;
    asm("{ .reg .f16 a, b;\n"
        "  cvt.rn.f16.f32 a, %1;\n"
        "  cvt.rn.f16.f32 b, %2;\n"
        "  mov.b32 %0, {a, b}; }\n"
        : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void q4s_mma_m16n8k8(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned b0
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

// Most eight-wide steps of a head: `d <= 128`.
#define Q4S_MMA_STEPS 16
// Most band blocks a row lists for its threads to share; past it a thread
// settles its own.
#define Q4S_BAND_CAP 2048
// What a rounded score may be off by, over `sum |q_j| |k_j| / sqrt(d)`: two
// binary16 roundings a product (2^-10), the tensor cores' fp32 sums and the
// fp32 kernel's own (under 3e-5 between them), and half as much again.
#define Q4S_SCORE_SLACK 1.5e-3f
// Keys a thread of `q4s_index_pick_settled` holds past sixteen: with the
// selection's sixty-four, 512 threads want more registers than a
// multiprocessor has.
#define Q4S_SETTLED_HELD_WIDE 32
// Most band blocks a row ranks against each other, a thread each, in
// place of bisecting the whole row again.
#define Q4S_BAND_RANKED 384

// One block's score as `q4s_index_score` sums it: each head's dot in index
// order, uncontracted, the heads in theirs. `q` is the row's `heads * d`
// queries.
__device__ __forceinline__ float q4s_exact_score(
    const float* q, const float* __restrict__ key, int heads, int d
) {
    float dot[Q4S_SCORE_HEADS];
    #pragma unroll
    for (int h = 0; h < Q4S_SCORE_HEADS; ++h) dot[h] = 0.0f;
    int j = 0;
    for (; j + Q4S_SCORE_TRIP <= d; j += Q4S_SCORE_TRIP) {
        float kv[Q4S_SCORE_TRIP];
        q4s_load_trip(key + j, kv);
        #pragma unroll
        for (int i = 0; i < Q4S_SCORE_TRIP; ++i) {
            #pragma unroll
            for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
                if (h < heads) dot[h] = Q4S_MAC(dot[h], q[h * d + j + i], kv[i]);
            }
        }
    }
    for (; j < d; ++j) {
        float kv = key[j];
        #pragma unroll
        for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
            if (h < heads) dot[h] = Q4S_MAC(dot[h], q[h * d + j], kv);
        }
    }
    float scale = 1.0f / sqrtf((float)d);
    float score = 0.0f;
    #pragma unroll
    for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
        if (h < heads && dot[h] > 0.0f) score = Q4S_MAC(score, dot[h], scale);
    }
    return score;
}

extern "C" {

// The visible block keys in binary16, two dimensions a word: the tensor
// cores' B operand as it is loaded.
//
// grid: (ceil(visible * d / 2 / blockDim.x),).
__global__ void q4s_index_keys_half(
    const float* __restrict__ pooled, unsigned* __restrict__ half,
    const int* __restrict__ first_position, int t, int d, int block
) {
    long long words = (long long)((*first_position + t) / block) * (d >> 1);
    long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= words) return;
    half[w] = q4s_pack_h2(pooled[2 * w], pooled[2 * w + 1]);
}

// `q4s_index_score` to binary16's rounding: `sum over heads of
// max(q_h . key_b, 0) / sqrt(d)` for sixteen query rows and eight block
// keys an instruction's worth, the operands rounded to binary16 and the
// sums the tensor cores'.
//
// Each of the block's four warps owns sixteen distinct query rows (64 rows a
// block), holding its queries in registers for the whole walk, while all four
// warps share each 32-key tile staged into shared memory via coalesced 16-byte
// loads — cutting `half` DRAM traffic 4x (and sector traffic 8x) at deep
// context with the exact same fp16 MMA arithmetic.
//
// grid: (ceil(rows / 64), key slices). block: four warps.
// shared: 32 * (d / 2 + 4) words.
__global__ void q4s_index_score_mma(
    const float* __restrict__ queries, const unsigned* __restrict__ half,
    float* __restrict__ scores, const int* __restrict__ first_position,
    int heads, int d, int block, int keep, int stride, int rows
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int g = lane >> 2;
    int tg = lane & 3;
    int r_blk = blockIdx.x * 64;
    int nr_blk = rows - r_blk < 64 ? rows - r_blk : 64;
    int p0 = *first_position;
    // The most blocks any row of the 64 sees: its last row's.
    int visible = (p0 + r_blk + nr_blk) / block;
    if (visible <= keep) return;
    int r0 = r_blk + warp * 16;
    int nr = rows - r0 < 16 ? (rows - r0 > 0 ? rows - r0 : 0) : 16;
    int steps = d >> 3;
    int words = d >> 1;
    int k_stride = words + 4;
    int vecs = words >> 2;
    int total_vecs = 32 * vecs;
    unsigned* k_sh = (unsigned*)q4s_shared;

    unsigned qa0[Q4S_SCORE_HEADS][Q4S_MMA_STEPS], qa1[Q4S_SCORE_HEADS][Q4S_MMA_STEPS];
    #pragma unroll
    for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
        const float* q0 = (g < nr && h < heads)
            ? queries + ((long long)(r0 + g) * heads + h) * d : 0;
        const float* q1 = (g + 8 < nr && h < heads)
            ? queries + ((long long)(r0 + g + 8) * heads + h) * d : 0;
        #pragma unroll
        for (int s = 0; s < Q4S_MMA_STEPS; ++s) {
            int c = 8 * s + 2 * tg;
            qa0[h][s] = (q0 && s < steps) ? q4s_pack_h2(q0[c], q0[c + 1]) : 0u;
            qa1[h][s] = (q1 && s < steps) ? q4s_pack_h2(q1[c], q1[c + 1]) : 0u;
        }
    }

    float scale = 1.0f / sqrtf((float)d);
    int row0 = r0 + g, row8 = r0 + g + 8;
    int visible0 = row0 < rows ? (p0 + row0 + 1) / block : 0;
    int visible8 = row8 < rows ? (p0 + row8 + 1) / block : 0;
    if (visible0 <= keep) visible0 = 0;
    if (visible8 <= keep) visible8 = 0;
    float* out0 = scores + (long long)row0 * stride;
    float* out8 = scores + (long long)row8 * stride;
    bool aligned_out = (stride & 1) == 0;

    int stride_tiles = 32 * gridDim.y;
    for (int j_tile = 32 * blockIdx.y; j_tile < visible; j_tile += stride_tiles) {
        // Coalesced 16-byte staging of up to 32 keys for all 4 warps.
        for (int idx = tid; idx < total_vecs; idx += 128) {
            int k_idx = idx / vecs;
            int vc = idx - k_idx * vecs;
            int gk = j_tile + k_idx;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (gk < visible) {
                v = q4s_ldg16(half + (long long)gk * words + vc * 4);
            }
            *(uint4*)(k_sh + k_idx * k_stride + vc * 4) = v;
        }
        __syncthreads();

        #pragma unroll
        for (int oct = 0; oct < 4; ++oct) {
            int j0 = j_tile + oct * 8;
            if (j0 >= visible) break;
            unsigned b[Q4S_MMA_STEPS];
            const unsigned* kp = k_sh + (oct * 8 + g) * k_stride;
            #pragma unroll
            for (int s = 0; s < Q4S_MMA_STEPS; ++s) b[s] = s < steps ? kp[4 * s + tg] : 0u;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            #pragma unroll
            for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
                if (h < heads) {
                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < Q4S_MMA_STEPS; ++s) {
                        if (s < steps) q4s_mma_m16n8k8(s0, s1, s2, s3, qa0[h][s], qa1[h][s], b[s]);
                    }
                    t0 += fmaxf(s0, 0.0f) * scale;
                    t1 += fmaxf(s1, 0.0f) * scale;
                    t2 += fmaxf(s2, 0.0f) * scale;
                    t3 += fmaxf(s3, 0.0f) * scale;
                }
            }
            int key = j0 + 2 * tg;
            if (aligned_out && key + 1 < visible0) {
                *(float2*)(out0 + key) = make_float2(t0, t1);
            } else {
                if (key < visible0) out0[key] = t0;
                if (key + 1 < visible0) out0[key + 1] = t1;
            }
            if (aligned_out && key + 1 < visible8) {
                *(float2*)(out8 + key) = make_float2(t2, t3);
            } else {
                if (key < visible8) out8[key] = t2;
                if (key + 1 < visible8) out8[key + 1] = t3;
            }
        }
        __syncthreads();
    }
}

}  // extern "C"

// The row's queries staged for the fp32 sums, and how far a rounded score
// can be from its fp32 one: `e` of `q4s_index_pick_settled`'s account.
//
// shared: words 96 to 160 + heads * d.
__device__ __forceinline__ float q4s_settle_slack(
    const float* __restrict__ q, int heads, int d, float key_bound
) {
    float* warp_sq = q4s_shared + 96;                        // [16][4]
    float* q_sh = warp_sq + 64;                              // [heads * d]
    int tid = threadIdx.x;
    int threads = blockDim.x;
    int warps = threads >> 5;
    int lane = tid & 31;
    int warp = tid >> 5;
    float sq[Q4S_SCORE_HEADS];
    #pragma unroll
    for (int h = 0; h < Q4S_SCORE_HEADS; ++h) sq[h] = 0.0f;
    for (int i = tid; i < heads * d; i += threads) {
        float v = q[i];
        q_sh[i] = v;
        int head = i / d;
        #pragma unroll
        for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
            if (h == head) sq[h] += v * v;
        }
    }
    #pragma unroll
    for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq[h] += __shfl_xor_sync(0xffffffff, sq[h], off);
        if (lane == 0) warp_sq[warp * Q4S_SCORE_HEADS + h] = sq[h];
    }
    __syncthreads();
    float norms = 0.0f;
    #pragma unroll
    for (int h = 0; h < Q4S_SCORE_HEADS; ++h) {
        float sum = 0.0f;
        for (int w = 0; w < warps; ++w) sum += warp_sq[w * Q4S_SCORE_HEADS + h];
        norms += sqrtf(sum);
    }
    float scale = 1.0f / sqrtf((float)d);
    float e = Q4S_SCORE_SLACK * scale * norms * key_bound + 1e-6f * (norms + key_bound);
    // Queries too large for binary16 rounded to infinities: nothing their
    // scores say is trusted, and every block is settled in fp32.
    if (!(norms < 3.0e4f)) e = __int_as_float(0x7f800000);
    return e;
}

// One row of `q4s_index_pick_settled`, its threads' chunks `HELD` keys in
// registers.
template<int HELD>
__device__ __forceinline__ void q4s_pick_settled_chunk(
    unsigned* keys, int* __restrict__ o, const float* __restrict__ pooled,
    int lo, int hi, int visible, int heads, int d, int keep, float e
) {
    unsigned* warp_band = (unsigned*)q4s_shared + 64;        // [16], the write's too
    float* q_sh = q4s_shared + 160;                          // [heads * d]
    int* list = (int*)(q_sh + heads * d);                    // [Q4S_BAND_CAP]
    unsigned* settled = (unsigned*)(list + Q4S_BAND_CAP);    // [Q4S_BAND_RANKED]
    int tid = threadIdx.x;
    int threads = blockDim.x;
    Q4sChunk<HELD> chunk;
    chunk.keys = keys;
    chunk.lo = lo;
    chunk.hi = hi;
    chunk.load();
    unsigned rounded = q4s_pick_threshold(chunk, visible, keep);
    float at = __uint_as_float(rounded);
    float below = at - 2.0f * e, above = at + 2.0f * e;

    // Settle what the rounded scores settle, and count the rest. A thread
    // with its chunk in memory marks the blocks it leaves open in a word a
    // key would not hold: a NaN's bits.
    unsigned band = 0u, kept = 0u;
    if (HELD > 0) {
        #pragma unroll
        for (int i = 0; i < HELD; ++i) {
            if (lo + i < hi) {
                float a = __uint_as_float(chunk.held[i]);
                if (a > above) { keys[lo + i] = 0x7f7fffffu; ++kept; }
                else if (a < below) keys[lo + i] = 0u;
                else ++band;
            }
        }
    } else {
        for (int b = lo; b < hi; ++b) {
            float a = __uint_as_float(keys[b]);
            if (a > above) { keys[b] = 0x7f7fffffu; ++kept; }
            else if (a < below) keys[b] = 0u;
            else { keys[b] = 0xffffffffu; ++band; }
        }
    }
    unsigned place, listed, kept_before, kept_all;
    q4s_pick_scan(band, warp_band, &place, &listed);
    q4s_pick_scan(kept, warp_band + 16, &kept_before, &kept_all);
    if (HELD > 0) {
        #pragma unroll
        for (int i = 0; i < HELD; ++i) {
            if (lo + i < hi) {
                float a = __uint_as_float(chunk.held[i]);
                if (!(a > above) && !(a < below)) {
                    if (place < Q4S_BAND_CAP) list[place] = lo + i;
                    else keys[lo + i] = __float_as_uint(
                        q4s_exact_score(q_sh, pooled + (long long)(lo + i) * d, heads, d));
                    ++place;
                }
            }
        }
    } else {
        for (int b = lo; b < hi; ++b) {
            if (keys[b] == 0xffffffffu) {
                if (place < Q4S_BAND_CAP) list[place] = b;
                else keys[b] = __float_as_uint(
                    q4s_exact_score(q_sh, pooled + (long long)b * d, heads, d));
                ++place;
            }
        }
    }
    __syncthreads();
    int n = listed < Q4S_BAND_CAP ? (int)listed : Q4S_BAND_CAP;
    // A band a thread a block can rank: each of its blocks is kept if fewer
    // blocks than the row still wants are better — a larger fp32 score, or
    // the same one earlier, as the list has them — and the row's kept
    // blocks are then the ones at the largest float.
    bool ranked = listed <= Q4S_BAND_RANKED && listed <= (unsigned)threads;
    for (int entry = tid; entry < n; entry += threads) {
        int b = list[entry];
        unsigned exact = __float_as_uint(
            q4s_exact_score(q_sh, pooled + (long long)b * d, heads, d));
        if (ranked) settled[entry] = exact;
        else keys[b] = exact;
    }
    __syncthreads();
    unsigned threshold;
    if (ranked) {
        if (tid < n) {
            unsigned mine = settled[tid];
            unsigned better = 0u;
            for (int other = 0; other < n; ++other) {
                unsigned theirs = settled[other];
                better += (theirs > mine || (theirs == mine && other < tid)) ? 1u : 0u;
            }
            keys[list[tid]] = kept_all + better < (unsigned)keep ? 0x7f7fffffu : 0u;
        }
        __syncthreads();
        threshold = 0x7f7fffffu;
        chunk.load();
    } else {
        chunk.load();
        threshold = q4s_pick_threshold(chunk, visible, keep);
    }
    q4s_pick_write(chunk, threshold, keep, o);
}

// One row of `q4s_index_pick_settled` whose threads hold their chunks: as
// `q4s_pick_settled_chunk`, with nothing of the row written back. A block
// the rounded scores settle becomes the largest float or zero in its
// thread's register; a band block's fp32 score, or what its rank made of
// it, comes back to its thread through the list's own slot. Rewriting the
// row in memory and loading it again was 57 MB a launch each way at 7,168
// blocks.
template<int HELD>
__device__ __forceinline__ void q4s_pick_settled_held(
    const unsigned* __restrict__ keys, int* __restrict__ o, const float* __restrict__ pooled,
    int lo, int hi, int visible, int heads, int d, int keep, float e,
    const unsigned short* __restrict__ map = 0
) {
    unsigned* warp_band = (unsigned*)q4s_shared + 64;        // [16], the write's too
    float* q_sh = q4s_shared + 160;                          // [heads * d]
    int* list = (int*)(q_sh + heads * d);                    // [Q4S_BAND_CAP]
    unsigned* settled = (unsigned*)(list + Q4S_BAND_CAP);    // [Q4S_BAND_RANKED]
    int tid = threadIdx.x;
    int threads = blockDim.x;
    Q4sChunk<HELD> chunk;
    chunk.keys = keys;
    chunk.lo = lo;
    chunk.hi = hi;
    chunk.load();
    unsigned rounded = q4s_pick_threshold(chunk, visible, keep);
    float at = __uint_as_float(rounded);
    float below = at - 2.0f * e, above = at + 2.0f * e;

    // Settle in the registers what the rounded scores settle; `open` is a
    // bit a slot the list will answer for.
    unsigned band = 0u, kept = 0u;
    unsigned long long open = 0ull;
    #pragma unroll
    for (int i = 0; i < HELD; ++i) {
        if (lo + i < hi) {
            float a = __uint_as_float(chunk.held[i]);
            if (a > above) { chunk.held[i] = 0x7f7fffffu; ++kept; }
            else if (a < below) chunk.held[i] = 0u;
            else { open |= 1ull << i; ++band; }
        }
    }
    unsigned place, listed, kept_before, kept_all;
    q4s_pick_scan(band, warp_band, &place, &listed);
    q4s_pick_scan(kept, warp_band + 16, &kept_before, &kept_all);
    // A thread's band blocks are consecutive in the list from `place`;
    // those past its end are settled here and leave `open`.
    {
        unsigned slot = place;
        #pragma unroll
        for (int i = 0; i < HELD; ++i) {
            if ((open >> i) & 1ull) {
                int block = map ? (int)map[lo + i] : lo + i;
                if (slot < Q4S_BAND_CAP) list[slot] = block;
                else {
                    chunk.held[i] = __float_as_uint(
                        q4s_exact_score(q_sh, pooled + (long long)block * d, heads, d));
                    open &= ~(1ull << i);
                }
                ++slot;
            }
        }
    }
    __syncthreads();
    int n = listed < Q4S_BAND_CAP ? (int)listed : Q4S_BAND_CAP;
    bool ranked = listed <= Q4S_BAND_RANKED;
    for (int entry = tid; entry < n; entry += threads) {
        unsigned exact = __float_as_uint(
            q4s_exact_score(q_sh, pooled + (long long)list[entry] * d, heads, d));
        if (ranked) settled[entry] = exact;
        else list[entry] = (int)exact;
    }
    __syncthreads();
    if (ranked) {
        // A band block is kept if fewer blocks than the row still wants are
        // better: a larger fp32 score, or the same one earlier.
        for (int entry = tid; entry < n; entry += threads) {
            unsigned mine = settled[entry];
            unsigned better = 0u;
            for (int other = 0; other < n; ++other) {
                unsigned theirs = settled[other];
                better += (theirs > mine || (theirs == mine && other < entry)) ? 1u : 0u;
            }
            list[entry] = kept_all + better < (unsigned)keep ? 0x7f7fffff : 0;
        }
        __syncthreads();
    }
    {
        unsigned slot = place;
        #pragma unroll
        for (int i = 0; i < HELD; ++i) {
            if ((open >> i) & 1ull) chunk.held[i] = (unsigned)list[slot++];
        }
    }
    unsigned threshold = ranked ? 0x7f7fffffu : q4s_pick_threshold(chunk, visible, keep);
    q4s_pick_write(chunk, threshold, keep, o, map);
}

// Keys a thread holds where a row has a block of four warps: sixteen times
// what one of sixteen warps holds, so to the same 8,192 blocks.
#define Q4S_SETTLED_HELD_NARROW 64

extern "C" {

// `q4s_index_pick` over the fp32 scores, from `q4s_index_score_mma`'s: the
// same blocks, with the fp32 sum taken only where the rounded score leaves
// the choice open.
//
// The rounded threshold `T` is bisected as the selection's is. A rounded
// score is within `e = Q4S_SCORE_SLACK * sum_h |q_h| |k| / sqrt(d)` of the
// fp32 one (Cauchy-Schwarz over each head's products, `key_bound` standing
// for every key's norm), so the fp32 threshold is within `e` of `T`: a
// block above `T + 2e` is kept and one below `T - 2e` is not, whatever
// their fp32 scores are, and are rewritten as the largest float and as
// zero. The blocks between are listed, a thread's in its own order, and
// the block's threads share the list out and take each its fp32 score.
// A list short enough is ranked, a thread a block, and its blocks
// rewritten as the others were; a longer one's scores are written in
// place and the selection runs over what the row holds.
//
// No block rewritten to zero can be kept: its fp32 score is below the fp32
// threshold, which is then above zero. No two rewritten to the largest
// float are told apart, and need not be: there are fewer than `keep`.
//
// grid: (rows,). block: 512 threads. shared: 96 + 64 + heads * d +
// Q4S_BAND_CAP + Q4S_BAND_RANKED + Q4S_SCREEN_CAP * 3 / 2 words.
__global__ void __launch_bounds__(512, 1) q4s_index_pick_settled(
    float* scores, int* __restrict__ out,
    const float* __restrict__ queries, const float* __restrict__ pooled,
    const int* __restrict__ first_position,
    int heads, int d, int block, int keep, int stride, float key_bound
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int threads = blockDim.x;
    int visible = (*first_position + row + 1) / block;
    unsigned* keys = (unsigned*)(scores + (long long)row * stride);
    int* o = out + (long long)row * keep;
    if (visible <= keep) {
        for (int b = tid; b < visible; b += threads) o[b] = b;
        return;
    }
    float e = q4s_settle_slack(queries + (long long)row * heads * d, heads, d, key_bound);
    int chunk = (visible + threads - 1) / threads;
    int lo = tid * chunk;
    int hi = lo + chunk < visible ? lo + chunk : visible;
    if (chunk <= Q4S_PICK_HELD) {
        q4s_pick_settled_held<Q4S_PICK_HELD>(keys, o, pooled, lo, hi, visible, heads, d, keep, e);
        return;
    }
    // A longer row is screened: what is under the floor by more than the
    // band's half-width is under the band, whatever the threshold turns out
    // to be, so the band is among what is staged.
    unsigned* vals = (unsigned*)(q4s_shared + 160 + heads * d) + Q4S_BAND_CAP + Q4S_BAND_RANKED;
    unsigned short* idx = (unsigned short*)(vals + Q4S_SCREEN_CAP);
    int staged = visible <= Q4S_SCREEN_BLOCKS
        ? q4s_screen(keys, visible, keep, 2.0f * e, vals, idx) : -1;
    if (staged < 0) {
        if (chunk <= Q4S_SETTLED_HELD_WIDE)
            q4s_pick_settled_held<Q4S_SETTLED_HELD_WIDE>(
                keys, o, pooled, lo, hi, visible, heads, d, keep, e);
        else q4s_pick_settled_chunk<0>(keys, o, pooled, lo, hi, visible, heads, d, keep, e);
        return;
    }
    q4s_screened_share(staged, &lo, &hi);
    if (staged <= threads * 4)
        q4s_pick_settled_held<4>(vals, o, pooled, lo, hi, staged, heads, d, keep, e, idx);
    else if (staged <= threads * 8)
        q4s_pick_settled_held<8>(vals, o, pooled, lo, hi, staged, heads, d, keep, e, idx);
    else q4s_pick_settled_held<16>(vals, o, pooled, lo, hi, staged, heads, d, keep, e, idx);
}

// The same, a row a block of four warps: a multiprocessor then runs four
// rows at once where a block of sixteen warps has it to itself, and most of
// what a row costs is its passes' barriers and reductions, not its scores —
// a launch was 1.0 ms for 2,048 rows of 1,000 blocks and 1.6 for rows of
// 7,000. For rows of at most `128 * Q4S_SETTLED_HELD_NARROW` blocks.
//
// grid: (rows,). block: 128 threads. shared: as `q4s_index_pick_settled`,
// less what a screened row stages.
__global__ void __launch_bounds__(128, 4) q4s_index_pick_settled_narrow(
    float* scores, int* __restrict__ out,
    const float* __restrict__ queries, const float* __restrict__ pooled,
    const int* __restrict__ first_position,
    int heads, int d, int block, int keep, int stride, float key_bound
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int threads = blockDim.x;
    int visible = (*first_position + row + 1) / block;
    unsigned* keys = (unsigned*)(scores + (long long)row * stride);
    int* o = out + (long long)row * keep;
    if (visible <= keep) {
        for (int b = tid; b < visible; b += threads) o[b] = b;
        return;
    }
    float e = q4s_settle_slack(queries + (long long)row * heads * d, heads, d, key_bound);
    int chunk = (visible + threads - 1) / threads;
    int lo = tid * chunk;
    int hi = lo + chunk < visible ? lo + chunk : visible;
    if (chunk <= Q4S_SETTLED_HELD_NARROW)
        q4s_pick_settled_held<Q4S_SETTLED_HELD_NARROW>(
            keys, o, pooled, lo, hi, visible, heads, d, keep, e);
    else
        q4s_pick_settled_chunk<0>(keys, o, pooled, lo, hi, visible, heads, d, keep, e);
}

}  // extern "C"
