// The pooled indexer's keys, and its scores.

// The pools a pass touches. The row that ends one there — its last member,
// or its sequence's last row — takes the whole pool: the values and gates of
// the members the pass brings, from `indexer_k`'s output, and the earlier
// members' from the sequence's ring.
//
//   PARTS & 1  a complete pool's key goes to the sequence's pool keys, as
//              binary16. It never changes afterwards.
//   PARTS & 2  the last HY_OPEN members of the pass go to the ring, at
//              position % HY_OPEN: value, gate, rotation.
//
// Both in one launch only where a sequence brings at most HY_OPEN - 4 rows:
// past that a new member can land on one its first pool still reads.
//
// `weights` is the layer's five tensors end to end: `[128]` the key's norm,
// `[128][128]` value, `[128][128]` gate, `[4][128]` the place bias, `[128]`
// the pool's norm.
//
// grid: (rows,). block: 128 threads, one a channel.
template <int PARTS>
__device__ __forceinline__ void hy4_pool_row(
    const float* __restrict__ raw, const float* __restrict__ weights,
    const float2* __restrict__ turns, const int4* __restrict__ rows,
    const unsigned long long* __restrict__ slots, float eps
) {
    __shared__ float sums[4][4];
    __shared__ float keys[4][HY_IX_DIM];
    const int row = blockIdx.x, c = threadIdx.x, warp = c >> 5;
    const int4 r = rows[row];
    const int p = r.x, last = p & 3;
    if (last != 3 && row != r.w - 1) return;
    if (PARTS == 1 && last != 3) return;
    const int kept = rows[r.w - 1].x - (HY_OPEN - 1);
    if (PARTS == 2 && p < kept) return;
    const int start = p - (row - r.z), base = p - last;
    // Members before `fresh` came with an earlier pass.
    const int fresh = start > base ? start - base : 0;
    const float* member = raw + (long long)(row - last) * HY_IX_DIM;
    float* open = (float*)slots[r.y * 3 + 2];

    const float* k_norm = weights;
    const float* value = weights + HY_IX_DIM + c * HY_IX_DIM;
    const float* gate = value + HY_IX_DIM * HY_IX_DIM;
    const float* ape = weights + HY_IX_DIM + 2 * HY_IX_DIM * HY_IX_DIM;
    const float* comp_norm = ape + 4 * HY_IX_DIM;

    float x[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        x[m] = (m >= fresh && m <= last) ? member[m * HY_IX_DIM + c] : 0.0f;
        const float s = hy_warp_sum(x[m] * x[m]);
        if ((c & 31) == 0) sums[m][warp] = s;
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float mean =
            (sums[m][0] + sums[m][1] + sums[m][2] + sums[m][3]) * (1.0f / HY_IX_DIM);
        keys[m][c] = x[m] * (1.0f / sqrtf(mean + eps)) * k_norm[c];
    }
    __syncthreads();

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f}, w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j < HY_IX_DIM; j += 4) {
        const float4 a = *(const float4*)(value + j), b = *(const float4*)(gate + j);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float4 k = *(const float4*)&keys[m][j];
            v[m] += a.x * k.x + a.y * k.y + a.z * k.z + a.w * k.w;
            w[m] += b.x * k.x + b.y * k.y + b.z * k.z + b.w * k.w;
        }
    }
    float turned = 0.0f;
    if (c < HY_ROPE)
        turned = fresh > 0 ? open[(base % HY_OPEN) * HY_OPEN_ROW + 2 * HY_IX_DIM + c]
                           : ((const float*)turns)[(long long)(row - last) * HY_ROPE + c];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float* o = open + ((base + m) % HY_OPEN) * HY_OPEN_ROW;
        if (m < fresh) {
            v[m] = o[c];
            w[m] = o[HY_IX_DIM + c];
        } else if ((PARTS & 2) && m <= last && base + m >= kept) {
            o[c] = v[m];
            o[HY_IX_DIM + c] = w[m];
            if (c < HY_ROPE)
                o[2 * HY_IX_DIM + c] =
                    ((const float*)turns)[(long long)(row - last + m) * HY_ROPE + c];
        }
    }
    if (!(PARTS & 1) || last != 3) return;

#pragma unroll
    for (int m = 0; m < 4; ++m) w[m] += ape[m * HY_IX_DIM + c];
    const float top = fmaxf(fmaxf(w[0], w[1]), fmaxf(w[2], w[3]));
    float total = 0.0f, pooled = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float e = expf(w[m] - top);
        total += e;
        pooled += e * v[m];
    }
    pooled /= total;
    const float s = hy_warp_sum(pooled * pooled);
    __syncthreads();
    if ((c & 31) == 0) sums[0][warp] = s;
    if (c < HY_ROPE) keys[1][c] = turned;
    __syncthreads();
    const float mean = (sums[0][0] + sums[0][1] + sums[0][2] + sums[0][3]) * (1.0f / HY_IX_DIM);
    keys[0][c] = pooled * (1.0f / sqrtf(mean + eps)) * comp_norm[c];
    __syncthreads();
    if (c & 1) return;
    float a = keys[0][c], b = keys[0][c + 1];
    if (c >= HY_IX_DIM - HY_ROPE) {
        const int i = c - (HY_IX_DIM - HY_ROPE);
        const float2 o = hy_turn(a, b, make_float2(keys[1][i], keys[1][i + 1]));
        a = o.x;
        b = o.y;
    }
    unsigned* pools = (unsigned*)slots[r.y * 3 + 1];
    pools[(long long)(p >> 2) * (HY_IX_DIM / 2) + (c >> 1)] = hy_pack(a, b);
}

#define HY_POOL_ENTRY(name, PARTS)                                                        \
    extern "C" __global__ void __launch_bounds__(128) name(                               \
        const float* raw, const float* weights, const float2* turns, const int4* rows,    \
        const unsigned long long* slots, float eps                                        \
    ) {                                                                                   \
        hy4_pool_row<PARTS>(raw, weights, turns, rows, slots, eps);                       \
    }
HY_POOL_ENTRY(hy4_pools_and_ring, 3)
HY_POOL_ENTRY(hy4_pools, 1)
HY_POOL_ENTRY(hy4_ring, 2)

// The score of every pool a row sees, for rows from `row0`:
// `sum_h w_h relu(q_h . pool)` over the sixteen indexer heads, in fp32 from
// binary16 operands.
//
// A warp is one row for the whole of a chunk of the pools. Its sixteen heads
// are the A operand, held in registers; lane quarter t owns elements
// [32t, 32t + 32) of a head, so a pool's share is one 64-byte run and the
// rotated pairs stay in a lane. The warps of a block walk the same pools
// together and the blocks beside each other the same chunk.
//
// `index_q`, `[rows][16][128]`, and `index_w`, `[rows][16]`, are the
// projections' outputs. `scores` is `[grid rows][stride]`; a row's entries
// from its own pool on are not written, nor any of a row that sees no more
// than HY_PICKS pools, which reads them all.
//
// grid: (ceil(rows / warps), chunks). block: 32 threads a row.
extern "C" __global__ void hy4_score(
    const float* __restrict__ index_q, const float* __restrict__ index_w,
    const float2* __restrict__ turns, const int4* __restrict__ rows,
    const unsigned long long* __restrict__ slots, float* __restrict__ scores,
    int row0, int end_row, int chunk, long long stride
) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int at = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int row = row0 + at;
    if (row >= end_row) return;
    const int4 r = rows[row];
    const int visible = r.x >> 2;
    const int from = blockIdx.y * chunk;
    if (visible <= HY_PICKS || from >= visible) return;
    const int to = min(from + chunk, visible);

    unsigned qa[16], qb[16];
    {
        const float* q = index_q + ((long long)row * HY_IX_HEADS + g) * HY_IX_DIM + 32 * t;
        const float2* cs = turns + (long long)row * 32 + (t - 2) * 16;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            float2 a = *(const float2*)(q + 2 * s);
            float2 b = *(const float2*)(q + 8 * HY_IX_DIM + 2 * s);
            if (t >= 2) {
                const float2 turn = cs[s];
                a = hy_turn(a.x, a.y, turn);
                b = hy_turn(b.x, b.y, turn);
            }
            qa[s] = hy_pack(a.x, a.y);
            qb[s] = hy_pack(b.x, b.y);
        }
    }
    // 1 / sqrt(128 * 16)
    const float* w = index_w + (long long)row * HY_IX_HEADS;
    const float wa = w[g] * 0.022097086912079608f, wb = w[8 + g] * 0.022097086912079608f;
    const unsigned char* pools = (const unsigned char*)slots[r.y * 3 + 1];
    float* out = scores + at * stride;

    for (int j0 = from; j0 < to; j0 += 8) {
        uint4 k[4];
        const bool live = j0 + g < to;
        const uint4* kp = (const uint4*)(pools + (long long)(j0 + g) * (HY_IX_DIM * 2) + 64 * t);
#pragma unroll
        for (int i = 0; i < 4; ++i) k[i] = live ? kp[i] : make_uint4(0u, 0u, 0u, 0u);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            hy_mma(d, qa[4 * i], qb[4 * i], k[i].x);
            hy_mma(d, qa[4 * i + 1], qb[4 * i + 1], k[i].y);
            hy_mma(d, qa[4 * i + 2], qb[4 * i + 2], k[i].z);
            hy_mma(d, qa[4 * i + 3], qb[4 * i + 3], k[i].w);
        }
        float a = fmaxf(d[0], 0.0f) * wa + fmaxf(d[2], 0.0f) * wb;
        float b = fmaxf(d[1], 0.0f) * wa + fmaxf(d[3], 0.0f) * wb;
#pragma unroll
        for (int off = 16; off > 2; off >>= 1) {
            a += __shfl_xor_sync(0xffffffff, a, off);
            b += __shfl_xor_sync(0xffffffff, b, off);
        }
        if (g == 0) {
            const int j = j0 + 2 * t;
            // Never a negative zero: the pick orders the scores by their bits.
            if (j < to) out[j] = a + 0.0f;
            if (j + 1 < to) out[j + 1] = b + 0.0f;
        }
    }
}
