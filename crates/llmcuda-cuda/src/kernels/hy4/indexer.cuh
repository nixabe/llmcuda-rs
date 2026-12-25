// The pooled indexer's keys.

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
// Two threads a channel, 256 a block: the value's and the gate's. The
// matrices are what takes long, so a thread loads a quarter of its row at a
// time, and the first before it knows what the block's row is.
struct HyPoolRoom {
    float sums[4][4];
    float keys[4][HY_IX_DIM];
    float logits[4][HY_IX_DIM];
    float norms[HY_IX_DIM];
    float turning[HY_ROPE];
};

template <int PARTS>
__device__ __forceinline__ void hy4_pool_row(
    HyPoolRoom& room, int row, const float* __restrict__ raw, const float* __restrict__ weights,
    const float2* __restrict__ turns, const int4* __restrict__ rows,
    const unsigned long long* __restrict__ slots, float eps
) {
    float(&sums)[4][4] = room.sums;
    float(&keys)[4][HY_IX_DIM] = room.keys;
    const int c = threadIdx.x & (HY_IX_DIM - 1), warp = c >> 5;
    const bool gates = threadIdx.x >= HY_IX_DIM;
    const float* matrix = weights + HY_IX_DIM + c * HY_IX_DIM + (gates ? HY_IX_DIM * HY_IX_DIM : 0);
    const float* ape = weights + HY_IX_DIM + 2 * HY_IX_DIM * HY_IX_DIM;
    float4 some[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) some[i] = ((const float4*)matrix)[i];
    // The key's norm; the pool's.
    const float norm = (gates ? ape + 4 * HY_IX_DIM : weights)[c];

    const int4 r = rows[row];
    const int p = r.x, last = p & 3;
    if (last != 3 && row != r.w - 1) return;
    if (PARTS == 1 && last != 3) return;
    const int start = p - (row - r.z), base = p - last;
    // Members before `fresh` came with an earlier pass.
    const int fresh = start > base ? start - base : 0;
    const float* member = raw + (long long)(row - last) * HY_IX_DIM;
    const int kept = rows[r.w - 1].x - (HY_OPEN - 1);
    float* open = (float*)slots[r.y * 3 + 2];
    float x[4];
#pragma unroll
    for (int m = 0; m < 4; ++m)
        x[m] = (!gates && m >= fresh && m <= last) ? member[m * HY_IX_DIM + c] : 0.0f;
    if (PARTS == 2 && p < kept) return;
    if (!gates)
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float s = hy_warp_sum(x[m] * x[m]);
            if ((c & 31) == 0) sums[m][warp] = s;
        }
    __syncthreads();
    if (!gates)
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float mean =
                (sums[m][0] + sums[m][1] + sums[m][2] + sums[m][3]) * (1.0f / HY_IX_DIM);
            keys[m][c] = x[m] * rsqrtf(mean + eps) * norm;
        }
    __syncthreads();

    // This thread's matrix times the members the pass brings.
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j < HY_IX_DIM; j += 32) {
        if (j > 0)
#pragma unroll
            for (int i = 0; i < 8; ++i) some[i] = ((const float4*)(matrix + j))[i];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < fresh || m > last) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 k = *(const float4*)&keys[m][j + 4 * i];
                v[m] += some[i].x * k.x + some[i].y * k.y + some[i].z * k.z + some[i].w * k.w;
            }
        }
    }
    float turned = 0.0f;
    if (gates && c < HY_ROPE)
        turned = fresh > 0 ? open[(base % HY_OPEN) * HY_OPEN_ROW + 2 * HY_IX_DIM + c]
                           : ((const float*)turns)[(long long)(row - last) * HY_ROPE + c];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        float* o = open + ((base + m) % HY_OPEN) * HY_OPEN_ROW;
        if (m < fresh) {
            v[m] = o[threadIdx.x];
        } else if ((PARTS & 2) && m <= last && base + m >= kept) {
            o[threadIdx.x] = v[m];
            if (gates && c < HY_ROPE)
                o[2 * HY_IX_DIM + c] =
                    ((const float*)turns)[(long long)(row - last + m) * HY_ROPE + c];
        }
    }
    if (!(PARTS & 1) || last != 3) return;

    // The gate threads end here: their logits, with the bias of a place, and
    // what the other half cannot have loaded.
    if (gates) {
#pragma unroll
        for (int m = 0; m < 4; ++m) room.logits[m][c] = v[m] + ape[m * HY_IX_DIM + c];
        room.norms[c] = norm;
        if (c < HY_ROPE) room.turning[c] = turned;
    }
    __syncthreads();
    if (gates) return;
    float w[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) w[m] = room.logits[m][c];
    const float top = fmaxf(fmaxf(w[0], w[1]), fmaxf(w[2], w[3]));
    float total = 0.0f, pooled = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float e = expf(w[m] - top);
        total += e;
        pooled += e * v[m];
    }
    pooled = __fdividef(pooled, total);
    const float s = hy_warp_sum(pooled * pooled);
    __syncthreads();
    if ((c & 31) == 0) sums[0][warp] = s;
    __syncthreads();
    const float mean = (sums[0][0] + sums[0][1] + sums[0][2] + sums[0][3]) * (1.0f / HY_IX_DIM);
    keys[0][c] = pooled * rsqrtf(mean + eps) * room.norms[c];
    __syncthreads();
    if (c & 1) return;
    float a = keys[0][c], b = keys[0][c + 1];
    if (c >= HY_IX_DIM - HY_ROPE) {
        const int i = c - (HY_IX_DIM - HY_ROPE);
        const float2 o = hy_turn(a, b, make_float2(room.turning[i], room.turning[i + 1]));
        a = o.x;
        b = o.y;
    }
    unsigned char* pools = (unsigned char*)slots[r.y * 3 + 1];
    *(unsigned*)(pools + hy_pool_at(p >> 2, (c >> 3) & 3, c >> 5) + (c & 6) * 2) = hy_pack(a, b);
}

#define HY_POOL_ENTRY(name, PARTS)                                                        \
    extern "C" __global__ void __launch_bounds__(2 * HY_IX_DIM) name(                     \
        const float* raw, const float* weights, const float2* turns, const int4* rows,    \
        const unsigned long long* slots, float eps                                        \
    ) {                                                                                   \
        __shared__ HyPoolRoom room;                                                       \
        hy4_pool_row<PARTS>(room, blockIdx.x, raw, weights, turns, rows, slots, eps);     \
    }
HY_POOL_ENTRY(hy4_pools_and_ring, 3)
HY_POOL_ENTRY(hy4_pools, 1)
HY_POOL_ENTRY(hy4_ring, 2)
