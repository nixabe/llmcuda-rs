// From a block's rows to its tokens, one after another: each row's logits are
// the target's head's and a correction from the token before it.
//
// The correction is `out (scale * down (silu(gate x) * up x))` with `x` the
// normed row and then the normed embedding of that token, so `gate x` and `up
// x` are a part of the row, made for the whole block at once, and a part of
// the token, made in its turn.

// Rows of the bottleneck.
#define DF_RANK 128
// Parts the vocabulary is searched in.
#define DF_PARTS 256

// The larger, the first of equals.
struct DfBest {
    float v;
    int at;

    __device__ __forceinline__ void take(float u, int i) {
        const bool other = u > v || (u == v && i < at);
        v = other ? u : v;
        at = other ? i : at;
    }
    __device__ __forceinline__ void over_warp() {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            take(__shfl_xor_sync(0xffffffff, v, off), __shfl_xor_sync(0xffffffff, at, off));
    }
};

// The bottleneck of one row, `low[128]`. `of_row` and `of_token` are the two
// parts of `[2][width]`: the gate's products and the up's.
//
// grid: (16,), a row of `down` a warp. block: 256 threads.
extern "C" __global__ void dfly_low(
    const float* __restrict__ of_row, const float* __restrict__ of_token,
    const float* __restrict__ down, const float* __restrict__ scale, float* __restrict__ low,
    int slot, int width
) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const float* w = down + (long long)row * width;
    float sum = 0.0f;
    for (int e = 4 * lane; e < width; e += 128) {
        const float4 a = *(const float4*)(of_row + e), b = *(const float4*)(of_token + e);
        const float4 c = *(const float4*)(of_row + width + e);
        const float4 d = *(const float4*)(of_token + width + e);
        const float4 k = *(const float4*)(w + e);
        const float4 g = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        sum += k.x * (g.x / (1.0f + expf(-g.x))) * (c.x + d.x);
        sum += k.y * (g.y / (1.0f + expf(-g.y))) * (c.y + d.y);
        sum += k.z * (g.z / (1.0f + expf(-g.z))) * (c.z + d.z);
        sum += k.w * (g.w / (1.0f + expf(-g.w))) * (c.w + d.w);
    }
    sum = hy_warp_sum(sum);
    if (lane == 0) low[row] = sum * scale[slot];
}

// The best of each part of a row's corrected logits: `logits[v] + out[v] .
// low`, over a card's `vocab` tokens. `quants[v][128]` and `scales[v][4]` are
// `out` in Q8_0.
//
// grid: (DF_PARTS,). block: 256 threads, a token each at a time.
extern "C" __global__ void dfly_pick_parts(
    const float* __restrict__ logits, const signed char* __restrict__ quants,
    const unsigned short* __restrict__ scales, const float* __restrict__ low,
    float* __restrict__ part_v, int* __restrict__ part_at, int vocab
) {
    __shared__ float4 staged[DF_RANK / 4];
    __shared__ float best_v[8];
    __shared__ int best_at[8];
    const int tid = threadIdx.x, lane = tid & 31;
    if (tid < DF_RANK / 4) staged[tid] = ((const float4*)low)[tid];
    __syncthreads();
    DfBest best = {HY_LOWEST, 0x7fffffff};
    for (int v = blockIdx.x * 256 + tid; v < vocab; v += DF_PARTS * 256) {
        const uint4* q = (const uint4*)(quants + (long long)v * DF_RANK);
        const uint2 h = *(const uint2*)(scales + (long long)v * (DF_RANK / 32));
        float sum = 0.0f;
#pragma unroll
        for (int b = 0; b < DF_RANK / 32; ++b) {
            const unsigned pair = b < 2 ? h.x : h.y;
            const unsigned short half = (unsigned short)(b & 1 ? pair >> 16 : pair);
            float d, part = 0.0f;
            asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(half));
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint4 codes = q[b * 2 + j];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned c = i == 0 ? codes.x : i == 1 ? codes.y : i == 2 ? codes.z : codes.w;
                    const float4 l = staged[(b * 2 + j) * 4 + i];
                    part += (float)(signed char)(c) * l.x;
                    part += (float)(signed char)(c >> 8) * l.y;
                    part += (float)(signed char)(c >> 16) * l.z;
                    part += (float)(signed char)(c >> 24) * l.w;
                }
            }
            sum += part * d;
        }
        best.take(logits[v] + sum, v);
    }
    best.over_warp();
    if (lane == 0) {
        best_v[tid >> 5] = best.v;
        best_at[tid >> 5] = best.at;
    }
    __syncthreads();
    if (tid < 32) {
        DfBest all = {lane < 8 ? best_v[lane] : HY_LOWEST, lane < 8 ? best_at[lane] : 0x7fffffff};
        all.over_warp();
        if (lane == 0) {
            part_v[blockIdx.x] = all.v;
            part_at[blockIdx.x] = all.at;
        }
    }
}

// The best of the parts, as `pair[2]`: its value's bits, and its token among
// every card's, whose own begin at `first`.
//
// grid: (1,). block: 32 threads.
extern "C" __global__ void dfly_pick(
    const float* __restrict__ part_v, const int* __restrict__ part_at, int* __restrict__ pair,
    int first
) {
    DfBest best = {HY_LOWEST, 0x7fffffff};
#pragma unroll
    for (int i = 0; i < DF_PARTS / 32; ++i)
        best.take(part_v[i * 32 + threadIdx.x], part_at[i * 32 + threadIdx.x]);
    best.over_warp();
    if (threadIdx.x == 0) {
        pair[0] = __float_as_int(best.v);
        pair[1] = first + best.at;
    }
}

// Row `slot`'s token, the best of the cards' `pairs[cards][2]`, and the
// probability that the target agrees with it: to `drafted[slot]` as `(token,
// probability's bits)`. And `before`, the token's normed embedding, which the
// next row's correction is made from. With no pairs the token is `last`, and
// only `before` is made.
//
// grid: (1,). block: 1024 threads.
extern "C" __global__ void dfly_next(
    const int* __restrict__ pairs, const unsigned char* __restrict__ table,
    const float* __restrict__ embed_norm, const float* __restrict__ row,
    const float* __restrict__ low, const float* __restrict__ confidence, float* __restrict__ before,
    int2* __restrict__ drafted, int cards, int last, int slot, int n, float bias, float eps
) {
    __shared__ float shared[DF_WARPS];
    int token = last;
    if (cards > 0) {
        DfBest best = {HY_LOWEST, 0x7fffffff};
        for (int i = 0; i < cards; ++i) best.take(__int_as_float(pairs[2 * i]), pairs[2 * i + 1]);
        token = best.at;
        float sum = 0.0f;
        for (int j = threadIdx.x; j < n; j += DF_THREADS) sum += row[j] * confidence[j];
        if (threadIdx.x < DF_RANK) sum += low[threadIdx.x] * confidence[n + threadIdx.x];
        sum = df_block_sum(sum, shared) + bias;
        if (threadIdx.x == 0)
            drafted[slot] = make_int2(token, __float_as_int(1.0f / (1.0f + expf(-sum))));
    }
    DfRow v(n);
    v.embed(table, token);
    v.norm(embed_norm, eps, shared);
    v.write(before);
}
