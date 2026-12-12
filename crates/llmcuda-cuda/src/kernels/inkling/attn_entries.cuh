#define INK_ATTN_ENTRY(NAME, Q8)                                                          \
    extern "C" __global__ void __launch_bounds__(32) NAME(                                \
        const float* __restrict__ q, const unsigned short* __restrict__ k_cache,          \
        const unsigned short* __restrict__ v_cache, const float* __restrict__ table,      \
        const float* __restrict__ r, const float* __restrict__ sink,                      \
        const float* __restrict__ rel_bias, float* __restrict__ out,                      \
        const int* __restrict__ pos, int window, int extent, int heads, int kv_heads,     \
        int tokens, float scale, int mask) {                                              \
        ink_attn_mma_impl<Q8>(q, k_cache, v_cache, table, r, sink, rel_bias, out, pos,    \
                              window, extent, heads, kv_heads, tokens, scale, mask);      \
    }
INK_ATTN_ENTRY(ink_attn_mma, false)
INK_ATTN_ENTRY(ink_attn_mma_q8, true)

#define INK_DEC_ATTN_ENTRY(NAME, Q8)                                                      \
    extern "C" __global__ void __launch_bounds__(128) NAME(                               \
        const float* __restrict__ proj, const unsigned long long* __restrict__ ptrs,      \
        const int* __restrict__ pos, const float* __restrict__ q_clip,                    \
        const float* __restrict__ rel_clip, const float* __restrict__ rel_bias,           \
        float* __restrict__ part, int ldo, int q_off, int rel_off, int sink_off,          \
        int heads, int kv_heads, int window, int extent, float qk_clip, float rel_bound,  \
        float alpha, float floor_at, int mask, int min_keys) {                            \
        ink_dec_attn_mma_impl<Q8>(proj, ptrs, pos, q_clip, rel_clip, rel_bias, part, ldo, \
                                  q_off, rel_off, sink_off, heads, kv_heads, window,      \
                                  extent, qk_clip, rel_bound, alpha, floor_at, mask,      \
                                  min_keys);                                              \
    }
INK_DEC_ATTN_ENTRY(ink_dec_attn_mma, false)
INK_DEC_ATTN_ENTRY(ink_dec_attn_mma_q8, true)

extern "C" {

// The partials of `ink_dec_attn_mma` joined, as `ink_dec_attn_merge` joins
// them - the sink (weight one at logit zero), the normalization, the
// output gate, binary16 out - but over the spans that hold keys only: the
// span length is recomputed from the row's position, and a shallow row of
// a full-attention layer has a few live spans of the grid's many.
//
// grid: (heads, rows), 128 threads.
extern "C" __global__ void __launch_bounds__(128) ink_dec_attn_merge_live(
    const float* __restrict__ part, const float* __restrict__ proj,
    const int* __restrict__ pos, unsigned short* __restrict__ out,
    int ldo, int gate_off, int nz, int window, int min_keys
) {
    const int tid = threadIdx.x, h = blockIdx.x, row = blockIdx.y, heads = gridDim.x;
    const int p = pos[row];
    const int lo = (window > 0 && p + 1 > window) ? p + 1 - window : 0;
    const int span = p + 1 - (lo & ~7);
    int len = (span + nz - 1) / nz;
    len = (max(len, min_keys) + 7) & ~7;
    const int live = min(nz, (span + len - 1) / len);
    const float* base = part + ((long long)row * heads + h) * nz * 130;
    float top = 0.0f;
    for (int z = 0; z < live; ++z) top = fmaxf(top, base[z * 130]);
    float total = expf(-top), acc = 0.0f;
    for (int z = 0; z < live; ++z) {
        const float* b = base + z * 130;
        const float w = expf(b[0] - top);
        total = fmaf(b[1], w, total);
        acc = fmaf(b[2 + tid], w, acc);
    }
    const float gate = proj[(long long)row * ldo + gate_off + h * 128 + tid];
    const float y = acc / total / (1.0f + expf(-gate));
    unsigned short half;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(half) : "f"(y));
    out[((long long)row * heads + h) * 128 + tid] = half;
}

// out[t][j] = sum_i w[j][i] * x[t][i] in fp32, ascending i, each product
// fused into the running sum: ink_linear's sums exactly, eight rows of x a
// block. A thread owns one output j and reads its weight row once for the
// eight; the rows of x come from a shared tile, 64 columns at a time.
// ink_linear read both operands from global memory for every product, in
// one thread a (row, output): 7.4 ms for the router at 1536 rows.
//
// grid: (ceil(rows / 128), ceil(tokens / 8)), 128 threads.
extern "C" __global__ void __launch_bounds__(128) ink_linear_tiled(
    const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ out,
    int rows, int k, int ldx, int tokens
) {
    __shared__ float xs[64][8];
    const int tid = threadIdx.x;
    const int j = blockIdx.x * 128 + tid;
    const int t0 = blockIdx.y * 8;
    const float* wr = w + (long long)min(j, rows - 1) * k;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int c0 = 0; c0 < k; c0 += 64) {
        const int len = min(64, k - c0);
#pragma unroll
        for (int idx = tid; idx < 512; idx += 128) {
            const int kk = idx >> 3, tok = idx & 7;
            float v = 0.0f;
            if (kk < len && t0 + tok < tokens) v = x[(long long)(t0 + tok) * ldx + c0 + kk];
            xs[kk][tok] = v;
        }
        __syncthreads();
        for (int kk = 0; kk < len; ++kk) {
            const float wv = wr[c0 + kk];
#pragma unroll
            for (int tok = 0; tok < 8; ++tok) acc[tok] = fmaf(wv, xs[kk][tok], acc[tok]);
        }
        __syncthreads();
    }
    if (j < rows) {
#pragma unroll
        for (int tok = 0; tok < 8; ++tok)
            if (t0 + tok < tokens) out[(long long)(t0 + tok) * rows + j] = acc[tok];
    }
}

}  // extern "C"
