// `muse-glimmer` (Muse Glimmer 1.5): the elementwise kernels, the Q4_K
// row gather and the decode GEMV. CPU references: `llmcuda_kernels::muse`,
// `llmcuda_kernels::norm`, `llmcuda_kernels::quant::dequantize_row_q4_k`.
//
// A row of activations is one block of MUSE_THREADS threads unless a kernel
// says otherwise. Every block reduction is a fixed tree: lane butterflies,
// then the warps' sums added in warp order by warp 0. Nothing here depends
// on how many rows a launch carries, so a row's bits are the same in a pass
// of one and of many.

#define MUSE_THREADS 1024
#define MUSE_WARPS (MUSE_THREADS / 32)
// Values of a row one thread keeps in registers: rows up to 8,192 wide.
// A decode step's row is one block, so the block is as wide as a block
// goes: at 256 threads of 32 values `muse_post` took 12.6 us a row, at
// 1,024 of eight 6.2. The row kernels are bounded to 64 registers by it.
#define MUSE_PER_THREAD 8
#define MUSE_NEG_INF __int_as_float(0xff800000)

#define Q4K_BYTES 144

__device__ __forceinline__ unsigned short muse_f2h(float x) {
    unsigned short r;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float muse_h2f(unsigned short h) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(h));
    return r;
}

// Sum over the block, the same tree in every block. `scratch` holds
// MUSE_WARPS floats; every thread gets the total.
__device__ __forceinline__ float muse_block_sum(float v, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < MUSE_WARPS; ++w) total += scratch[w];
    return total;
}

// Where a producer leaves the GEMV's activations (`gemv.cuh`): 22-bit
// integers in three byte planes — a signed high byte of six bits and two
// unsigned bytes under it — and each block of 32's scale and scaled sum.
// Called by all 32 lanes of a warp, lane `l` holding element `at` of a
// `[rows][k]` matrix with `at % 32 == l` and `k` a multiple of 32, so a
// warp is a block. An activation is rounded at 2^-21 of its block's
// largest.
__device__ __forceinline__ void muse_q22_put(signed char* __restrict__ hi,
                                             unsigned char* __restrict__ mid,
                                             unsigned char* __restrict__ lo,
                                             float* __restrict__ d, float* __restrict__ fsum,
                                             long long at, float v) {
    float mx = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
    const float dd = mx * (1.0f / 2097151.0f);
    const float id = dd > 0.0f ? 1.0f / dd : 0.0f;
    // The largest may round a step past the range.
    int xi = (int)rintf(v * id);
    xi = xi > 2097151 ? 2097151 : xi < -2097151 ? -2097151 : xi;
    hi[at] = (signed char)(xi >> 16);
    mid[at] = (unsigned char)((xi >> 8) & 255);
    lo[at] = (unsigned char)(xi & 255);
    int s = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) {
        d[at >> 5] = dd;
        fsum[at >> 5] = dd * (float)s;
    }
}

// A producer's planes, null `q_hi` for none; and its store of element `at`.
// Every lane of a warp reaches the store or none does. Only producers of
// many blocks a row write them: see `muse_post`.
#define MUSE_Q22_PARAMS                                                                        \
    signed char *__restrict__ q_hi, unsigned char *__restrict__ q_mid,                         \
        unsigned char *__restrict__ q_lo, float *__restrict__ q_d, float *__restrict__ q_sum
#define MUSE_Q22_PUT(at, v)                                                                     \
    if (q_hi) muse_q22_put(q_hi, q_mid, q_lo, q_d, q_sum, (at), (v))

// Sub-block `j`'s six-bit scale and minimum of a Q4_K superblock:
// llama.cpp's `get_scale_min_k4`.
__device__ __forceinline__ void muse_q4k_scale_min(const unsigned char* s, int j, int& sc, int& m) {
    if (j < 4) {
        sc = s[j] & 63;
        m = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// Element `e` (0..255) of a Q4_K superblock, as `dequantize_row_q4_K`
// computes it: d * sc * q - dmin * m, each product rounded in fp32.
__device__ __forceinline__ float muse_q4k_element(const unsigned char* blk, int e) {
    const float d = muse_h2f(*(const unsigned short*)blk);
    const float dmin = muse_h2f(*(const unsigned short*)(blk + 2));
    const unsigned char* scales = blk + 4;
    const unsigned char* qs = blk + 16;
    const int sub = e >> 5;          // sub-block 0..7
    const int pair = sub >> 1;       // 32-byte run of qs
    const int l = e & 31;
    int sc, m;
    muse_q4k_scale_min(scales, sub, sc, m);
    const unsigned char byte = qs[pair * 32 + l];
    const int q = (sub & 1) ? (byte >> 4) : (byte & 0xF);
    // Rounded as the reference rounds: no contraction into an FMA.
    const float d1 = __fmul_rn(d, (float)sc);
    const float m1 = __fmul_rn(dmin, (float)m);
    return __fsub_rn(__fmul_rn(d1, (float)q), m1);
}

// Gather a token's row of the Q4_K embedding table and normalize it with no
// weight: `h = rms_norm(embed(token), eps)`. A block a row.
extern "C" __global__ void __launch_bounds__(MUSE_THREADS) muse_embed(const unsigned char* __restrict__ table, const int* __restrict__ tokens,
                           float* __restrict__ h, int n, float eps) {
    __shared__ float scratch[MUSE_WARPS];
    const int row = blockIdx.x;
    const long long row_bytes = (long long)(n / 256) * Q4K_BYTES;
    const unsigned char* src = table + (long long)tokens[row] * row_bytes;
    float v[MUSE_PER_THREAD];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < MUSE_PER_THREAD; ++i) {
        const int e = threadIdx.x + i * MUSE_THREADS;
        v[i] = 0.0f;
        if (e < n) {
            v[i] = muse_q4k_element(src + (long long)(e >> 8) * Q4K_BYTES, e & 255);
            sq += v[i] * v[i];
        }
    }
    const float total = muse_block_sum(sq, scratch);
    const float scale = rsqrtf(total / (float)n + eps);
    float* out = h + (long long)row * n;
#pragma unroll
    for (int i = 0; i < MUSE_PER_THREAD; ++i) {
        const int e = threadIdx.x + i * MUSE_THREADS;
        if (e < n) out[e] = v[i] * scale;
    }
}

// `out = rms_norm(x, w, eps)` a row, as binary16 (`out16`) and/or fp32
// (`out32`); either may be null.
extern "C" __global__ void __launch_bounds__(MUSE_THREADS) muse_norm(const float* __restrict__ x, const float* __restrict__ w,
                          unsigned short* __restrict__ out16, float* __restrict__ out32,
                          int n, float eps) {
    __shared__ float scratch[MUSE_WARPS];
    const long long base = (long long)blockIdx.x * n;
    float v[MUSE_PER_THREAD];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < MUSE_PER_THREAD; ++i) {
        const int e = threadIdx.x + i * MUSE_THREADS;
        v[i] = e < n ? x[base + e] : 0.0f;
        sq += v[i] * v[i];
    }
    const float total = muse_block_sum(sq, scratch);
    const float scale = rsqrtf(total / (float)n + eps);
#pragma unroll
    for (int i = 0; i < MUSE_PER_THREAD; ++i) {
        const int e = threadIdx.x + i * MUSE_THREADS;
        if (e < n) {
            const float y = (v[i] * scale) * w[e];
            if (out16) out16[base + e] = muse_f2h(y);
            if (out32) out32[base + e] = y;
        }
    }
}

// The residual add after a branch, whose norm sits on the branch:
//   h += rms_norm(o, w_post, eps_post)
// then, with `w_next`, the next pre-norm of the new stream into `out16` /
// `out32`: rms_norm(h, w_next, eps_next).
//
// It does not write the GEMV's planes, though its output feeds one: a decode
// step's row is one block, and the quantization is a block's work a row
// where `muse_quant22` spreads it over the card. Measured at one row, 11.6
// us with the planes against 6.2 without, more than the launch it saves.
extern "C" __global__ void __launch_bounds__(MUSE_THREADS) muse_post(float* __restrict__ h, const float* __restrict__ o,
                          const float* __restrict__ w_post, const float* __restrict__ w_next,
                          unsigned short* __restrict__ out16, float* __restrict__ out32,
                          int n, float eps_post, float eps_next) {
    __shared__ float scratch[MUSE_WARPS];
    const long long base = (long long)blockIdx.x * n;
    float v[MUSE_PER_THREAD];
    float sq = 0.0f;
#pragma unroll
    for (int i = 0; i < MUSE_PER_THREAD; ++i) {
        const int e = threadIdx.x + i * MUSE_THREADS;
        v[i] = e < n ? o[base + e] : 0.0f;
        sq += v[i] * v[i];
    }
    const float total = muse_block_sum(sq, scratch);
    const float scale = rsqrtf(total / (float)n + eps_post);
    float sq2 = 0.0f;
#pragma unroll
    for (int i = 0; i < MUSE_PER_THREAD; ++i) {
        const int e = threadIdx.x + i * MUSE_THREADS;
        if (e < n) {
            const float y = h[base + e] + (v[i] * scale) * w_post[e];
            h[base + e] = y;
            v[i] = y;
            sq2 += y * y;
        }
    }
    if (w_next == nullptr) return;
    const float total2 = muse_block_sum(sq2, scratch);
    const float scale2 = rsqrtf(total2 / (float)n + eps_next);
#pragma unroll
    for (int i = 0; i < MUSE_PER_THREAD; ++i) {
        const int e = threadIdx.x + i * MUSE_THREADS;
        if (e < n) {
            const float y = (v[i] * scale2) * w_next[e];
            if (out16) out16[base + e] = muse_f2h(y);
            if (out32) out32[base + e] = y;
        }
    }
}

// Where a pass's rows go: `segments` runs of consecutive positions, each of
// one sequence. Row `r` is in the last segment whose first row is <= r.
// `seg[2 s]` is segment s's first row and `seg[2 s + 1]` its first
// position. `kv[(layer * max_segments + s) * 2 + {0, 1}]` are the device
// addresses of that layer's key and value caches for the segment.
__device__ __forceinline__ int muse_segment_of(const int* seg, int segments, int row) {
    int s = 0;
    for (int i = 1; i < segments; ++i)
        if (seg[2 * i] <= row) s = i;
    return s;
}

// Rotary pairs of a head, angles for one position, in double precision and
// reduced to [-pi, pi] before the sine: `llmcuda_kernels::muse::rope_angle`.
__device__ __forceinline__ void muse_rope_table(float* cs, float* sn, int pos, int pairs, float base) {
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        const double freq = pow((double)base, -2.0 * (double)i / (double)(2 * pairs));
        double theta = (double)pos * freq;
        const double tau = 6.283185307179586476925286766559;
        theta -= rint(theta / tau) * tau;
        double s, c;
        sincos(theta, &s, &c);
        cs[i] = (float)c;
        sn[i] = (float)s;
    }
}

// The query/key head norms, the rotation on a sliding layer, and the cache
// append. `qkv` is the fused projection's output, a row of `stride` floats
// with the queries at `q_off` (q_heads heads), keys at `k_off` and values
// at `v_off` (kv_heads heads each). The queries go to `q16`
// `[rows][q_heads][128]`; keys and values go to the row's segment's caches
// at row `position & mask`, binary16. A block a row.
extern "C" __global__ void __launch_bounds__(MUSE_THREADS) muse_qk(const float* __restrict__ qkv, int stride, int q_off, int k_off, int v_off,
                        const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                        unsigned short* __restrict__ q16,
                        const unsigned long long* __restrict__ kv, int layer, int max_segments,
                        const int* __restrict__ seg, int segments,
                        int q_heads, int kv_heads, int rope, float base, float eps, int mask) {
    __shared__ float cs[64], sn[64];
    const int row = blockIdx.x;
    const int s = muse_segment_of(seg, segments, row);
    const int pos = seg[2 * s + 1] + (row - seg[2 * s]);
    if (rope) muse_rope_table(cs, sn, pos, 64, base);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned short* kc = (unsigned short*)kv[((long long)layer * max_segments + s) * 2];
    unsigned short* vc = (unsigned short*)kv[((long long)layer * max_segments + s) * 2 + 1];
    const long long slot = (long long)(pos & mask) * kv_heads * 128;
    const float* src = qkv + (long long)row * stride;
    const int heads = q_heads + 2 * kv_heads;
    for (int h = warp; h < heads; h += MUSE_WARPS) {
        if (h >= q_heads + kv_heads) {
            // A value head: stored as computed.
            const int vh = h - q_heads - kv_heads;
            const float4 x = *(const float4*)(src + v_off + vh * 128 + 4 * lane);
            unsigned short* dst = vc + slot + vh * 128 + 4 * lane;
            dst[0] = muse_f2h(x.x);
            dst[1] = muse_f2h(x.y);
            dst[2] = muse_f2h(x.z);
            dst[3] = muse_f2h(x.w);
            continue;
        }
        const bool is_q = h < q_heads;
        const float* in = is_q ? src + q_off + h * 128 : src + k_off + (h - q_heads) * 128;
        const float* w = is_q ? q_norm : k_norm;
        float4 x = *(const float4*)(in + 4 * lane);
        float sq = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffff, sq, o);
        const float scale = rsqrtf(sq / 128.0f + eps);
        const float4 wv = *(const float4*)(w + 4 * lane);
        x.x = (x.x * scale) * wv.x;
        x.y = (x.y * scale) * wv.y;
        x.z = (x.z * scale) * wv.z;
        x.w = (x.w * scale) * wv.w;
        if (rope) {
            // Lane holds dims 4l..4l+3: pairs 2l and 2l+1.
            const int p0 = 2 * lane, p1 = 2 * lane + 1;
            const float a0 = x.x * cs[p0] - x.y * sn[p0];
            const float b0 = x.x * sn[p0] + x.y * cs[p0];
            const float a1 = x.z * cs[p1] - x.w * sn[p1];
            const float b1 = x.z * sn[p1] + x.w * cs[p1];
            x.x = a0; x.y = b0; x.z = a1; x.w = b1;
        }
        unsigned short* dst = is_q ? q16 + ((long long)row * q_heads + h) * 128 + 4 * lane
                                   : kc + slot + (h - q_heads) * 128 + 4 * lane;
        dst[0] = muse_f2h(x.x);
        dst[1] = muse_f2h(x.y);
        dst[2] = muse_f2h(x.z);
        dst[3] = muse_f2h(x.w);
    }
}

// `out = silu(gu[:, :n]) * gu[:, n:]` a row, `gu` `[rows][2 n]`, into
// binary16 and/or fp32. SiLU is ggml's `x / (1 + exp(-x))`.
extern "C" __global__ void muse_swiglu(const float* __restrict__ gu, unsigned short* __restrict__ out16,
                            float* __restrict__ out32, MUSE_Q22_PARAMS, int rows, int n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)rows * n) return;
    const long long r = i / n, c = i - r * n;
    const float g = gu[r * 2 * n + c];
    const float u = gu[r * 2 * n + n + c];
    const float y = (g / (1.0f + expf(-g))) * u;
    if (out16) out16[i] = muse_f2h(y);
    if (out32) out32[i] = y;
    MUSE_Q22_PUT(i, y);
}

// The logit transform, in place: `cap * tanh(scale * x / cap)`, or
// `scale * x` with no cap. Each step rounded as llama.cpp's graph does.
extern "C" __global__ void muse_cap(float* __restrict__ x, long long n, float scale, float cap) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * scale;
    if (cap > 0.0f) v = tanhf(v * (1.0f / cap)) * cap;
    x[i] = v;
}

// The largest logit of each row and its lowest index: a block a row.
extern "C" __global__ void __launch_bounds__(MUSE_THREADS) muse_argmax(const float* __restrict__ x, int n, int* __restrict__ out) {
    __shared__ float bv[MUSE_THREADS];
    __shared__ int bi[MUSE_THREADS];
    const float* row = x + (long long)blockIdx.x * n;
    float v = MUSE_NEG_INF;
    int id = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += MUSE_THREADS) {
        const float y = row[i];
        if (y > v) { v = y; id = i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int half = MUSE_THREADS / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) {
            const float o = bv[threadIdx.x + half];
            const int oi = bi[threadIdx.x + half];
            if (o > bv[threadIdx.x] || (o == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = o;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi[0];
}

// ---------------------------------------------------------------------------
// The `k` largest of each row's `n` values, largest first and the lowest
// index first among equals, in two launches: each part of a row (2,048
// values) leaves its own `k` largest, and a block a row picks the `k`
// largest of those. An element among its row's `k` largest is among its
// part's, so the two give what one pick over the row gives, bit for bit.
// `llmcuda_cuda::kernels::dflash2`'s `df2_top_k` is that one pick, a block
// a row: at a drafter's two or three rows of 202,048 it ran on two or three
// SMs, 883 us a call.
//
// A pick `j` is the best of what orders after pick `j - 1` (`muse_after`),
// found by a butterfly in each warp and then across the warps. Neither
// comparison admits a NaN, so a NaN is never picked; a pick with nothing
// left is -inf at index 0x7fffffff, as `df2_top_k`'s.
// ---------------------------------------------------------------------------

#define MUSE_TOPK_THREADS 256
#define MUSE_TOPK_PART 2048

__device__ __forceinline__ bool muse_after(float x, int i, float pv, int pid) {
    return x < pv || (x == pv && i > pid);
}
__device__ __forceinline__ void muse_better(float& v, int& id, float x, int i) {
    if (x > v || (x == v && i < id)) { v = x; id = i; }
}
__device__ __forceinline__ void muse_topk_warp(float& v, int& id) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float x = __shfl_xor_sync(0xffffffffu, v, o);
        const int i = __shfl_xor_sync(0xffffffffu, id, o);
        muse_better(v, id, x, i);
    }
}

// The `k` largest of `m` candidates, block-wide: values `v`, and indices
// `ids`, or with `ids` null `base` plus the position. Into `ov`, `oi`.
__device__ void muse_topk_pick(const float* __restrict__ v, const int* __restrict__ ids, int base,
                               int m, int k, float* __restrict__ ov, int* __restrict__ oi) {
    __shared__ float wv[MUSE_TOPK_THREADS / 32];
    __shared__ int wi[MUSE_TOPK_THREADS / 32];
    __shared__ float sv;
    __shared__ int si;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float pv = __int_as_float(0x7f800000);
    int pid = -1;
    for (int j = 0; j < k; ++j) {
        float bv = MUSE_NEG_INF;
        int bi = 0x7fffffff;
        for (int c = threadIdx.x; c < m; c += MUSE_TOPK_THREADS) {
            const float x = v[c];
            const int i = ids ? ids[c] : base + c;
            if (muse_after(x, i, pv, pid)) muse_better(bv, bi, x, i);
        }
        muse_topk_warp(bv, bi);
        if (lane == 0) {
            wv[warp] = bv;
            wi[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            bv = lane < MUSE_TOPK_THREADS / 32 ? wv[lane] : MUSE_NEG_INF;
            bi = lane < MUSE_TOPK_THREADS / 32 ? wi[lane] : 0x7fffffff;
            muse_topk_warp(bv, bi);
            if (lane == 0) {
                sv = bv;
                si = bi;
                ov[j] = bv;
                oi[j] = bi;
            }
        }
        __syncthreads();
        pv = sv;
        pid = si;
    }
}

// Each part's `k` largest: grid (parts, rows), `parts = ceil(n /
// MUSE_TOPK_PART)`; into `cv`, `ci` `[rows][parts][k]`.
extern "C" __global__ void __launch_bounds__(MUSE_TOPK_THREADS)
    muse_top_k_part(const float* __restrict__ x, int n, int k, float* __restrict__ cv,
                    int* __restrict__ ci) {
    const int base = blockIdx.x * MUSE_TOPK_PART;
    const long long out = ((long long)blockIdx.y * gridDim.x + blockIdx.x) * k;
    muse_topk_pick(x + (long long)blockIdx.y * n + base, nullptr, base,
                   min(MUSE_TOPK_PART, n - base), k, cv + out, ci + out);
}

// The `k` largest of a row's parts': grid (rows).
extern "C" __global__ void __launch_bounds__(MUSE_TOPK_THREADS)
    muse_top_k_merge(const float* __restrict__ cv, const int* __restrict__ ci, int parts, int k,
                     int* __restrict__ ids, float* __restrict__ values) {
    const long long in = (long long)blockIdx.x * parts * k;
    muse_topk_pick(cv + in, ci + in, 0, parts * k, k, values + (long long)blockIdx.x * k,
                   ids + (long long)blockIdx.x * k);
}
