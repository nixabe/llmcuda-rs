// `muse-glimmer` attention on the tensor cores: head_dim 128, sixteen query
// heads to a KV head, a sliding window over a ring cache on three layers in
// four and the whole linear cache on the fourth. CPU reference:
// `llmcuda_kernels::muse::attention`.
//
// Caches are binary16 `[slot][kv_heads][128]`; position `p` lives in slot
// `p & mask` (`mask` -1 for a linear cache). Key `j` is visible to a query at
// position `p` when `j <= p` and, with a window `W`, `p - j < W`.
//
// `mma.sync.m16n8k8.row.col.f32.f16.f16.f32` fragments, with
// `g = lane >> 2`, `t = lane & 3`:
//   A (16x8): a0 = {A[g][2t], A[g][2t+1]}, a1 = {A[g+8][2t], A[g+8][2t+1]}
//   B (8x8):  b0 = {B[2t][g], B[2t+1][g]}
//   C (16x8): c0,c1 = C[g][2t], C[g][2t+1]; c2,c3 = C[g+8][2t], C[g+8][2t+1]

#define MA_D 128
#define MA_LOG2E 1.4426950408889634f

__device__ __forceinline__ unsigned ma_pack(float lo, float hi) {
    unsigned r;
    asm("{ .reg .f16 a, b;\n"
        "  cvt.rn.f16.f32 a, %1;\n"
        "  cvt.rn.f16.f32 b, %2;\n"
        "  mov.b32 %0, {a, b}; }\n"
        : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void ma_mma(float* d, unsigned a0, unsigned a1, unsigned b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ unsigned ma_smem(const void* p) {
    unsigned a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

__device__ __forceinline__ void ma_ldsm4(unsigned* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(ma_smem(p)));
}

__device__ __forceinline__ void ma_ldsm4t(unsigned* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(ma_smem(p)));
}

// 2^x by the special-function unit alone: `exp2f` adds a range fix-up for
// results under 2^-126, which a softmax term there does not need.
__device__ __forceinline__ float ma_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ma_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ---------------------------------------------------------------------------
// Prefill: one sequence's rows `[rows][q_heads][128]` binary16 at positions
// `first ..`, already written to the caches.
//
// grid: (ceil(rows / 16), q_heads / 8). block: 8 warps, a warp a query head,
// sixteen rows each; the eight heads of a block share a KV head, whose keys
// and values are staged 32 at a time in shared and read by all eight. The
// stage is double buffered: a trip issues the next tile's loads to
// registers, computes on the current tile, then stores. A row keeps a
// running maximum and normalizer, updated once a tile.
//
// Output: `out16` and/or `out32` `[rows][q_heads * 128]`, multiplied by
// `sigmoid(gate[row * gate_stride + h * 128 + d])` when `gate` is given.
//
// With `ws`, a block's keys are cut into `gridDim.z` consecutive runs of
// tiles, block `z` taking run `z`, and each leaves its rows' unnormalized
// output, maximum and normalizer in `ws` `[z][rows][q_heads][128 + 2]`;
// `muse_attn_prefill_combine` merges the runs in order. That is for a
// launch whose blocks would fill the card's last wave poorly: at depth every
// block of a full layer costs the same, and 2,048 rows' 512 blocks are 7.1
// waves of 72. Heavier row tiles -- later ones, under the causal mask --
// are launched first.
#define MP_QT 16
#define MP_HPB 8
#define MP_KT 32
#define MP_ROW 136   // halves a staged row: 128 and 8 of padding (272 bytes)
#define MP_BUF (2 * MP_KT * MP_ROW)

extern "C" __global__ void __launch_bounds__(256, 1) muse_attn_prefill(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ kc,
    const unsigned short* __restrict__ vc, const float* __restrict__ gate, int gate_stride,
    unsigned short* __restrict__ out16, float* __restrict__ out32, float* __restrict__ ws,
    int rows, int first, int q_heads, int kv_heads, int window, int mask, float scale) {
    __shared__ __align__(16) unsigned short sh[2 * MP_BUF];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int r0 = (gridDim.x - 1 - blockIdx.x) * MP_QT;
    const int h = blockIdx.y * MP_HPB + warp;
    const int kvh = (blockIdx.y * MP_HPB) / (q_heads / kv_heads);
    const float sl2 = scale * MA_LOG2E;

    // This warp's queries in the A layout, for the whole key loop.
    unsigned qa[16][2];
    {
        const int ra = r0 + g, rb = r0 + g + 8;
        const unsigned* pa = (const unsigned*)(q + ((long long)ra * q_heads + h) * MA_D);
        const unsigned* pb = (const unsigned*)(q + ((long long)rb * q_heads + h) * MA_D);
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            qa[s][0] = ra < rows ? pa[4 * s + t] : 0u;
            qa[s][1] = rb < rows ? pb[4 * s + t] : 0u;
        }
    }
    float o[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float mx0 = MUSE_NEG_INF, mx1 = MUSE_NEG_INF, l0 = 0.0f, l1 = 0.0f;

    const int last_row = min(r0 + MP_QT, rows) - 1;
    const int p_first = first + r0, p_last = first + last_row;
    const int pa = first + r0 + g, pb = first + r0 + g + 8;
    int lo = window > 0 ? max(0, p_first - window + 1) : 0;
    lo &= ~(MP_KT - 1);
    const int all_tiles = (p_last - lo) / MP_KT + 1;
    // This block's run of them.
    const int t_beg = (int)((long long)all_tiles * blockIdx.z / gridDim.z);
    const int t_end = (int)((long long)all_tiles * (blockIdx.z + 1) / gridDim.z);
    lo += t_beg * MP_KT;
    const int tiles = t_end - t_beg;

    // Staging: a tile is 32 keys and 32 values of 256 bytes; thread `tid`
    // carries 16 bytes of each at row `tid >> 4` and `(tid >> 4) + 16`.
    const int srow = tid >> 4, scol = (tid & 15) * 8;
    const long long rstride = (long long)kv_heads * MA_D;
    const unsigned short* kbase = kc + (long long)kvh * MA_D + scol;
    const unsigned short* vbase = vc + (long long)kvh * MA_D + scol;
    uint4 pk[2], pv[2];
    auto load = [&](int tile) {
        const int j0 = lo + tile * MP_KT;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // A tile can run past the last written position; on a linear
            // cache that can be past the allocation. Such keys are masked.
            const long long slot = (long long)(min(j0 + srow + 16 * i, p_last) & mask);
            pk[i] = *(const uint4*)(kbase + slot * rstride);
            pv[i] = *(const uint4*)(vbase + slot * rstride);
        }
    };
    auto store = [&](int buf) {
        unsigned short* ks = sh + buf * MP_BUF;
        unsigned short* vs = ks + MP_KT * MP_ROW;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            *(uint4*)(ks + (srow + 16 * i) * MP_ROW + scol) = pk[i];
            *(uint4*)(vs + (srow + 16 * i) * MP_ROW + scol) = pv[i];
        }
    };
    if (tiles > 0) {
        load(0);
        store(0);
    }
    __syncthreads();

    for (int tile = 0; tile < tiles; ++tile) {
        const int buf = tile & 1;
        if (tile + 1 < tiles) load(tile + 1);
        const unsigned short* ks = sh + buf * MP_BUF;
        const unsigned short* vs = ks + MP_KT * MP_ROW;
        const int j0 = lo + tile * MP_KT;

        // Scores: four key octets, sixteen dimension steps.
        float s[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                // Four dimension steps of key octet n: matrix i is dims
                // 32c + 8i .. of keys 8n ..; lane l addresses its row l & 7.
                unsigned b[4];
                ma_ldsm4(b, ks + (8 * n + (lane & 7)) * MP_ROW + 32 * c + 8 * (lane >> 3));
#pragma unroll
                for (int i = 0; i < 4; ++i) ma_mma(s[n], qa[4 * c + i][0], qa[4 * c + i][1], b[i]);
            }
        }
        // Mask, then the tile's maxima, of the unscaled scores: the scale
        // is positive, so it is applied with the exponent's subtraction,
        // one fused multiply-add. A tile every row of the block sees whole
        // -- at depth, all but the last few -- is not masked.
        const bool whole = j0 + MP_KT - 1 <= p_first && (window <= 0 || p_last - j0 < window);
        float m0 = MUSE_NEG_INF, m1 = MUSE_NEG_INF;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                if (!whole) {
                    const int j = j0 + 8 * n + 2 * t + e;
                    const bool va = j <= pa && (window <= 0 || pa - j < window);
                    const bool vb = j <= pb && (window <= 0 || pb - j < window);
                    s[n][e] = va ? s[n][e] : MUSE_NEG_INF;
                    s[n][2 + e] = vb ? s[n][2 + e] : MUSE_NEG_INF;
                }
                m0 = fmaxf(m0, s[n][e]);
                m1 = fmaxf(m1, s[n][2 + e]);
            }
        }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
        const float n0 = fmaxf(mx0, m0 * sl2), n1 = fmaxf(mx1, m1 * sl2);
        const float c0 = n0 == MUSE_NEG_INF ? 1.0f : ma_ex2(mx0 - n0);
        const float c1 = n1 == MUSE_NEG_INF ? 1.0f : ma_ex2(mx1 - n1);
        // A row whose maximum is masked out has no term yet.
        const float z0 = n0 == MUSE_NEG_INF ? 0.0f : -n0;
        const float z1 = n1 == MUSE_NEG_INF ? 0.0f : -n1;
        float sum0 = 0.0f, sum1 = 0.0f;
        unsigned pa_[4][2];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float e0 = ma_ex2(fmaf(s[n][0], sl2, z0));
            const float e1 = ma_ex2(fmaf(s[n][1], sl2, z0));
            const float e2 = ma_ex2(fmaf(s[n][2], sl2, z1));
            const float e3 = ma_ex2(fmaf(s[n][3], sl2, z1));
            sum0 += e0 + e1;
            sum1 += e2 + e3;
            pa_[n][0] = ma_pack(e0, e1);
            pa_[n][1] = ma_pack(e2, e3);
        }
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
        l0 = l0 * c0 + sum0;
        l1 = l1 * c1 + sum1;
        mx0 = n0;
        mx1 = n1;
        // Multiplying by one is the identity: skipped when no row's maximum
        // moved, which at depth is most tiles.
        if (!__all_sync(0xffffffff, c0 == 1.0f && c1 == 1.0f)) {
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= c0; o[n][1] *= c0;
                o[n][2] *= c1; o[n][3] *= c1;
            }
        }
        // Values: four key steps, sixteen dimension octets. Matrix i of a
        // transposed load is dims 8 (4 d + i) .. of keys 8 n ..
#pragma unroll
        for (int n = 0; n < 4; ++n) {
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                unsigned b[4];
                ma_ldsm4t(b, vs + (8 * n + (lane & 7)) * MP_ROW + 32 * d + 8 * (lane >> 3));
#pragma unroll
                for (int i = 0; i < 4; ++i) ma_mma(o[4 * d + i], pa_[n][0], pa_[n][1], b[i]);
            }
        }
        if (tile + 1 < tiles) store(buf ^ 1);
        __syncthreads();
    }

    const int ra = r0 + g, rb = r0 + g + 8;
    if (ws) {
        // A run's part: the output unnormalized, with its row's maximum
        // (scaled, base 2) and normalizer.
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = half ? rb : ra;
            if (r >= rows) continue;
            float* part = ws + (((long long)blockIdx.z * rows + r) * q_heads + h) * (MA_D + 2);
#pragma unroll
            for (int n = 0; n < 16; ++n)
                *(float2*)(part + 8 * n + 2 * t) = make_float2(o[n][2 * half], o[n][2 * half + 1]);
            if (t == 0) {
                part[MA_D] = half ? mx1 : mx0;
                part[MA_D + 1] = half ? l1 : l0;
            }
        }
        return;
    }
    const float inv0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    const float inv1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        const int d = 8 * n + 2 * t;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = half ? rb : ra;
            if (r >= rows) continue;
            const float inv = half ? inv1 : inv0;
            float y0 = o[n][2 * half] * inv, y1 = o[n][2 * half + 1] * inv;
            const long long col = (long long)h * MA_D + d;
            if (gate) {
                const float* gp = gate + (long long)r * gate_stride + col;
                y0 *= ma_sigmoid(gp[0]);
                y1 *= ma_sigmoid(gp[1]);
            }
            const long long at = (long long)r * q_heads * MA_D + col;
            if (out16) *(unsigned*)(out16 + at) = ma_pack(y0, y1);
            if (out32) {
                out32[at] = y0;
                out32[at + 1] = y1;
            }
        }
    }
}

// The runs of `muse_attn_prefill` merged, in run order, into its output.
// grid: (rows, q_heads / 2); block: 2 heads of 128 dimensions.
extern "C" __global__ void __launch_bounds__(256) muse_attn_prefill_combine(
    const float* __restrict__ ws, int runs, const float* __restrict__ gate, int gate_stride,
    unsigned short* __restrict__ out16, float* __restrict__ out32, int rows, int q_heads) {
    const int r = blockIdx.x, h = blockIdx.y * 2 + (threadIdx.x >> 7), d = threadIdx.x & 127;
    const long long run = (long long)rows * q_heads * (MA_D + 2);
    const float* part = ws + ((long long)r * q_heads + h) * (MA_D + 2);
    float m = MUSE_NEG_INF;
    for (int z = 0; z < runs; ++z) m = fmaxf(m, part[z * run + MA_D]);
    float l = 0.0f, y = 0.0f;
    if (m != MUSE_NEG_INF) {
        for (int z = 0; z < runs; ++z) {
            const float* p = part + z * run;
            const float c = p[MA_D] == MUSE_NEG_INF ? 0.0f : ma_ex2(p[MA_D] - m);
            l = fmaf(p[MA_D + 1], c, l);
            y = fmaf(p[d], c, y);
        }
    }
    y = l > 0.0f ? y * (1.0f / l) : 0.0f;
    const long long col = (long long)h * MA_D + d;
    if (gate) y *= ma_sigmoid(gate[(long long)r * gate_stride + col]);
    const long long at = (long long)r * q_heads * MA_D + col;
    if (out16) {
        const float other = __shfl_xor_sync(0xffffffff, y, 1);
        if ((d & 1) == 0) *(unsigned*)(out16 + at) = ma_pack(y, other);
    }
    if (out32) out32[at] = y;
}

// ---------------------------------------------------------------------------
// Decode: one query row a sequence, `rows` of them, each against its own
// cache. A KV head's sixteen query heads are the sixteen rows of one MMA
// tile, so a key is read once for all of them.
//
// The keys a row sees are cut into splits of `muse_decode_chunk(visible)`
// keys -- a function of the row's own depth only, so a row computes the
// same bits whatever else is in the batch. A warp is a split: it streams its
// keys from global sixteen at a time, prefetching the next sixteen. The four
// warps of a block are four consecutive splits; they merge in shared memory,
// in split order, and the block leaves one part -- unnormalized output,
// maximum and normalizer -- in `ws`, with whole-line stores. A second launch
// combines the parts in order.
//
// The merge is what makes the stores whole. A warp's output is in MMA
// fragment order, a lane holding two heads at 32 dimensions apart; stored
// from there, each of a warp's 64 stores touched 32 lines, and at 2,048
// positions the stores were more than half the kernel (8.2 us a layer
// without them against 17.9 at one sequence; 15.2 against 37.8 at three).
//
// The dimension order is permuted where that makes loads whole: for the
// scores, dimension step `4 c + w`, lane column `t` is dimensions
// `32 c + 8 t + 2 w ..` (a lane reads 16 contiguous bytes of a key); for the
// values, output column `n` of dimension octet `i` is dimension `16 n + i`
// (a lane reads 32 contiguous bytes of a value), so lane `t` ends holding
// dimensions `32 t ..` of its two heads.
//
// The rows are the grid's fastest dimension. A verify pass's rows are one
// sequence's consecutive positions, which read the same keys split for
// split; launched side by side, their blocks find them in L2, where with
// the rows outermost each row read the whole cache from memory again.
//
// grid: (rows, ceil(max_splits / 4), kv_heads). block: 4 warps.
// ws: `[rows][kv_heads][ceil(max_splits / 4)][16 heads][128 + 2]` floats.
#define MD_KEYS 16
#define MD_WARPS 4
#define MD_MAX_SPLITS 1024
#define MD_SPLIT_FLOATS (16 * (MA_D + 2))
// A warp's output in shared memory: head `hh` at `hh * MD_SH_HEAD`, then
// dimension `32 t + j` at `33 t + j`. Lane (g, t) stores heads g and g + 8
// at banks 4 g + t (+ j), and a warp reading 32 dimensions of one head reads
// 32 banks.
#define MD_SH_HEAD 132
#define MD_SH_WARP (16 * MD_SH_HEAD + 32)

__device__ __forceinline__ int muse_decode_chunk(int visible) {
    // At least 64 keys a split, and at most MD_MAX_SPLITS splits.
    int c = (visible + MD_MAX_SPLITS - 1) / MD_MAX_SPLITS;
    c = (c + 63) & ~63;
    return c < 64 ? 64 : c;
}

extern "C" __global__ void __launch_bounds__(128) muse_attn_decode(
    const unsigned short* __restrict__ q, const unsigned long long* __restrict__ kv,
    int layer, int max_segments, const int* __restrict__ positions, float* __restrict__ ws,
    int max_splits, int q_heads, int kv_heads, int window, int mask, float scale) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int row = blockIdx.x, kvh = blockIdx.z, part = blockIdx.y;
    const int split = part * MD_WARPS + warp;
    const int p = positions[row];
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    const int visible = p - lo + 1;
    const int chunk = muse_decode_chunk(visible);
    const int splits = (visible + chunk - 1) / chunk;
    if (part * MD_WARPS >= splits) return;
    const int live = min(MD_WARPS, splits - part * MD_WARPS);
    __shared__ float sh[MD_WARPS * MD_SH_WARP];
    if (split < splits) {
        const int j_begin = lo + split * chunk;
        const int j_end = min(j_begin + chunk, p + 1);
        const int group = q_heads / kv_heads;
        const unsigned short* kc =
            (const unsigned short*)kv[((long long)layer * max_segments + row) * 2];
        const unsigned short* vc =
            (const unsigned short*)kv[((long long)layer * max_segments + row) * 2 + 1];
        const float sl2 = scale * MA_LOG2E;

        // Queries, A layout under the score permutation: rows are heads
        // `kvh * 16 + g` and `+ 8`; step `4 c + w` reads dimension pair
        // `32 c + 8 t + 2 w`.
        unsigned qa[16][2];
        {
            const unsigned short* qr = q + (long long)row * q_heads * MA_D;
            const uint4* q0 = (const uint4*)(qr + (long long)(kvh * group + g) * MA_D);
            const uint4* q1 = (const uint4*)(qr + (long long)(kvh * group + g + 8) * MA_D);
    #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 a = q0[4 * c + t], b = q1[4 * c + t];
                qa[4 * c + 0][0] = a.x; qa[4 * c + 1][0] = a.y; qa[4 * c + 2][0] = a.z; qa[4 * c + 3][0] = a.w;
                qa[4 * c + 0][1] = b.x; qa[4 * c + 1][1] = b.y; qa[4 * c + 2][1] = b.z; qa[4 * c + 3][1] = b.w;
            }
        }
        float o[16][4];
    #pragma unroll
        for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
        float mx0 = MUSE_NEG_INF, mx1 = MUSE_NEG_INF, l0 = 0.0f, l1 = 0.0f;

        const long long rstride = (long long)kv_heads * MA_D;
        const unsigned short* kh = kc + (long long)kvh * MA_D;
        const unsigned short* vh = vc + (long long)kvh * MA_D;
        // A step's loads: for key octet `o8`, keys `8 o8 + g` (64 bytes at
        // `32 c + 8 t`, c = 0..3), and values `8 o8 + 2 t`, `+ 1` (32 bytes at
        // `16 g`).
        uint4 kr[2][4], vr[2][4];
        auto load = [&](int j0) {
    #pragma unroll
            for (int o8 = 0; o8 < 2; ++o8) {
                const int jk = min(j0 + 8 * o8 + g, j_end - 1);
                const uint4* kp = (const uint4*)(kh + (long long)(jk & mask) * rstride);
    #pragma unroll
                for (int c = 0; c < 4; ++c) kr[o8][c] = kp[4 * c + t];
                const int jv0 = min(j0 + 8 * o8 + 2 * t, j_end - 1);
                const int jv1 = min(j0 + 8 * o8 + 2 * t + 1, j_end - 1);
                const uint4* v0 = (const uint4*)(vh + (long long)(jv0 & mask) * rstride + 16 * g);
                const uint4* v1 = (const uint4*)(vh + (long long)(jv1 & mask) * rstride + 16 * g);
                vr[o8][0] = v0[0]; vr[o8][1] = v0[1];
                vr[o8][2] = v1[0]; vr[o8][3] = v1[1];
            }
        };
        load(j_begin);
        for (int j0 = j_begin; j0 < j_end; j0 += MD_KEYS) {
            uint4 kn[2][4], vn[2][4];
    #pragma unroll
            for (int o8 = 0; o8 < 2; ++o8)
    #pragma unroll
                for (int c = 0; c < 4; ++c) { kn[o8][c] = kr[o8][c]; vn[o8][c] = vr[o8][c]; }
            if (j0 + MD_KEYS < j_end) load(j0 + MD_KEYS);

            float s[2][4];
    #pragma unroll
            for (int o8 = 0; o8 < 2; ++o8) {
                s[o8][0] = s[o8][1] = s[o8][2] = s[o8][3] = 0.0f;
    #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint4 b = kn[o8][c];
                    ma_mma(s[o8], qa[4 * c + 0][0], qa[4 * c + 0][1], b.x);
                    ma_mma(s[o8], qa[4 * c + 1][0], qa[4 * c + 1][1], b.y);
                    ma_mma(s[o8], qa[4 * c + 2][0], qa[4 * c + 2][1], b.z);
                    ma_mma(s[o8], qa[4 * c + 3][0], qa[4 * c + 3][1], b.w);
                }
            }
            float m0 = MUSE_NEG_INF, m1 = MUSE_NEG_INF;
    #pragma unroll
            for (int o8 = 0; o8 < 2; ++o8) {
    #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const bool live = j0 + 8 * o8 + 2 * t + e < j_end;
                    s[o8][e] = live ? s[o8][e] * sl2 : MUSE_NEG_INF;
                    s[o8][2 + e] = live ? s[o8][2 + e] * sl2 : MUSE_NEG_INF;
                    m0 = fmaxf(m0, s[o8][e]);
                    m1 = fmaxf(m1, s[o8][2 + e]);
                }
            }
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
            const float n0 = fmaxf(mx0, m0), n1 = fmaxf(mx1, m1);
            const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
            float sum0 = 0.0f, sum1 = 0.0f;
            unsigned pa_[2][2];
    #pragma unroll
            for (int o8 = 0; o8 < 2; ++o8) {
                const float e0 = exp2f(s[o8][0] - n0), e1 = exp2f(s[o8][1] - n0);
                const float e2 = exp2f(s[o8][2] - n1), e3 = exp2f(s[o8][3] - n1);
                sum0 += e0 + e1;
                sum1 += e2 + e3;
                pa_[o8][0] = ma_pack(e0, e1);
                pa_[o8][1] = ma_pack(e2, e3);
            }
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
            l0 = l0 * c0 + sum0;
            l1 = l1 * c1 + sum1;
            mx0 = n0;
            mx1 = n1;
    #pragma unroll
            for (int n = 0; n < 16; ++n) {
                o[n][0] *= c0; o[n][1] *= c0;
                o[n][2] *= c1; o[n][3] *= c1;
            }
            // Values: B for octet `i` is {V[2t][16 g + i], V[2t + 1][16 g + i]}.
    #pragma unroll
            for (int o8 = 0; o8 < 2; ++o8) {
                const unsigned a[8] = {vn[o8][0].x, vn[o8][0].y, vn[o8][0].z, vn[o8][0].w,
                                       vn[o8][1].x, vn[o8][1].y, vn[o8][1].z, vn[o8][1].w};
                const unsigned b[8] = {vn[o8][2].x, vn[o8][2].y, vn[o8][2].z, vn[o8][2].w,
                                       vn[o8][3].x, vn[o8][3].y, vn[o8][3].z, vn[o8][3].w};
    #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    ma_mma(o[2 * w], pa_[o8][0], pa_[o8][1], __byte_perm(a[w], b[w], 0x5410));
                    ma_mma(o[2 * w + 1], pa_[o8][0], pa_[o8][1], __byte_perm(a[w], b[w], 0x7632));
                }
            }
        }

        // Lane (g, t) holds dimensions 32 t + n (columns 2 t of octet n) and
        // 32 t + 16 + n (column 2 t + 1) of heads g and g + 8.
        float* mine = sh + warp * MD_SH_WARP;
    #pragma unroll
        for (int half = 0; half < 2; ++half) {
            float* hp = mine + (g + 8 * half) * MD_SH_HEAD + 33 * t;
    #pragma unroll
            for (int n = 0; n < 16; ++n) {
                hp[n] = o[n][2 * half];
                hp[16 + n] = o[n][2 * half + 1];
            }
            if (t == 0) {
                mine[16 * MD_SH_HEAD + 2 * (g + 8 * half)] = half ? mx1 : mx0;
                mine[16 * MD_SH_HEAD + 2 * (g + 8 * half) + 1] = half ? l1 : l0;
            }
        }
    }
    __syncthreads();

    // The block's splits in order: a head's coefficients once, then a
    // thread a dimension of every head.
    __shared__ float coef[16][MD_WARPS + 2];
    if (threadIdx.x < 16) {
        const int hh = threadIdx.x;
        float m = MUSE_NEG_INF;
#pragma unroll
        for (int w = 0; w < MD_WARPS; ++w)
            if (w < live) m = fmaxf(m, sh[w * MD_SH_WARP + 16 * MD_SH_HEAD + 2 * hh]);
        float l = 0.0f;
#pragma unroll
        for (int w = 0; w < MD_WARPS; ++w) {
            const float c = w < live ? exp2f(sh[w * MD_SH_WARP + 16 * MD_SH_HEAD + 2 * hh] - m) : 0.0f;
            coef[hh][w] = c;
            if (w < live) l += c * sh[w * MD_SH_WARP + 16 * MD_SH_HEAD + 2 * hh + 1];
        }
        coef[hh][MD_WARPS] = m;
        coef[hh][MD_WARPS + 1] = l;
    }
    __syncthreads();
    const int parts = (max_splits + MD_WARPS - 1) / MD_WARPS;
    float* base = ws + (((long long)row * kv_heads + kvh) * parts + part) * MD_SPLIT_FLOATS;
    const int d = threadIdx.x, at = 33 * (d >> 5) + (d & 31);
#pragma unroll
    for (int hh = 0; hh < 16; ++hh) {
        float acc = 0.0f;
#pragma unroll
        for (int w = 0; w < MD_WARPS; ++w)
            if (w < live) acc += coef[hh][w] * sh[w * MD_SH_WARP + hh * MD_SH_HEAD + at];
        base[hh * (MA_D + 2) + d] = acc;
    }
    if (d < 32) base[(d >> 1) * (MA_D + 2) + MA_D + (d & 1)] = coef[d >> 1][MD_WARPS + (d & 1)];
}

// The parts of each (row, head), in order: `out = sum_s 2^(m_s - M) o_s /
// sum_s 2^(m_s - M) l_s`, then the output gate. grid: (q_heads, rows).
// block: 128 threads, a dimension each.
extern "C" __global__ void muse_attn_combine(
    const float* __restrict__ ws, const int* __restrict__ positions, int max_splits,
    const float* __restrict__ gate, int gate_stride, unsigned short* __restrict__ out16,
    float* __restrict__ out32, MUSE_Q22_PARAMS, int q_heads, int kv_heads, int window) {
    const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
    const int group = q_heads / kv_heads;
    const int kvh = h / group, hl = h - kvh * group;
    const int p = positions[row];
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    const int visible = p - lo + 1;
    const int chunk = muse_decode_chunk(visible);
    const int splits = (visible + chunk - 1) / chunk;
    const int parts = (splits + MD_WARPS - 1) / MD_WARPS;
    const int max_parts = (max_splits + MD_WARPS - 1) / MD_WARPS;
    const float* base = ws + ((long long)row * kv_heads + kvh) * max_parts * MD_SPLIT_FLOATS
                      + hl * (MA_D + 2);
    float m = MUSE_NEG_INF;
    for (int s = 0; s < parts; ++s) m = fmaxf(m, base[(long long)s * MD_SPLIT_FLOATS + MA_D]);
    float acc = 0.0f, l = 0.0f;
    for (int s = 0; s < parts; ++s) {
        const float* sp = base + (long long)s * MD_SPLIT_FLOATS;
        const float w = exp2f(sp[MA_D] - m);
        acc += w * sp[d];
        l += w * sp[MA_D + 1];
    }
    float y = acc / l;
    const long long col = (long long)h * MA_D + d;
    if (gate) y *= ma_sigmoid(gate[(long long)row * gate_stride + col]);
    const long long at = (long long)row * q_heads * MA_D + col;
    if (out16) out16[at] = muse_f2h(y);
    if (out32) out32[at] = y;
    MUSE_Q22_PUT(at, y);
}
