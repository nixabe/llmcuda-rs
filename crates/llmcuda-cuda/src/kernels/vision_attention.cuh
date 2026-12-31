// An image encoder's attention on the tensor cores: every row of a run over
// every row of it, unmasked, a softmax with no score written down. CPU
// reference: `llmcuda_kernels::inkling_vision::attention`.
//
// Compiled with `VA_D`, the dimensions of a head (a multiple of 8, at most
// 128), and `VA_G`, the groups of sixteen query rows a warp takes: two where
// the output of 32 rows fits in registers, up to 96 dimensions.
//
// `qkv` is binary16 `[rows][3][heads][VA_D]`: queries, keys, values. A block
// is 8 warps over 128 `VA_G` query rows of one head, and reads that head's
// keys and values once for all of them, 32 at a time through shared memory.
// The stage is double buffered by hand: a trip issues the next tile's loads
// to registers, computes on the current one, then stores. Blocks side by side
// in the grid are one head's, so what one loads the next finds in L2.
//
// `mma.sync.m16n8k8.row.col.f32.f16.f16.f32` fragments, with
// `g = lane >> 2`, `t = lane & 3`:
//   A (16x8): a0 = {A[g][2t], A[g][2t+1]}, a1 = {A[g+8][2t], A[g+8][2t+1]}
//   B (8x8):  b0 = {B[2t][g], B[2t+1][g]}
//   C (16x8): c0,c1 = C[g][2t], C[g][2t+1]; c2,c3 = C[g+8][2t], C[g+8][2t+1]
// The scores' C is the layout that the product with the values takes as A.

#define VA_WARPS 8
#define VA_KEYS 32
#define VA_THREADS (32 * VA_WARPS)
#define VA_OCTETS (VA_D / 8)
#define VA_LOG2E 1.4426950408889634f
#define VA_NEG_INF __int_as_float(0xff800000)
// Halves a staged row takes. An `ldmatrix` reads sixteen bytes of each of
// eight rows, from eight different banks when a row is an odd number of
// sixteen-byte units.
#define VA_UNITS (VA_OCTETS | 1)
#define VA_ROW (VA_UNITS * 8)
#define VA_TILE (VA_KEYS * VA_ROW)
// Sixteen-byte units in a tile of keys, and what a thread carries of a tile
// of keys and one of values.
#define VA_TILE_UNITS (VA_KEYS * VA_OCTETS)
#define VA_CARRY ((2 * VA_TILE_UNITS + VA_THREADS - 1) / VA_THREADS)

__device__ __forceinline__ unsigned va_pack(float lo, float hi) {
    unsigned r;
    asm("{ .reg .f16 a, b;\n"
        "  cvt.rn.f16.f32 a, %1;\n"
        "  cvt.rn.f16.f32 b, %2;\n"
        "  mov.b32 %0, {a, b}; }\n"
        : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void va_mma(float* d, const unsigned* a, unsigned b) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b));
}

__device__ __forceinline__ unsigned va_shared(const void* p) {
    unsigned a;
    asm("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(a) : "l"(p));
    return a;
}

// B fragments of dimension octets `c ..` of the eight rows from `at`, four of
// them or, at the end of a head whose octets are no multiple of four, one.
// Rows are keys: transposed, columns are dimensions and rows the values'.
template <bool VALUES>
__device__ __forceinline__ void va_octets(unsigned* b, const unsigned short* at, int count) {
    const int lane = threadIdx.x & 31;
    const unsigned row = va_shared(at + (lane & 7) * VA_ROW + (count == 4 ? 8 * (lane >> 3) : 0));
    if (count == 4) {
        if (VALUES)
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(row));
        else
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(row));
    } else {
        if (VALUES)
            asm volatile("ldmatrix.sync.aligned.m8n8.x1.trans.shared.b16 {%0}, [%1];\n"
                         : "=r"(b[0]) : "r"(row));
        else
            asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];\n"
                         : "=r"(b[0]) : "r"(row));
    }
}

// 2^x by the special-function unit alone: `exp2f` adds a range fix-up for
// results under 2^-126, which a softmax term does not need.
__device__ __forceinline__ float va_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// `tiles[blockIdx.x]` is {first query row, how many, first row of its run,
// end of its run}. grid: (tiles, heads). block: 8 warps.
// `out` is binary16 `[rows][heads * VA_D]`.
extern "C" __global__ void __launch_bounds__(VA_THREADS, 1) vision_attention(
    const unsigned short* __restrict__ qkv, unsigned short* __restrict__ out,
    const int4* __restrict__ tiles, int heads, float scale) {
    __shared__ __align__(16) unsigned short sh[2][2 * VA_TILE];
    const int tid = threadIdx.x, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int4 tile_rows = tiles[blockIdx.x];
    const int head = blockIdx.y * VA_D, hidden = heads * VA_D;
    const long long stride = 3 * hidden;
    const float to_log2 = scale * VA_LOG2E;
    const int first = tile_rows.x + (tid >> 5) * 16 * VA_G, end = tile_rows.x + tile_rows.y;

    // This warp's queries in the A layout, for the whole loop.
    unsigned q[VA_G][VA_OCTETS][2];
#pragma unroll
    for (int k = 0; k < VA_G; ++k) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = first + 16 * k + g + 8 * half;
            const unsigned* from = (const unsigned*)(qkv + r * stride + head);
#pragma unroll
            for (int c = 0; c < VA_OCTETS; ++c) q[k][c][half] = r < end ? from[4 * c + t] : 0u;
        }
    }
    float o[VA_G][VA_OCTETS][4], most[VA_G][2], total[VA_G][2];
#pragma unroll
    for (int k = 0; k < VA_G; ++k) {
#pragma unroll
        for (int c = 0; c < VA_OCTETS; ++c) o[k][c][0] = o[k][c][1] = o[k][c][2] = o[k][c][3] = 0.0f;
        most[k][0] = most[k][1] = VA_NEG_INF;
        total[k][0] = total[k][1] = 0.0f;
    }

    const int lo = tile_rows.z, hi = tile_rows.w;
    const int count = (hi - lo + VA_KEYS - 1) / VA_KEYS;
    // Unit `u` of a stage: keys' units, then the values'.
    uint4 carried[VA_CARRY];
    auto load = [&](int tile) {
#pragma unroll
        for (int i = 0; i < VA_CARRY; ++i) {
            const int u = tid + i * VA_THREADS;
            if (u >= 2 * VA_TILE_UNITS) continue;
            const int values = u >= VA_TILE_UNITS, w = u - values * VA_TILE_UNITS;
            // Past the run's end its last row again, whose score is dropped.
            const int j = min(lo + tile * VA_KEYS + w / VA_OCTETS, hi - 1);
            const unsigned short* row = qkv + j * stride + (1 + values) * hidden + head;
            carried[i] = ((const uint4*)row)[w % VA_OCTETS];
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int i = 0; i < VA_CARRY; ++i) {
            const int u = tid + i * VA_THREADS;
            if (u >= 2 * VA_TILE_UNITS) continue;
            const int values = u >= VA_TILE_UNITS, w = u - values * VA_TILE_UNITS;
            const int at = (w / VA_OCTETS) * VA_UNITS + w % VA_OCTETS;
            ((uint4*)(sh[buf] + values * VA_TILE))[at] = carried[i];
        }
    };
    load(0);
    store(0);
    __syncthreads();

    for (int tile = 0; tile < count; ++tile) {
        const int buf = tile & 1;
        if (tile + 1 < count) load(tile + 1);

        // Scores: every key octet in turn, so that no product waits for the
        // one before it.
        float s[VA_G][4][4];
#pragma unroll
        for (int k = 0; k < VA_G; ++k)
#pragma unroll
            for (int n = 0; n < 4; ++n) s[k][n][0] = s[k][n][1] = s[k][n][2] = s[k][n][3] = 0.0f;
#pragma unroll
        for (int c = 0; c < VA_OCTETS; c += 4) {
            const int m = VA_OCTETS - c >= 4 ? 4 : 1;
            unsigned b[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n)
                va_octets<false>(b[n], sh[buf] + 8 * n * VA_ROW + 8 * c, m);
#pragma unroll
            for (int i = 0; i < m; ++i)
#pragma unroll
                for (int k = 0; k < VA_G; ++k)
#pragma unroll
                    for (int n = 0; n < 4; ++n) va_mma(s[k][n], q[k][c + i], b[n][i]);
        }

        // The softmax against a running maximum, each phase over all of the
        // warp's rows: one row's shuffles hide another's wait. The scale
        // rides the exponent's subtraction, one fused multiply-add.
        const int live = hi - (lo + tile * VA_KEYS);
        float m[VA_G][2], c[VA_G][2], sum[VA_G][2];
        unsigned p[VA_G][4][2];
#pragma unroll
        for (int k = 0; k < VA_G; ++k)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                m[k][half] = VA_NEG_INF;
#pragma unroll
                for (int n = 0; n < 4; ++n)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        float& v = s[k][n][2 * half + e];
                        if (live < VA_KEYS && 8 * n + 2 * t + e >= live) v = VA_NEG_INF;
                        m[k][half] = fmaxf(m[k][half], v);
                    }
            }
#pragma unroll
        for (int step = 1; step < 4; ++step)
#pragma unroll
            for (int k = 0; k < VA_G; ++k)
#pragma unroll
                for (int half = 0; half < 2; ++half)
                    if (step < 3) {
                        m[k][half] = fmaxf(m[k][half], __shfl_xor_sync(0xffffffff, m[k][half], step));
                    } else {
                        m[k][half] = fmaxf(most[k][half], m[k][half] * to_log2);
                        c[k][half] = va_ex2(most[k][half] - m[k][half]);
                        most[k][half] = m[k][half];
                    }
#pragma unroll
        for (int k = 0; k < VA_G; ++k)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                sum[k][half] = 0.0f;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const float e0 = va_ex2(fmaf(s[k][n][2 * half], to_log2, -m[k][half]));
                    const float e1 = va_ex2(fmaf(s[k][n][2 * half + 1], to_log2, -m[k][half]));
                    sum[k][half] += e0 + e1;
                    p[k][n][half] = va_pack(e0, e1);
                }
            }
#pragma unroll
        for (int step = 1; step < 3; ++step)
#pragma unroll
            for (int k = 0; k < VA_G; ++k)
#pragma unroll
                for (int half = 0; half < 2; ++half)
                    sum[k][half] += __shfl_xor_sync(0xffffffff, sum[k][half], step);
        // Multiplying by one is the identity: skipped when no row's maximum
        // moved, which after the first tiles is most of them.
        bool still = true;
#pragma unroll
        for (int k = 0; k < VA_G; ++k)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                total[k][half] = total[k][half] * c[k][half] + sum[k][half];
                still = still && c[k][half] == 1.0f;
            }
        if (!__all_sync(0xffffffff, still)) {
#pragma unroll
            for (int k = 0; k < VA_G; ++k)
#pragma unroll
                for (int n = 0; n < VA_OCTETS; ++n)
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        o[k][n][2 * half] *= c[k][half];
                        o[k][n][2 * half + 1] *= c[k][half];
                    }
        }

#pragma unroll
        for (int n = 0; n < 4; ++n)
#pragma unroll
            for (int c = 0; c < VA_OCTETS; c += 4) {
                const int m = VA_OCTETS - c >= 4 ? 4 : 1;
                unsigned b[4];
                va_octets<true>(b, sh[buf] + VA_TILE + 8 * n * VA_ROW + 8 * c, m);
#pragma unroll
                for (int k = 0; k < VA_G; ++k)
#pragma unroll
                    for (int i = 0; i < m; ++i) va_mma(o[k][c + i], p[k][n], b[i]);
            }
        if (tile + 1 < count) store(buf ^ 1);
        __syncthreads();
    }

#pragma unroll
    for (int k = 0; k < VA_G; ++k)
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = first + 16 * k + g + 8 * half;
            if (r >= end) continue;
            const float inv = 1.0f / total[k][half];
            unsigned* to = (unsigned*)(out + (long long)r * hidden + head);
#pragma unroll
            for (int c = 0; c < VA_OCTETS; ++c)
                to[4 * c + t] = va_pack(o[k][c][2 * half] * inv, o[k][c][2 * half + 1] * inv);
        }
}
