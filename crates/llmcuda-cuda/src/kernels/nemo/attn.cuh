// Attention of many query heads over one key and value head, each query row
// over positions of its own: `sel[row]`, `budget` ascending positions, or
// every one up to its own while there are no more than `budget`. CPU
// reference: `llmcuda_kernels::nemochonk::forward`.
//
// A block is one row, its two warps eight heads each, and it reads sixteen
// keys a window. The fragments are `qwen4_rows.cuh`'s, which has them drawn
// out: `S[key][head] = K[key] . Q[head]` with the keys as the sixteen rows
// of `mma.m16n8k8`, and `O[dim][head] = V^T P^T`. The two warps stage a
// window's keys in shared memory together, and its values in their place when
// the scores are made: either's loads go to registers behind the product with
// the other.
//
// A wide pass's rows are at consecutive positions of one sequence (`NaPass`).
// Each of the few of a narrow one names its own (`NemoRows`).
//
// With `splits` above one a row's windows are dealt to that many blocks,
// whose sums `nemo_attn_combine` puts together: a decode step's one row
// would leave the card idle otherwise. A sum in fp32 depends on how it is
// cut, so a row of a narrow pass takes as many of them as a pass of that row
// alone has, whatever rows are beside it and whoever's they are.
#define NA_DIM 256
#define NA_HEADS 16
#define NA_KEYS 16                     // keys a window
#define NA_KSTRIDE (NA_DIM / 2 + 4)    // words of a staged key row
#define NA_VSTRIDE 33
#define NA_VROWS 64
#define NA_PSTRIDE 12
#define NA_OT (NA_DIM / 16)
#define NA_NEG_INF __int_as_float(0xff800000)

__device__ __forceinline__ void na_mma(float (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// The caches a row reads, how many positions of them it has behind it with
// its own, and the blocks that `count` of them are dealt to, of the pass's
// `splits`.
struct NaPass {
    const void *kc, *vc;
    int first;
    __device__ __forceinline__ const void* keys_of(int) const { return kc; }
    __device__ __forceinline__ const void* values_of(int) const { return vc; }
    __device__ __forceinline__ int seen_by(int row) const { return first + row + 1; }
    __device__ __forceinline__ int dealt(int, int splits) const { return splits; }
};
// Rows of a narrow pass: addresses, and how many positions each has
// behind it with its own. Mirrors `RowsArg` of `each.rs`.
//
// A pointer made of an address could be to any memory, as far as the compiler
// knows, and its loads are slower for it. So a kernel that takes addresses
// takes a null pointer too, `mem`, and adds them to that: what is reached
// from a kernel's pointer is global memory.
struct NemoRows {
    unsigned long long keys[NEMO_FEW], values[NEMO_FEW], index[NEMO_FEW];
    int seen[NEMO_FEW];
};
struct NaEach {
    const char* mem;
    const NemoRows& of;
    __device__ __forceinline__ const void* keys_of(int row) const {
        return mem + nemo_of(of.keys, row);
    }
    __device__ __forceinline__ const void* values_of(int row) const {
        return mem + nemo_of(of.values, row);
    }
    __device__ __forceinline__ int seen_by(int row) const { return nemo_of(of.seen, row); }
    // At least four windows each, as `NemoKernels::attention_splits` has it.
    __device__ __forceinline__ int dealt(int count, int splits) const {
        const int windows = (count + NA_KEYS - 1) / NA_KEYS;
        return min(splits, max(1, (windows + 3) / 4));
    }
};

// One head's sixteen scores of a window into probabilities against the
// running maximum, in place; the rescale of what the head has summed.
__device__ __forceinline__ float na_softmax(float& a, float& b, bool la, bool lb, float& top,
                                            float& norm) {
    a = la ? a : NA_NEG_INF;
    b = lb ? b : NA_NEG_INF;
    float m = fmaxf(a, b);
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    const float next = fmaxf(top, m);
    const float keep = top == NA_NEG_INF ? 0.0f : expf(top - next);
    a = la ? expf(a - next) : 0.0f;
    b = lb ? expf(b - next) : 0.0f;
    float s = a + b;
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    norm = __fmaf_rn(norm, keep, s);
    top = next;
    return keep;
}

// Four int8 times one binary16 scale (both halves of `s2`), as two pairs of
// binary16, rounded once.
__device__ __forceinline__ void na_q8x4(unsigned q, unsigned s2, unsigned& lo, unsigned& hi) {
    q ^= 0x80808080u;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(q), "r"(0x64646464u), "r"(0x5150u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(q), "r"(0x64646464u), "r"(0x5352u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(0x64806480u));
    asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(0x64806480u));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(lo) : "r"(s2));
    asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(hi) : "r"(s2));
}

// A q8_0 cache row: the row's int8, then a binary16 scale for each 32.
#define NA_Q8_ROW (NA_DIM + NA_DIM / 16)

// Lane `lane`'s eight dimensions of a cache row: as the cache has them, and in
// binary16. A row on its way is kept as the first, or its conversion would
// wait for it before the work it was to arrive behind.
template <bool Q8>
struct NaRow {
    uint4 of;
    __device__ __forceinline__ void none() { of = make_uint4(0u, 0u, 0u, 0u); }
    __device__ __forceinline__ void load(const void* cache, long long row, int lane) {
        of = ((const uint4*)((const unsigned short*)cache + row * NA_DIM))[lane];
    }
    __device__ __forceinline__ uint4 halves() const { return of; }
};
template <>
struct NaRow<true> {
    uint2 codes;
    unsigned scale;
    __device__ __forceinline__ void none() { codes = make_uint2(0u, 0u), scale = 0u; }
    __device__ __forceinline__ void load(const void* cache, long long row, int lane) {
        const unsigned char* base = (const unsigned char*)cache + row * NA_Q8_ROW;
        codes = ((const uint2*)base)[lane];
        scale = ((const unsigned short*)(base + NA_DIM))[lane >> 2];
    }
    __device__ __forceinline__ uint4 halves() const {
        const unsigned s = scale | scale << 16;
        uint4 r;
        na_q8x4(codes.x, s, r.x, r.y);
        na_q8x4(codes.y, s, r.z, r.w);
        return r;
    }
};

// Block `b` of 32 of a row `x` of fp32 keys or values into the q8_0 cache row
// `out`: its scale is its largest over 127, and a code the nearest of
// `x / scale`, as llama.cpp's quantize_row_q8_0_ref.
__device__ __forceinline__ void na_put_q8(const float* x, unsigned char* out, int b) {
    const float4* v4 = (const float4*)(x + 32 * b);
    float v[32], top = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 f = v4[i];
        v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) top = fmaxf(top, fabsf(v[i]));
    const float d = top / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    unsigned w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) w[i] |= ((unsigned)(int)roundf(v[4 * i + j] * id) & 255u) << (8 * j);
    }
    ((uint4*)(out + 32 * b))[0] = make_uint4(w[0], w[1], w[2], w[3]);
    ((uint4*)(out + 32 * b))[1] = make_uint4(w[4], w[5], w[6], w[7]);
    ((unsigned short*)(out + NA_DIM))[b] = muse_f2h(d);
}
// Consecutive rows, a thread a block.
extern "C" __global__ void __launch_bounds__(256) nemo_put_q8(
    const float* __restrict__ x, unsigned char* __restrict__ to, int rows) {
    const long long at = (long long)blockIdx.x * 256 + threadIdx.x;
    const long long row = at / (NA_DIM / 32);
    if (row < rows) na_put_q8(x + row * NA_DIM, to + row * NA_Q8_ROW, (int)(at % (NA_DIM / 32)));
}
// The key and the value of each row of a narrow pass at the end of its own
// caches. grid: (rows); a thread two halves, or a block of 32.
extern "C" __global__ void __launch_bounds__(NA_DIM) nemo_put_each(
    const float* __restrict__ k, const float* __restrict__ v, char* __restrict__ mem,
    NemoRows of) {
    const long long row = blockIdx.x, at = nemo_of(of.seen, row) - 1;
    const long long from = row * NA_DIM + threadIdx.x, to = at * NA_DIM + threadIdx.x;
    ((unsigned short*)(mem + nemo_of(of.keys, row)))[to] = muse_f2h(k[from]);
    ((unsigned short*)(mem + nemo_of(of.values, row)))[to] = muse_f2h(v[from]);
}
extern "C" __global__ void __launch_bounds__(32) nemo_put_q8_each(
    const float* __restrict__ k, const float* __restrict__ v, char* __restrict__ mem,
    NemoRows of) {
    const long long row = blockIdx.x, at = nemo_of(of.seen, row) - 1;
    const int b = threadIdx.x, blocks = NA_DIM / 32;
    unsigned char* to = (unsigned char*)mem + at * NA_Q8_ROW;
    if (b < blocks) {
        na_put_q8(k + row * NA_DIM, to + nemo_of(of.keys, row), b);
    } else if (b < 2 * blocks) {
        na_put_q8(v + row * NA_DIM, to + nemo_of(of.values, row), b - blocks);
    }
}

// `q` `[rows][NA_HEADS][NA_DIM]` and the caches `[position][NA_DIM]`,
// binary16, or the caches q8_0, of whom `of` says. `out` `[rows][NA_HEADS]
// [NA_DIM]`, or with splits `part` `[rows][splits][NA_HEADS][NA_DIM + 2]`:
// a head's sums, its maximum and its normalizer. grid: (splits, rows).
template <bool Q8, class Of>
__device__ __forceinline__ void na_attn(
    const unsigned short* __restrict__ q, const Of& of, const int* __restrict__ sel,
    float* __restrict__ out, float* __restrict__ part, int budget, float scale) {
    // A window's keys, and then its values: with room for both a processor
    // had three blocks, which wait for memory together.
    __shared__ __align__(16) unsigned staged[NA_KEYS * NA_KSTRIDE];
    static_assert(NA_VROWS * NA_VSTRIDE <= NA_KEYS * NA_KSTRIDE, "one room for both");
    unsigned *const ks = staged, *const vs = staged;
    __shared__ int pos[NA_KEYS];
    __shared__ unsigned ps[2][8 * NA_PSTRIDE];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tg = lane & 3;
    const int row = blockIdx.y, splits = gridDim.x;
    const void* __restrict__ kc = of.keys_of(row);
    const void* __restrict__ vc = of.values_of(row);
    const bool listed = of.seen_by(row) > budget;
    const int count = listed ? budget : of.seen_by(row);
    const int* list = sel + (long long)row * budget;
    const int windows = (count + NA_KEYS - 1) / NA_KEYS;
    const int dealt = of.dealt(count, splits);
    // A row that one block reads whole has no sums to put together.
    if (dealt == 1 && blockIdx.x > 0) return;
    const int per = (windows + dealt - 1) / dealt;
    const int w0 = blockIdx.x * per, w1 = min(w0 + per, windows);

    // Eight heads of the row, the B operand of `Q K^T`.
    unsigned qb[NA_DIM / 8];
    const unsigned* qp = (const unsigned*)(q + ((long long)row * NA_HEADS + warp * 8 + g) * NA_DIM);
#pragma unroll
    for (int s = 0; s < NA_DIM / 8; ++s) qb[s] = qp[4 * s + tg];
    float o[NA_OT][4];
#pragma unroll
    for (int t = 0; t < NA_OT; ++t) o[t][0] = o[t][1] = o[t][2] = o[t][3] = 0.0f;
    float top0 = NA_NEG_INF, top1 = NA_NEG_INF, norm0 = 0.0f, norm1 = 0.0f;

    // A warp stages eight keys of a window, and then their values: sixteen
    // bytes of a row a lane, loaded behind the product before.
    NaRow<Q8> rows[8];
    int pr[8];
    auto load = [&](const void* __restrict__ cache) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            rows[i].none();
            if (pr[i] >= 0) rows[i].load(cache, pr[i], lane);
        }
    };
    auto load_keys = [&](int w) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int slot = w * NA_KEYS + warp * 8 + i;
            pr[i] = slot < count ? (listed ? list[slot] : slot) : -1;
        }
        load(kc);
    };
    auto store_keys = [&]() {
#pragma unroll
        for (int i = 0; i < 8; ++i)
            *(uint4*)(ks + (warp * 8 + i) * NA_KSTRIDE + 4 * lane) = rows[i].halves();
        if (lane < 8) {
            int p = pr[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) p = lane == i ? pr[i] : p;
            pos[warp * 8 + lane] = p;
        }
    };
    auto store_values = [&]() {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int slot = warp * 8 + i;
            // Eight dimensions a lane, a binary16 each to its dimension's
            // row, beside the other key of the pair.
            unsigned short* vh =
                (unsigned short*)(vs + ((slot >> 3) * 32 + ((slot >> 1) & 3) * 8) * NA_VSTRIDE +
                                  lane) + (slot & 1);
            const uint4 value = rows[i].halves();
            const unsigned v[4] = {value.x, value.y, value.z, value.w};
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                vh[(2 * d) * 2 * NA_VSTRIDE] = (unsigned short)v[d];
                vh[(2 * d + 1) * 2 * NA_VSTRIDE] = (unsigned short)(v[d] >> 16);
            }
        }
    };
    if (w0 < w1) {
        load_keys(w0);
        store_keys();
    }
    __syncthreads();
    for (int w = w0; w < w1; ++w) {
        const bool more = w + 1 < w1;
        load(vc);
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int i = 0; i < NA_DIM / 8; ++i)
            na_mma(s, ks[g * NA_KSTRIDE + 4 * i + tg], ks[(g + 8) * NA_KSTRIDE + 4 * i + tg], qb[i]);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= scale;
        const bool l0 = pos[g] >= 0, l8 = pos[g + 8] >= 0;
        const float c0 = na_softmax(s[0], s[2], l0, l8, top0, norm0);
        const float c1 = na_softmax(s[1], s[3], l0, l8, top1, norm1);
        // A lane holds two heads of keys g and g + 8; `P V` wants two keys
        // of head g, twice.
        unsigned short* ph = (unsigned short*)ps[warp];
        ph[(2 * tg) * 2 * NA_PSTRIDE + g] = muse_f2h(s[0]);
        ph[(2 * tg) * 2 * NA_PSTRIDE + g + 8] = muse_f2h(s[2]);
        ph[(2 * tg + 1) * 2 * NA_PSTRIDE + g] = muse_f2h(s[1]);
        ph[(2 * tg + 1) * 2 * NA_PSTRIDE + g + 8] = muse_f2h(s[3]);
        __syncwarp();
        const unsigned p0 = ps[warp][g * NA_PSTRIDE + tg];
        const unsigned p1 = ps[warp][g * NA_PSTRIDE + 4 + tg];
        __syncthreads();
        store_values();
        __syncthreads();
        if (more) load_keys(w + 1);
        const unsigned* v0 = vs + (tg * 8 + g) * NA_VSTRIDE;
        const unsigned* v1 = v0 + 32 * NA_VSTRIDE;
#pragma unroll
        for (int t = 0; t < NA_OT; ++t) {
            o[t][0] *= c0; o[t][1] *= c1; o[t][2] *= c0; o[t][3] *= c1;
            na_mma(o[t], v0[2 * t], v0[2 * t + 1], p0);
            na_mma(o[t], v1[2 * t], v1[2 * t + 1], p1);
        }
        __syncthreads();
        if (more) store_keys();
        __syncthreads();
    }
    const int h0 = warp * 8 + 2 * tg;
    if (dealt == 1) {
        const float i0 = 1.0f / norm0, i1 = 1.0f / norm1;
        float* a = out + ((long long)row * NA_HEADS + h0) * NA_DIM;
#pragma unroll
        for (int t = 0; t < NA_OT; ++t) {
            a[16 * t + g] = o[t][0] * i0;
            a[NA_DIM + 16 * t + g] = o[t][1] * i1;
            a[16 * t + g + 8] = o[t][2] * i0;
            a[NA_DIM + 16 * t + g + 8] = o[t][3] * i1;
        }
    } else {
        const int width = NA_DIM + 2;
        float* a = part + (((long long)row * splits + blockIdx.x) * NA_HEADS + h0) * width;
#pragma unroll
        for (int t = 0; t < NA_OT; ++t) {
            a[16 * t + g] = o[t][0];
            a[width + 16 * t + g] = o[t][1];
            a[16 * t + g + 8] = o[t][2];
            a[width + 16 * t + g + 8] = o[t][3];
        }
        if (g == 0) {
            a[NA_DIM] = top0;
            a[NA_DIM + 1] = norm0;
            a[width + NA_DIM] = top1;
            a[width + NA_DIM + 1] = norm1;
        }
    }
}

#define NA_ENTRY(name, q8)                                                                      \
    extern "C" __global__ void __launch_bounds__(64) name(                                     \
        const unsigned short* __restrict__ q, const void* __restrict__ kc,                     \
        const void* __restrict__ vc, const int* __restrict__ sel, float* __restrict__ out,     \
        float* __restrict__ part, int first, int budget, float scale) {                        \
        na_attn<q8>(q, NaPass{kc, vc, first}, sel, out, part, budget, scale);                  \
    }                                                                                          \
    extern "C" __global__ void __launch_bounds__(64) name##_each(                              \
        const unsigned short* __restrict__ q, const char* __restrict__ mem, NemoRows of,       \
        const int* __restrict__ sel, float* __restrict__ out, float* __restrict__ part,        \
        int budget, float scale) {                                                             \
        na_attn<q8>(q, NaEach{mem, of}, sel, out, part, budget, scale);                        \
    }
NA_ENTRY(nemo_attn, false)
NA_ENTRY(nemo_attn_q8, true)

// The splits of each row and head put together, in split order: a thread a
// dimension. grid: (NA_HEADS, rows).
__device__ __forceinline__ void na_combine(const float* __restrict__ part,
                                           float* __restrict__ out, int splits) {
    const long long row = blockIdx.y;
    const int head = blockIdx.x, width = NA_DIM + 2;
    const float* p = part + (row * splits * NA_HEADS + head) * width;
    const long long step = (long long)NA_HEADS * width;
    float top = NA_NEG_INF;
    for (int s = 0; s < splits; ++s) top = fmaxf(top, p[s * step + NA_DIM]);
    float sum = 0.0f, norm = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float m = p[s * step + NA_DIM];
        if (m == NA_NEG_INF) continue;
        const float c = expf(m - top);
        sum += c * p[s * step + threadIdx.x];
        norm += c * p[s * step + NA_DIM + 1];
    }
    out[(row * NA_HEADS + head) * NA_DIM + threadIdx.x] = sum / norm;
}
extern "C" __global__ void __launch_bounds__(NA_DIM) nemo_attn_combine(
    const float* __restrict__ part, float* __restrict__ out, int splits) {
    na_combine(part, out, splits);
}
// Of a narrow pass, the rows that more than one block read.
extern "C" __global__ void __launch_bounds__(NA_DIM) nemo_attn_combine_each(
    const float* __restrict__ part, float* __restrict__ out, int splits, NemoRows of, int budget) {
    const NaEach rows = {0, of};
    const int count = min(rows.seen_by(blockIdx.y), budget);
    if (rows.dealt(count, splits) > 1) na_combine(part, out, splits);
}
