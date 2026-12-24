// Attention of many query heads over one key and value head, each query row
// over positions of its own: `sel[row]`, `budget` ascending positions, or
// every one up to its own while there are no more than `budget`. CPU
// reference: `llmcuda_kernels::nemochonk::forward`.
//
// A block is one row, its two warps eight heads each, and it reads sixteen
// keys a window. The fragments are `qwen4_rows.cuh`'s, which has them drawn
// out: `S[key][head] = K[key] . Q[head]` with the keys as the sixteen rows
// of `mma.m16n8k8`, and `O[dim][head] = V^T P^T`. The two warps stage a
// window's keys and values in shared memory together, the next window's
// loads going to registers while this one is worked.
//
// With `splits` above one a row's windows are dealt to that many blocks,
// whose sums `nemo_attn_combine` puts together: a decode step's one row
// would leave the card idle otherwise.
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

// `q` `[rows][NA_HEADS][NA_DIM]` and the caches `[position][NA_DIM]`,
// binary16. Row `r` is at position `first + r`. `out` `[rows][NA_HEADS]
// [NA_DIM]`, or with splits `part` `[rows][splits][NA_HEADS][NA_DIM + 2]`:
// a head's sums, its maximum and its normalizer. grid: (splits, rows).
extern "C" __global__ void __launch_bounds__(64) nemo_attn(
    const unsigned short* __restrict__ q, const unsigned short* __restrict__ kc,
    const unsigned short* __restrict__ vc, const int* __restrict__ sel, float* __restrict__ out,
    float* __restrict__ part, int first, int budget, float scale) {
    __shared__ __align__(16) unsigned ks[NA_KEYS * NA_KSTRIDE];
    __shared__ __align__(16) unsigned vs[NA_VROWS * NA_VSTRIDE];
    __shared__ int pos[NA_KEYS];
    __shared__ unsigned ps[2][8 * NA_PSTRIDE];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, tg = lane & 3;
    const int row = blockIdx.y, splits = gridDim.x;
    const int visible = first + row + 1;
    const bool listed = visible > budget;
    const int count = listed ? budget : visible;
    const int* list = sel + (long long)row * budget;
    const int windows = (count + NA_KEYS - 1) / NA_KEYS;
    const int per = (windows + splits - 1) / splits;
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

    // A warp stages eight keys of a window: sixteen bytes of a key and of
    // its value a lane.
    uint4 kr[8], vr[8];
    int pr[8];
    auto load = [&](int w) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int slot = w * NA_KEYS + warp * 8 + i;
            pr[i] = slot < count ? (listed ? list[slot] : slot) : -1;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kr[i] = vr[i] = make_uint4(0u, 0u, 0u, 0u);
            if (pr[i] >= 0) {
                kr[i] = ((const uint4*)(kc + (long long)pr[i] * NA_DIM))[lane];
                vr[i] = ((const uint4*)(vc + (long long)pr[i] * NA_DIM))[lane];
            }
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int slot = warp * 8 + i;
            *(uint4*)(ks + slot * NA_KSTRIDE + 4 * lane) = kr[i];
            // Eight dimensions a lane, a binary16 each to its dimension's
            // row, beside the other key of the pair.
            unsigned short* vh =
                (unsigned short*)(vs + ((slot >> 3) * 32 + ((slot >> 1) & 3) * 8) * NA_VSTRIDE +
                                  lane) + (slot & 1);
            const unsigned v[4] = {vr[i].x, vr[i].y, vr[i].z, vr[i].w};
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                vh[(2 * d) * 2 * NA_VSTRIDE] = (unsigned short)v[d];
                vh[(2 * d + 1) * 2 * NA_VSTRIDE] = (unsigned short)(v[d] >> 16);
            }
        }
        if (lane < 8) {
            int p = pr[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) p = lane == i ? pr[i] : p;
            pos[warp * 8 + lane] = p;
        }
    };
    if (w0 < w1) {
        load(w0);
        store();
    }
    __syncthreads();
    for (int w = w0; w < w1; ++w) {
        const bool more = w + 1 < w1;
        if (more) load(w + 1);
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
        __syncwarp();
        const unsigned* v0 = vs + (tg * 8 + g) * NA_VSTRIDE;
        const unsigned* v1 = v0 + 32 * NA_VSTRIDE;
#pragma unroll
        for (int t = 0; t < NA_OT; ++t) {
            o[t][0] *= c0; o[t][1] *= c1; o[t][2] *= c0; o[t][3] *= c1;
            na_mma(o[t], v0[2 * t], v0[2 * t + 1], p0);
            na_mma(o[t], v1[2 * t], v1[2 * t + 1], p1);
        }
        __syncthreads();
        if (more) store();
        __syncthreads();
    }
    const int h0 = warp * 8 + 2 * tg;
    if (splits == 1) {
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

// The splits of each row and head put together, in split order: a thread a
// dimension. grid: (NA_HEADS, rows).
extern "C" __global__ void __launch_bounds__(NA_DIM) nemo_attn_combine(
    const float* __restrict__ part, float* __restrict__ out, int splits) {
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
