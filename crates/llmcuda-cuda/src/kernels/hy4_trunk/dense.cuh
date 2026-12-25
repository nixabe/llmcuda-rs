// out[t][n] = sum_k w[n][k] * x[t][k] over a split Q8_0 matrix (int8 rows,
// binary16 scales a block of 32), for the passes a tensor-core GEMM is too
// wide for: one to eight rows of activations.
//
// The step is `gdn_proj_split_rows`'s (llmcuda-engine's gdn/split.cuh), whose
// header has why it looks as it does: sixteen quants a lane, `RT` adjacent
// rows a warp fed from the same activation registers, and the next step's
// weights prefetched into registers. The chain of additions for one output
// depends on neither `TT` nor `RT`, so a row is the same bits whatever pass
// it runs in.
//
// A warp goes on to further rows when it is through with its own, and has
// their first weights on the way by then. Rows here are as short as two
// steps, and a warp that ended with them would spend most of its time
// starting.
//
// What is this model's is that the rows are several matrices', which read
// the same activations: `H4Stack` has a run of rows for each, with its own
// weights and its own output. One launch does all of an attention block's
// inputs, where each alone would be a wave or less.

struct H4Stack {
    const signed char* wq[4];
    const unsigned short* ws[4];
    float* out[4];
    // First row past run `i`; runs are multiples of eight rows.
    int end[4];
    // Elements between two positions' rows in run `i`'s output.
    int stride[4];
};

// Where a warp is: some adjacent rows of one matrix.
struct H4Rows {
    const signed char* wq;
    const unsigned short* ws;
    float* out;
    int stride;

    // Each run is named by a constant: indexed by a variable, `of` would be
    // a copy of every parameter in each thread's local memory, which cost a
    // launch 5 us.
    __device__ __forceinline__ void at(const H4Stack& of, int first, int k_dim) {
        wq = of.wq[0];
        ws = of.ws[0];
        out = of.out[0];
        stride = of.stride[0];
        int n0 = first;
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (first < of.end[i - 1]) continue;
            wq = of.wq[i];
            ws = of.ws[i];
            out = of.out[i];
            stride = of.stride[i];
            n0 = first - of.end[i - 1];
        }
        wq += (long long)n0 * k_dim;
        ws += (long long)n0 * (k_dim >> 5);
        out += n0;
    }

    template <int RT>
    __device__ __forceinline__ void read(int e, int k_dim, uint4 (&w)[RT], float (&d)[RT]) const {
        #pragma unroll
        for (int r = 0; r < RT; ++r) {
            w[r] = *(const uint4*)(wq + e + r * k_dim);
            d[r] = h4_widen(ws[(e >> 5) + r * (k_dim >> 5)]);
        }
    }
};

// The activations of a pass, where the launch before left them.
struct H4Rows32 {
    const float* x;
    int k_dim;
    __device__ __forceinline__ void stage() const {}
    __device__ __forceinline__ float4 at(int t, int e) const {
        return *(const float4*)(x + (long long)t * k_dim + e);
    }
};

template <int TT, int RT, class X>
__device__ __forceinline__ void h4_gemv_body(
    const H4Stack& of, const X& x, int k_dim, int n_rows, int n_tokens) {
    const int warps = gridDim.x * (blockDim.x >> 5) * RT;
    int first = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RT;
    int t0 = blockIdx.y * TT;
    if (first >= n_rows || t0 >= n_tokens) return;
    int lane = threadIdx.x & 31;
    int off = 16 * lane;
    H4Rows at;
    at.at(of, first, k_dim);
    float acc[RT][TT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int i = 0; i < TT; ++i) acc[r][i] = 0.0f;
    }
    uint4 cur[RT];
    float dcur[RT];
    at.read<RT>(off, k_dim, cur, dcur);
    // Behind the first weights: they are on their way meanwhile.
    x.stage();
    int c = 0;
    while (true) {
        // What follows this step, in these rows or in the warp's next: its
        // weights are on their way while this step's are multiplied.
        H4Rows next = at;
        int cn = c + 512;
        if (cn == k_dim) {
            cn = 0;
            first += warps;
            if (first < n_rows) next.at(of, first, k_dim);
        }
        const bool more = first < n_rows;
        uint4 nxt[RT];
        float dnxt[RT];
        if (more) next.read<RT>(cn + off, k_dim, nxt, dnxt);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int e0 = c + off + 4 * u;
            float4 xv[TT];
            #pragma unroll
            for (int i = 0; i < TT; ++i) {
                xv[i] = (t0 + i < n_tokens) ? x.at(t0 + i, e0)
                                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                unsigned int q = ((const unsigned int*)&cur[r])[u];
                float d = dcur[r];
                float w0 = (float)(signed char)(unsigned char)(q) * d;
                float w1 = (float)(signed char)(unsigned char)(q >> 8) * d;
                float w2 = (float)(signed char)(unsigned char)(q >> 16) * d;
                float w3 = (float)(signed char)(unsigned char)(q >> 24) * d;
                #pragma unroll
                for (int i = 0; i < TT; ++i) {
                    acc[r][i] += w0 * xv[i].x;
                    acc[r][i] += w1 * xv[i].y;
                    acc[r][i] += w2 * xv[i].z;
                    acc[r][i] += w3 * xv[i].w;
                }
            }
        }
        if (cn == 0) {
            #pragma unroll
            for (int r = 0; r < RT; ++r) {
                #pragma unroll
                for (int i = 0; i < TT; ++i) {
                    float sum = h4_warp_sum(acc[r][i]);
                    if (lane == 0 && t0 + i < n_tokens) {
                        at.out[(long long)(t0 + i) * at.stride + r] = sum;
                    }
                    acc[r][i] = 0.0f;
                }
            }
        }
        if (!more) return;
        #pragma unroll
        for (int r = 0; r < RT; ++r) { cur[r] = nxt[r]; dcur[r] = dnxt[r]; }
        at = next;
        c = cn;
    }
}

// What every form of the product is launched with.
#define H4_GEMV_ARGS                                                                           \
    const signed char* q0, const signed char* q1, const signed char* q2, const signed char* q3, \
    const unsigned short* d0, const unsigned short* d1, const unsigned short* d2,              \
    const unsigned short* d3, float* o0, float* o1, float* o2, float* o3,                      \
    int e0, int e1, int e2, int e3, int s0, int s1, int s2, int s3,                            \
    int k_dim, int n_rows, int n_tokens
#define H4_GEMV_STACK                                                                          \
    { { q0, q1, q2, q3 }, { d0, d1, d2, d3 }, { o0, o1, o2, o3 }, { e0, e1, e2, e3 },          \
      { s0, s1, s2, s3 } }

#define H4_GEMV(NAME, TT, RT)                                                                  \
extern "C" __global__ void NAME(const float* __restrict__ x, H4_GEMV_ARGS) {                   \
    const H4Stack of = H4_GEMV_STACK;                                                          \
    const H4Rows32 rows = { x, k_dim };                                                        \
    h4_gemv_body<TT, RT>(of, rows, k_dim, n_rows, n_tokens);                                   \
}
H4_GEMV(h4_gemv_t1, 1, 8)
H4_GEMV(h4_gemv_t2, 2, 8)
H4_GEMV(h4_gemv_t3, 3, 8)
H4_GEMV(h4_gemv_t4, 4, 8)
H4_GEMV(h4_gemv_t5, 5, 8)
H4_GEMV(h4_gemv_t6, 6, 8)

// The same product over a matrix of floats: the router's and the indexer's
// head weights. `H4Floats` reads sixteen bytes a row and a lane, and says how
// many columns those are.
struct H4Full {
    typedef float word;
    static const int columns = 4;
    __device__ __forceinline__ static float at(const uint4& w, int i) {
        return __uint_as_float(((const unsigned int*)&w)[i]);
    }
};
// bf16: the upper half of a float.
struct H4Brain {
    typedef unsigned short word;
    static const int columns = 8;
    __device__ __forceinline__ static float at(const uint4& w, int i) {
        unsigned int pair = ((const unsigned int*)&w)[i >> 1];
        return __uint_as_float(i & 1 ? pair & 0xffff0000u : pair << 16);
    }
};

template <class F, int TT, int RT>
__device__ __forceinline__ void h4_gemv_float_body(
    const typename F::word* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ out, int k_dim, int n_rows, int n_tokens) {
    // The weights of a step are asked for a step ahead.
    const int step = 32 * F::columns;
    const int n0 = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * RT;
    const int t0 = blockIdx.y * TT;
    if (n0 >= n_rows || t0 >= n_tokens) return;
    const int lane = threadIdx.x & 31;
    const typename F::word* from = w + (long long)n0 * k_dim + lane * F::columns;
    float acc[RT][TT];
    uint4 cur[RT];
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        cur[r] = *(const uint4*)(from + (long long)r * k_dim);
        #pragma unroll
        for (int i = 0; i < TT; ++i) acc[r][i] = 0.0f;
    }
    for (int c = 0; c < k_dim; c += step) {
        uint4 nxt[RT];
        if (c + step < k_dim) {
            #pragma unroll
            for (int r = 0; r < RT; ++r)
                nxt[r] = *(const uint4*)(from + (long long)r * k_dim + c + step);
        }
        #pragma unroll
        for (int i = 0; i < TT; ++i) {
            if (t0 + i >= n_tokens) break;
            #pragma unroll
            for (int u = 0; u < F::columns; u += 4) {
                float4 xv = *(const float4*)(x + (long long)(t0 + i) * k_dim + c
                                             + lane * F::columns + u);
                #pragma unroll
                for (int r = 0; r < RT; ++r) {
                    acc[r][i] += F::at(cur[r], u) * xv.x;
                    acc[r][i] += F::at(cur[r], u + 1) * xv.y;
                    acc[r][i] += F::at(cur[r], u + 2) * xv.z;
                    acc[r][i] += F::at(cur[r], u + 3) * xv.w;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RT; ++r) cur[r] = nxt[r];
    }
    #pragma unroll
    for (int r = 0; r < RT; ++r) {
        #pragma unroll
        for (int i = 0; i < TT; ++i) {
            float sum = h4_warp_sum(acc[r][i]);
            if (lane == 0 && t0 + i < n_tokens)
                out[(long long)(t0 + i) * n_rows + n0 + r] = sum;
        }
    }
}

#define H4_GEMV_FLOAT(NAME, F, TT, RT)                                                         \
extern "C" __global__ void NAME(const F::word* __restrict__ w, const float* __restrict__ x,    \
    float* __restrict__ out, int k_dim, int n_rows, int n_tokens) {                            \
    h4_gemv_float_body<F, TT, RT>(w, x, out, k_dim, n_rows, n_tokens);                         \
}
H4_GEMV_FLOAT(h4_gemv_f32_t1, H4Full, 1, 4)
H4_GEMV_FLOAT(h4_gemv_f32_t2, H4Full, 2, 4)
H4_GEMV_FLOAT(h4_gemv_f32_t4, H4Full, 4, 4)
H4_GEMV_FLOAT(h4_gemv_f32_t8, H4Full, 8, 4)
H4_GEMV_FLOAT(h4_gemv_bf16_t1, H4Brain, 1, 4)
H4_GEMV_FLOAT(h4_gemv_bf16_t2, H4Brain, 2, 4)
H4_GEMV_FLOAT(h4_gemv_bf16_t4, H4Brain, 4, 4)
H4_GEMV_FLOAT(h4_gemv_bf16_t8, H4Brain, 8, 4)

// Rows of raw Q8_0 blocks (34 bytes a 32: a binary16 scale, 32 quants) as
// fp32, each written to all of `copies` streams: the embedding.
extern "C" __global__ void h4_embed(const unsigned char* __restrict__ rows, float* __restrict__ out,
                                    int n, int copies) {
    int t = blockIdx.x;
    const unsigned char* row = rows + (long long)t * (n / 32 * 34);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const unsigned char* b = row + j / 32 * 34;
        float d = h4_widen((unsigned short)(b[0] | (b[1] << 8)));
        float v = (float)(signed char)b[2 + (j & 31)] * d;
        for (int s = 0; s < copies; ++s) out[((long long)t * copies + s) * n + j] = v;
    }
}

// Rows of a matrix as binary16, `code * scale` rounded once, which is what
// the tensor-core GEMM (`hgemm`) stages a tile of them as: sixteen codes a
// thread, a warp sixteen blocks of 32.
extern "C" __global__ void h4_dense_half(
    const signed char* __restrict__ q, const unsigned short* __restrict__ d,
    unsigned short* __restrict__ out, long long words) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const uint4 codes = ((const uint4*)q)[i];
    const float scale = h4_widen(d[i >> 1]);
    uint4 to[2];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned int four = ((const unsigned int*)&codes)[j >> 1] >> (j & 1 ? 16 : 0);
        const unsigned int low = h4_narrow((float)(signed char)four * scale);
        const unsigned int high = h4_narrow((float)(signed char)(four >> 8) * scale);
        ((unsigned int*)to)[j] = low | high << 16;
    }
    ((uint4*)out)[2 * i] = to[0];
    ((uint4*)out)[2 * i + 1] = to[1];
}

// fp32 to binary16.
extern "C" __global__ void h4_to_half(const float* __restrict__ x, unsigned short* __restrict__ out,
                                      long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long)gridDim.x * blockDim.x) {
        out[i] = h4_narrow(x[i]);
    }
}

// y = x / rms(x) * weight, a block a row: the query residual's norm.
extern "C" __global__ void h4_norm(const float* __restrict__ x, const float* __restrict__ weight,
                                   float* __restrict__ out32, unsigned short* __restrict__ out16,
                                   int n, float eps) {
    __shared__ float sh[8];
    const long long row = (long long)blockIdx.x * n;
    float sq[1] = { 0.0f };
    for (int j = threadIdx.x; j < n; j += blockDim.x) sq[0] += x[row + j] * x[row + j];
    h4_block_sum<8, 1>(sq, sh);
    float unit = 1.0f / sqrtf(sq[0] / n + eps);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float y = x[row + j] * unit * weight[j];
        if (out32) out32[row + j] = y;
        if (out16) out16[row + j] = h4_narrow(y);
    }
}

