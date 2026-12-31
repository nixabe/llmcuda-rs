// The `pixtral` vision tower's own kernels. CPU references:
// `llmcuda_kernels::quant::dequantize_row_q8_0`,
// `llmcuda_kernels::pixtral_vision::rope_rows` and
// `llmcuda_kernels::norm::{swiglu, rms_norm}`.

// A Q8_0 matrix as the file stores it, blocks of 34 bytes (a binary16 scale,
// then 32 codes), as binary16: each product rounded once. A warp a block.
extern "C" __global__ void pixtral_q8_half(const unsigned char* __restrict__ w,
                                           unsigned short* __restrict__ out, long long blocks) {
    const long long b = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (b >= blocks) return;
    const int lane = threadIdx.x & 31;
    const unsigned char* block = w + b * 34;
    const float d = muse_h2f(*(const unsigned short*)block);
    out[b * 32 + lane] = muse_f2h((float)(signed char)block[2 + lane] * d);
}

// The rotary of queries and keys in place: rows `[3 * hidden]` of queries,
// keys and values, heads of 128, in cell order (the four patches of a cell
// together, cells and a cell's patches raster) over a grid `grid_w` patches
// wide. A head's pairs of its first half turn by the patch's row, those of
// its second by the column: pair `i` of half `s` at theta^(-(4 i + 2 s) /
// 128). A block a row.
extern "C" __global__ void __launch_bounds__(256) pixtral_rope(
    unsigned short* __restrict__ qkv, int hidden, int grid_w, float theta) {
    __shared__ float cs[64], sn[64];
    const int row = blockIdx.x, cell = row >> 2, across = grid_w >> 1;
    if (threadIdx.x < 64) {
        const int half = threadIdx.x >> 5, i = threadIdx.x & 31;
        const int y = 2 * (cell / across) + ((row >> 1) & 1);
        const int x = 2 * (cell % across) + (row & 1);
        const double step = -(double)(4 * i + 2 * half) / 128.0;
        double s, c;
        sincos((double)(half ? x : y) * pow((double)theta, step), &s, &c);
        cs[threadIdx.x] = (float)c;
        sn[threadIdx.x] = (float)s;
    }
    __syncthreads();
    // Two values a pair, and as many of keys as of queries.
    unsigned* pairs = (unsigned*)(qkv + (long long)row * 3 * hidden);
    for (int p = threadIdx.x; p < hidden; p += blockDim.x) {
        const unsigned v = pairs[p];
        const float a = muse_h2f((unsigned short)v), b = muse_h2f((unsigned short)(v >> 16));
        const float c = cs[p & 63], s = sn[p & 63];
        pairs[p] = (unsigned)muse_f2h(a * c - b * s) | ((unsigned)muse_f2h(a * s + b * c) << 16);
    }
}

// `silu(gu[:, :n]) * gu[:, n:] * scale` a row, `gu` `[rows][2 n]`, both in
// binary16, `n` even. The last blocks' products pass what binary16 holds.
// A thread takes a pair of columns, of `PX_SWIGLU_ROWS` rows.
// grid: (ceil(n / 512), ceil(rows / PX_SWIGLU_ROWS)).
#define PX_SWIGLU_ROWS 16
__device__ __forceinline__ float px_swish(float g, float u) { return g / (1.0f + expf(-g)) * u; }

extern "C" __global__ void pixtral_swiglu(const unsigned* __restrict__ gu,
                                          unsigned* __restrict__ out, int rows, int n,
                                          float scale) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x, pairs = n >> 1;
    if (pair >= pairs) return;
    const int first = blockIdx.y * PX_SWIGLU_ROWS, end = min(first + PX_SWIGLU_ROWS, rows);
    for (int r = first; r < end; ++r) {
        const unsigned g = gu[(long long)r * n + pair], u = gu[(long long)r * n + pairs + pair];
        const float lo = px_swish(muse_h2f((unsigned short)g), muse_h2f((unsigned short)u));
        const float hi = px_swish(muse_h2f((unsigned short)(g >> 16)),
                                  muse_h2f((unsigned short)(u >> 16)));
        out[(long long)r * pairs + pair] =
            (unsigned)muse_f2h(lo * scale) | ((unsigned)muse_f2h(hi * scale) << 16);
    }
}

// `x += y * unit` where `y` is not null, then the row's RMS norm
// `x * w / sqrt(mean(x^2) + eps)`, as binary16 (`out16`) and/or fp32
// (`out32`), either of which may be null. `n` is a multiple of four, at most
// 2,048. A block a row.
#define PX_NORM_THREADS 256
#define PX_NORM_EACH 2
extern "C" __global__ void __launch_bounds__(PX_NORM_THREADS) pixtral_norm(
    float4* __restrict__ x, const float4* __restrict__ y, float unit,
    const float4* __restrict__ w, unsigned* __restrict__ out16, float4* __restrict__ out32, int n,
    float eps) {
    __shared__ float sums[PX_NORM_THREADS / 32];
    const int fours = n >> 2;
    const long long row = (long long)blockIdx.x * fours;
    float4 v[PX_NORM_EACH], add[PX_NORM_EACH];
#pragma unroll
    for (int i = 0; i < PX_NORM_EACH; ++i) {
        const int e = threadIdx.x + i * PX_NORM_THREADS;
        v[i] = add[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (e < fours) {
            v[i] = x[row + e];
            if (y) add[i] = y[row + e];
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < PX_NORM_EACH; ++i) {
        const int e = threadIdx.x + i * PX_NORM_THREADS;
        if (y) {
            v[i].x = fmaf(add[i].x, unit, v[i].x);
            v[i].y = fmaf(add[i].y, unit, v[i].y);
            v[i].z = fmaf(add[i].z, unit, v[i].z);
            v[i].w = fmaf(add[i].w, unit, v[i].w);
            if (e < fours) x[row + e] = v[i];
        }
        sum += (v[i].x * v[i].x + v[i].y * v[i].y) + (v[i].z * v[i].z + v[i].w * v[i].w);
    }
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, step);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = sum;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < PX_NORM_THREADS / 32; ++i) total += sums[i];
    const float scale = rsqrtf(total / (float)n + eps);
#pragma unroll
    for (int i = 0; i < PX_NORM_EACH; ++i) {
        const int e = threadIdx.x + i * PX_NORM_THREADS;
        if (e >= fours) continue;
        const float4 g = w[e];
        const float a = v[i].x * scale * g.x, b = v[i].y * scale * g.y;
        const float c = v[i].z * scale * g.z, d = v[i].w * scale * g.w;
        if (out16) {
            const unsigned lo = (unsigned)muse_f2h(a) | ((unsigned)muse_f2h(b) << 16);
            const unsigned hi = (unsigned)muse_f2h(c) | ((unsigned)muse_f2h(d) << 16);
            ((uint2*)out16)[row + e] = make_uint2(lo, hi);
        }
        if (out32) out32[row + e] = make_float4(a, b, c, d);
    }
}
