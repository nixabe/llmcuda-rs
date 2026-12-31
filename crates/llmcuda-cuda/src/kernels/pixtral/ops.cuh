// The `pixtral` vision tower's own kernels. CPU references:
// `llmcuda_kernels::quant::dequantize_row_q8_0`,
// `llmcuda_kernels::pixtral_vision::rope_rows` and
// `llmcuda_kernels::norm::swiglu`.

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
