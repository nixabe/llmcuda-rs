// Between two blocks of a layer, in a pass of a few positions: what `h4_turn`
// does, over many blocks a position.
//
// A turn reads 432 KiB a position, most of it the gate's, and one processor
// takes some 20 us over that however few positions there are. Spread, no
// block sees the whole of a sum, and the turn has three, each of which needs
// the one before: the output's norm, the gate's products with the streams
// that output was added to, and the norm of what the gate lets through. All
// three follow from sums over the streams as they were. With `x` the streams,
// `p` the output times its norm's weight, `u` one over its root mean square
// and `w` the writing weights, the streams become `x + u w p`, so
//
//   mix . (x + u w p)        = mix . x + u (mix . w p)
//   |sum_s g_s (x_s + u w_s p)|^2
//       = sum_st g_s g_t (x_s . x_t + 2 u w_s (x_t . p) + u^2 w_s w_t p . p)
//
// A block takes those sums over its channels and leaves a row of them for the
// others, adds everybody's rows up, in one fixed order, and writes: it has
// the streams in its registers still. A row is there once its words carry the
// launch's number, which is how long a block waits. So every block has to be
// on the card at once: SPREAD_ROWS rows of 24 blocks of 128 threads are a few
// a processor.

#define H4_PART 128  // channels, and threads, a block
#define H4_PART_WARPS (H4_PART / 32)
// Rows of a position's sums a warp adds up: of up to 4,096 channels.
#define H4_PART_ROWS (4096 / H4_PART / H4_PART_WARPS)
// Sums a block: `mix . x` by gate, `mix . w p` by gate, `x_s . x_t` for
// s <= t, `x_s . p`, `p . p`, and the output with itself.
#define H4_SUM_X 0
#define H4_SUM_P 8
#define H4_SUM_XX 16
#define H4_SUM_XP 26
#define H4_SUM_PP 30
#define H4_SUM_OO 31

// Lane `i` returns the warp's sum of `v[i]`: each step halves the values a
// lane still has.
__device__ __forceinline__ float h4_warp_sums(float (&v)[32]) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int half = 16; half > 0; half >>= 1) {
        const bool upper = lane & half;
        #pragma unroll
        for (int i = 0; i < half; ++i) {
            float keep = upper ? v[i + half] : v[i], give = upper ? v[i] : v[i + half];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, give, half);
        }
    }
    return v[0];
}

// Where a turn has the output from: `o`, or the sum of every card's
// `o`, which it does on the way (`joint.cuh`) and leaves there.
struct H4Whole {
    typedef const float* output;
    __device__ __forceinline__ void send(float) const {}
    __device__ __forceinline__ bool take(float mine, float* whole) const { *whole = mine; return true; }
    __device__ __forceinline__ void done() const {}
    __device__ __forceinline__ void keep(output, long long, float) const {}
};
#ifdef H4_JOINT
struct H4Joint {
    typedef float* output;
    JointSum sum;
    __device__ __forceinline__ void send(float mine) const { sum.send(mine); }
    __device__ __forceinline__ bool take(float mine, float* whole) const { return sum.take(mine, whole); }
    __device__ __forceinline__ void done() const { sum.done(); }
    __device__ __forceinline__ void keep(output o, long long at, float whole) const { o[at] = whole; }
};
#endif

template <class FROM>
__device__ __forceinline__ void h4_turn_spread_body(
    const FROM& from, float* __restrict__ streams, typename FROM::output o,
    const float* __restrict__ o_norm, const float* __restrict__ w_in,
    const float* __restrict__ mix, const float* __restrict__ base,
    const float* __restrict__ scale, const float* __restrict__ norm, float* __restrict__ out32,
    unsigned short* __restrict__ out16, float* __restrict__ w_out,
    volatile unsigned long long* sums, unsigned int number, int n, int gates, float eps,
    float gate_eps, float magnitude) {
    __shared__ float sh[(H4_PART_WARPS + 1) * 32];
    const int t = blockIdx.y, c = blockIdx.x * H4_PART + threadIdx.x;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bool in = c < n;
    const long long at_o = (long long)t * n + c;
    const float mine = in && o ? o[at_o] : 0.0f;
    from.send(mine);
    // All that is read is on its way before anything is waited for.
    float x[H4_STREAMS], w0[H4_STREAMS], v[32], m[2 * H4_STREAMS][H4_STREAMS];
    #pragma unroll
    for (int s = 0; s < H4_STREAMS; ++s) {
        x[s] = in ? streams[((long long)t * H4_STREAMS + s) * n + c] : 0.0f;
        w0[s] = o ? w_in[t * H4_STREAMS + s] : 0.0f;
    }
    const float weight = in && o ? o_norm[c] : 0.0f, weight_in = in && norm ? norm[c] : 0.0f;
    #pragma unroll
    for (int g = 0; g < 2 * H4_STREAMS; ++g) {
        #pragma unroll
        for (int s = 0; s < H4_STREAMS; ++s)
            m[g][s] = in && g < gates ? mix[((long long)g * H4_STREAMS + s) * n + c] : 0.0f;
    }
    float bases[2 * H4_STREAMS], scales[2];
    #pragma unroll
    for (int g = 0; g < 2 * H4_STREAMS; ++g) bases[g] = g < gates ? base[g] : 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) scales[i] = i * H4_STREAMS < gates ? scale[i] : 0.0f;
    float raw;
    // Without the others' parts the pass has failed, and the card's other
    // blocks wait for this one all the same.
    if (!from.take(mine, &raw)) raw = mine;
    if (in && o) from.keep(o, at_o, raw);
    const float p = raw * weight;
    #pragma unroll
    for (int g = 0; g < 2 * H4_STREAMS; ++g) {
        float with_x = 0.0f, with_w = 0.0f;
        #pragma unroll
        for (int s = 0; s < H4_STREAMS; ++s) {
            with_x += m[g][s] * x[s];
            with_w += m[g][s] * w0[s];
        }
        v[H4_SUM_X + g] = with_x;
        v[H4_SUM_P + g] = with_w * p;
    }
    int at = H4_SUM_XX;
    #pragma unroll
    for (int a = 0; a < H4_STREAMS; ++a) {
        #pragma unroll
        for (int b = a; b < H4_STREAMS; ++b) v[at++] = x[a] * x[b];
        v[H4_SUM_XP + a] = x[a] * p;
    }
    v[H4_SUM_PP] = p * p;
    v[H4_SUM_OO] = raw * raw;
    sh[warp * 32 + lane] = h4_warp_sums(v);
    __syncthreads();
    from.done();
    const int blocks = gridDim.x, mine_at = t * blocks + blockIdx.x;
    if (warp == 0) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < H4_PART_WARPS; ++i) sum += sh[i * 32 + lane];
        sums[(long long)mine_at * 32 + lane] =
            (unsigned long long)number << 32 | __float_as_uint(sum);
    }

    // A warp takes every fourth block's row, and asks for all of them before
    // it looks at one.
    unsigned long long word[H4_PART_ROWS];
    bool here;
    do {
        #pragma unroll
        for (int i = 0; i < H4_PART_ROWS; ++i) {
            const int row = warp + i * H4_PART_WARPS;
            word[i] = row < blocks ? sums[(long long)(t * blocks + row) * 32 + lane]
                                   : (unsigned long long)number << 32;
        }
        here = true;
        #pragma unroll
        for (int i = 0; i < H4_PART_ROWS; ++i) here = here && (unsigned int)(word[i] >> 32) == number;
    } while (!here);
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < H4_PART_ROWS; ++i) sum += __uint_as_float((unsigned int)word[i]);
    __syncthreads();
    sh[(warp + 1) * 32 + lane] = sum;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int i = 2; i <= H4_PART_WARPS; ++i) sum += sh[i * 32 + lane];
        sh[lane] = sum;
    }
    __syncthreads();

    float w[H4_STREAMS], xp[H4_STREAMS], xx[H4_STREAMS][H4_STREAMS];
    const float u = o ? 1.0f / sqrtf(sh[H4_SUM_OO] / n + eps) : 0.0f;
    const float pp = sh[H4_SUM_PP];
    at = H4_SUM_XX;
    #pragma unroll
    for (int a = 0; a < H4_STREAMS; ++a) {
        // The weight of `p` in stream `a`.
        w[a] = o ? u * w0[a] : 0.0f;
        xp[a] = sh[H4_SUM_XP + a];
        #pragma unroll
        for (int b = a; b < H4_STREAMS; ++b) xx[a][b] = xx[b][a] = sh[at++];
    }
    // The streams' products with each other once the output is in them.
    float all = 0.0f;
    #pragma unroll
    for (int a = 0; a < H4_STREAMS; ++a) {
        #pragma unroll
        for (int b = a; b < H4_STREAMS; ++b) {
            float to = xx[a][b] + (w[a] * xp[b] + w[b] * xp[a]) + w[a] * w[b] * pp;
            xx[a][b] = xx[b][a] = to;
        }
        all += xx[a][a];
    }
    const float unit = 1.0f / sqrtf(all / (H4_STREAMS * n) + eps);
    float g[H4_STREAMS];
    #pragma unroll
    for (int s = 0; s < H4_STREAMS; ++s) {
        float dot = sh[H4_SUM_X + s] + u * sh[H4_SUM_P + s];
        g[s] = h4_sigmoid(dot * unit * scales[0] + bases[s]) + gate_eps;
    }
    if (gates > H4_STREAMS && blockIdx.x == 0 && threadIdx.x < H4_STREAMS) {
        const int s = threadIdx.x, i = H4_STREAMS + s;
        float dot = sh[H4_SUM_X + i] + u * sh[H4_SUM_P + i];
        float o_gate = h4_sigmoid(dot * unit * scales[1] + bases[i]);
        w_out[t * H4_STREAMS + s] = o_gate * magnitude + gate_eps;
    }
    float square = 0.0f;
    #pragma unroll
    for (int a = 0; a < H4_STREAMS; ++a) {
        square += g[a] * g[a] * xx[a][a];
        #pragma unroll
        for (int b = a + 1; b < H4_STREAMS; ++b) square += 2.0f * g[a] * g[b] * xx[a][b];
    }
    const float inv = 1.0f / sqrtf(fmaxf(square, 0.0f) / n + eps);

    if (!in) return;
    float y = 0.0f;
    #pragma unroll
    for (int s = 0; s < H4_STREAMS; ++s) {
        float to = x[s];
        if (o) { to += p * w[s]; streams[((long long)t * H4_STREAMS + s) * n + c] = to; }
        y += to * g[s];
    }
    y *= inv * weight_in;
    if (out32) out32[(long long)t * n + c] = y;
    if (out16) out16[(long long)t * n + c] = h4_narrow(y);
}

#define H4_TURN_ARGS(OUTPUT)                                                                   \
    float* __restrict__ streams, OUTPUT o, const float* __restrict__ o_norm,                   \
    const float* __restrict__ w_in, const float* __restrict__ mix,                             \
    const float* __restrict__ base, const float* __restrict__ scale,                           \
    const float* __restrict__ norm, float* __restrict__ out32,                                 \
    unsigned short* __restrict__ out16, float* __restrict__ w_out,                             \
    unsigned long long* sums, unsigned int number, int n, int gates, float eps,                \
    float gate_eps, float magnitude
#define H4_TURN_WITH(FROM)                                                                     \
    h4_turn_spread_body(FROM, streams, o, o_norm, w_in, mix, base, scale, norm, out32, out16,  \
                        w_out, sums, number, n, gates, eps, gate_eps, magnitude)

#ifdef H4_JOINT
extern "C" __global__ void h4_turn_joint(H4_TURN_ARGS(H4Joint::output), Joint joint) {
    const H4Joint from = { JointSum(joint, blockIdx.y * gridDim.x + blockIdx.x) };
    H4_TURN_WITH(from);
}
#else
extern "C" __global__ void h4_turn_spread(H4_TURN_ARGS(H4Whole::output)) {
    H4_TURN_WITH(H4Whole());
}
#endif
