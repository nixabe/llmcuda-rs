// The recurrent layer of a narrow pass in one launch: what `nemo_conv`,
// `nemo_carry`, `nemo_scan` and `nemo_gated_norm` do (`delta.cuh`), of which
// each is over for a row or a few before the next has begun. Same pieces,
// same order of every sum: the state, the history and the output are their
// bits.
//
// A pass's rows are one sequence's, or those of several, one's after the
// other's: a block has a head of one sequence, and walks down its rows alone.
// So sequences run beside each other, and a row's bits are the ones it has
// without the others.
//
// The first six warps of a block convolve a row, and leave it in
// shared memory, where all eight read it: each corrects ND_COLS columns of
// the state, which it holds from the first row to the last, and takes the
// keys' products for itself rather than wait for another's. The first warp
// norms what the query read.
//
// `kept`, if any, takes the history and then the state as they are after each
// row but a sequence's last, one such row's `apart` floats behind the other's:
// where a drafted row may turn out not to stand.
// `gate` `[rows][heads][ND_V]`, `norm` `[heads][ND_V]`; the output as
// `nemo_gated_norm`'s. grid: (heads, sequences).
//
// What each sequence of a pass carries, as addresses to add to a null `mem`
// (`NemoRows` says why), and the row its own end before. Mirrors `RunsArg` of
// `delta.rs`.
struct NdRuns {
    unsigned long long hist[NEMO_FEW], state[NEMO_FEW];
    int end[NEMO_FEW];
};
extern "C" __global__ void __launch_bounds__(256) nemo_turn(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ weight, char* __restrict__ mem, NdRuns of,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ dt, const float* __restrict__ a, const float* __restrict__ gate,
    const float* __restrict__ norm, float* __restrict__ o32, MUSE_Q22_PARAMS, int heads,
    float floor, float eps, float* __restrict__ kept, long long apart) {
    __shared__ __align__(16) float rec[ND_REC];
    __shared__ __align__(16) float4 rates;
    __shared__ float seen[ND_V];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, head = blockIdx.x;
    const int team = lane / ND_TEAM, first = warp * ND_COLS, col = first + team;
    const int run = blockIdx.y, from = run ? nemo_of(of.end, run - 1) : 0;
    const int end = nemo_of(of.end, run);
    float* hist = (float*)(mem + nemo_of(of.hist, run));
    float* state = (float*)(mem + nemo_of(of.state, run));
    NdLane my;
    const bool taps = warp <= 5 && my.of(q, k, v, heads, head, warp, lane);
    float4 w0, w1, w2, w3, x0, x1, x2;
    float4* past = (float4*)(hist + my.ch);
    const int row = heads * ND_REC / 4;
    if (taps) {
        const float4* at = (const float4*)(weight + (long long)my.ch * 4);
        w0 = at[0]; w1 = at[1]; w2 = at[2]; w3 = at[3];
        x0 = past[0]; x1 = past[row]; x2 = past[2 * row];
    }
    float4* st = (float4*)(state + ((long long)head * ND_V + first) * ND_K) + lane;
    float4 s[ND_COLS];
#pragma unroll
    for (int c = 0; c < ND_COLS; ++c) s[c] = st[(c ^ team) * (ND_K / 4)];
    for (int r = from; r < end; ++r) {
        if (taps) {
            const float4 x3 = *(const float4*)(my.src + (long long)r * my.width + my.c);
            float4 y =
                make_float4(nd_tap(x0.x, x1.x, x2.x, x3.x, w0), nd_tap(x0.y, x1.y, x2.y, x3.y, w1),
                            nd_tap(x0.z, x1.z, x2.z, x3.z, w2), nd_tap(x0.w, x1.w, x2.w, x3.w, w3));
            if (warp <= ND_R) y = nd_unit(y);
            *(float4*)(rec + my.rec) = y;
            x0 = x1;
            x1 = x2;
            x2 = x3;
        }
        if (threadIdx.x == 7 * 32) rates = nd_gate(alpha, beta, dt, a, heads, head, r, floor);
        __syncthreads();
        NdToken now;
#pragma unroll
        for (int j = 0; j <= ND_R; ++j)
            now.x[j] = ((const float4*)rec)[(j < ND_R ? 1 + j : 0) * (ND_K / 4) + lane];
#pragma unroll
        for (int j = 0; j < ND_R; ++j) now.v[j] = rec[ND_K * (1 + ND_R) + j * ND_V + col];
        now.gate = rates;
        float p[6] = {nd_part(now.x[0], now.x[1]), nd_part(now.x[0], now.x[2]),
                      nd_part(now.x[1], now.x[2]), nd_part(now.x[3], now.x[0]),
                      nd_part(now.x[3], now.x[1]), nd_part(now.x[3], now.x[2])};
        nd_sums(p);
        now.keys = make_float4(p[0], p[1], p[2], 0.0f);
        now.read = make_float4(p[3], p[4], p[5], 0.0f);
        const float o = nd_turn(s, now);
        if (lane % ND_TEAM == 0) seen[col] = o;
        __syncthreads();
        if (warp == 0) {
            const long long at = ((long long)r * heads + head) * ND_V + lane;
            const float x[2] = {seen[lane], seen[lane + 32]};
            float y[2];
            nd_gated_norm(x, gate + at, norm + head * ND_V + lane, eps, y);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (o32) o32[at + 32 * j] = y[j];
                MUSE_Q22_PUT(at + 32 * j, y[j]);
            }
        }
        if (kept && r + 1 < end) {
            // Of each sequence before this one there is a row less.
            float* after = kept + (long long)(r - run) * apart;
            if (taps) {
                float4* h = (float4*)(after + my.ch);
                h[0] = x0;
                h[row] = x1;
                h[2 * row] = x2;
            }
            after += 3 * heads * ND_REC + ((long long)head * ND_V + first) * ND_K;
#pragma unroll
            for (int c = 0; c < ND_COLS; ++c)
                ((float4*)after)[(c ^ team) * (ND_K / 4) + lane] = s[c];
        }
    }
#pragma unroll
    for (int c = 0; c < ND_COLS; ++c) st[(c ^ team) * (ND_K / 4)] = s[c];
    if (taps) {
        past[0] = x0;
        past[row] = x1;
        past[2 * row] = x2;
    }
}
