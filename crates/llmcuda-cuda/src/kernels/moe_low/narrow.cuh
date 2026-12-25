// -------------------------------------------------------------------------
// One token: a (token, expert) pair at a time.
// -------------------------------------------------------------------------
//
// A thread owns whole records, 64 weights of a row, so a warp's loads are
// eight rows of four quarters, whole cache lines; and it owns the record
// eight rows on, for the same activations.
//
// Every warp of a launch is resident at once, and what it waits for it waits
// for alone. So a block asks for its codebook, one to four kilobytes that
// are read at random out of shared memory, before it knows its expert, and
// for its first weights before it has the codebook.
//
// Three launches a layer: the input quantized; gate, up and the activation,
// written as the down projection's own quantized input; and the down
// projection. The token's sum over its experts is taken by whichever of the
// blocks is last, of what all of them wrote, so the grid is as fine as the
// pairs and there is no fourth launch.
//
// `shared.cuh` is the same for a few tokens, and a token has the same bits
// from both: no sum crosses a row of the batch, and each is taken in one
// order, every rounding spelled out (`ml_add`).

// Rows `r0 .. r0 + 16` of an expert's matrix, or of two of one shape,
// against row `row` of activations: a lane a
// record of two rows eight apart, both in one tile. The four sums of rows
// `r0 + lane` and `+ 8` of `wa`, then of `wb`, on lanes 0 to 7. `ready` is
// called once the first loads are out.
template<int FA, int FB, bool PAIR, int OUT, int KD, class Ready>
__device__ __forceinline__ float4 ml_contract(
    const unsigned char* __restrict__ wa, const unsigned char* __restrict__ wb,
    int e, int r0, const MlActs& acts, int row,
    const unsigned char* book_a, const unsigned char* book_b, Ready ready
) {
    constexpr int B = PAIR ? 2 : 1, SBS = KD / 256;
    const int lane = threadIdx.x & 31, q = lane >> 3, r = r0 + (lane & 7);
    const unsigned char* ta = ml_tile<FA, OUT, KD>(wa, e, r);
    const unsigned char* tb = PAIR ? ml_tile<FB, OUT, KD>(wb, e, r) : ta;
    struct Step { MlRec a[2], b[B]; MlAct x[2]; } next;
    auto load = [&](Step& s, int sb) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            ml_rec<FA>(ta, sb, q, (r & 31) + 8 * g, s.a[g]);
            if (PAIR) ml_rec<FB>(tb, sb, q, (r & 31) + 8 * g, s.b[PAIR ? g : 0]);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) s.x[i] = ml_act<KD>(acts, row, 8 * sb + 2 * q + i);
    };
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    load(next, 0);
    ready();
    for (int sb = 0; sb < SBS; ++sb) {
        // Declared anew a step, so that where nothing is loaded there is
        // nothing to keep: a copy of the old would be a move a register.
        Step now = next, then;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            ml_settle<FA>(now.a[g]);
            if (PAIR) ml_settle<FB>(now.b[PAIR ? g : 0]);
        }
        if (sb + 1 < SBS) load(then, sb + 1);
        next = then;
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                MlUnit w;
                ml_unpack<FA>(now.a[g], i, 2 * q + i, book_a, w);
                if (g == 0) v.x = ml_add<FA>(w, now.x[i], v.x); else v.y = ml_add<FA>(w, now.x[i], v.y);
                if (!PAIR) continue;
                ml_unpack<FB>(now.b[PAIR ? g : 0], i, 2 * q + i, book_b, w);
                if (g == 0) v.z = ml_add<FB>(w, now.x[i], v.z); else v.w = ml_add<FB>(w, now.x[i], v.w);
            }
    }
    return ml_quarters(v);
}

// Gate, up and the activation of one pair, ML_FN_ROWS rows a block, into the
// down projection's planes: a warp sixteen rows, and then a warp a block of
// 32 activations.
//
// grid: (ML_FF / ML_FN_ROWS, pairs), a warp sixteen rows.
template<int FG, int FU>
__device__ __forceinline__ void ml_ffn_narrow_impl(
    const unsigned char* __restrict__ gate, const unsigned char* __restrict__ up,
    const int* __restrict__ ids, const unsigned char* __restrict__ xq,
    const float* __restrict__ xd, int xrows, const unsigned char* __restrict__ cb,
    unsigned char* __restrict__ iq, float* __restrict__ id, int irows
) {
    __shared__ float y[ML_FN_ROWS];
    __shared__ __align__(16) unsigned char book[ml_shared_book(FU, FG, true)];
    MlBooks<FU, FG, 2 * ML_FN_ROWS> books;
    books.load(cb);
    const int pair = blockIdx.y, e = ids[pair];
    if (e < 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r0 = blockIdx.x * ML_FN_ROWS;
    const float4 v = ml_contract<FU, FG, ML_GATED, ML_FF, ML_K>(
        up, gate, e, r0 + warp * 16, {xq, xd, xrows}, pair / ML_TOPK,
        book, books.second(book), [&] { books.store(book); if (books.HELD) __syncthreads(); });
    if (lane < 8) {
        y[warp * 16 + lane] = ml_activate(v.z, v.x);
        y[warp * 16 + 8 + lane] = ml_activate(v.w, v.y);
    }
    __syncthreads();
    if (warp < ML_FN_ROWS / 32)
        ml_store32<ML_FF>(y[threadIdx.x], iq, id, irows, pair, r0 / 32 + warp);
}

// ML_DN_ROWS output rows of one pair's down projection, weighted, a warp
// sixteen. The warp that is the token's last to finish with its sixteen sums
// them over the experts, in the router's order.
//
// grid: (ML_OUT / ML_DN_ROWS, pairs), a warp sixteen rows.
template<int F>
__device__ __forceinline__ void ml_down_narrow_impl(
    const unsigned char* __restrict__ down, const int* __restrict__ ids,
    const float* __restrict__ weights, const unsigned char* __restrict__ iq,
    const float* __restrict__ id, int irows, const unsigned char* __restrict__ cb,
    volatile float* __restrict__ partial, int* __restrict__ done, float* __restrict__ out
) {
    __shared__ __align__(16) unsigned char book[ml_shared_book(F, F, true)];
    MlBooks<F, F, 2 * ML_DN_ROWS> books;
    books.load(cb);
    const int pair = blockIdx.y, e = ids[pair];
    const int lane = threadIdx.x & 31, r0 = blockIdx.x * ML_DN_ROWS + 16 * (threadIdx.x >> 5);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (e >= 0) {
        v = ml_contract<F, F, false, ML_OUT, ML_FF>(
            down, down, e, r0, {iq, id, irows}, pair, book, book, [&] { books.store(book); if (books.HELD) __syncthreads(); });
        const float wt = weights[pair];
        v.x *= wt;
        v.y *= wt;
    }
    if (lane < 8) {
        volatile float* const to = partial + ((long long)pair * ML_OUT + r0 + lane);
        to[0] = v.x;
        to[8] = v.y;
    }
    const int n = r0 + (lane & 15);
    // Every lane's sums are out before the one count that says so.
    __threadfence();
    __syncwarp();
    int seen = 0;
    if (lane == 0) seen = atomicAdd(&done[r0 / 16], 1);
    seen = __shfl_sync(0xffffffff, seen, 0);
    if (seen != ML_TOPK - 1) return;
    __threadfence();
    if (lane == 0) done[r0 / 16] = 0;
    if (lane < 16) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < ML_TOPK; ++k) sum += partial[(long long)k * ML_OUT + n];
        out[n] = sum;
    }
}

extern "C" {

// The layer's input, quantized. grid: (tokens, ML_K / 256), 256 threads.
__global__ void ml_quant(
    const float* __restrict__ x, unsigned char* __restrict__ xq, float* __restrict__ xd, int xrows
) {
    const int b = blockIdx.y * 8 + (threadIdx.x >> 5);
    const float v = x[(long long)blockIdx.x * ML_K + b * 32 + (threadIdx.x & 31)];
    ml_store32<ML_K>(v, xq, xd, xrows, blockIdx.x, b);
}

}  // extern "C"

#define ML_FFN_NARROW(NAME, FG, FU) \
    extern "C" __global__ void NAME( \
        const unsigned char* __restrict__ gate, const unsigned char* __restrict__ up, \
        const int* __restrict__ ids, const unsigned char* __restrict__ xq, \
        const float* __restrict__ xd, int xrows, const unsigned char* __restrict__ cb, \
        unsigned char* __restrict__ iq, float* __restrict__ id, int irows \
    ) { ml_ffn_narrow_impl<FG, FU>(gate, up, ids, xq, xd, xrows, cb, iq, id, irows); }

#define ML_DOWN_NARROW(NAME, F) \
    extern "C" __global__ void NAME( \
        const unsigned char* __restrict__ down, const int* __restrict__ ids, \
        const float* __restrict__ weights, const unsigned char* __restrict__ iq, \
        const float* __restrict__ id, int irows, const unsigned char* __restrict__ cb, \
        volatile float* __restrict__ partial, int* __restrict__ done, float* __restrict__ out \
    ) { ml_down_narrow_impl<F>(down, ids, weights, iq, id, irows, cb, partial, done, out); }
