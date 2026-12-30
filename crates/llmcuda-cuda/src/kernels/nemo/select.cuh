// The positions of the `budget` best scores of each row of a tile. CPU
// reference: `llmcuda_kernels::nemochonk::sparse_selection`.
//
// Row `r` of a tile picks among its first scores, as many as `NsSeen` says,
// which are more than `budget`, and its picks go out ascending, the earlier
// among equals. A row with no scores picks nothing and leaves `sel` alone.
// The least score kept is found exactly: a score's bits read as an unsigned
// integer of the same order, its digits settled from the top, each by a
// histogram of the scores that agree with the digits before it. A row's
// scores are dealt to `splits` blocks in order, so one row fills the card as
// well as many.
//
// A tile's `work` is NS_STATE words a row: what is settled, a histogram,
// and two counts a split. The histograms are zero between launches.
#define NS_THREADS 256
#define NS_WARPS (NS_THREADS / 32)
#define NS_DIGIT 11
#define NS_BINS (1 << NS_DIGIT)
#define NS_SPLITS 288
#define NS_HIST 4
#define NS_COUNTS (NS_HIST + NS_BINS)
#define NS_STATE (NS_COUNTS + 2 * NS_SPLITS)
#define NS_AHEAD 4  // scores a thread reads at a time

// Adding zero makes one zero of the two.
__device__ __forceinline__ unsigned ns_key(float x) {
    const unsigned u = __float_as_uint(x + 0.0f);
    return (u >> 31) ? ~u : u | 0x80000000u;
}

// How many scores a row of a tile has: one more than the row before it, or,
// with `first` at zero, each of a narrow pass its own number. Mirrors `Seen`
// of `attention.rs`.
struct NsSeen {
    int first, own[NEMO_FEW];
    __device__ __forceinline__ int by(int row) const {
        return first ? first + row : nemo_of(own, row);
    }
};
// The scores of this block's split: `from .. to` of its row.
struct NsPart {
    const float* row;
    int from, to;
};
__device__ __forceinline__ NsPart ns_part(const float* scores, const NsSeen& seen, int stride) {
    const int n = seen.by(blockIdx.y);
    const int each = (n + (int)gridDim.x * NS_THREADS - 1) / ((int)gridDim.x * NS_THREADS);
    const long long from = (long long)blockIdx.x * each * NS_THREADS;
    NsPart p;
    p.row = scores + (long long)blockIdx.y * stride;
    p.from = (int)min(from, (long long)n);
    p.to = (int)min(from + (long long)each * NS_THREADS, (long long)n);
    return p;
}

// Adds a split's scores to its row's histogram of the digit at `shift`.
// grid: (splits, rows).
extern "C" __global__ void __launch_bounds__(NS_THREADS) nemo_pick_digit(
    const float* __restrict__ scores, unsigned* __restrict__ work, NsSeen seen, int stride,
    int shift) {
    __shared__ unsigned hist[NS_BINS];
    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < NS_BINS / NS_THREADS; ++i) hist[i * NS_THREADS + tid] = 0u;
    __syncthreads();
    unsigned* state = work + (long long)blockIdx.y * NS_STATE;
    const NsPart p = ns_part(scores, seen, stride);
    // The digits above this one: none before the first.
    const int above = shift + NS_DIGIT;
    const unsigned settled = above < 32 ? state[0] >> above : 0u;
    for (int i = p.from + tid; i < p.to; i += NS_AHEAD * NS_THREADS) {
        unsigned k[NS_AHEAD];
#pragma unroll
        for (int a = 0; a < NS_AHEAD; ++a) {
            const int j = i + a * NS_THREADS;
            k[a] = j < p.to ? ns_key(p.row[j]) : 0u;
        }
#pragma unroll
        for (int a = 0; a < NS_AHEAD; ++a) {
            const bool in = i + a * NS_THREADS < p.to && (above >= 32 || k[a] >> above == settled);
            if (in) atomicAdd(&hist[(k[a] >> shift) & (NS_BINS - 1)], 1u);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NS_BINS / NS_THREADS; ++i) {
        const int b = i * NS_THREADS + tid;
        if (hist[b]) atomicAdd(&state[NS_HIST + b], hist[b]);
    }
}

// Settles a row's digit at `shift`: the bin, from the top, in which the
// count reaches what is still needed. Clears the histogram.
// grid: (rows).
extern "C" __global__ void __launch_bounds__(NS_THREADS) nemo_pick_settle(
    unsigned* __restrict__ work, int budget, int shift) {
    __shared__ unsigned sums[NS_THREADS];
    const int tid = threadIdx.x;
    unsigned* state = work + (long long)blockIdx.x * NS_STATE;
    const bool first = shift + NS_DIGIT >= 32;
    const unsigned lo = first ? 0u : state[0], need = first ? (unsigned)budget : state[1];
    // A thread has eight bins next to each other.
    const int per = NS_BINS / NS_THREADS;
    unsigned c[NS_BINS / NS_THREADS], sum = 0u;
#pragma unroll
    for (int i = 0; i < per; ++i) {
        c[i] = state[NS_HIST + tid * per + i];
        state[NS_HIST + tid * per + i] = 0u;
        sum += c[i];
    }
    sums[tid] = sum;
    __syncthreads();
    // The counts of the threads from this one up.
    unsigned from = sum;
    for (int o = 1; o < NS_THREADS; o <<= 1) {
        const unsigned t = tid + o < NS_THREADS ? sums[tid + o] : 0u;
        __syncthreads();
        from += t;
        sums[tid] = from;
        __syncthreads();
    }
    unsigned over = from - sum;
    if (over >= need || from < need) return;
    for (int i = per - 1; i >= 0; --i) {
        if (over + c[i] >= need) {
            state[0] = lo | (unsigned)(tid * per + i) << shift;
            state[1] = need - over;
            return;
        }
        over += c[i];
    }
}

// A split's scores above the least one kept, and those equal to it.
// grid: (splits, rows).
extern "C" __global__ void __launch_bounds__(NS_THREADS) nemo_pick_count(
    const float* __restrict__ scores, unsigned* __restrict__ work, NsSeen seen, int stride) {
    __shared__ unsigned counts[2][NS_WARPS];
    const int tid = threadIdx.x;
    unsigned* state = work + (long long)blockIdx.y * NS_STATE;
    const unsigned lo = state[0];
    const NsPart p = ns_part(scores, seen, stride);
    unsigned more = 0u, same = 0u;
    for (int i = p.from + tid; i < p.to; i += NS_AHEAD * NS_THREADS) {
        unsigned k[NS_AHEAD];
#pragma unroll
        for (int a = 0; a < NS_AHEAD; ++a) {
            const int j = i + a * NS_THREADS;
            k[a] = j < p.to ? ns_key(p.row[j]) : 0u;
        }
#pragma unroll
        for (int a = 0; a < NS_AHEAD; ++a) {
            more += k[a] > lo;
            same += k[a] == lo && i + a * NS_THREADS < p.to;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        more += __shfl_xor_sync(0xffffffff, more, o);
        same += __shfl_xor_sync(0xffffffff, same, o);
    }
    if ((tid & 31) == 0) {
        counts[0][tid >> 5] = more;
        counts[1][tid >> 5] = same;
    }
    __syncthreads();
    if (tid < 2) {
        unsigned total = 0u;
#pragma unroll
        for (int w = 0; w < NS_WARPS; ++w) total += counts[tid][w];
        state[NS_COUNTS + 2 * blockIdx.x + tid] = total;
    }
}

// Writes a split's picks where the splits before it end.
// grid: (splits, rows).
extern "C" __global__ void __launch_bounds__(NS_THREADS) nemo_pick_write(
    const float* __restrict__ scores, const unsigned* __restrict__ work, int* __restrict__ sel,
    NsSeen seen, int stride, int budget) {
    __shared__ unsigned counts[2][NS_WARPS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const unsigned* state = work + (long long)blockIdx.y * NS_STATE;
    const unsigned lo = state[0], need = state[1];
    const NsPart p = ns_part(scores, seen, stride);
    int* out = sel + (long long)blockIdx.y * budget;
    // What the splits before have above the least score, and equal to it.
    unsigned done[2] = {0u, 0u};
    for (int s = lane; s < (int)blockIdx.x; s += 32) {
        done[0] += state[NS_COUNTS + 2 * s];
        done[1] += state[NS_COUNTS + 2 * s + 1];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        done[0] += __shfl_xor_sync(0xffffffff, done[0], o);
        done[1] += __shfl_xor_sync(0xffffffff, done[1], o);
    }
    const unsigned below = (1u << lane) - 1u;
    for (int base = p.from; base < p.to; base += NS_THREADS) {
        const int i = base + tid;
        const unsigned k = i < p.to ? ns_key(p.row[i]) : 0u;
        const unsigned above = __ballot_sync(0xffffffff, i < p.to && k > lo);
        const unsigned equal = __ballot_sync(0xffffffff, i < p.to && k == lo);
        if (lane == 0) {
            counts[0][warp] = (unsigned)__popc(above);
            counts[1][warp] = (unsigned)__popc(equal);
        }
        __syncthreads();
        unsigned before[2] = {done[0], done[1]};
#pragma unroll
        for (int w = 0; w < NS_WARPS; ++w) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const unsigned c = counts[e][w];
                before[e] += w < warp ? c : 0u;
                done[e] += c;
            }
        }
        // Picks before this position: all above, and of the equal ones the
        // earliest `need`.
        const unsigned ties = before[1] + (unsigned)__popc(equal & below);
        const unsigned at = before[0] + (unsigned)__popc(above & below) + min(ties, need);
        if (i < p.to && (k > lo || (k == lo && ties < need))) out[at] = i;
        __syncthreads();
    }
}
