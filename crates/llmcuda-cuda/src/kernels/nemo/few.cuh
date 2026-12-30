// The positions that the rows of a narrow pass read, picked with the pieces of
// a wide pass's picks at depth (`deep.cuh`, `choose.cuh`): floors from a sample, one walk
// over the keys that lists what reaches them, and an exact choice from the
// lists. A row's picks are the best of one total order over scores that have
// the same bits in every kernel here, so they are what the row has alone,
// whatever rows are beside it, and whether one card walks its positions or two
// a half each.
//
// The rows of one sequence that are next to each other are a set, up to four
// of them, and its keys are read once for all of them.

// Mirrors `SetsArg` of `few.rs`. Row `first + r` of the pass sees `seen + r`
// positions of its sequence, and this card walks those from `from` to `to`.
struct NemoSets {
    unsigned long long index[NEMO_FEW];
    int first[NEMO_FEW], rows[NEMO_FEW], seen[NEMO_FEW], from[NEMO_FEW], to[NEMO_FEW];
};

// Set blockIdx.y's places, or for `step` one those that are this card's,
// `chunk` a warp: `each(row, visible, place, scores)`, the caller to drop the
// places a row does not have.
template <class Each>
__device__ __forceinline__ void np_set_walk(const float* q, const float* w, const char* mem,
                                            const NemoSets& of, int chunk, int step, float scale,
                                            Each each) {
    const int lane = threadIdx.x & 31, set = blockIdx.y;
    const int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int first = nemo_of(of.first, set), rows = nemo_of(of.rows, set);
    const int seen = nemo_of(of.seen, set), places = (seen + rows - 1) / step;
    const int from = (step == 1 ? nemo_of(of.from, set) : 0) + warp * chunk;
    const int last = step == 1 ? min(nemo_of(of.to, set), places) : places;
    if (from >= last) return;
    const int four[4] = {first, first + 1, first + 2, first + 3};
    NpQueries<1> held;
    held.load(0, NpFloats{q}, w, four, first + rows, scale);
    const int mine = (lane >> 4) + 2 * ((lane >> 3) & 1);
    const int visible = mine < rows ? (seen + mine) / step : 0;
    const unsigned short* keys = (const unsigned short*)(mem + nemo_of(of.index, set));
    np_walk(held, keys, from, min(from + chunk, last), step,
            [&](int place, const float (&s)[1][2]) { each(first + mine, visible, place, s[0]); });
}

// The samples' scores, a row's where its list goes. grid: (blocks, sets).
extern "C" __global__ void __launch_bounds__(128, 4) nemo_few_sample(
    const float* __restrict__ q, const float* __restrict__ w, const char* __restrict__ mem,
    const NemoSets of, float* __restrict__ lists, int chunk, int step, float scale) {
    np_set_walk(q, w, mem, of, chunk, step, scale,
                [&](int row, int visible, int place, const float (&s)[2]) {
        float* out = lists + (long long)row * NP_LIST_WORDS;
        if (place < visible) out[place] = s[0];
        if (place + 8 < visible) out[place + 8] = s[1];
    });
}

// A row's floor, of a row that `seen` has. grid: (rows).
extern "C" __global__ void __launch_bounds__(NP_THREADS) nemo_few_floor(
    unsigned* __restrict__ lists, NsSeen seen, int step, int rank) {
    __shared__ NpRoom room;
    const int n = seen.by(blockIdx.x);
    if (n > 0) np_make_floor<NP_SAMPLED / NP_THREADS>(lists, n, step, rank, room);
}

// The lists: of what reaches a row's floor, or, where `all` that a row sees has
// room in one, of all of it, each position at its own place.
// grid: (blocks, sets).
extern "C" __global__ void __launch_bounds__(128, 4) nemo_few_scan(
    const float* __restrict__ q, const float* __restrict__ w, const char* __restrict__ mem,
    const NemoSets of, unsigned* __restrict__ lists, int chunk, int all, float scale) {
    const int lane = threadIdx.x & 31, set = blockIdx.y;
    const int mine = min((lane >> 4) + 2 * ((lane >> 3) & 1), nemo_of(of.rows, set) - 1);
    const NpFloor floor = NpList(lists, nemo_of(of.first, set) + mine).floor();
    np_set_walk(q, w, mem, of, chunk, 1, scale,
                [&](int row, int visible, int position, const float (&s)[2]) {
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            const unsigned key = ns_key(s[o]);
            const int p = position + 8 * o;
            if (p >= visible || !(all || floor.under(key, p))) continue;
            const NpList list(lists, row);
            list.put(all ? p : (int)atomicAdd(list.head, 1u), key, p);
        }
    });
}

// The picks of a row that `seen` has. grid: (rows).
extern "C" __global__ void __launch_bounds__(NP_THREADS) nemo_few_choose(
    const float* __restrict__ q, const float* __restrict__ w, const char* __restrict__ mem,
    NemoRows of, unsigned* lists, int* __restrict__ sel, NsSeen seen, int all, int budget,
    float scale, const WireIn take, const WireOut leave) {
    __shared__ NpRoom room;
    const int row = blockIdx.x, n = seen.by(row);
    if (n == 0) return;
    const unsigned short* index = (const unsigned short*)(mem + nemo_of(of.index, row));
    const int count = all ? n : (int)NpList(lists, row).head[0];
    np_choose(NpFloats{q}, w, index, lists, sel, row, n, count, budget, scale, take, leave, room);
}
