// The collectives' kernels. Each rank launches the same one on its own card;
// they meet through mailboxes, not through the host.
//
// A mailbox is memory of the receiving card where the sender can write to it,
// and page-locked host memory where it cannot. Nothing below depends on
// which. The launcher prepends the sizes named in capitals.
//
// Every exchange is all to all, so a rank that has finished one knows that
// each other rank has finished the one before it. That is what makes two
// slots enough: what is written for exchange k + 2 replaces what was read for
// exchange k. Counts of exchanges are kept a block, in device memory, so a
// captured launch replays.
//
// A kernel that waits needs what it waits for to be running or done. A block
// therefore sends before it waits, and no launch has more blocks than are on
// a card at once.

enum { SUM, GATHER, ROOT, SUM_HALF };

// Two floats as the two binary16 they round to, and back.
__device__ __forceinline__ u32 as_halves(const u32* pair)
{
    const uint2 two = *(const uint2*)pair;
    unsigned short low, high;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(low) : "f"(__uint_as_float(two.x)));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(high) : "f"(__uint_as_float(two.y)));
    return (u32)low | (u32)high << 16;
}
__device__ __forceinline__ float2 of_halves(u32 word)
{
    const unsigned short low = word, high = word >> 16;
    float2 two;
    asm("cvt.f32.f16 %0, %1;" : "=f"(two.x) : "h"(low));
    asm("cvt.f32.f16 %0, %1;" : "=f"(two.y) : "h"(high));
    return two;
}

// Wait until the count at `at` has reached `turn`.
__device__ __forceinline__ bool reach(const volatile u32* at, u32 turn, u32 peer, const Links& l)
{
    long long since = 0;
    for (u32 spins = 1; (int)(*at - turn) < 0; ++spins) {
        if (spins % SPINS == 0) {
            if (since == 0) since = clock64();
            if (give_up(l.halt, l.late, l.patience, since, peer)) return false;
        }
    }
    return true;
}

__device__ __forceinline__ volatile u32* count_at(u64 mailbox, u32 counts, u32 lane)
{
    return (volatile u32*)(mailbox + counts + lane * COUNT_STRIDE);
}

// ---- small exchanges: a word at a time, no fence and no flag -------------

template <int OP>
__device__ __forceinline__ void words(u32* x, u32 n, u32 each, u32 root, u32 me, const Links& l)
{
    const u32 block = blockIdx.x, t = threadIdx.x;
    u32* counter = l.turns + TURNS_WORDS + block;
    const u32 turn = *counter + 1;
    const u32 slot = (turn & 1) * WORD_SLOT;
    const u32 first = block * (THREADS * WORDS_EACH) + t;
    const u32* own = OP == GATHER ? x + (size_t)me * each : x;

    u32 mine[WORDS_EACH];
    for (u32 k = 0; k < WORDS_EACH; ++k) {
        const u32 i = first + k * THREADS;
        if (i >= n) break;
        mine[k] = OP == ROOT && me != root ? 0 : own[i];
        const u64 word = (u64)turn << 32 | mine[k];
        for (u32 p = 0; p < RANKS; ++p)
            if (p != me) ((volatile u64*)(l.out[p] + WORDS_AT))[slot + i] = word;
    }
    // Every thread of the block has read the count.
    __syncthreads();
    if (t == 0) *counter = turn;

    for (u32 k = 0; k < WORDS_EACH; ++k) {
        const u32 i = first + k * THREADS;
        if (i >= n) break;
        float sum = 0.0f;
        for (u32 p = 0; p < RANKS; ++p) {
            u32 value = mine[k];
            if (p != me && !take_word((volatile u64*)(l.in[p] + WORDS_AT) + slot + i, turn, p, l, &value))
                return;
            // In the order of the ranks on every one of them, so that all
            // have the same bits.
            if (OP == SUM) sum = p == 0 ? __uint_as_float(value) : sum + __uint_as_float(value);
            if (OP == GATHER && p != me) x[(size_t)p * each + i] = value;
            if (OP == ROOT && p == root && p != me) x[i] = value;
        }
        if (OP == SUM) x[i] = __float_as_uint(sum);
    }
}

// ---- large exchanges: a block's share at a time, then a count ------------
//
// SUM_HALF is a sum of floats whose words are two of them each, in binary16:
// every rank adds what all have rounded, its own as well, so that all have
// the same bits.

// Words of each rank a thread has on the way at a time.
#ifndef AHEAD
#define AHEAD 4
#endif

template <int OP>
__device__ __forceinline__ void lanes(u32* x, u32 n, u32 each, u32 per, u32 root, u32 me,
                                      const Links& l)
{
    const u32 lane = blockIdx.x, t = threadIdx.x;
    u32* counter = l.turns + TURNS_LANES + lane;
    const u32 turn = *counter + 1;
    const size_t slot = (size_t)((turn & 1) * LANES + lane) * LANE_WORDS;
    const u32 begin = lane * per;
    const u32 count = begin < n ? min(per, n - begin) : 0;

    if (OP != ROOT || me == root) {
        const u32* own = (OP == GATHER ? x + (size_t)me * each : x) + begin;
        if (OP == SUM_HALF) own += begin;
        for (u32 i = t; i < count; i += THREADS) {
            const u32 value = OP == SUM_HALF ? as_halves(own + 2 * i) : own[i];
            for (u32 p = 0; p < RANKS; ++p)
                if (p != me) ((u32*)(l.out[p] + LANES_AT))[slot + i] = value;
        }
    }
    // The count may be seen only after what it counts.
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        *counter = turn;
        for (u32 p = 0; p < RANKS; ++p)
            if (p != me) *count_at(l.out[p], LANE_COUNTS_AT, lane) = turn;
    }

    for (u32 p = 0; p < RANKS; ++p)
        if (p != me && !reach(count_at(l.in[p], LANE_COUNTS_AT, lane), turn, p, l)) return;
    __threadfence();

    if (OP == ROOT && me == root) return;
    for (u32 i = t; i < count; i += THREADS * AHEAD) {
        // All are asked for before any is used: a word of host memory takes
        // a trip over the bus, and a thread that waits for each has one
        // word on the way at a time.
        u32 got[RANKS][AHEAD];
        for (u32 p = 0; p < RANKS; ++p) {
            if ((OP == ROOT && p != root) || (OP == GATHER && p == me)) continue;
            const u32* from =
                p == me ? x + begin + i : (const u32*)(l.in[p] + LANES_AT) + slot + i;
            for (u32 k = 0; k < AHEAD; ++k) {
                if (i + k * THREADS >= count) break;
                got[p][k] = OP == SUM_HALF && p == me
                                ? as_halves(x + 2 * (begin + i + k * THREADS))
                                : from[k * THREADS];
            }
        }
        for (u32 k = 0; k < AHEAD; ++k) {
            const u32 at = begin + i + k * THREADS;
            if (at >= begin + count) break;
            if (OP == ROOT) x[at] = got[root][k];
            float sum = 0.0f;
            float2 sums = make_float2(0.0f, 0.0f);
            for (u32 p = 0; p < RANKS; ++p) {
                if (OP == SUM_HALF) {
                    const float2 two = of_halves(got[p][k]);
                    sums.x = p == 0 ? two.x : sums.x + two.x;
                    sums.y = p == 0 ? two.y : sums.y + two.y;
                }
                if (OP == SUM) {
                    const float value = __uint_as_float(got[p][k]);
                    sum = p == 0 ? value : sum + value;
                }
                if (OP == GATHER && p != me) x[(size_t)p * each + at] = got[p][k];
            }
            if (OP == SUM) x[at] = __float_as_uint(sum);
            if (OP == SUM_HALF) ((float2*)x)[at] = sums;
        }
    }
}

#define EXCHANGE(name, OP)                                                                        \
    extern "C" __global__ void comm_words_##name(u32* x, u32 n, u32 each, u32 root, u32 me,       \
                                                 Links l)                                         \
    {                                                                                             \
        words<OP>(x, n, each, root, me, l);                                                       \
    }                                                                                             \
    extern "C" __global__ void comm_lanes_##name(u32* x, u32 n, u32 each, u32 per, u32 root,      \
                                                 u32 me, Links l)                                 \
    {                                                                                             \
        lanes<OP>(x, n, each, per, root, me, l);                                                  \
    }
EXCHANGE(sum, SUM)
EXCHANGE(gather, GATHER)
EXCHANGE(root, ROOT)

extern "C" __global__ void comm_lanes_sum_half(u32* x, u32 n, u32 each, u32 per, u32 root, u32 me,
                                               Links l)
{
    lanes<SUM_HALF>(x, n, each, per, root, me, l);
}

// ---- a sum whose parts the copy engines bring (`runs.rs`) ----------------

// Two words of two binary16 each at a time a rank, in a thread's sixteen
// bytes.
struct Eights {
    uint4 of[RANKS];
};

// Wait until rank `p` has sent what goes with the word `label_at`: false if
// it is not to come.
__device__ __forceinline__ bool sent(u32 p, u64 label_at, u32 label, const Links& l)
{
    const volatile u32* said = (const volatile u32*)(l.in[p] + label_at);
    long long since = 0;
    for (u32 spins = 1; *said != label; ++spins) {
        if (spins % SPINS == 0) {
            if (since == 0) since = clock64();
            if (give_up(l.halt, l.late, l.patience, since, p)) return false;
        }
    }
    return true;
}

// `out[i]` is the sum of every rank's `i`th of `n` binary16 values: this
// rank's own at `own`, another's `at` bytes into its mailbox, where they are
// once its word `label_at` says `label`.
extern "C" __global__ void comm_take_run(const uint4* own, float4* out, u32 n, u32 per, u64 at,
                                         u64 label_at, u32 label, u32 me, Links l)
{
    for (u32 p = 0; p < RANKS; ++p)
        if (p != me && !sent(p, label_at, label, l)) return;
    __threadfence();
    // In sixteens of bytes, eight elements each.
    const u32 first = blockIdx.x * (per / 8), all = n / 8;
    const u32 end = min(first + per / 8, all);
    for (u32 i = first + threadIdx.x; i < end; i += THREADS * AHEAD) {
        Eights got[AHEAD];
        for (u32 k = 0; k < AHEAD; ++k) {
            const u32 j = i + k * THREADS;
            if (j >= end) break;
            for (u32 p = 0; p < RANKS; ++p)
                got[k].of[p] = p == me ? own[j] : ((const uint4*)(l.in[p] + at))[j];
        }
        for (u32 k = 0; k < AHEAD; ++k) {
            const u32 j = i + k * THREADS;
            if (j >= end) break;
            float2 sums[4];
            for (u32 p = 0; p < RANKS; ++p) {
                const u32 words[4] = {got[k].of[p].x, got[k].of[p].y, got[k].of[p].z,
                                      got[k].of[p].w};
                for (u32 w = 0; w < 4; ++w) {
                    const float2 two = of_halves(words[w]);
                    sums[w].x = p == 0 ? two.x : sums[w].x + two.x;
                    sums[w].y = p == 0 ? two.y : sums[w].y + two.y;
                }
            }
            out[2 * j] = make_float4(sums[0].x, sums[0].y, sums[1].x, sums[1].y);
            out[2 * j + 1] = make_float4(sums[2].x, sums[2].y, sums[3].x, sums[3].y);
        }
    }
}

// The `n` halves of rank `from`'s that are `at` bytes into its mailbox, to
// `out`, once its word `label_at` says `label`.
extern "C" __global__ void comm_take_rows(uint4* out, u32 n, u32 per, u64 at, u64 label_at,
                                          u32 label, u32 from, Links l)
{
    if (!sent(from, label_at, label, l)) return;
    __threadfence();
    const uint4* in = (const uint4*)(l.in[from] + at);
    const u32 first = blockIdx.x * (per / 8), all = n / 8;
    const u32 end = min(first + per / 8, all);
    for (u32 i = first + threadIdx.x; i < end; i += THREADS * AHEAD) {
        uint4 got[AHEAD];
        for (u32 k = 0; k < AHEAD; ++k)
            if (i + k * THREADS < end) got[k] = in[i + k * THREADS];
        for (u32 k = 0; k < AHEAD; ++k)
            if (i + k * THREADS < end) out[i + k * THREADS] = got[k];
    }
}

// ---- from a rank to the next ---------------------------------------------

// Leave `n` words for the next rank in a slot of its mailbox, once it has
// taken what that slot held. Done when they are there: the next rank may
// still be busy with those before.
extern "C" __global__ void comm_send(const u32* x, u32 n, u32 per, u32 room, u32 slots, u32 me,
                                     Links l)
{
    const u32 lane = blockIdx.x, t = threadIdx.x, next = me + 1;
    u32* counter = l.turns + TURNS_SEND + lane;
    const u32 turn = *counter + 1;
    const size_t slot = (size_t)((turn & (slots - 1)) * LANES + lane) * room;
    const u32 begin = lane * per;
    const u32 count = begin < n ? min(per, n - begin) : 0;

    const bool free = reach(count_at(l.in[next], TAKEN_AT, lane), turn - slots, next, l);
    if (free) {
        for (u32 i = t; i < count; i += THREADS)
            ((u32*)(l.out[next] + RELAY_AT))[slot + i] = x[begin + i];
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0 && free) {
        *counter = turn;
        *count_at(l.out[next], RELAY_COUNTS_AT, lane) = turn;
    }
}

// Take the `n` words the rank before has left, and say so.
extern "C" __global__ void comm_recv(u32* x, u32 n, u32 per, u32 room, u32 slots, u32 me, Links l)
{
    const u32 lane = blockIdx.x, t = threadIdx.x, before = me - 1;
    u32* counter = l.turns + TURNS_RECV + lane;
    const u32 turn = *counter + 1;
    const size_t slot = (size_t)((turn & (slots - 1)) * LANES + lane) * room;
    const u32 begin = lane * per;
    const u32 count = begin < n ? min(per, n - begin) : 0;

    const bool there = reach(count_at(l.in[before], RELAY_COUNTS_AT, lane), turn, before, l);
    if (there) {
        __threadfence();
        for (u32 i = t; i < count; i += THREADS)
            x[begin + i] = ((const u32*)(l.in[before] + RELAY_AT))[slot + i];
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0 && there) {
        *counter = turn;
        *count_at(l.out[before], TAKEN_AT, lane) = turn;
    }
}
