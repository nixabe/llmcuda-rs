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

typedef unsigned int u32;
typedef unsigned long long u64;

struct Links {
    u64 out[MAX_RANKS];   // the mailbox rank p reads from this rank
    u64 in[MAX_RANKS];    // the mailbox this rank reads from rank p
    u32* turns;           // exchanges done, a count a block
    volatile u32* halt;   // host: not zero once a rank has failed
    volatile u32* late;   // host: the rank this one gave up on, plus one
    u64 patience;         // clocks to wait before that
};

enum { SUM, GATHER, ROOT };

// Waiting that has gone on for a while: whether to stop.
__device__ __noinline__ bool give_up(const volatile u32* halt, volatile u32* late, u64 patience,
                                     long long since, u32 peer)
{
    if (*halt != 0) return true;
    if ((u64)(clock64() - since) < patience) return false;
    *late = peer + 1;
    return true;
}

#define SPINS 1024

// The word rank `peer` sends for exchange `turn`: its value below, the
// exchange it belongs to above. The two arrive together, so there is nothing
// else to wait for.
__device__ __forceinline__ bool take_word(const volatile u64* at, u32 turn, u32 peer,
                                          const Links& l, u32* value)
{
    long long since = 0;
    for (u32 spins = 1;; ++spins) {
        const u64 word = *at;
        if ((u32)(word >> 32) == turn) {
            *value = (u32)word;
            return true;
        }
        if (spins % SPINS == 0) {
            if (since == 0) since = clock64();
            if (give_up(l.halt, l.late, l.patience, since, peer)) return false;
        }
    }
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
        for (u32 i = t; i < count; i += THREADS) {
            const u32 value = own[i];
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
            for (u32 k = 0; k < AHEAD; ++k)
                if (i + k * THREADS < count) got[p][k] = from[k * THREADS];
        }
        for (u32 k = 0; k < AHEAD; ++k) {
            const u32 at = begin + i + k * THREADS;
            if (at >= begin + count) break;
            if (OP == ROOT) x[at] = got[root][k];
            float sum = 0.0f;
            for (u32 p = 0; p < RANKS; ++p) {
                if (OP == SUM) {
                    const float value = __uint_as_float(got[p][k]);
                    sum = p == 0 ? value : sum + value;
                }
                if (OP == GATHER && p != me) x[(size_t)p * each + at] = got[p][k];
            }
            if (OP == SUM) x[at] = __float_as_uint(sum);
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
