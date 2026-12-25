// What a rank's kernels know of the others, and how one waits for another's
// word. For the collectives' own kernels (`comm.cu`) and for those that do
// an exchange on the way (`joint.cuh`).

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
