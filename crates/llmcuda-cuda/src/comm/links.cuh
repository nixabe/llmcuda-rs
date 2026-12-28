// What a rank's kernels know of the others, and how one waits for another's
// word. For the collectives' own kernels (`comm.cu`) and for those that do
// an exchange on the way (`joint.cuh`). Behind `words.cuh`.

struct Links {
    u64 out[MAX_RANKS];   // the mailbox rank p reads from this rank
    u64 in[MAX_RANKS];    // the mailbox this rank reads from rank p
    u32* turns;           // exchanges done, a count a block
    volatile u32* halt;   // host: not zero once a rank has failed
    volatile u32* late;   // host: the rank this one gave up on, plus one
    u64 patience;         // clocks to wait before that
};

// The word rank `peer` sends for exchange `turn`.
__device__ __forceinline__ bool take_word(const volatile u64* at, u32 turn, u32 peer,
                                          const Links& l, u32* value)
{
    return take_tagged(at, turn, peer, l.halt, l.late, l.patience, value);
}
