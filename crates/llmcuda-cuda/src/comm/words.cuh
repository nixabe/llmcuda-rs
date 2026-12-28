// A word at a time from a kernel of one card to a kernel of another: what the
// ranks' kernels (`links.cuh`), and those of two cards that one thread drives
// (`wire.rs`), wait with.

typedef unsigned int u32;
typedef unsigned long long u64;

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

// The word `peer` sends for exchange `turn`: its value below, the exchange it
// belongs to above. The two arrive together, so there is nothing else to wait
// for.
__device__ __forceinline__ bool take_tagged(const volatile u64* at, u32 turn, u32 peer,
                                            const volatile u32* halt, volatile u32* late,
                                            u64 patience, u32* value)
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
            if (give_up(halt, late, patience, since, peer)) return false;
        }
    }
}

// Where a kernel leaves the words of a message, and where another card's
// takes them: `WireOut` and `WireIn` of `wire.rs`. A turn of zero is none.
struct WireOut {
    u64 at;
    u32 turn, pad;
};
struct WireIn {
    u64 at;
    u32 turn, from;
    volatile u32* halt;
    volatile u32* late;
    u64 patience;
};
__device__ __forceinline__ void wire_put(const WireOut& to, long long i, u32 word)
{
    ((volatile u64*)to.at)[i] = (u64)to.turn << 32 | word;
}
// Words `first`, `first + step` and so on of the message, those of `N` that are
// before `end`. All are asked for before any is waited for.
template <int N>
__device__ __forceinline__ bool wire_get(const WireIn& of, long long first, long long step,
                                         long long end, u32 (&word)[N])
{
    const volatile u64* at = (const volatile u64*)of.at;
    u64 got[N];
#pragma unroll
    for (int j = 0; j < N; ++j) got[j] = first + j * step < end ? at[first + j * step] : 0;
#pragma unroll
    for (int j = 0; j < N; ++j) {
        if (first + j * step >= end) break;
        word[j] = (u32)got[j];
        if ((u32)(got[j] >> 32) != of.turn &&
            !take_tagged(at + first + j * step, of.turn, of.from, of.halt, of.late, of.patience,
                         word + j))
            return false;
    }
    return true;
}
