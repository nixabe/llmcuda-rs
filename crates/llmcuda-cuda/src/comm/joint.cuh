// A sum over the ranks inside another kernel, ahead of which `links.cuh` and
// this are compiled: the kernel's blocks each send their share of a value,
// go on with what does not need the others', and take the sum when they
// come to it. It saves the launch of a sum's own.
//
// The exchange is `comm.cu`'s of a word at a time, with counts and a part of
// the mailbox to itself: a count belongs to the words a block has, and the
// blocks here are smaller. What it says of blocks that wait holds here too.
// A kernel has at most JOINT_BLOCKS blocks of JOINT_THREADS threads.

struct Joint {
    Links links;
    u32 me;
};

struct JointSum {
    const Joint& j;
    u32 block, i, turn;

    // For block `block` of the launch, on every thread of it.
    __device__ __forceinline__ JointSum(const Joint& joint, u32 block)
        : j(joint), block(block), i(block * JOINT_THREADS + threadIdx.x)
    {
        turn = j.links.turns[TURNS_JOINT + block] + 1;
    }

    __device__ __forceinline__ u32 at() const { return (turn & 1) * JOINT_SLOT + i; }

    // Give the other ranks this thread's word.
    __device__ __forceinline__ void send(float mine) const
    {
        const u64 word = (u64)turn << 32 | __float_as_uint(mine);
        for (u32 p = 0; p < RANKS; ++p)
            if (p != j.me) ((volatile u64*)(j.links.out[p] + JOINT_AT))[at()] = word;
    }

    // The sum of all ranks' words, taken in the order of the ranks on each
    // of them, so that all have the same bits. False once one has failed.
    __device__ __forceinline__ bool take(float mine, float* sum) const
    {
        for (u32 p = 0; p < RANKS; ++p) {
            u32 value = __float_as_uint(mine);
            if (p != j.me &&
                !take_word((const volatile u64*)(j.links.in[p] + JOINT_AT) + at(), turn, p,
                           j.links, &value))
                return false;
            *sum = p == 0 ? __uint_as_float(value) : *sum + __uint_as_float(value);
        }
        return true;
    }

    // Count the exchange, behind a `__syncthreads` that is behind `send`.
    __device__ __forceinline__ void done() const
    {
        if (threadIdx.x == 0) j.links.turns[TURNS_JOINT + block] = turn;
    }
};
