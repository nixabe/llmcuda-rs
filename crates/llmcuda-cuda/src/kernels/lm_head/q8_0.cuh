#define ARGMAX_THREADS 256
#define LM_HEAD_STAGE_BLOCKS 16
#define LM_HEAD_STAGE_U4 ((LM_HEAD_STAGE_BLOCKS * 34) / 16)
#define LM_HEAD_STAGE_PER_LANE ((LM_HEAD_STAGE_U4 + 31) / 32)

// Reinterpret two little-endian bytes as an IEEE half and widen to float.
//
// Copied verbatim from `kernels/dequant.rs`. NVRTC compiles from a string
// with no include path, so <cuda_fp16.h> is unreachable and `__half2float`
// is not available; `cvt.f32.f16` is the same hardware conversion it lowers
// to, which is what makes the widening bit-identical to the host's.
__device__ __forceinline__ float load_half_le(const unsigned char* p) {
    unsigned short bits = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(bits));
    return f;
}

// One warp per RT adjacent vocabulary rows; BT tokens share the pass.
//
// grid.x  : ceil(vocab / (warps_per_block * RT))
// blockDim: (32, warps_per_block)
//
// RT is the register tile over rows the module docs name as the next lever
// past the batch tile: past BT = 1 the activation loads scale with BT while
// the weight read does not, so a second row per warp lets one `float4`
// activation load feed two rows' FMAs and halves the activation-pipe traffic
// per weight element. The weight traffic itself is unchanged — different
// rows are different bytes — which is why RT tiles the *activation* cost
// only. RT > 1 requires `vocab % RT == 0` (the launch path checks it), so
// every row of a warp's group is live together and no per-row guard is
// needed inside the loop.
//
// `weight` is the raw Q8_0 tensor exactly as it appears in the GGUF file,
// [vocab][hidden] with hidden fastest-varying (GGUF dims [2048, 248320]), so
// row v starts at v * (hidden/32) * 34 and is contiguous.
//
// `hidden_states` is [max_tokens][hidden_dim] and `logits` is
// [max_tokens][vocab]; `token_base` selects this tile's slice of both. The
// tile is a *host* decision, not a device-side gate as in `moe.rs` — the LM
// head has no indirection to build and runs once per step rather than once
// per layer, and at decode the token count is fixed by the step shape, so
// the launch sequence is constant across replays of a given shape.
//
// The dequant prologue is `moe.rs`'s `q8_0_element`, specialized to the
// sequential walk: the delta is loaded once per block instead of once per
// element, and the operand order `(float)q * d` is preserved because that is
// what makes the weight bit-identical to the scalar reference.
//
// THE ALIGNMENT STAGE is the reason this kernel is not a plain byte-load
// loop, and it is worth 1.9x on real hardware -- see the module docs for the
// measurement. Global memory is read only through 16-byte `uint4` loads at
// 32-byte-aligned addresses, into a per-warp shared-memory buffer; the
// 34-byte-granular unpacking then happens against shared memory, where
// alignment costs nothing.
template <int BT, int RT>
__device__ __forceinline__ void lm_head_rows(
    const unsigned char* __restrict__ weight,
    const float* __restrict__ hidden_states,
    int hidden_dim,
    int vocab,
    int token_base,
    float* __restrict__ logits
) {
    // One staging buffer per warp: LM_HEAD_STAGE_U4 uint4 (544 B) per row.
    // Declared as uint4 rather than unsigned char so the array's 16-byte
    // alignment is a property of its type, which is what every vector load
    // and store below depends on.
    extern __shared__ uint4 lm_head_stage[];

    int row = (blockIdx.x * blockDim.y + threadIdx.y) * RT;
    int lane = threadIdx.x;
    uint4* s4 = lm_head_stage + threadIdx.y * (LM_HEAD_STAGE_U4 * RT);
    const unsigned char* mine = (const unsigned char*)s4;

    // Uniform across the warp: blockDim.x is exactly one warp, so `row`
    // depends only on threadIdx.y. The early return therefore never strands
    // a lane inside a warp barrier or the shuffle reduction below -- and it
    // is the reason the staging buffer is per warp rather than per block: a
    // block-wide barrier behind this return would hang. At RT > 1 the launch
    // path guarantees `vocab % RT == 0`, so the whole group is live or the
    // whole group is past the end -- there is no partially live warp.
    if (row >= vocab) return;

    int nblocks = hidden_dim >> 5;
    const uint4* g4[RT];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        g4[rt] = (const uint4*)(weight + (long long)(row + rt) * nblocks * 34);
    }
    const float* x = hidden_states + (long long)token_base * hidden_dim;

    // Four consecutive elements per lane, eight lanes per Q8_0 block, four
    // blocks per warp iteration. See the module docs: this is what turns the
    // activation read into one `float4` per lane -- 512 contiguous bytes per
    // warp instruction, the widest a load can be -- instead of four separate
    // scalar loads, and it amortizes the block's delta over four elements.
    int blk = lane >> 3;
    int sub = lane & 7;

    float acc[RT * BT];
    #pragma unroll
    for (int t = 0; t < RT * BT; ++t) acc[t] = 0.0f;

    // LM_HEAD_STAGE_BLOCKS * 34 = 544 bytes = 34 uint4 per warp per stage.
    // 544 is a multiple of 32, and a row starts at a multiple of
    // (hidden/32)*34 which is also a multiple of 32, so every stage begins at
    // a 32-byte boundary and the 32-lane uint4 load below covers exactly 16
    // whole sectors. Nothing is fetched that is not used.
    //
    // `hidden` is validated to be a multiple of 32 * LM_HEAD_STAGE_BLOCKS at
    // construction, so the last stage is never ragged and no load runs past
    // the row.
    //
    // The stage is double-buffered *through registers*, which is what
    // hand-rolled prefetch looks like on a part with no `cp.async`: the
    // global loads for segment s+1 are issued immediately after segment s is
    // published to shared memory, so their DRAM latency overlaps segment s's
    // arithmetic instead of stalling in front of it. Keeping the second
    // buffer in registers rather than in shared memory costs two `uint4` per
    // lane and leaves the shared footprint at one segment.
    uint4 pre[RT][LM_HEAD_STAGE_PER_LANE];
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (int k = 0; k < LM_HEAD_STAGE_PER_LANE; ++k) {
            int i = lane + k * 32;
            if (i < LM_HEAD_STAGE_U4) pre[rt][k] = g4[rt][i];
        }
    }

    for (int seg = 0; seg < nblocks; seg += LM_HEAD_STAGE_BLOCKS) {
        #pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            #pragma unroll
            for (int k = 0; k < LM_HEAD_STAGE_PER_LANE; ++k) {
                int i = lane + k * 32;
                if (i < LM_HEAD_STAGE_U4) s4[rt * LM_HEAD_STAGE_U4 + i] = pre[rt][k];
            }
        }
        __syncwarp();

        int next = seg + LM_HEAD_STAGE_BLOCKS;
        if (next < nblocks) {
            #pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                const uint4* src = g4[rt] + (next / LM_HEAD_STAGE_BLOCKS) * LM_HEAD_STAGE_U4;
                #pragma unroll
                for (int k = 0; k < LM_HEAD_STAGE_PER_LANE; ++k) {
                    int i = lane + k * 32;
                    if (i < LM_HEAD_STAGE_U4) pre[rt][k] = src[i];
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < LM_HEAD_STAGE_BLOCKS; r += 4) {
            int j = ((seg + r + blk) << 5) + 4 * sub;
            // One `float4` per token per group, loaded before the row loop so
            // all RT rows' FMAs feed from the same registers. This is the
            // whole point of the row tile: the activation read no longer
            // scales with RT while the weight read (which does scale) is the
            // part DRAM was already paying for.
            float4 xv[BT];
            #pragma unroll
            for (int t = 0; t < BT; ++t) {
                // 16-byte aligned: `hidden_dim` is a multiple of 512 and `j`
                // a multiple of 4, and the base allocation is 256-aligned.
                xv[t] = *(const float4*)(x + (long long)t * hidden_dim + j);
            }
            #pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                const unsigned char* bp = mine + rt * (LM_HEAD_STAGE_U4 * 16) + (r + blk) * 34;
                float d = load_half_le(bp);

                // The four quants as two 16-bit shared loads. `bp` inherits
                // the staging buffer's 16-byte alignment through a 34-byte
                // block stride, and `2 + 4*sub` is even, so the address is
                // 2-byte aligned -- but never reliably 4-byte aligned, which
                // is why this is two `ushort` loads and not one `uint`. The
                // high byte is narrowed through `unsigned char` first so that
                // the int8 quant sign-extends rather than taking an
                // implementation-defined conversion from a value above 127.
                const unsigned short* qp = (const unsigned short*)(bp + 2 + 4 * sub);
                unsigned short p0 = qp[0];
                unsigned short p1 = qp[1];
                // Operand order `(float)q * d` throughout, exactly as in
                // `moe.rs`'s q8_0_element; reassociating to `d * q` rounds
                // differently and costs bit-identical weights.
                float w0 = (float)(signed char)(unsigned char)(p0 & 0xFF) * d;
                float w1 = (float)(signed char)(unsigned char)(p0 >> 8) * d;
                float w2 = (float)(signed char)(unsigned char)(p1 & 0xFF) * d;
                float w3 = (float)(signed char)(unsigned char)(p1 >> 8) * d;

                #pragma unroll
                for (int t = 0; t < BT; ++t) {
                    acc[rt * BT + t] += w0 * xv[t].x + w1 * xv[t].y + w2 * xv[t].z + w3 * xv[t].w;
                }
            }
        }
        // The next stage overwrites what the loop above is still reading.
        __syncwarp();
    }

    // 32 lane subtotals -> one. Five shuffles per token per row and no
    // barrier of any kind: the warp is the whole reduction domain, which is
    // the second reason a row is owned by a warp rather than by a block.
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        #pragma unroll
        for (int t = 0; t < BT; ++t) {
            float v = acc[rt * BT + t];
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, off);
            }
            if (lane == 0) {
                logits[(long long)(token_base + t) * vocab + row + rt] = v;
            }
        }
    }
}

// One entry point per batch tile. The tile is a template parameter and not a
// runtime argument on purpose: `acc[]` must live in registers, and a
// register array cannot be indexed by a loop whose bound the compiler does
// not know. A runtime bound would either spill `acc` to local memory or, if
// unrolled to MAX_BATCH_TILE with a `t < batch` predicate, issue eight times
// the loads and FMAs for a decode step that needs one -- about 0.5 ms of
// issue against a 0.8 ms DRAM floor, i.e. enough to stop being
// bandwidth-bound.
//
// Every tile from 1 to 8 gets an entry point, not just the powers of two.
// Eight extra kernels is eight extra template instantiations in one NVRTC
// compile; the alternative costs a whole extra 540 MB pass on the decode
// batches that are most common. A greedy power-of-two decomposition would
// serve 3 tokens as 2+1 and 7 as 4+2+1 -- two and three passes over the
// weights for batches that fit in one.
#define LM_HEAD_ENTRY(NAME, BT)                                             \
extern "C" __global__ void NAME(                                            \
    const unsigned char* __restrict__ weight,                               \
    const float* __restrict__ hidden_states,                                \
    int hidden_dim,                                                         \
    int vocab,                                                              \
    int token_base,                                                         \
    float* __restrict__ logits                                              \
) {                                                                         \
    lm_head_rows<BT, 1>(weight, hidden_states, hidden_dim, vocab,           \
                        token_base, logits);                                \
}

LM_HEAD_ENTRY(lm_head_gemv_b1, 1)
LM_HEAD_ENTRY(lm_head_gemv_b2, 2)
LM_HEAD_ENTRY(lm_head_gemv_b3, 3)
LM_HEAD_ENTRY(lm_head_gemv_b4, 4)
LM_HEAD_ENTRY(lm_head_gemv_b5, 5)
LM_HEAD_ENTRY(lm_head_gemv_b6, 6)
LM_HEAD_ENTRY(lm_head_gemv_b7, 7)
LM_HEAD_ENTRY(lm_head_gemv_b8, 8)

// The row-tiled decode entry points. Only the three-token tile gets them:
// that is the N=3 batched decode shape, the one place the profile shows the
// activation-pipe cost (2.22 ms against a 0.92 ms weight-read floor,
// docs/BENCHMARKS.md). Row arithmetic and order are identical to
// the RT=1 instantiations -- only the number of accumulators in flight
// differs -- so `b3r2`/`b3r4` against three `b1` launches must be
// bit-identical, and the differential test asserts exactly that.
#define LM_HEAD_ENTRY_RT(NAME, BT, RT)                                      \
extern "C" __global__ void NAME(                                            \
    const unsigned char* __restrict__ weight,                               \
    const float* __restrict__ hidden_states,                                \
    int hidden_dim,                                                         \
    int vocab,                                                              \
    int token_base,                                                         \
    float* __restrict__ logits                                              \
) {                                                                         \
    lm_head_rows<BT, RT>(weight, hidden_states, hidden_dim, vocab,          \
                         token_base, logits);                               \
}

LM_HEAD_ENTRY_RT(lm_head_gemv_b3r2, 3, 2)
LM_HEAD_ENTRY_RT(lm_head_gemv_b3r4, 3, 4)

