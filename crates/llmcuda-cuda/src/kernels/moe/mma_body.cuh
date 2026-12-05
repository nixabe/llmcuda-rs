// Write one slot's weighted contribution, or nothing at all if the slot is
// padding.
//
// The sentinel is exactly `valid_tokens * top_k`
// (`llmcuda_kernels::moe::dispatch::padding_sentinel`), so `flat >= numel` is
// the padding test and `flat` is a valid index into `topk_weights` whenever
// it passes.
__device__ __forceinline__ void store_slot_contribution(
    float* __restrict__ partial, const float* __restrict__ topk_weights,
    int flat, int numel, int hidden, int h, float s
) {
    if (flat >= numel) return;
    partial[(long long)flat * hidden + h] = topk_weights[flat] * s;
}

#define MOE_MMA_WARPS 8
#define MOE_MMA_N     8
#define MOE_MMA_ROWS  (MOE_MMA_WARPS * MOE_MMA_N)
// Slots staged per block. `block_size` must not exceed this; the Rust side
// checks it, because a larger dispatch block would silently drop its tail.
//
// 64, not 32: this kernel is bandwidth-bound on the *weight* tile it stages
// (see `MOE_MMA_BLOCKS_PER_SM` below), so the arithmetic intensity that
// matters is how many dispatch slots share one staged weight tile before it
// is discarded. Doubling `M` halves the weight-tile loads per routed token
// for any expert with enough traffic to fill more than one tile, at the
// cost of the occupancy `MOE_MMA_BLOCKS_PER_SM` gives up to make room for
// the wider `sa`/`sas`/`rows` tiles. See "Widening M on the routed-expert
// MMA kernels" in docs/BENCHMARKS.md for the traffic argument and the
// measurement against the occupancy loss.
#define MOE_MMA_M     64
#define MOE_MMA_MF    (MOE_MMA_M / 8)
// Contraction staged per trip: one Q6_K *half*, which is the unit the format's
// `ql`/`qh` split is addressed in. Half a superblock rather than a whole one
// halves the shared footprint for no extra loop overhead.
#define MOE_MMA_KC    128

// Bytes per staged activation row.
//
// 144 and not `MOE_MMA_KC`. A 128-byte row stride is exactly 32 shared banks,
// and the fragment load `sa + (mf * 8 + arow) * stride + kk + quad` varies
// `arow` over eight rows and `quad` over four words -- so with a 32-word
// stride all eight rows land on the same four banks and every one of these
// loads is an **eight-way conflict**, on the kernel that is a quarter of
// prefill. 144 bytes is 36 words and `36 mod 32 = 4`, so row `i` starts four
// banks along from row `i - 1` and the eight rows tile the 32 banks exactly
// once. The sixteen wasted bytes a row buy a conflict-free load.
#define MOE_MMA_ASTRIDE (MOE_MMA_KC + 16)

// Bytes per staged weight row: 64 of `ql`, then 32 of `qh` at offset 64.
//
// 112 and not the 96 the payload needs. The operand load varies the row over
// eight values and the word within a row over four, so a conflict-free stride
// has to send each row exactly four banks along from the last: **the stride in
// words must be 4 mod 32**. 112 bytes is 28 words, `28 * i mod 32` walks
// 0, 28, 24, ..., 4, and the four words each row contributes fill the gaps, so
// the warp's 32 lanes tile the 32 banks exactly once.
//
// 96 is 24 words and `gcd(24, 32) = 8`, which collapses the eight rows into
// four bank groups -- a two-way conflict. 100 was the first fix and only
// spread the rows: 25 is coprime with 32 so the eight row bases are distinct,
// but they are not four apart, and three of the eight collided once the word
// offset was added. Worth about nothing next to
// `MOE_MMA_ASTRIDE`, and kept because it is the shape that is provably right
// rather than the shape that happened to measure the same.
#define MOE_MMA_WSTRIDE 112
// Bytes per staged scale row: 8 int8 sub-scales, then the fp32 superblock
// delta at offset 8 (which is where the 4-byte alignment requirement lands).
#define MOE_MMA_SSTRIDE 16

// Two blocks per SM, asked for explicitly.
//
// This kernel is bandwidth-bound, not compute-bound: at 512 tokens it moves
// 470 MB of Q6_K per layer and issues about 5% of the card's int8 throughput
// doing it, so what it needs from the scheduler is loads in flight, and what
// puts loads in flight is resident warps. At `MOE_MMA_M` 32 its shared
// footprint was 21,760 bytes and three blocks fit Turing's 65,536 with 256
// to spare. At `MOE_MMA_M` 64 -- see that constant's own comment for why --
// the footprint is 27,136 bytes: three would need 81,408, past the ceiling,
// so the occupancy target drops to two (54,272, with 11,264 to spare) and
// ptxas is told to fit registers for two blocks rather than three.
//
// The second argument is the one that matters. The first is redundant with the
// launch's `block_dim` and is stated so the pair cannot drift apart silently.
#define MOE_MMA_BLOCKS_PER_SM 2

// Bytes per staged weight row: MOE_MMA_KC quants, then one fp32 scale per 32
// at offset MOE_MMA_KC.
//
// 144 is 36 words, and the eight rows a warp reads land on banks
// `4r + (quad/4)` — thirty-two distinct banks across the warp, no conflict.
#define MOE_MMA_DSTRIDE (MOE_MMA_KC + (MOE_MMA_KC / 32) * 4)

// Three blocks per SM, for the same reason the gate/up kernel asks for two.
// Q8_0 stages one weight tile rather than two, so at `MOE_MMA_M` 32 this
// kernel's footprint was 14,720 bytes and four fit in 65,536 with room left;
// at `MOE_MMA_M` 64 it is 20,224 bytes, four would need 80,896 past the
// ceiling, and three fits with 4,864 to spare.
#define MOE_DOWN_BLOCKS_PER_SM 3

// The routed-expert MMA bodies, templated on the dispatch-slot ceiling
// `M` (and its accumulator-array size `MF`, always `M/8`) so the two
// occupancy targets below -- `M` 32 at three blocks/SM, `M` 64 at two --
// compile from one written body instead of two hand-kept copies of ~300
// lines of staging and MMA logic apiece. Outside `extern "C"` like every
// other template in this file (`tile_gemm_pair` above): a template needs
// C++ linkage, and neither body is ever looked up by name from the host --
// only the `__global__` wrappers just inside `extern "C"` below are.
template<int M, int MF, bool FUSE_IQ = false>
__device__ __forceinline__ void
moe_expert_ffn_mma_impl(
    const unsigned char* __restrict__ gate_q,
    const unsigned char* __restrict__ up_q,
    const signed char* __restrict__ xq,
    const float* __restrict__ xscale,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    float* __restrict__ inter,
    signed char* __restrict__ iq,
    float* __restrict__ iq_scales
) {
    unsigned char* swg = (unsigned char*)llmcuda_shared;
    unsigned char* swu = swg + MOE_MMA_ROWS * MOE_MMA_WSTRIDE;
    unsigned char* ssg = swu + MOE_MMA_ROWS * MOE_MMA_WSTRIDE;
    unsigned char* ssu = ssg + MOE_MMA_ROWS * MOE_MMA_SSTRIDE;
    signed char*   sa  = (signed char*)(ssu + MOE_MMA_ROWS * MOE_MMA_SSTRIDE);
    float*         sas = (float*)(sa + M * MOE_MMA_ASTRIDE);
    long long*     rows = (long long*)(sas + M * (MOE_MMA_KC / 32));

    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    int numel = (*valid_tokens) * top_k;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int r0   = blockIdx.x * MOE_MMA_ROWS;

    if (tid < M) {
        int flat = tid < block_size
            ? sorted_token_ids[(long long)blk * block_size + tid]
            : numel;
        // The activation *row*, not a byte offset: this tile indexes int8.
        rows[tid] = flat < numel ? (long long)(flat / top_k) : -1;
    }
    __syncthreads();

    // Lane roles. The operand split (stride 4) and the accumulator split
    // (stride 2) are different, which is the characteristic MMA trap: `nload`
    // is the row this lane *loads* an operand for, `ccol` the two columns it
    // *owns* in the accumulator. They are not the same rows.
    int nload = warp * MOE_MMA_N + (lane >> 2);
    int arow  = lane >> 2;
    int quad  = (lane & 3) * 4;
    int ccol  = warp * MOE_MMA_N + (lane & 3) * 2;

    long long ebase = (long long)e * intermediate * hidden;
    int kblocks = hidden >> 5;

    float accg[MF][2];
    float accu[MF][2];
    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) {
        accg[mf][0] = 0.0f; accg[mf][1] = 0.0f;
        accu[mf][0] = 0.0f; accu[mf][1] = 0.0f;
    }

    for (int kc = 0; kc < hidden; kc += MOE_MMA_KC) {
        __syncthreads();

        // Stage the weights. This is the whole point of the rewrite: read
        // straight from global in the fragment layout and consecutive lanes
        // land on rows `hidden` elements apart, so every four-byte operand
        // costs a full 32-byte sector and eight-ninths of the fetch is
        // thrown away. Here a warp walks one row's bytes contiguously — one
        // sector per 32 lanes — and the scatter happens in shared, which has
        // no coalescing to lose.
        // Eight rows per instruction, not one row per four.
        //
        // A warp stages exactly the eight rows it will compute with, and the
        // lane split is `row = lane & 7`, `chunk = lane >> 3`. That does two
        // things at once. The global side becomes `int4`: with the device
        // stride padded to 224 every field of every superblock is 16-byte
        // aligned, so 8 rows x 64 bytes of `ql` is one load where the 210-byte
        // file layout forced 16-bit loads and eight of them. The shared side
        // becomes conflict-free: a 128-bit store is serviced eight lanes at a
        // time and those eight lanes hold eight *different* rows, so with a
        // stride of 28 words -- `28 mod 32 = -4` -- each lane's four banks sit
        // four along from the last and the eight tile the 32 banks exactly.
        //
        // Staging measured 32 ms of this kernel's 62 and stayed that expensive
        // with every byte already in L1, so what it cost was the count of
        // loads. Four per row per matrix becomes four per *eight* rows.
        int half = (kc >> 7) & 1;
        {
            int jq = lane & 7;
            int c4 = lane >> 3;
            int rq = warp * MOE_MMA_N + jq;
            int nq = r0 + rq;
            int live = nq < intermediate;
            long long iq = ebase + (long long)nq * hidden + kc;
            const unsigned char* gq = gate_q + (iq >> 8) * Q6K_SB;
            const unsigned char* uq = up_q   + (iq >> 8) * Q6K_SB;

            if (live) {
                *(uint4*)(swg + rq * MOE_MMA_WSTRIDE + c4 * 16) =
                    *(const uint4*)(gq + half * 64 + c4 * 16);
                *(uint4*)(swu + rq * MOE_MMA_WSTRIDE + c4 * 16) =
                    *(const uint4*)(uq + half * 64 + c4 * 16);
                if (lane < 16) {
                    *(uint4*)(swg + rq * MOE_MMA_WSTRIDE + 64 + c4 * 16) =
                        *(const uint4*)(gq + 128 + half * 32 + c4 * 16);
                    *(uint4*)(swu + rq * MOE_MMA_WSTRIDE + 64 + c4 * 16) =
                        *(const uint4*)(uq + 128 + half * 32 + c4 * 16);
                }
            }
            if (lane < 8) {
                if (live) {
                    *(uint2*)(ssg + rq * MOE_MMA_SSTRIDE) =
                        *(const uint2*)(gq + 192 + half * 8);
                    *(uint2*)(ssu + rq * MOE_MMA_SSTRIDE) =
                        *(const uint2*)(uq + 192 + half * 8);
                    *(float*)(ssg + rq * MOE_MMA_SSTRIDE + 8) =
                        half_bits_to_float(*(const unsigned short*)(gq + 208));
                    *(float*)(ssu + rq * MOE_MMA_SSTRIDE + 8) =
                        half_bits_to_float(*(const unsigned short*)(uq + 208));
                } else {
                    // A row past `intermediate` contributes nothing, and
                    // zeroing the *scale* is enough to guarantee that without
                    // zeroing 96 bytes of quants: every product it feeds is
                    // multiplied by it.
                    *(float*)(ssg + rq * MOE_MMA_SSTRIDE + 8) = 0.0f;
                    *(float*)(ssu + rq * MOE_MMA_SSTRIDE + 8) = 0.0f;
                }
            }
        }

        // Stage the activations as words: `hidden` and `MOE_MMA_KC` are
        // multiples of 4, so every one of these is aligned. A padding slot
        // stages zeros, which makes its products exactly zero and keeps the
        // inner loop branch-free.
        for (int idx = tid; idx < M * (MOE_MMA_KC / 4); idx += blockDim.x) {
            int m  = idx / (MOE_MMA_KC / 4);
            int k4 = (idx % (MOE_MMA_KC / 4)) * 4;
            long long row = rows[m];
            unsigned int v = row >= 0
                ? *(const unsigned int*)(xq + row * hidden + kc + k4)
                : 0u;
            *(unsigned int*)(sa + m * MOE_MMA_ASTRIDE + k4) = v;
        }
        for (int idx = tid; idx < M * (MOE_MMA_KC / 32); idx += blockDim.x) {
            int m  = idx / (MOE_MMA_KC / 32);
            int kb = idx % (MOE_MMA_KC / 32);
            long long row = rows[m];
            sas[m * (MOE_MMA_KC / 32) + kb] =
                row >= 0 ? xscale[row * kblocks + (kc >> 5) + kb] : 0.0f;
        }
        __syncthreads();

        // Hoisted: the superblock delta moves once per staged half, not once
        // per sub-block.
        float dg0 = *(const float*)(ssg + ccol * MOE_MMA_SSTRIDE + 8);
        float dg1 = *(const float*)(ssg + (ccol + 1) * MOE_MMA_SSTRIDE + 8);
        float du0 = *(const float*)(ssu + ccol * MOE_MMA_SSTRIDE + 8);
        float du1 = *(const float*)(ssu + (ccol + 1) * MOE_MMA_SSTRIDE + 8);

        // Two 16-wide sub-blocks per trip, because 32 is the span one
        // activation scale covers and that is what lets the pair share a
        // single conversion to float.
        //
        // # Why the loop is shaped around `I2F`
        //
        // The obvious inner loop converts each MMA result to float and scales
        // it there: four accumulators times four activation fragments is
        // sixteen `I2F` per 16 elements of contraction, plus four more for the
        // sub-scales. SASS says 20 of the loop's 105 instructions were `I2F`,
        // and on Turing integer-to-float runs on the conversion pipe at a
        // quarter of the FMA pipe's rate -- so those 20 cost as much as the
        // other 85 together, in a kernel that is a quarter of prefill.
        //
        // The sub-scale is an int8 and the MMA result is at most
        // `32 * 127 * 16 = 65,024`, so their product fits in 23 bits and the
        // two sub-blocks' products sum to at most 16.5 M. Accumulating *that*
        // in int32 is exact, needs one `IMAD` per sub-block, and leaves one
        // conversion per accumulator per 32 elements where there were four.
        // The int8 sub-scales never become floats at all.
        //
        // The float arithmetic that remains is `(float)acc * (dx * d)`, where
        // `d` is the superblock delta hoisted above and `dx` the activation
        // scale for these 32 elements. That is one rounding per pair of
        // sub-blocks where scaling each MMA result separately takes three;
        // `tests/forward_pass.rs` gates the result against llama.cpp's own
        // activations.
        for (int kk = 0; kk < MOE_MMA_KC; kk += 32) {
            unsigned int bg[2], bu[2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int rp  = kk + 16 * h + quad;
                int grp = rp >> 5;
                int l   = rp & 31;
                int shift = 2 * grp;
                // `l` is a multiple of 4 and the shared stride is too, so these
                // are aligned word loads where the equivalent global reads had to
                // be assembled byte by byte: Q6_K's 210-byte block stride leaves
                // no alignment to rely on, but a layout this kernel chose does.
                unsigned int qlg = *(const unsigned int*)(
                    swg + nload * MOE_MMA_WSTRIDE + ((grp & 1) ? l + 32 : l));
                unsigned int qhg = *(const unsigned int*)(
                    swg + nload * MOE_MMA_WSTRIDE + 64 + l);
                unsigned int qlu = *(const unsigned int*)(
                    swu + nload * MOE_MMA_WSTRIDE + ((grp & 1) ? l + 32 : l));
                unsigned int qhu = *(const unsigned int*)(
                    swu + nload * MOE_MMA_WSTRIDE + 64 + l);

                // Four Q6_K codes to four signed bytes with no per-element work
                // at all. Every step below acts on all four lanes of the word at
                // once, and none of them can carry a bit across a byte boundary:
                //
                //   nibble   `(q >> 4) & 0x0F0F0F0F` takes bits 4..7 of each byte
                //   high two `(qh >> shift) & 0x03030303`, shift <= 6, so bits
                //            shift..shift+1 of each byte and no further
                //   bias     Q6_K stores `raw - 32` in offset binary, and offset
                //            binary *is* two's complement with the sign bit
                //            flipped -- so `^ 0x20` converts all four codes at
                //            once, leaving a 6-bit signed value per byte
                //   extend   bit 5 is now the sign; copying it into bits 6 and 7
                //            with two shifted ORs widens all four to int8
                //
                // Nine word operations per matrix where the per-element loop
                // needed about forty, on the kernel that is 25% of prefill. The
                // byte patterns are identical, so the MMA sees the same operands
                // it always did.
                unsigned int tg = ((((grp < 2) ? qlg : (qlg >> 4)) & 0x0F0F0F0Fu)
                    | (((qhg >> shift) & 0x03030303u) << 4)) ^ 0x20202020u;
                unsigned int tu = ((((grp < 2) ? qlu : (qlu >> 4)) & 0x0F0F0F0Fu)
                    | (((qhu >> shift) & 0x03030303u) << 4)) ^ 0x20202020u;
                unsigned int sg = tg & 0x20202020u;
                unsigned int su = tu & 0x20202020u;
                bg[h] = tg | (sg << 1) | (sg << 2);
                bu[h] = tu | (su << 1) | (su << 2);
            }

            int sub = kk >> 4;
            int cg0[2], cg1[2], cu0[2], cu1[2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                cg0[h] = (signed char)ssg[ccol * MOE_MMA_SSTRIDE + sub + h];
                cg1[h] = (signed char)ssg[(ccol + 1) * MOE_MMA_SSTRIDE + sub + h];
                cu0[h] = (signed char)ssu[ccol * MOE_MMA_SSTRIDE + sub + h];
                cu1[h] = (signed char)ssu[(ccol + 1) * MOE_MMA_SSTRIDE + sub + h];
            }

            #pragma unroll
            for (int mf = 0; mf < MF; ++mf) {
                float dx = sas[(mf * 8 + arow) * (MOE_MMA_KC / 32) + (kk >> 5)];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    unsigned int a = *(const unsigned int*)(
                        sa + (mf * 8 + arow) * MOE_MMA_ASTRIDE + kk + 16 * h + quad);
                    int g0 = 0, g1 = 0, u0 = 0, u1 = 0;
                    asm volatile(
                        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                        "{%0,%1}, {%2}, {%3}, {%0,%1};"
                        : "+r"(g0), "+r"(g1) : "r"(a), "r"(bg[h]));
                    asm volatile(
                        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                        "{%0,%1}, {%2}, {%3}, {%0,%1};"
                        : "+r"(u0), "+r"(u1) : "r"(a), "r"(bu[h]));
                    accg[mf][0] += (float)g0 * dx * (dg0 * (float)cg0[h]);
                    accg[mf][1] += (float)g1 * dx * (dg1 * (float)cg1[h]);
                    accu[mf][0] += (float)u0 * dx * (du0 * (float)cu0[h]);
                    accu[mf][1] += (float)u1 * dx * (du1 * (float)cu1[h]);
                }
            }
        }
    }

    // The k-loop's own barriers sit at the TOP of each staging trip, so
    // nothing orders the last trip's consume phase against what comes next.
    // The FUSE_IQ tile below reuses the staging allocation, and without this
    // barrier a warp that finished its fragments early overwrites staged
    // weight and activation bytes a sibling warp is still contracting. The
    // corruption pattern follows the block schedule, so it changes with the
    // pass width and reads as flattening error. The non-fused instantiation
    // writes only to global `inter` and needs no barrier here.
    if constexpr (FUSE_IQ) {
        __syncthreads();
    }

    // SwiGLU, written exactly as `llmcuda_kernels::norm::silu`: x / (1 + exp(-x)),
    // not the algebraically equal x * sigmoid(x). Padding slots are dropped
    // rather than written, which is what lets `moe_expert_down` treat an
    // unwritten `inter` row as unreachable instead of as zero.
    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) {
        int m = mf * 8 + arow;
        if (m < block_size && rows[m] >= 0) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int n = r0 + ccol + j;
                if (n < intermediate) {
                    float g = (j == 0) ? accg[mf][0] : accg[mf][1];
                    float u = (j == 0) ? accu[mf][0] : accu[mf][1];
                    float act = g / (1.0f + expf(-g));
                    float v = act * u;
                    if constexpr (FUSE_IQ) {
                        // The contraction staging is dead here. Reuse its
                        // allocation as one complete [M, 64] output tile so
                        // each 32-column Q8 block can reduce its absmax in a
                        // warp without a global fp32 round trip.
                        ((float*)llmcuda_shared)[m * MOE_MMA_ROWS + ccol + j] = v;
                    } else {
                        inter[((long long)blk * block_size + m) * intermediate + n] = v;
                    }
                }
            }
        }
    }

    if constexpr (FUSE_IQ) {
        __syncthreads();
        float* tile = (float*)llmcuda_shared;
        // One warp owns one contiguous 32-column quantization block at a
        // time. There are M*2 such blocks in this 64-column output tile.
        for (int qb = warp; qb < M * 2; qb += MOE_MMA_WARPS) {
            int m = qb >> 1;
            if (m >= block_size || rows[m] < 0) continue;
            int qg = qb & 1;
            float v = tile[m * MOE_MMA_ROWS + qg * 32 + lane];
            float a = fabsf(v);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, off));
            float d = a > 0.0f ? a / 127.0f : 1.0f;
            float inv = a > 0.0f ? 127.0f / a : 0.0f;
            int qv = (int)rintf(v * inv);
            qv = qv < -127 ? -127 : (qv > 127 ? 127 : qv);
            long long slot = (long long)blk * block_size + m;
            int n = r0 + qg * 32 + lane;
            iq[slot * intermediate + n] = (signed char)qv;
            if (lane == 0)
                iq_scales[slot * (intermediate / 32) + (n >> 5)] = d;
        }
    }
}

template<int M, int MF>
__device__ __forceinline__ void
moe_expert_down_mma_impl(
    const unsigned char* __restrict__ down_q,
    const signed char* __restrict__ iq,
    const float* __restrict__ iscale,
    const float* __restrict__ topk_weights,
    const int* __restrict__ sorted_token_ids,
    const int* __restrict__ expert_ids,
    const int* __restrict__ valid_tokens,
    int top_k,
    int block_size,
    int hidden,
    int intermediate,
    float* __restrict__ partial
) {
    unsigned char* sw  = (unsigned char*)llmcuda_shared;
    signed char*   sa  = (signed char*)(sw + MOE_MMA_ROWS * MOE_MMA_DSTRIDE);
    float*         sas = (float*)(sa + M * MOE_MMA_ASTRIDE);
    long long*     rows = (long long*)(sas + M * (MOE_MMA_KC / 32));
    int*           slot_flat = (int*)(rows + M);

    int blk = blockIdx.y;
    int e = expert_ids[blk];
    if (e < 0) return;
    int numel = (*valid_tokens) * top_k;

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int r0   = blockIdx.x * MOE_MMA_ROWS;

    if (tid < M) {
        int m = tid;
        int flat = m < block_size
            ? sorted_token_ids[(long long)blk * block_size + m]
            : numel;
        slot_flat[m] = flat;
        // The `inter` row, which is the *slot* index and not the token index:
        // the ffn kernel wrote one row per dispatch slot.
        rows[m] = flat < numel ? (long long)blk * block_size + m : -1;
    }
    __syncthreads();

    int nload = warp * MOE_MMA_N + (lane >> 2);
    int arow  = lane >> 2;
    int quad  = (lane & 3) * 4;
    int ccol  = warp * MOE_MMA_N + (lane & 3) * 2;

    // [hidden x intermediate] per expert — GGUF `[intermediate, hidden, experts]`.
    long long ebase = (long long)e * hidden * intermediate;
    int kblocks = intermediate >> 5;

    float acc[MF][2];
    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) { acc[mf][0] = 0.0f; acc[mf][1] = 0.0f; }

    for (int kc = 0; kc < intermediate; kc += MOE_MMA_KC) {
        __syncthreads();

        for (int r = warp; r < MOE_MMA_ROWS; r += MOE_MMA_WARPS) {
            int n = r0 + r;
            if (n < hidden) {
                const unsigned char* src =
                    down_q + ((ebase + (long long)n * intermediate + kc) >> 5) * 34;
                // Each trip reads 32 bytes contiguous within one block, so the
                // fetch coalesces even though the block stride does not let it
                // be a word load.
                // Two bytes per lane. The quants of a Q8_0 block start at
                // byte 2 of a 34-byte block, so they are even-aligned and
                // never word-aligned; 16-bit is the widest legal load, and it
                // halves the instructions this copy costs.
                for (int t = lane * 2; t < MOE_MMA_KC; t += 64) {
                    *(unsigned short*)(sw + r * MOE_MMA_DSTRIDE + t) =
                        *(const unsigned short*)(src + (t >> 5) * 34 + 2 + (t & 31));
                }
                if (lane < (MOE_MMA_KC / 32)) {
                    // One 16-bit load, not `load_half_le`'s two 8-bit ones: a
                    // Q8_0 block starts on an even byte, so the fp16 scale at
                    // its head is 2-byte aligned even though the 34-byte
                    // stride never makes it 4-byte aligned. Staging is what
                    // this kernel spends its time on, and this is one of the
                    // four loads a row was costing.
                    *(float*)(sw + r * MOE_MMA_DSTRIDE + MOE_MMA_KC + lane * 4) =
                        half_bits_to_float(*(const unsigned short*)(src + lane * 34));
                }
            } else if (lane < (MOE_MMA_KC / 32)) {
                // Zeroing the scale is enough: every product it feeds is
                // multiplied by it.
                *(float*)(sw + r * MOE_MMA_DSTRIDE + MOE_MMA_KC + lane * 4) = 0.0f;
            }
        }

        for (int idx = tid; idx < M * (MOE_MMA_KC / 4); idx += blockDim.x) {
            int m  = idx / (MOE_MMA_KC / 4);
            int k4 = (idx % (MOE_MMA_KC / 4)) * 4;
            long long row = rows[m];
            unsigned int v = row >= 0
                ? *(const unsigned int*)(iq + row * intermediate + kc + k4)
                : 0u;
            *(unsigned int*)(sa + m * MOE_MMA_ASTRIDE + k4) = v;
        }
        for (int idx = tid; idx < M * (MOE_MMA_KC / 32); idx += blockDim.x) {
            int m  = idx / (MOE_MMA_KC / 32);
            int kb = idx % (MOE_MMA_KC / 32);
            long long row = rows[m];
            sas[m * (MOE_MMA_KC / 32) + kb] =
                row >= 0 ? iscale[row * kblocks + (kc >> 5) + kb] : 0.0f;
        }
        __syncthreads();

        for (int kk = 0; kk < MOE_MMA_KC; kk += 16) {
            unsigned int b = *(const unsigned int*)(
                sw + nload * MOE_MMA_DSTRIDE + kk + quad);

            // One Q8_0 scale spans 32 contraction elements, so it is the same
            // for this k-step and the next.
            int sb = kk >> 5;
            float w0 = *(const float*)(
                sw + ccol * MOE_MMA_DSTRIDE + MOE_MMA_KC + sb * 4);
            float w1 = *(const float*)(
                sw + (ccol + 1) * MOE_MMA_DSTRIDE + MOE_MMA_KC + sb * 4);

            #pragma unroll
            for (int mf = 0; mf < MF; ++mf) {
                unsigned int a = *(const unsigned int*)(
                    sa + (mf * 8 + arow) * MOE_MMA_ASTRIDE + kk + quad);
                int d0 = 0, d1 = 0;
                asm volatile(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
                    "{%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(d0), "+r"(d1) : "r"(a), "r"(b));
                float dx = sas[(mf * 8 + arow) * (MOE_MMA_KC / 32) + sb];
                acc[mf][0] += (float)d0 * dx * w0;
                acc[mf][1] += (float)d1 * dx * w1;
            }
        }
    }

    #pragma unroll
    for (int mf = 0; mf < MF; ++mf) {
        int m = mf * 8 + arow;
        if (m < block_size) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int n = r0 + ccol + j;
                if (n < hidden) {
                    store_slot_contribution(
                        partial, topk_weights, slot_flat[m], numel, hidden, n,
                        (j == 0) ? acc[mf][0] : acc[mf][1]);
                }
            }
        }
    }
}

