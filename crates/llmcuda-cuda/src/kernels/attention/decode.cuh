// ---------------------------------------------------------------------------
// Flash decoding: one query row, the key range split across blocks.
//
// grid: (path-specific splits, kv_heads) for the split pass, (q_heads,) for
// the combine.
// block: (q_heads / kv_heads) warps, one warp per query head, as above.
//
// ## Why decode needs its own shape
//
// `attn_flash_causal_t1` launches `(n_query, q_heads)`, and decode is
// `n_query == 1`. That is **sixteen blocks on a 72-SM card**: 78% of the
// machine is idle before the eightfold K/V redundancy is even counted. Nothing
// about the query tile can fix that, because there is only one query row to
// tile. The parallelism has to come from the key axis instead.
//
// So each block takes a contiguous slice of the key range and runs the same
// online softmax over just that slice, emitting a partial `(m, l, acc)`. A
// second pass merges the slices. The merge is exact in exact arithmetic:
// writing `gm` for `max_s m_s`,
//
//     sum_s exp(m_s - gm) * acc_s = sum_s sum_{j in s} exp(s_j - gm) * v_j
//     sum_s exp(m_s - gm) * l_s   = sum_s sum_{j in s} exp(s_j - gm)
//
// which are the numerator and denominator a single pass would have built, and
// `gm` is the global maximum because the maximum of the slice maxima is it.
//
// ## Rule 5
//
// Both split counts are host constants, but no slice boundary is. The slice
// width is computed on the device from `*key_offset` and rounded up to a whole `DEC_KT`
// tile, so a tile never straddles a boundary and every block's trip count comes
// from device state alone. Splits past the end of a short window run zero trips
// and write the identity partial — `m = -inf`, `l = 0`, `acc = 0` — which the
// combine folds in as `exp(-inf - gm) = 0`, exactly.
#define DEC_KT 8
#define DEC_WARP_SPLITS 96
#define DEC_MMA_SPLITS 72

// ---------------------------------------------------------------------------
// Flash decoding again, with a warp as the whole split and no shared memory.
//
// grid: (DEC_WARP_SPLITS, kv_heads). block: one warp.
//
// ## Why the kernel below it was not enough
//
// `attn_flash_decode_split` gives a warp one query head, so a warp needs every
// dimension of every key and the tile has to be staged in shared for the eight
// warps of a KV group to share. Measured at a 131,072-key window it moved
// 184.8 GB/s -- 27.5% of this card -- and the reason is arithmetic rather than
// mystery:
//
//   shared per block-tile = 8 warps * 2 * DEC_KT * head_dim * 4 B = 128 KiB
//   DRAM   per block-tile =           2 * DEC_KT * head_dim * 2 B =   8 KiB
//
// At 128 B/cycle the shared traffic is ~1,152 cycles against ~1,224 for the
// DRAM it is meant to be hiding behind. The staging *is* the bottleneck. Two
// cheaper explanations were measured and rejected first: a split count of 144,
// 288, 432 and 576 gives 1.453, 1.453, 1.466, 1.477 ms, so it is not block
// parallelism; and the tile already keeps ~24 KiB in flight per SM against the
// ~4 KiB Little's law asks for, so it is not memory-level parallelism.
//
// That splits sweep varies the resident warps 3.5x at *fixed* total work and
// moves the time 1.7%, which
// rules out a latency bound as surely as it rules out a parallelism one: more
// warps would hide more latency. Invariance to parallelism at fixed work is
// the signature of a saturated per-SM resource, and the sector amplification
// documented at the `wpl == 4` branch below is one.
//
// ## The shape
//
// A lane holds `head_dim/32` **consecutive** dimensions, so the 32 lanes of one
// warp cover a whole key and can load it as one coalesced run straight from
// global -- though only if the load is written as a single wide access; see
// the `wpl == 4` branch below.
// The warp then owns *every* query head of its KV head, reusing that key
// `gqa` times out of registers. K and V are read exactly once each, by exactly
// one warp, and shared memory disappears along with every barrier.
//
// The partition is the point. "One lane per dimension" would also reuse the
// key, but then each of the `gqa * DEC_KT` dot products reduces across 32 lanes
// separately -- eight times the shuffles. Holding `head_dim/32` dims per lane
// makes the inner sum sequential and free, and leaves the shuffle count per
// warp exactly what the staged kernel already paid.
//
// ## Rescaling is rare, not per key
//
// The online softmax rescales when the running maximum moves, which after the
// first few keys is O(log n) of them. Guarding the rescale on `nm != m` costs a
// warp-uniform branch -- the score is identical in every lane after the
// reduction -- and removes both an `expf` and a `head_dim/32`-wide multiply
// from the common path. Without that guard this shape would pay two `expf` per
// key per head where the staged kernel pays one per *tile*.
//
// A warp is simply a finer split, so `attn_flash_decode_combine` merges these
// with the identity it already implements and needs no change.
#define DEC_MAXG 8
// Keys whose loads are issued before any of them is consumed.
#define DEC_KB 1

// `half2` accumulation for `P V` was tried and measured slower -- 1.334 vs
// 1.198 ms at a 131,072-key window, +11.3%, despite compiling to *fewer*
// registers (155 vs 195) and *fewer* static instructions (1,424 vs 1,536).
// `fma.rn.f16x2`/`mul.f16x2` replace the eight-wide fp32 FMA with a four-wide
// f16x2 one straight against the `uint4` load's packed word, no `h2f2` unpack
// needed. That accounting made it look free; the measurement says the
// packing (`F2F`+`PRMT` per head per key, to broadcast the scalar softmax
// weight into a `half2`) costs more than the FMAs it removes, and where that
// cost lands is still open -- `ncu` cannot run on this host. See
// docs/BENCHMARKS.md for the SASS breakdown. Not applied.
__global__ void attn_flash_decode_warp(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* __restrict__ key_offset,
    float scale,
    int n_splits
) {
    int gqa = q_heads / kv_heads;
    int dpl = head_dim >> 5;          // dimensions this lane owns
    int wpl = dpl >> 1;               // packed 32-bit words behind them
    int lane = threadIdx.x;
    int split = blockIdx.x;
    int kvh = blockIdx.y;

    long long n_visible = (long long)(*key_offset) + 1;
    long long per = (n_visible + n_splits - 1) / n_splits;
    long long begin = (long long)split * per;
    long long end = begin + per;
    if (end > n_visible) end = n_visible;

    float qr[DEC_MAXG][ATTN_MAXD];
    float acc[DEC_MAXG][ATTN_MAXD];
    float m[DEC_MAXG], l[DEC_MAXG];
    #pragma unroll
    for (int hh = 0; hh < DEC_MAXG; ++hh) {
        m[hh] = neg_inf();
        l[hh] = 0.0f;
        #pragma unroll
        for (int i = 0; i < ATTN_MAXD; ++i) { qr[hh][i] = 0.0f; acc[hh][i] = 0.0f; }
        if (hh < gqa) {
            const float* qp =
                q + (long long)(kvh * gqa + hh) * (long long)head_dim;
            #pragma unroll
            for (int i = 0; i < ATTN_MAXD; ++i) {
                if (i < dpl) qr[hh][i] = qp[dpl * lane + i];
            }
        }
    }

    // Keys are taken `DEC_KB` at a time with every load issued before any of
    // the arithmetic. The loop bound is a runtime value, so ptxas cannot
    // unroll it and the next key's loads would otherwise wait on this key's
    // registers -- one key in flight per warp, which is the same
    // memory-parallelism bound that held the prefill staging to a third of
    // peak. A batch of `DEC_KB` puts `8 * DEC_KB` requests in flight instead.
    for (long long j0 = begin; j0 < end; j0 += DEC_KB) {
        unsigned kw[DEC_KB][ATTN_MAXD / 2], vw[DEC_KB][ATTN_MAXD / 2];
        #pragma unroll
        for (int jj = 0; jj < DEC_KB; ++jj) {
            long long key = j0 + jj;
            bool live = key < end;
            long long at = (key * (long long)kv_heads + kvh) * (long long)head_dim;
            const unsigned* kp = (const unsigned*)(k + at);
            const unsigned* vp = (const unsigned*)(v + at);
            // A lane owns `wpl` consecutive words, so `kp[wpl * lane + p]` is a
            // stride-`wpl` access across the warp -- not the single `uint4` the
            // partition above describes. At head_dim 256 that is a 16-byte
            // stride: each of the four loads touches all sixteen 32-byte
            // sectors of the 512-byte key and takes four bytes from each, and
            // the four loads then request the same sixteen sectors again. Four
            // times the sector traffic for the same bytes, which caps the
            // kernel near a quarter of peak -- 27.5% was measured.
            //
            // ptxas cannot rescue it: `wpl` comes from the runtime `head_dim`
            // argument, so neither `wpl == 4` nor 16-byte alignment is provable
            // at compile time, and the per-element `p < wpl` predicate blocks
            // vectorisation on its own. `cuobjdump -sass` confirmed the kernel
            // emitted no `LDG.E.128` at all while `attn_flash_causal_mma` in
            // this same file emits two, so the compiler vectorises here when
            // the pattern permits and this pattern did not permit it.
            //
            // Naming the width restores it. `at` is a multiple of `head_dim`,
            // so at head_dim 256 the address is 512-byte aligned and a `uint4`
            // load is legal; lane `l` takes bytes `[16l, 16l+16)`, which is the
            // same eight binary16 dimensions `[8l, 8l+8)` it read before as
            // four strided words. Identical data, one instruction, and the warp
            // now covers 512 contiguous bytes with every sector fully consumed.
            if (wpl == 4) {
                const uint4* kp4 = (const uint4*)kp;
                const uint4* vp4 = (const uint4*)vp;
                uint4 kq = make_uint4(0u, 0u, 0u, 0u);
                uint4 vq = make_uint4(0u, 0u, 0u, 0u);
                if (live) { kq = kp4[lane]; vq = vp4[lane]; }
                kw[jj][0] = kq.x; kw[jj][1] = kq.y;
                kw[jj][2] = kq.z; kw[jj][3] = kq.w;
                vw[jj][0] = vq.x; vw[jj][1] = vq.y;
                vw[jj][2] = vq.z; vw[jj][3] = vq.w;
            } else {
                #pragma unroll
                for (int p = 0; p < (ATTN_MAXD >> 1); ++p) {
                    kw[jj][p] = (live && p < wpl) ? kp[wpl * lane + p] : 0u;
                    vw[jj][p] = (live && p < wpl) ? vp[wpl * lane + p] : 0u;
                }
            }
        }
        #pragma unroll
        for (int jj = 0; jj < DEC_KB; ++jj) {
        if (j0 + jj >= end) break;
        float kk[ATTN_MAXD], vv[ATTN_MAXD];
        #pragma unroll
        for (int p = 0; p < (ATTN_MAXD >> 1); ++p) {
            if (p < wpl) {
                h2f2(kw[jj][p], &kk[2 * p], &kk[2 * p + 1]);
                h2f2(vw[jj][p], &vv[2 * p], &vv[2 * p + 1]);
            }
        }
        #pragma unroll
        for (int hh = 0; hh < DEC_MAXG; ++hh) {
            if (hh < gqa) {
                float part = 0.0f;
                #pragma unroll
                for (int i = 0; i < ATTN_MAXD; ++i) {
                    if (i < dpl) part += qr[hh][i] * kk[i];
                }
                for (int off = 16; off > 0; off >>= 1) {
                    part += __shfl_xor_sync(0xffffffff, part, off);
                }
                // Identical in every lane from here, so the branch below is
                // warp-uniform and the scalars need no broadcast.
                float s = part * scale;
                float nm = fmaxf(m[hh], s);
                if (nm != m[hh]) {
                    float corr = (m[hh] == neg_inf()) ? 0.0f : expf(m[hh] - nm);
                    l[hh] *= corr;
                    #pragma unroll
                    for (int i = 0; i < ATTN_MAXD; ++i) acc[hh][i] *= corr;
                    m[hh] = nm;
                }
                float e = expf(s - nm);
                l[hh] += e;
                #pragma unroll
                for (int i = 0; i < ATTN_MAXD; ++i) {
                    if (i < dpl) acc[hh][i] += e * vv[i];
                }
            }
        }
        }
    }

    #pragma unroll
    for (int hh = 0; hh < DEC_MAXG; ++hh) {
        if (hh < gqa) {
            int h = kvh * gqa + hh;
            float* pa =
                part_acc + ((long long)split * q_heads + h) * (long long)head_dim;
            #pragma unroll
            for (int i = 0; i < ATTN_MAXD; ++i) {
                if (i < dpl) pa[dpl * lane + i] = acc[hh][i];
            }
            if (lane == 0) {
                part_m[split * q_heads + h] = m[hh];
                part_l[split * q_heads + h] = l[hh];
            }
        }
    }
}

__global__ void attn_flash_decode_split(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int q_heads,
    int kv_heads,
    int head_dim,
    const int* __restrict__ key_offset,
    float scale,
    int n_splits
) {
    extern __shared__ float smem[];
    int gqa = q_heads / kv_heads;
    int dpt = head_dim >> 5;
    float* k_sh = smem;                        // DEC_KT * head_dim
    float* v_sh = k_sh + DEC_KT * head_dim;    // DEC_KT * head_dim
    float* s_sh = v_sh + DEC_KT * head_dim;    // gqa * DEC_KT

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nthr = blockDim.x;
    int split = blockIdx.x;
    int kvh = blockIdx.y;
    int h = kvh * gqa + warp;
    float* my_s = s_sh + warp * DEC_KT;

    // Decode's single row sits at absolute position *key_offset and sees keys
    // [0, *key_offset]. Every quantity below is block-uniform, so the barriers
    // in the trip loop are reached by every warp the same number of times.
    long long n_visible = (long long)(*key_offset) + 1;
    long long per = (n_visible + n_splits - 1) / n_splits;
    per = ((per + DEC_KT - 1) / DEC_KT) * DEC_KT;
    long long begin = (long long)split * per;
    long long end = begin + per;
    if (end > n_visible) end = n_visible;

    float qr[ATTN_MAXD];
    const float* qp = q + (long long)h * (long long)head_dim;
    #pragma unroll
    for (int i = 0; i < ATTN_MAXD; ++i) qr[i] = (i < dpt) ? qp[lane + 32 * i] : 0.0f;

    float acc[ATTN_MAXD];
    #pragma unroll
    for (int i = 0; i < ATTN_MAXD; ++i) acc[i] = 0.0f;
    float m = neg_inf();
    float l = 0.0f;

    for (long long j0 = begin; j0 < end; j0 += DEC_KT) {
        int n_this = (int)((end - j0) < (long long)DEC_KT ? (end - j0) : (long long)DEC_KT);
        __syncthreads();
        // Every load for the tile is issued before any of it is stored.
        //
        // Writing straight into shared makes each store depend on the load
        // just above it, which leaves the tile with about one outstanding
        // request per thread at a time; the kernel then waits out the full
        // DRAM latency DEC_KT times per trip instead of once. Landing the
        // whole tile in registers first leaves `2 * DEC_KT` requests in
        // flight, which is what turns this loop from latency-bound into
        // bandwidth-bound. Costs `2 * DEC_KT` registers, which this kernel
        // has because one query row makes `qr` and `acc` a quarter of what
        // the prefill kernel carries.
        // Two dimensions per thread, because they are one 32-bit word in a
        // binary16 cache. Loading them singly would halve the bytes and keep
        // the load count, which measured as a net loss on decode even while it
        // won on prefill.
        int hd2 = head_dim >> 1;
        for (int d2 = tid; d2 < hd2; d2 += nthr) {
            unsigned kreg[DEC_KT];
            unsigned vreg[DEC_KT];
            #pragma unroll
            for (int jj = 0; jj < DEC_KT; ++jj) {
                long long key = j0 + jj;
                bool live = jj < n_this;
                long long at = (key * (long long)kv_heads + kvh) * (long long)head_dim;
                const unsigned* kp = (const unsigned*)(k + at);
                const unsigned* vp = (const unsigned*)(v + at);
                kreg[jj] = live ? kp[d2] : 0u;
                vreg[jj] = live ? vp[d2] : 0u;
            }
            #pragma unroll
            for (int jj = 0; jj < DEC_KT; ++jj) {
                float lo, hi;
                h2f2(kreg[jj], &lo, &hi);
                k_sh[jj * head_dim + 2 * d2] = lo;
                k_sh[jj * head_dim + 2 * d2 + 1] = hi;
                h2f2(vreg[jj], &lo, &hi);
                v_sh[jj * head_dim + 2 * d2] = lo;
                v_sh[jj * head_dim + 2 * d2 + 1] = hi;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int jj = 0; jj < DEC_KT; ++jj) {
            float part = 0.0f;
            #pragma unroll
            for (int i = 0; i < ATTN_MAXD; ++i) {
                if (i < dpt) part += qr[i] * k_sh[jj * head_dim + lane + 32 * i];
            }
            for (int off = 16; off > 0; off >>= 1) {
                part += __shfl_xor_sync(0xffffffff, part, off);
            }
            if (lane == 0) my_s[jj] = part * scale;
        }
        __syncwarp();

        // Serial and ascending over the tile, like every other form here.
        float tmax = neg_inf();
        for (int w = 0; w < n_this; ++w) tmax = fmaxf(tmax, my_s[w]);
        float nm = fmaxf(m, tmax);
        float corr = (m == neg_inf()) ? 0.0f : expf(m - nm);

        float wl = (lane < n_this) ? expf(my_s[lane] - nm) : 0.0f;
        __syncwarp();
        if (lane < DEC_KT) my_s[lane] = wl;
        __syncwarp();

        float lsum = 0.0f;
        for (int w = 0; w < n_this; ++w) lsum += my_s[w];
        l = l * corr + lsum;

        #pragma unroll
        for (int i = 0; i < ATTN_MAXD; ++i) acc[i] *= corr;
        for (int w = 0; w < n_this; ++w) {
            float ww = my_s[w];
            #pragma unroll
            for (int i = 0; i < ATTN_MAXD; ++i) {
                if (i < dpt) acc[i] += ww * v_sh[w * head_dim + lane + 32 * i];
            }
        }
        m = nm;
    }

    float* pa = part_acc + ((long long)split * q_heads + h) * (long long)head_dim;
    #pragma unroll
    for (int i = 0; i < ATTN_MAXD; ++i) {
        if (i < dpt) pa[lane + 32 * i] = acc[i];
    }
    if (lane == 0) {
        part_m[split * q_heads + h] = m;
        part_l[split * q_heads + h] = l;
    }
}

