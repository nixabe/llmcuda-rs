__device__ __forceinline__ unsigned long long attn_slot(
    int z,
    unsigned long long s0, unsigned long long s1,
    unsigned long long s2, unsigned long long s3,
    unsigned long long s4, unsigned long long s5,
    unsigned long long s6, unsigned long long s7
) {
    switch (z) {
        case 0: return s0; case 1: return s1; case 2: return s2; case 3: return s3;
        case 4: return s4; case 5: return s5; case 6: return s6; default: return s7;
    }
}

// Same split arithmetic, with independent sequence pointer slots.
// Pointer slots match the scalar batch API; each z-plane owns one cache.
// MAX_DIM bounds register arrays. The 128 variants also fix address arithmetic;
// Rust dispatch checks head_dim before selecting either specialized entry.
#define K2_MMA_SLOTS \
    , unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3, unsigned long long p4, unsigned long long p5, unsigned long long p6, unsigned long long p7 \
    , unsigned long long k0, unsigned long long k1, unsigned long long k2, unsigned long long k3, unsigned long long k4, unsigned long long k5, unsigned long long k6, unsigned long long k7 \
    , unsigned long long v0, unsigned long long v1, unsigned long long v2, unsigned long long v3, unsigned long long v4, unsigned long long v5, unsigned long long v6, unsigned long long v7
#define K2_MMA_SETUP \
    int seq=blockIdx.z; \
    q+=(long long)seq*q_heads*head_dim; \
    part_acc+=(long long)seq*n_splits*q_heads*head_dim; \
    part_m+=(long long)seq*n_splits*q_heads;part_l+=(long long)seq*n_splits*q_heads; \
    key_offset=(const int*)attn_slot(seq,p0,p1,p2,p3,p4,p5,p6,p7); \
    k=(const unsigned short*)attn_slot(seq,k0,k1,k2,k3,k4,k5,k6,k7); \
    v=(const unsigned short*)attn_slot(seq,v0,v1,v2,v3,v4,v5,v6,v7);
ATTN_DECODE_MMA(attn_flash_decode_mma_k2_batch_wpo2, 2, true, 128, KV_KQ8, KV_VQ8, K2_MMA_SLOTS, K2_MMA_SETUP)
ATTN_DECODE_MMA(attn_flash_decode_mma_k2_batch_wpo4, 4, true, 128, KV_KQ8, KV_VQ8, K2_MMA_SLOTS, K2_MMA_SETUP)
#undef K2_MMA_SLOTS
#undef K2_MMA_SETUP
} // extern C
// Keep the scalar reduction tree while bounding K2's four heads and four
// dimensions per lane. Other geometries retain the generic register bounds.
template<int HD,int GQA>
__device__ __forceinline__ void attn_k2_warp_body(const float* __restrict__ q,const unsigned short* __restrict__ k,const unsigned short* __restrict__ v,float* __restrict__ part_acc,float* __restrict__ part_m,float* __restrict__ part_l,int q_heads,int kv_heads,int head_dim,const int* key_offset,float scale,int n_splits) {
    if(HD)head_dim=HD;
    constexpr int MAXD=HD ? HD/32 : ATTN_MAXD, MAXG=GQA ? GQA : DEC_MAXG;
    int gqa = GQA ? GQA : q_heads / kv_heads;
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

    float qr[MAXG][MAXD];
    float acc[MAXG][MAXD];
    float m[MAXG], l[MAXG];
    #pragma unroll
    for (int hh = 0; hh < MAXG; ++hh) {
        m[hh] = neg_inf();
        l[hh] = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAXD; ++i) { qr[hh][i] = 0.0f; acc[hh][i] = 0.0f; }
        if (hh < gqa) {
            const float* qp =
                q + (long long)(kvh * gqa + hh) * (long long)head_dim;
            #pragma unroll
            for (int i = 0; i < MAXD; ++i) {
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
        unsigned kw[DEC_KB][MAXD / 2], vw[DEC_KB][MAXD / 2];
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
#if KV_KQ8 || KV_VQ8
            // A q8_0 half at head_dim 128: lane `l` owns dimensions
            // [4l, 4l + 4), one word of codes and block l / 8's scale, held
            // in the two slots its binary16 words would use and converted
            // with the arithmetic below.
            if (HD == 128) {
                long long rb = kvq8_row_bytes(kv_heads * 128);
                long long cat = (long long)kvh * 128 + 4 * lane;
                long long sat = (long long)kv_heads * 128 + 2 * (kvh * 4 + (lane >> 3));
                const unsigned char* kr = (const unsigned char*)k + key * rb;
                const unsigned char* vr = (const unsigned char*)v + key * rb;
                if (KV_KQ8) {
                    kw[jj][0] = live ? *(const unsigned*)(kr + cat) : 0u;
                    kw[jj][1] = live ? (unsigned)*(const unsigned short*)(kr + sat) : 0u;
                } else {
                    kw[jj][0] = live ? kp[2 * lane] : 0u;
                    kw[jj][1] = live ? kp[2 * lane + 1] : 0u;
                }
                if (KV_VQ8) {
                    vw[jj][0] = live ? *(const unsigned*)(vr + cat) : 0u;
                    vw[jj][1] = live ? (unsigned)*(const unsigned short*)(vr + sat) : 0u;
                } else {
                    vw[jj][0] = live ? vp[2 * lane] : 0u;
                    vw[jj][1] = live ? vp[2 * lane + 1] : 0u;
                }
            } else
#endif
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
                for (int p = 0; p < MAXD / 2; ++p) {
                    kw[jj][p] = (live && p < wpl) ? kp[wpl * lane + p] : 0u;
                    vw[jj][p] = (live && p < wpl) ? vp[wpl * lane + p] : 0u;
                }
            }
        }
        #pragma unroll
        for (int jj = 0; jj < DEC_KB; ++jj) {
        if (j0 + jj >= end) break;
        float kk[MAXD], vv[MAXD];
#if KV_KQ8 || KV_VQ8
        if (HD == 128) {
            unsigned kx[2] = {kw[jj][0], kw[jj][1]}, vx[2] = {vw[jj][0], vw[jj][1]};
            if (KV_KQ8) kvq8_dequant4(kw[jj][0], (unsigned short)kw[jj][1], &kx[0], &kx[1]);
            if (KV_VQ8) kvq8_dequant4(vw[jj][0], (unsigned short)vw[jj][1], &vx[0], &vx[1]);
            h2f2(kx[0], &kk[0], &kk[1]);
            h2f2(kx[1], &kk[2], &kk[3]);
            h2f2(vx[0], &vv[0], &vv[1]);
            h2f2(vx[1], &vv[2], &vv[3]);
        } else
#endif
        {
        #pragma unroll
        for (int p = 0; p < MAXD / 2; ++p) {
            if (p < wpl) {
                h2f2(kw[jj][p], &kk[2 * p], &kk[2 * p + 1]);
                h2f2(vw[jj][p], &vv[2 * p], &vv[2 * p + 1]);
            }
        }
        }
        #pragma unroll
        for (int hh = 0; hh < MAXG; ++hh) {
            if (hh < gqa) {
                float part = 0.0f;
                #pragma unroll
                for (int i = 0; i < MAXD; ++i) {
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
                    for (int i = 0; i < MAXD; ++i) acc[hh][i] *= corr;
                    m[hh] = nm;
                }
                float e = expf(s - nm);
                l[hh] += e;
                #pragma unroll
                for (int i = 0; i < MAXD; ++i) {
                    if (i < dpl) acc[hh][i] += e * vv[i];
                }
            }
        }
        }
    }

    #pragma unroll
    for (int hh = 0; hh < MAXG; ++hh) {
        if (hh < gqa) {
            int h = kvh * gqa + hh;
            float* pa =
                part_acc + ((long long)split * q_heads + h) * (long long)head_dim;
            #pragma unroll
            for (int i = 0; i < MAXD; ++i) {
                if (i < dpl) pa[dpl * lane + i] = acc[hh][i];
            }
            if (lane == 0) {
                part_m[split * q_heads + h] = m[hh];
                part_l[split * q_heads + h] = l[hh];
            }
        }
    }
}
extern "C" {
__global__ void attn_flash_decode_warp_k2_batch(
    const float* __restrict__ q,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int q_heads,
    int kv_heads,
    int head_dim,
    float scale,
    int n_splits,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3, unsigned long long p4, unsigned long long p5, unsigned long long p6, unsigned long long p7,
    unsigned long long k0, unsigned long long k1, unsigned long long k2, unsigned long long k3, unsigned long long k4, unsigned long long k5, unsigned long long k6, unsigned long long k7,
    unsigned long long v0, unsigned long long v1, unsigned long long v2, unsigned long long v3, unsigned long long v4, unsigned long long v5, unsigned long long v6, unsigned long long v7
) {
    int seq=blockIdx.z;
    q+=(long long)seq*q_heads*head_dim;
    part_acc+=(long long)seq*n_splits*q_heads*head_dim;
    part_m+=(long long)seq*n_splits*q_heads;part_l+=(long long)seq*n_splits*q_heads;
    const int* key_offset=(const int*)attn_slot(seq,p0,p1,p2,p3,p4,p5,p6,p7);
    const unsigned short* k=(const unsigned short*)attn_slot(seq,k0,k1,k2,k3,k4,k5,k6,k7);
    const unsigned short* v=(const unsigned short*)attn_slot(seq,v0,v1,v2,v3,v4,v5,v6,v7);
    attn_k2_warp_body<0,0>(q,k,v,part_acc,part_m,part_l,q_heads,kv_heads,head_dim,key_offset,scale,n_splits);
}
__global__ void attn_flash_decode_warp_k2_128_batch(
    const float* __restrict__ q,
    float* __restrict__ part_acc,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int q_heads,
    int kv_heads,
    int head_dim,
    float scale,
    int n_splits,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3, unsigned long long p4, unsigned long long p5, unsigned long long p6, unsigned long long p7,
    unsigned long long k0, unsigned long long k1, unsigned long long k2, unsigned long long k3, unsigned long long k4, unsigned long long k5, unsigned long long k6, unsigned long long k7,
    unsigned long long v0, unsigned long long v1, unsigned long long v2, unsigned long long v3, unsigned long long v4, unsigned long long v5, unsigned long long v6, unsigned long long v7
) {
    int seq=blockIdx.z;
    q+=(long long)seq*q_heads*head_dim;
    part_acc+=(long long)seq*n_splits*q_heads*head_dim;
    part_m+=(long long)seq*n_splits*q_heads;part_l+=(long long)seq*n_splits*q_heads;
    const int* key_offset=(const int*)attn_slot(seq,p0,p1,p2,p3,p4,p5,p6,p7);
    const unsigned short* k=(const unsigned short*)attn_slot(seq,k0,k1,k2,k3,k4,k5,k6,k7);
    const unsigned short* v=(const unsigned short*)attn_slot(seq,v0,v1,v2,v3,v4,v5,v6,v7);
    attn_k2_warp_body<128,4>(q,k,v,part_acc,part_m,part_l,q_heads,kv_heads,head_dim,key_offset,scale,n_splits);
}
__global__ void attn_flash_decode_warp_k2_128(const float* __restrict__ q,const unsigned short* __restrict__ k,const unsigned short* __restrict__ v,float* __restrict__ part_acc,float* __restrict__ part_m,float* __restrict__ part_l,int q_heads,int kv_heads,int head_dim,const int* key_offset,float scale,int n_splits){attn_k2_warp_body<128,4>(q,k,v,part_acc,part_m,part_l,q_heads,kv_heads,head_dim,key_offset,scale,n_splits);}

}
