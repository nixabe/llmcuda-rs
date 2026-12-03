// The generic attention kernel set's decode entry points, for this backend.
//
// `llmcuda-cuda/src/kernels/attention.rs` launches these; its own source is
// CUDA C++ on tensor-core `mma` and inline PTX. What is here is the part of
// that set a one-row call takes at more than one query head a KV head —
// flash decoding, which is what the `inkling2_loop` drafter runs its blocks
// through — written to the same contracts:
//
//   attn_flash_decode_warp        grid (n_splits, kv_heads), one wave a block
//   attn_flash_decode_mma_wpo2/4  grid (blocks <= n_splits, kv_heads),
//                                 2 or 4 waves a block, striding the splits
//
// Each writes, for every split of the visible keys and every query head of
// its KV head, the split's unnormalized weighted value sum, its running
// maximum and its normalizer; `attn_flash_decode_combine` merges them.
//
// The prefill entry points of the set are not here. The launcher loads an
// entry this source lacks as one whose launch fails (`dev::kernel`), so a
// path that would need one says so instead of computing nothing.
//
// The CUDA `mma` decode kernels round their operands to binary16 and
// compensate the query; these accumulate in fp32 throughout, as the CUDA
// warp kernel does, under the names the launcher picks at depth. The split
// boundaries and the partial layout are the launcher's, so the combine sees
// what it sees on CUDA up to the arithmetic of a slice.

#define ATTN_MAXD 8
#define DEC_MAXG 8

__device__ __forceinline__ float attn_neg_inf() { return __int_as_float((int)0xff800000u); }

typedef unsigned int attn_u32x4 __attribute__((ext_vector_type(4)));

// One split of one KV head, by one wave: every query head of the KV head
// against keys `[begin, end)`, each key and value row read once.
//
// A lane holds `head_dim / 32` consecutive dimensions, so the wave covers a
// whole key in one coalesced run and reuses it for each query head out of
// registers. The online softmax rescales only when the running maximum
// moves, which is warp-uniform: the score is the same in every lane after
// the reduction.
__device__ __forceinline__ void attn_decode_slice(
    const float* __restrict__ q, const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int q_heads, int kv_heads,
    int head_dim, float scale, int split, int kvh, int lane, long long begin, long long end) {
  int gqa = q_heads / kv_heads;
  int dpl = head_dim >> 5;  // dimensions this lane owns
  int wpl = dpl >> 1;       // packed 32-bit words behind them

  float qr[DEC_MAXG][ATTN_MAXD];
  float acc[DEC_MAXG][ATTN_MAXD];
  float m[DEC_MAXG], l[DEC_MAXG];
#pragma unroll
  for (int hh = 0; hh < DEC_MAXG; ++hh) {
    m[hh] = attn_neg_inf();
    l[hh] = 0.0f;
#pragma unroll
    for (int i = 0; i < ATTN_MAXD; ++i) {
      qr[hh][i] = 0.0f;
      acc[hh][i] = 0.0f;
    }
    if (hh < gqa) {
      const float* qp = q + (long long)(kvh * gqa + hh) * (long long)head_dim;
#pragma unroll
      for (int i = 0; i < ATTN_MAXD; ++i) {
        if (i < dpl) qr[hh][i] = qp[dpl * lane + i];
      }
    }
  }

  for (long long key = begin; key < end; ++key) {
    long long at = (key * (long long)kv_heads + kvh) * (long long)head_dim;
    const unsigned* kp = (const unsigned*)(k + at);
    const unsigned* vp = (const unsigned*)(v + at);
    unsigned kw[ATTN_MAXD / 2], vw[ATTN_MAXD / 2];
    if (wpl == 4) {
      // Sixteen bytes a lane in one load: the wave reads the 512-byte row
      // as one run.
      attn_u32x4 kq, vq;
      __builtin_memcpy(&kq, kp + 4 * lane, 16);
      __builtin_memcpy(&vq, vp + 4 * lane, 16);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        kw[p] = kq[p];
        vw[p] = vq[p];
      }
    } else if (wpl == 2) {
      unsigned long long kq, vq;
      __builtin_memcpy(&kq, kp + 2 * lane, 8);
      __builtin_memcpy(&vq, vp + 2 * lane, 8);
      kw[0] = (unsigned)kq;
      kw[1] = (unsigned)(kq >> 32);
      vw[0] = (unsigned)vq;
      vw[1] = (unsigned)(vq >> 32);
      kw[2] = kw[3] = vw[2] = vw[3] = 0u;
    } else {
#pragma unroll
      for (int p = 0; p < (ATTN_MAXD >> 1); ++p) {
        kw[p] = (p < wpl) ? kp[wpl * lane + p] : 0u;
        vw[p] = (p < wpl) ? vp[wpl * lane + p] : 0u;
      }
    }
    float kk[ATTN_MAXD], vv[ATTN_MAXD];
#pragma unroll
    for (int p = 0; p < (ATTN_MAXD >> 1); ++p) {
      kk[2 * p] = __llmcuda_h2f((unsigned short)(kw[p] & 0xffffu));
      kk[2 * p + 1] = __llmcuda_h2f((unsigned short)(kw[p] >> 16));
      vv[2 * p] = __llmcuda_h2f((unsigned short)(vw[p] & 0xffffu));
      vv[2 * p + 1] = __llmcuda_h2f((unsigned short)(vw[p] >> 16));
    }
#pragma unroll
    for (int hh = 0; hh < DEC_MAXG; ++hh) {
      if (hh < gqa) {
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < ATTN_MAXD; ++i) {
          if (i < dpl) part = fmaf(qr[hh][i], kk[i], part);
        }
        for (int off = 16; off > 0; off >>= 1) {
          part += __shfl_xor_sync(0xffffffffu, part, off);
        }
        // Identical in every lane from here.
        float s = part * scale;
        float nm = fmaxf(m[hh], s);
        if (nm != m[hh]) {
          float corr = (m[hh] == attn_neg_inf()) ? 0.0f : expf(m[hh] - nm);
          l[hh] *= corr;
#pragma unroll
          for (int i = 0; i < ATTN_MAXD; ++i) acc[hh][i] *= corr;
          m[hh] = nm;
        }
        float e = expf(s - nm);
        l[hh] += e;
#pragma unroll
        for (int i = 0; i < ATTN_MAXD; ++i) {
          if (i < dpl) acc[hh][i] = fmaf(e, vv[i], acc[hh][i]);
        }
      }
    }
  }

#pragma unroll
  for (int hh = 0; hh < DEC_MAXG; ++hh) {
    if (hh < gqa) {
      int h = kvh * gqa + hh;
      float* pa = part_acc + ((long long)split * q_heads + h) * (long long)head_dim;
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

extern "C" {

// grid: (n_splits, kv_heads). block: one wave.
//
// The row sits at absolute position `*key_offset` and sees keys
// `[0, *key_offset]`. A split past the end of a short window writes the
// identity partial: m = -inf, l = 0, acc = 0.
__global__ void attn_flash_decode_warp(
    const float* __restrict__ q, const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int q_heads, int kv_heads,
    int head_dim, const int* __restrict__ key_offset, float scale, int n_splits) {
  int split = blockIdx.x;
  long long n_visible = (long long)(*key_offset) + 1;
  long long per = (n_visible + n_splits - 1) / n_splits;
  long long begin = (long long)split * per;
  long long end = begin + per;
  if (end > n_visible) end = n_visible;
  attn_decode_slice(q, k, v, part_acc, part_m, part_l, q_heads, kv_heads, head_dim, scale, split,
                    (int)blockIdx.y, (int)threadIdx.x, begin, end);
}

}  // extern "C"

// grid: (blocks, kv_heads), blocks <= n_splits. block: `WPO` waves.
//
// `n_splits` is the logical split count; the grid is scheduling. A block
// strides the splits by the grid's width and its waves take them in turn,
// so each split is computed once by one wave whatever the block count.
#define ATTN_DECODE_STRIDED(NAME, WPO)                                                         \
  extern "C" __global__ void NAME(                                                             \
      const float* __restrict__ q, const unsigned short* __restrict__ k,                       \
      const unsigned short* __restrict__ v, float* __restrict__ part_acc,                      \
      float* __restrict__ part_m, float* __restrict__ part_l, int q_heads, int kv_heads,       \
      int head_dim, const int* __restrict__ key_offset, float scale, int n_splits) {           \
    int lane = threadIdx.x & 31;                                                               \
    int wave = threadIdx.x >> 5;                                                               \
    long long n_visible = (long long)(*key_offset) + 1;                                        \
    long long per = (n_visible + n_splits - 1) / n_splits;                                     \
    for (int split = (int)blockIdx.x + (int)gridDim.x * wave; split < n_splits;                \
         split += (int)gridDim.x * (WPO)) {                                                    \
      long long begin = (long long)split * per;                                                \
      long long end = begin + per;                                                             \
      if (end > n_visible) end = n_visible;                                                    \
      attn_decode_slice(q, k, v, part_acc, part_m, part_l, q_heads, kv_heads, head_dim, scale, \
                        split, (int)blockIdx.y, lane, begin, end);                             \
    }                                                                                          \
  }

ATTN_DECODE_STRIDED(attn_flash_decode_mma_wpo2, 2)
ATTN_DECODE_STRIDED(attn_flash_decode_mma_wpo4, 4)
