// The stream mixers' elementwise steps around their two products, for
// `gq.h`'s set: several of `qwen4.h`'s kernels and the activations'
// quantization in one launch each.
//
// A mixer is a normalization, a product down to the bottleneck, an
// activation, a product back up and a gate, and a layer runs two with a
// combine between them. At a decode step each of those is a launch over a
// few thousand floats, so a launch costs more than what it computes, and a
// step runs 81 mixers. The two kernels here do the work of five launches
// of every layer in two, with the arithmetic of the kernels they stand in
// for, operation for operation, so the results are theirs bit for bit:
// `tests/gq_differential` holds them to that.

// One (position, stream) row of the residual into its mixer's input.
//
// With `output` given, the layer's combine first, as `q4_combine` does it:
// the row gains `output[position] * 2 * sigmoid(w)`, `w` at
// `inject[position * inject_stride + inject_offset + stream]`, and is
// stored. Then `q4_stream_norm`: the row's RMSNorm with the stream's row of
// `weight`, into `normalized`. Then, with `y` given, `gq_quantize_q8_1` of
// the normalized row: `y` is `[positions][streams * hidden / 32]` blocks.
//
// The sum of squares is `inverse_rms`'s (`prelude.h`): a thread's elements
// in order by fused multiply-add, a wave's threads by shuffles, the waves
// in order. grid: `positions * streams`. block: 1,024 threads, or the row
// rounded up to whole waves if that is fewer; `hidden` is a multiple of 32
// when `y` is given, so that a wave holds a whole q8_1 block.
extern "C" __global__ void gq_mix_in(float* __restrict__ residual,
                                     const float* __restrict__ output,
                                     const float* __restrict__ inject, long long inject_stride,
                                     int inject_offset, const float* __restrict__ weight,
                                     float* __restrict__ normalized, block_q8_1* __restrict__ y,
                                     int hidden, int streams, float eps) {
  __shared__ float red[32];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int t = row / streams, s = row % streams;
  float* r = residual + (long long)row * hidden;
  float partial = 0.0f;
  if (output) {
    const float* o = output + (long long)t * hidden;
    float w = inject[(long long)t * inject_stride + inject_offset + s];
    w = 2.0f * (1.0f / (1.0f + expf(-w)));
    for (int j = tid; j < hidden; j += blockDim.x) {
      float v = r[j];
      v += o[j] * w;
      r[j] = v;
      partial = fmaf(v, v, partial);
    }
  } else {
    for (int j = tid; j < hidden; j += blockDim.x) {
      const float v = r[j];
      partial = fmaf(v, v, partial);
    }
  }
  for (int o = 16; o > 0; o >>= 1) partial += __shfl_down_sync(0xffffffffu, partial, o);
  if ((tid & 31) == 0) red[tid >> 5] = partial;
  __syncthreads();
  if (tid == 0) {
    const int waves = (blockDim.x + 31) >> 5;
    float total = 0.0f;
    for (int w = 0; w < waves; ++w) total += red[w];
    red[0] = total;
  }
  __syncthreads();
  const float inv = 1.0f / sqrtf(red[0] / (float)hidden + eps);

  const float* gain = weight + (long long)s * hidden;
  float* n = normalized + (long long)row * hidden;
  block_q8_1* blocks = y ? y + (long long)row * (hidden / QK8_1) : nullptr;
  for (int j = tid; j < hidden; j += blockDim.x) {
    const float x = r[j] * inv * gain[j];
    n[j] = x;
    if (blocks) {
      const float amax = gq_wave_max(fabsf(x));
      const float sum = gq_wave_sum(x);
      const float d = amax / 127.0f;
      block_q8_1* out = blocks + (j >> 5);
      out->qs[j & 31] = amax == 0.0f ? (int8_t)0 : (int8_t)roundf(x / d);
      if ((j & 31) == 0) {
        out->ds.x = (half)d;
        out->ds.y = (half)sum;
      }
    }
  }
}

// A mixer's bottleneck, in place, and its q8_1 copy for the product back
// up: `q4_mix_bottleneck` (every element of a position's `row` scaled by
// `inv`, the first `rank` then through a SiLU) and `gq_quantize_q8_1` of
// those `rank`. `y` is `[positions][rank / 32]` blocks. The `row - rank`
// injection weights after the bottleneck are scaled by the block's first
// threads. grid: positions. block: `rank` threads, whole waves, at most
// 1,024 and at least `row - rank`.
extern "C" __global__ void gq_mix_bottleneck_q8(float* __restrict__ lo, block_q8_1* __restrict__ y,
                                                int row, int rank, float inv) {
  const int j = threadIdx.x;
  float* p = lo + (long long)blockIdx.x * row;
  float v = p[j] * inv;
  v = v / (1.0f + expf(-v));
  p[j] = v;
  if (j < row - rank) p[rank + j] = p[rank + j] * inv;
  const float amax = gq_wave_max(fabsf(v));
  const float sum = gq_wave_sum(v);
  const float d = amax / 127.0f;
  block_q8_1* out = y + (long long)blockIdx.x * (rank / QK8_1) + (j >> 5);
  out->qs[j & 31] = amax == 0.0f ? (int8_t)0 : (int8_t)roundf(v / d);
  if ((j & 31) == 0) {
    out->ds.x = (half)d;
    out->ds.y = (half)sum;
  }
}

// The MTP block's input before its projection, one (position, stream) row:
// the position's token embedding RMS-normalized with `enorm` over `hidden`,
// then the stream's `hidden` of the position's trunk residual `h`,
// RMS-normalized with `hnorm` over the whole of its `streams * hidden`
// (llama.cpp qwen4exp.cpp `graph_mtp`: `e_norm` repeated a stream,
// concatenated with `h_norm`). `out` is `[positions][streams][2 * hidden]`.
// grid: `positions * streams`. block: 1,024 threads or `hidden` rounded up
// to whole waves if that is fewer.
extern "C" __global__ void gq_mtp_input(const float* __restrict__ e, const float* __restrict__ h,
                                        const float* __restrict__ enorm,
                                        const float* __restrict__ hnorm, float* __restrict__ out,
                                        int hidden, int streams, float eps) {
  __shared__ float red[32];
  const int row = blockIdx.x, tid = threadIdx.x;
  const int t = row / streams, s = row % streams;
  const long long wide = (long long)hidden * streams;
  const float* er = e + (long long)t * hidden;
  const float* hr = h + (long long)t * wide;
  float pe = 0.0f, ph = 0.0f;
  for (int j = tid; j < hidden; j += blockDim.x) pe = fmaf(er[j], er[j], pe);
  for (long long j = tid; j < wide; j += blockDim.x) ph = fmaf(hr[j], hr[j], ph);
  const float inv_e = 1.0f / sqrtf(gq_block_sum(pe, red) / (float)hidden + eps);
  const float inv_h = 1.0f / sqrtf(gq_block_sum(ph, red) / (float)wide + eps);
  float* o = out + (long long)row * 2 * hidden;
  const float* hs = hr + (long long)s * hidden;
  const float* gain = hnorm + (long long)s * hidden;
  for (int j = tid; j < hidden; j += blockDim.x) {
    o[j] = er[j] * inv_e * enorm[j];
    o[hidden + j] = hs[j] * inv_h * gain[j];
  }
}
