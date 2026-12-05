// ---- qwen4.rs ---------------------------------------------------------------
//
// `qwen4exp`: the stream mixers, the sigmoid-gated Gated DeltaNet tail, the
// n-gram hash embedding and the sparse-attention indexer.

// RMSNorm over every stream of every position, with a gain per stream and
// channel: row `r` of `x` is stream `r % streams`, and takes row
// `r % streams` of `weight`.
extern "C" __global__ void q4_stream_norm(
    const f32* x, const f32* weight, f32* out, i32 width, i32 streams, f32 eps) {
  f32 inv = inverse_rms(x, width, eps);
  u64 row = (u64)blockIdx.x;
  u64 base = row * (u64)width;
  u64 gain = (row % (u64)streams) * (u64)width;
  i32 j = (i32)threadIdx.x;
  while (j < width) {
    out[base + (u64)j] = x[base + (u64)j] * inv * weight[gain + (u64)j];
    j += (i32)blockDim.x;
  }
}

// The mixer's bottleneck, in place: every element is scaled by `inv`, and
// the first `rank` of each `width`-long row then take a SiLU.
extern "C" __global__ void q4_mix_bottleneck(f32* lo, i64 n, i32 width, i32 rank, f32 inv) {
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  while (i < n) {
    f32 v = lo[(u64)i] * inv;
    i32 col = (i32)(i % (i64)width);
    lo[(u64)i] = col < rank ? v / (1.0f + expf(-v)) : v;
    i += stride;
  }
}

// The mixer's output: per position and channel, the mean over streams of
// `normalized * sigmoid(gate)`, summed in stream order and scaled once.
extern "C" __global__ void q4_mix_gate(
    const f32* xn, const f32* gate, f32* mixed, i64 n, i32 hidden_, i32 streams, f32 inv) {
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  i64 hidden = (i64)hidden_;
  while (i < n) {
    i64 t = i / hidden;
    i64 j = i - t * hidden;
    f32 acc = 0.0f;
    i64 s = 0;
    while (s < (i64)streams) {
      u64 at = (u64)((t * (i64)streams + s) * hidden + j);
      f32 x = xn[at];
      f32 g = gate[at];
      acc += x * (1.0f / (1.0f + expf(-g)));
      s += 1;
    }
    mixed[(u64)i] = acc * inv;
    i += stride;
  }
}

// Add a block's output to every stream: stream `s` of a position gains
// `output * 2 * sigmoid(w)`, with `w` at `inject[position * inject_stride +
// inject_offset + s]`.
extern "C" __global__ void q4_combine(
    f32* residual, const f32* output, const f32* inject, i64 n, i32 hidden_, i32 streams,
    i32 inject_stride, i32 inject_offset) {
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  i64 hidden = (i64)hidden_;
  i64 wide = hidden * (i64)streams;
  while (i < n) {
    i64 t = i / wide;
    i64 within = i - t * wide;
    i64 s = within / hidden;
    i64 j = within - s * hidden;
    f32 w = inject[(u64)(t * (i64)inject_stride + (i64)inject_offset + s)];
    w = 2.0f * (1.0f / (1.0f + expf(-w)));
    residual[(u64)i] += output[(u64)(t * hidden + j)] * w;
    i += stride;
  }
}

// `q4_combine` and the `q4_stream_norm` of what it leaves, in one launch: a
// block adds the output to its stream's row of the residual, then normalizes
// that row. A thread reads back only the elements it wrote, and both halves
// are the two kernels' own arithmetic in their own order.
extern "C" __global__ void q4_combine_norm(
    f32* residual, const f32* output, const f32* inject, const f32* weight, f32* out, i32 width,
    i32 streams, i32 inject_stride, i32 inject_offset, f32 eps) {
  u64 row = (u64)blockIdx.x;
  u64 t = row / (u64)streams;
  u64 s = row % (u64)streams;
  u64 base = row * (u64)width;
  u64 from = t * (u64)width;
  f32 w = inject[t * (u64)inject_stride + (u64)inject_offset + s];
  w = 2.0f * (1.0f / (1.0f + expf(-w)));
  i32 j = (i32)threadIdx.x;
  while (j < width) {
    residual[base + (u64)j] += output[from + (u64)j] * w;
    j += (i32)blockDim.x;
  }
  f32 inv = inverse_rms(residual, width, eps);
  u64 gain = s * (u64)width;
  j = (i32)threadIdx.x;
  while (j < width) {
    out[base + (u64)j] = residual[base + (u64)j] * inv * weight[gain + (u64)j];
    j += (i32)blockDim.x;
  }
}

// RMSNorm and the sigmoid gate that consumes it, in one launch:
// `rms_norm_swiglu_rows` with `sigmoid(gate)` where that has `silu(gate)`.
extern "C" __global__ void q4_rms_norm_sigmoid_rows(
    const f32* x, const f32* weight, const f32* gate, f32* normed, f32* out, i32 width,
    f32 eps) {
  f32 inv = inverse_rms(x, width, eps);
  u64 base = (u64)blockIdx.x * (u64)width;
  i32 j = (i32)threadIdx.x;
  while (j < width) {
    f32 nv = x[base + (u64)j] * inv * weight[(u64)j];
    normed[base + (u64)j] = nv;
    f32 g = gate[base + (u64)j];
    out[base + (u64)j] = (1.0f / (1.0f + expf(-g))) * nv;
    j += (i32)blockDim.x;
  }
}

// One entry of `kvalues_iq4nl` (ggml-common.h), the sixteen values a 4-bit
// IQ4 index selects, a byte each in two words.
__device__ __forceinline__ f32 iq4nl_value(u32 index) {
  // -127 -104 -83 -65 -49 -35 -22 -10 | 1 13 25 38 53 69 89 113
  const u64 LO = 0xF6EADDCFBFAD9881ull;
  const u64 HI = 0x7159453526190D01ull;
  u64 word = (index & 8u) != 0u ? HI : LO;
  return (f32)(i8)(u8)(word >> (8u * (index & 7u)));
}

// Gather and dequantize rows of the IQ4_NL n-gram table: block `b` writes
// table row `rows[b]` to row `b` of `out`.
extern "C" __global__ void q4_engram_gather(
    const u8* table, const i32* rows, f32* out, i32 row_dim) {
  u64 b = (u64)blockIdx.x;
  u64 row_bytes = ((u64)row_dim / 32) * 18;
  const u8* src = table + (u64)rows[b] * row_bytes;
  i32 j = (i32)threadIdx.x;
  while (j < row_dim) {
    const u8* blk = src + ((u64)j / 32) * 18;
    u64 l = (u64)j % 32;
    u32 q = (u32)blk[2 + l % 16];
    u32 index = l >= 16 ? q >> 4 : q & 15u;
    out[b * (u64)row_dim + (u64)j] = load_half_le(blk) * iq4nl_value(index);
    j += (i32)blockDim.x;
  }
}

// The n-gram embedding's gate, per position and stream. Block `r` is
// position `r / streams`, stream `r % streams`.
//
// One departure from the Rust, and it is a barrier, not arithmetic: a
// `__syncthreads()` after each of the first three block reductions, as
// `gdn.rs`'s `normalize_qk_row` has between its two. `block_reduce_sum`
// returns the total from `scratch[0]`, and the next call's first store is
// wave 0's partial into that slot; without a barrier between, wave 0 can
// overwrite the total before the block's other waves have read it. The Rust
// kernel has the same hazard. Here, at 32 waves a block, it was not latent:
// the gate came out at max_abs 0.44 from the reference, and 5.7e-7 with the
// barriers.
extern "C" __global__ void q4_engram_gate(
    const f32* key, const f32* value, const f32* residual, const f32* norm_key,
    const f32* norm_query, const f32* norm_conv, f32* gate, f32* gated, f32* normalized,
    i32 width, i32 streams, f32 eps) {
  u64 row = (u64)blockIdx.x;
  u64 w = (u64)width;
  u64 base = row * w;
  u64 gain = (row % (u64)streams) * w;
  u64 val = (row / (u64)streams) * w;
  u64 step = (u64)blockDim.x;
  u64 first = (u64)threadIdx.x;

  f32 pk = 0.0f;
  f32 pq = 0.0f;
  u64 j = first;
  while (j < w) {
    f32 k = key[base + j];
    f32 q = residual[base + j];
    pk = fmaf(k, k, pk);
    pq = fmaf(q, q, pq);
    j += step;
  }
  f32 inv_k = 1.0f / sqrtf(block_reduce_sum(pk) / (f32)width + eps);
  __syncthreads();
  f32 inv_q = 1.0f / sqrtf(block_reduce_sum(pq) / (f32)width + eps);
  __syncthreads();

  f32 pd = 0.0f;
  j = first;
  while (j < w) {
    f32 k = key[base + j] * inv_k * norm_key[gain + j];
    f32 q = residual[base + j] * inv_q * norm_query[gain + j];
    pd += k * q;
    j += step;
  }
  f32 s = block_reduce_sum(pd) / sqrtf((f32)width);
  __syncthreads();
  f32 sign = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
  f32 g = 1.0f / (1.0f + expf(-(sign * sqrtf(fmaxf(fabsf(s), 1e-6f)))));
  if (first == 0) {
    gate[row] = g;
  }

  f32 pg = 0.0f;
  j = first;
  while (j < w) {
    f32 v = value[val + j] * g;
    gated[base + j] = v;
    pg = fmaf(v, v, pg);
    j += step;
  }
  f32 inv_g = 1.0f / sqrtf(block_reduce_sum(pg) / (f32)width + eps);
  j = first;
  while (j < w) {
    normalized[base + j] = gated[base + j] * inv_g * norm_conv[gain + j];
    j += step;
  }
}

// The n-gram embedding's causal depthwise convolution and its residual add.
// Tap `k` reads `(kernel - 1 - k) * dilation` positions back, from
// `normalized` within this launch and from `history` before it.
extern "C" __global__ void q4_engram_conv(
    const f32* normalized, const f32* history, const f32* weight, const f32* gated,
    f32* residual, f32* conv_out, i64 n, i32 wide_, i32 kernel, i32 dilation) {
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  i64 wide = (i64)wide_;
  i64 carried = ((i64)kernel - 1) * (i64)dilation;
  while (i < n) {
    i64 t = i / wide;
    i64 c = i - t * wide;
    f32 acc = 0.0f;
    i64 k = 0;
    while (k < (i64)kernel) {
      i64 p = t - ((i64)kernel - 1 - k) * (i64)dilation;
      f32 v = p >= 0 ? normalized[(u64)(p * wide + c)]
                     : history[(u64)((carried + p) * wide + c)];
      acc += weight[(u64)(c * (i64)kernel + k)] * v;
      k += 1;
    }
    f32 s = acc / (1.0f + expf(-acc));
    conv_out[(u64)i] = s;
    residual[(u64)i] += gated[(u64)i] + s;
    i += stride;
  }
}

// Advance the convolution history by `tokens` positions: afterwards it holds
// the last `rows` positions of the old history followed by `normalized`.
extern "C" __global__ void q4_engram_advance(
    f32* history, const f32* normalized, i32 tokens, i32 wide, i32 rows) {
  i32 stride = (i32)blockDim.x * (i32)gridDim.x;
  i32 c = (i32)blockIdx.x * (i32)blockDim.x + (i32)threadIdx.x;
  while (c < wide) {
    i32 h = 0;
    while (h < rows) {
      i32 src = h + tokens;
      history[(u64)(h * wide + c)] = src < rows ? history[(u64)(src * wide + c)]
                                                : normalized[(u64)((src - rows) * wide + c)];
      h += 1;
    }
    c += stride;
  }
}

// One rotary pair of the indexer: NEOX pairing (`j` with `j + half`), the
// frequency from the global pair index, as `attn_rope_partial_neox`.
__device__ __forceinline__ void index_rotate(f32* v, i32 half, f64 position, f32 theta) {
  i32 j = 0;
  while (j < half) {
    f64 freq = pow((f64)theta, -2.0 * (f64)j / (f64)(2 * half));
    f64 angle = position * freq;
    f32 sin_a = (f32)sin(angle);
    f32 cos_a = (f32)cos(angle);
    f32 x0 = v[(u64)j];
    f32 x1 = v[(u64)(j + half)];
    v[(u64)j] = x0 * cos_a - x1 * sin_a;
    v[(u64)(j + half)] = x0 * sin_a + x1 * cos_a;
    j += 1;
  }
}

// `x * w / sqrt(mean(x^2) + eps)` over one `d`-wide row, in place, summed in
// index order as the reference sums it.
__device__ __forceinline__ void index_normalize(f32* v, const f32* weight, i32 d, f32 eps) {
  f32 sum = 0.0f;
  i32 j = 0;
  while (j < d) {
    f32 x = v[(u64)j];
    sum += x * x;
    j += 1;
  }
  f32 scale = 1.0f / sqrtf(sum / (f32)d + eps);
  j = 0;
  while (j < d) {
    v[(u64)j] = v[(u64)j] * scale * weight[(u64)j];
    j += 1;
  }
}

// The indexer's block keys for the blocks a pass completes, and the carry
// for the one it leaves open. Thread `i` owns block `p0 / block + i`.
// grid: 1. block: at least `(p0 + t) / block - p0 / block + 1` threads.
extern "C" __global__ void q4_index_pool(
    const f32* raw, f32* partial, f32* pooled, const f32* weight, const i32* first_position,
    i32 t, i32 d, i32 block, f32 eps, i32 rotated, f32 theta) {
  i32 p0 = *first_position;
  i32 first_block = p0 / block;
  i32 complete = (p0 + t) / block - first_block;
  i32 i = (i32)threadIdx.x;
  if (i < complete) {
    i32 b = first_block + i;
    f32* key = pooled + (u64)b * (u64)d;
    i32 j = 0;
    while (j < d) {
      // Members before the pass are in the carry, and only the first block
      // has any.
      f32 sum = i == 0 ? partial[(u64)j] : 0.0f;
      i32 m = 0;
      while (m < block) {
        i32 row = b * block + m - p0;
        if (row >= 0) {
          sum += raw[(u64)row * (u64)d + (u64)j];
        }
        m += 1;
      }
      key[(u64)j] = sum / (f32)block;
      j += 1;
    }
    index_normalize(key, weight, d, eps);
    index_rotate(key, rotated / 2, (f64)(b * block), theta);
  }
  __syncthreads();
  if (i == complete) {
    i32 open = (first_block + complete) * block;
    i32 j = 0;
    while (j < d) {
      f32 sum = complete == 0 ? partial[(u64)j] : 0.0f;
      i32 row = open > p0 ? open - p0 : 0;
      while (row < t) {
        sum += raw[(u64)row * (u64)d + (u64)j];
        row += 1;
      }
      partial[(u64)j] = sum;
      j += 1;
    }
  }
}

// The indexer's queries: each head's row RMS-normalized and rotated to its
// position, in place. grid: (positions, heads). block: 1.
extern "C" __global__ void q4_index_query(
    f32* q, const f32* weight, const i32* first_position, i32 d, f32 eps, i32 rotated,
    f32 theta) {
  u64 row = (u64)blockIdx.x;
  u64 head = (u64)blockIdx.y;
  f32* v = q + (row * (u64)gridDim.y + head) * (u64)d;
  index_normalize(v, weight, d, eps);
  index_rotate(v, rotated / 2, (f64)(*first_position + (i32)row), theta);
}

// The blocks one query reads: the `keep` best-scoring complete blocks
// visible to it, ascending; ties go to the earlier block. The threshold is
// found by bisecting the score's bit pattern.
//
// The Rust reads the scores back through a `u32` view of the same memory;
// here the stored float is reread and its bits taken, which is the same
// value without a type-punned load the compiler may reorder.
//
// grid: (queries,). block: at most 256 threads.
extern "C" __global__ void q4_index_select(
    const f32* queries, const f32* pooled, f32* scores_, i32* out_, const i32* first_position,
    i32 heads, i32 d, i32 block, i32 keep, i32 stride) {
  __shared__ u32 COUNT_A[256];
  __shared__ u32 COUNT_B[256];
  __shared__ u32 TOTAL[2];
  u32* count_a = COUNT_A;
  u32* count_b = COUNT_B;
  u32* total = TOTAL;
  u64 row = (u64)blockIdx.x;
  i32 tid = (i32)threadIdx.x;
  i32 threads = (i32)blockDim.x;
  i32 visible = (*first_position + (i32)row + 1) / block;
  i32* out = out_ + row * (u64)keep;
  if (visible <= keep) {
    i32 b = tid;
    while (b < visible) {
      out[(u64)b] = b;
      b += threads;
    }
    return;
  }
  // Contiguous chunks, so that each thread's selected blocks are a run of
  // the ascending output.
  i32 chunk = (visible + threads - 1) / threads;
  i32 lo = tid * chunk;
  i32 hi = lo + chunk < visible ? lo + chunk : visible;
  f32* scores = scores_ + row * (u64)stride;
  const f32* q = queries + row * (u64)heads * (u64)d;
  f32 scale = 1.0f / sqrtf((f32)d);
  i32 b = lo;
  while (b < hi) {
    const f32* key = pooled + (u64)b * (u64)d;
    f32 score = 0.0f;
    i32 h = 0;
    while (h < heads) {
      const f32* qh = q + (u64)h * (u64)d;
      f32 dot = 0.0f;
      i32 j = 0;
      while (j < d) {
        dot += qh[(u64)j] * key[(u64)j];
        j += 1;
      }
      if (dot > 0.0f) {
        score += dot * scale;
      }
      h += 1;
    }
    scores[(u64)b] = score;
    b += 1;
  }
  // The largest threshold at least `keep` scores reach.
  u32 threshold = 0u;
  i32 bit = 32;
  while (bit > 0) {
    bit -= 1;
    u32 candidate = threshold | (1u << bit);
    u32 n = 0u;
    i32 bb = lo;
    while (bb < hi) {
      if (__float_as_uint(scores[(u64)bb]) >= candidate) {
        n += 1u;
      }
      bb += 1;
    }
    count_a[tid] = n;
    __syncthreads();
    if (tid == 0) {
      u32 sum = 0u;
      i32 c = 0;
      while (c < threads) {
        sum += count_a[c];
        c += 1;
      }
      *total = sum;
    }
    __syncthreads();
    if (*total >= (u32)keep) {
      threshold = candidate;
    }
  }
  // Everything above the threshold is kept, and the earliest of those at it
  // until `keep` are.
  u32 above = 0u;
  u32 at = 0u;
  b = lo;
  while (b < hi) {
    u32 key = __float_as_uint(scores[(u64)b]);
    if (key > threshold) {
      above += 1u;
    } else if (key == threshold) {
      at += 1u;
    }
    b += 1;
  }
  count_a[tid] = above;
  count_b[tid] = at;
  __syncthreads();
  if (tid == 0) {
    u32 all_above = 0u;
    i32 c = 0;
    while (c < threads) {
      all_above += count_a[c];
      c += 1;
    }
    u32 ties = (u32)keep - all_above;
    u32 offset = 0u;
    u32 before = 0u;
    c = 0;
    while (c < threads) {
      u32 above_c = count_a[c];
      u32 at_c = count_b[c];
      u32 after = before + at_c;
      u32 taken = (after < ties ? after : ties) - (before < ties ? before : ties);
      count_a[c] = offset;
      count_b[c] = before;
      offset += above_c + taken;
      before = after;
      c += 1;
    }
    total[1] = ties;
  }
  __syncthreads();
  u32 ties = total[1];
  u32 offset = count_a[tid];
  u32 before = count_b[tid];
  b = lo;
  while (b < hi) {
    u32 key = __float_as_uint(scores[(u64)b]);
    if (key > threshold || (key == threshold && before < ties)) {
      out[(u64)offset] = b;
      offset += 1u;
    }
    if (key == threshold) {
      before += 1u;
    }
    b += 1;
  }
}

// Copy the cache rows one query reads into a dense run: the members of
// `n_blocks` selected blocks, ascending, then the positions from
// `tail_start` on. Grid row `r` writes row `r` of `dst`.
extern "C" __global__ void q4_gather_rows(
    const u16* src_, u16* dst_, const i32* blocks, i32 row_words, i32 n_blocks, i32 block,
    i32 tail_start) {
  i32 r = (i32)blockIdx.x;
  i32 from = r < n_blocks * block ? blocks[(u64)(r / block)] * block + r % block
                                  : tail_start + r - n_blocks * block;
  const u16* src = src_ + (u64)from * (u64)row_words;
  u16* dst = dst_ + (u64)r * (u64)row_words;
  i32 w = (i32)threadIdx.x;
  while (w < row_words) {
    dst[(u64)w] = src[(u64)w];
    w += (i32)blockDim.x;
  }
}
