// ---- inkling.rs -------------------------------------------------------------
//
// `inkling2_loop`: the embedding gather, depth mixing, loop controllers,
// short convolutions, head clipping, relative-position attention and the
// expert glue around the grouped GEMMs.

// Token rows of a Q8_0 (`bf16 == 0`) or bf16 embedding table as fp32.
// grid: (ceil(hidden / block), tokens).
extern "C" __global__ void ink_embed(
    const u8* table, const i32* ids, f32* out, i32 hidden, i32 bf16) {
  i64 i = (i64)(blockIdx.x * blockDim.x + threadIdx.x);
  i64 t = (i64)blockIdx.y;
  if (i >= (i64)hidden) {
    return;
  }
  i64 row = (i64)ids[(u64)t];
  f32 v;
  if (bf16 != 0) {
    const u8* p = table + (u64)((row * (i64)hidden + i) * 2);
    v = __uint_as_float((((u32)p[0]) | ((u32)p[1] << 8)) << 16);
  } else {
    const u8* block = table + (u64)((row * ((i64)hidden / 32) + i / 32) * 34);
    v = (f32)(i8)block[2 + (u64)(i % 32)] * load_half_le(block);
  }
  out[(u64)(t * (i64)hidden + i)] = v;
}

// `out[t][j] = sum_i w[j][i] * x[t][i]`, fp32, ascending i, each product
// fused into the running sum. grid: (ceil(rows / block), tokens).
extern "C" __global__ void ink_linear(
    const f32* w, const f32* x, f32* out, i32 rows, i32 k, i32 ldx) {
  i64 j = (i64)(blockIdx.x * blockDim.x + threadIdx.x);
  i64 t = (i64)blockIdx.y;
  if (j >= (i64)rows) {
    return;
  }
  const f32* wr = w + (u64)(j * (i64)k);
  const f32* xr = x + (u64)(t * (i64)ldx);
  f32 acc = 0.0f;
  for (u64 i = 0; i < (u64)k; i += 1) {
    acc = fmaf(wr[i], xr[i], acc);
  }
  out[(u64)(t * (i64)rows + j)] = acc;
}

// Attention over the depth: each state row is RMS-normalized (epsilon 1e-6),
// scored against each query at `1 / sqrt(n)`, and the queries'
// softmax-weighted sums of the normalized states are written out.
//
// `stack` is `[states][tokens][n]`, `queries` `[queries][n]`, `out`
// `[queries][tokens][n]`; states <= 8 and queries <= 4. grid: (tokens), 256
// threads, dynamic shared memory of one f32 per warp.
__device__ __forceinline__ void ink_mix_body(
    const f32* stack, const f32* queries, f32* out, i32 n, i32 states, i32 n_queries,
    i32 tokens);
extern "C" __global__ void ink_mix(
    const f32* stack, const f32* queries, f32* out, i32 n, i32 states, i32 n_queries,
    i32 tokens) {
  ink_mix_body(stack, queries, out, n, states, n_queries, tokens);
}

// `ink_mix` for several sets of queries over the same stack at once: group
// `blockIdx.y` reads queries `[group][queries][n]` and writes out
// `[group][queries][tokens][n]`, each block exactly as `ink_mix`'s. This
// backend's own entry, with no Rust counterpart: a decode step's loop
// messages are a mix of one bank for each of a pass's layers, and a launch
// of `ink_mix` at a handful of rows is a handful of blocks on an idle card.
// grid: (tokens, groups), as `ink_mix` otherwise.
extern "C" __global__ void ink_mix_groups(
    const f32* stack, const f32* queries, f32* out, i32 n, i32 states, i32 n_queries,
    i32 tokens) {
  const i64 group = (i64)blockIdx.y;
  ink_mix_body(stack, queries + group * (i64)n_queries * (i64)n,
               out + group * (i64)n_queries * (i64)tokens * (i64)n, n, states, n_queries,
               tokens);
}

__device__ __forceinline__ void ink_mix_body(
    const f32* stack, const f32* queries, f32* out, i32 n, i32 states, i32 n_queries,
    i32 tokens) {
  // The most states blended and the most queries answered.
  const u64 MIX_STATES = 8;
  const u64 MIX_QUERIES = 4;
  // Iterations whose loads are issued together.
  const i32 MIX_AHEAD = 8;
  __shared__ f32 INV[MIX_STATES];
  __shared__ f32 COEF[MIX_STATES * MIX_QUERIES];
  i32 tid = (i32)threadIdx.x;
  i32 step = (i32)blockDim.x;
  i64 t = (i64)blockIdx.x;
  i64 plane = (i64)tokens * (i64)n;
  for (i32 s = 0; s < states; s += 1) {
    const f32* row = stack + (u64)((i64)s * plane + t * (i64)n);
    f32 partial = 0.0f;
    i32 i = tid;
    // Loads a batch ahead of the sum they feed, as in inkling_decode.h.
    while (i + (MIX_AHEAD - 1) * step < n) {
      f32 v[MIX_AHEAD];
      for (i32 b = 0; b < MIX_AHEAD; b += 1) v[b] = row[i + b * step];
      for (i32 b = 0; b < MIX_AHEAD; b += 1) partial = fmaf(v[b], v[b], partial);
      i += MIX_AHEAD * step;
    }
    for (; i < n; i += step) {
      f32 v = row[i];
      partial = fmaf(v, v, partial);
    }
    f32 total = block_reduce_sum(partial);
    if (tid == 0) {
      INV[(u64)s] = 1.0f / sqrtf(total / (f32)n + 1e-6f);
    }
  }
  f32 scale = 1.0f / sqrtf((f32)n);
  for (i32 q = 0; q < n_queries; q += 1) {
    const f32* query = queries + (u64)((i64)q * (i64)n);
    for (i32 s = 0; s < states; s += 1) {
      const f32* row = stack + (u64)((i64)s * plane + t * (i64)n);
      f32 partial = 0.0f;
      i32 i = tid;
      while (i + (MIX_AHEAD - 1) * step < n) {
        f32 v[MIX_AHEAD], qv[MIX_AHEAD];
        for (i32 b = 0; b < MIX_AHEAD; b += 1) {
          v[b] = row[i + b * step];
          qv[b] = query[i + b * step];
        }
        for (i32 b = 0; b < MIX_AHEAD; b += 1) partial = fmaf(v[b], qv[b], partial);
        i += MIX_AHEAD * step;
      }
      for (; i < n; i += step) {
        partial = fmaf(row[i], query[i], partial);
      }
      f32 total = block_reduce_sum(partial);
      if (tid == 0) {
        COEF[(u64)q * MIX_STATES + (u64)s] = total * INV[(u64)s] * scale;
      }
    }
  }
  if (tid == 0) {
    for (u64 q = 0; q < (u64)n_queries; q += 1) {
      f32 max = COEF[q * MIX_STATES];
      u64 s = 1;
      while (s < (u64)states) {
        max = fmaxf(max, COEF[q * MIX_STATES + s]);
        s += 1;
      }
      f32 sum = 0.0f;
      s = 0;
      while (s < (u64)states) {
        f32 e = expf(COEF[q * MIX_STATES + s] - max);
        COEF[q * MIX_STATES + s] = e;
        sum += e;
        s += 1;
      }
      s = 0;
      while (s < (u64)states) {
        COEF[q * MIX_STATES + s] = COEF[q * MIX_STATES + s] / sum * INV[s];
        s += 1;
      }
    }
  }
  __syncthreads();
  for (i32 q = 0; q < n_queries; q += 1) {
    f32* dst = out + (u64)((i64)q * plane + t * (i64)n);
    for (i32 i = tid; i < n; i += step) {
      f32 vs[MIX_STATES];
      for (i32 s = 0; s < states; s += 1) {
        vs[s] = stack[(u64)((i64)s * plane + t * (i64)n + (i64)i)];
      }
      f32 acc = 0.0f;
      for (i32 s = 0; s < states; s += 1) {
        acc = fmaf(COEF[(u64)q * MIX_STATES + (u64)s], vs[s], acc);
      }
      dst[i] = acc;
    }
  }
}

// A loop controller's gate input: the RMS-normalized (epsilon 1e-6) current
// row and message row, side by side, as binary16. grid: (tokens), dynamic
// shared memory of one f32 per warp.
extern "C" __global__ void ink_ctrl_pair(const f32* cur, const f32* msg, u16* out, i32 n) {
  i32 tid = (i32)threadIdx.x;
  i32 step = (i32)blockDim.x;
  u64 t = (u64)blockIdx.x;
  for (u64 half = 0; half < 2; half += 1) {
    const f32* src = (half == 0 ? cur : msg) + t * (u64)n;
    f32 partial = 0.0f;
    for (i32 i = tid; i < n; i += step) {
      f32 v = src[i];
      partial = fmaf(v, v, partial);
    }
    f32 inv = 1.0f / sqrtf(block_reduce_sum(partial) / (f32)n + 1e-6f);
    u16* dst = out + (t * 2 + half) * (u64)n;
    for (i32 i = tid; i < n; i += step) {
      dst[i] = f2h(src[i] * inv);
    }
  }
}

// `out = cur - tanh(forget) * cur + tanh(gain) * msg`.
extern "C" __global__ void ink_ctrl_apply(
    const f32* cur, const f32* msg, const f32* gain, const f32* forget, f32* out, i64 count) {
  i64 i_ = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  if (i_ >= count) {
    return;
  }
  u64 i = (u64)i_;
  f32 c = cur[i];
  out[i] = c - tanhf(forget[i]) * c + tanhf(gain[i]) * msg[i];
}

// One sequence's input `u` of a short convolution: the row itself, or the
// carried state for the positions before this pass. `u >= -carry`.
__device__ __forceinline__ f32 conv_input(
    const f32* x, const f32* state, i32 u, u64 c, u64 channels, i32 carry) {
  if (u >= 0) {
    return x[(u64)u * channels + c];
  } else {
    return state[c * (u64)carry + (u64)(carry + u)];
  }
}

// Causal short convolution with a residual, over one sequence's `rows`
// consecutive positions, then the carried state advanced past them.
//
// `out[t][c] = (x[t][c] + sum_i in(t + i - carry)[c] * w[c][i]
//              + sum_lag in(t - lag)[c] * dynamic[t][head(c)][lag]) * norm`
// with `carry = taps - 1` and `in` reading `state[c][carry + u]` for
// `u < 0`. `dynamic` may be null. grid: (ceil(channels / block)).
extern "C" __global__ void ink_conv(
    const f32* x, const f32* weight, const f32* dynamic, f32* state, f32* out, i32 channels,
    i32 taps, i32 heads, i32 rows, f32 norm) {
  u64 c = (u64)(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= (u64)channels) {
    return;
  }
  u64 ch = (u64)channels;
  i32 carry = taps - 1;
  u64 head;
  if (dynamic == nullptr) {
    head = 0;
  } else {
    head = c / (ch / (u64)heads);
  }
  for (i32 t = 0; t < rows; t += 1) {
    f32 sum = 0.0f;
    for (i32 i = 0; i < taps; i += 1) {
      sum += conv_input(x, state, t + i - carry, c, ch, carry) * weight[c * (u64)taps + (u64)i];
    }
    if (dynamic != nullptr) {
      const f32* tap = dynamic + ((u64)t * (u64)heads + head) * (u64)taps;
      for (i32 lag = 0; lag < taps; lag += 1) {
        sum += conv_input(x, state, t - lag, c, ch, carry) * tap[lag];
      }
    }
    out[(u64)t * ch + c] = (x[(u64)t * ch + c] + sum) * norm;
  }
  // Slot i takes input rows - carry + i, which is a later slot of the old
  // state or a row of x: ascending i never reads a written slot.
  for (i32 i = 0; i < carry; i += 1) {
    f32 v = conv_input(x, state, rows - carry + i, c, ch, carry);
    state[c * (u64)carry + (u64)i] = v;
  }
}

// Scale each `width`-long group of a row to an L2 norm of at most
// `threshold`, after an optional per-channel scale (`scale[group][i]`), then
// by the row's logarithmic position scale when `alpha >= 0`:
// `1 + alpha * ln(max(1, (position + 1) / floor))`, the position being
// `pos[0] + row`. grid: (tokens), one thread a group.
extern "C" __global__ void ink_clip(
    f32* x, const f32* scale, const i32* pos, i32 width, i32 groups, f32 threshold, f32 alpha,
    f32 floor) {
  u64 g = (u64)threadIdx.x;
  u64 t = (u64)blockIdx.x;
  if (g >= (u64)groups) {
    return;
  }
  u64 w = (u64)width;
  f32* row = x + (t * (u64)groups + g) * w;
  f32 sq = 0.0f;
  u64 i = 0;
  while (i < w) {
    f32 v = row[i];
    if (scale != nullptr) {
      v *= scale[g * w + i];
      row[i] = v;
    }
    sq = fmaf(v, v, sq);
    i += 1;
  }
  f32 factor = fminf(threshold / (sqrtf(sq) + 1e-6f), 1.0f);
  if (alpha >= 0.0f) {
    f32 p = (f32)(*pos + (i32)t + 1) / floor;
    factor *= 1.0f + alpha * logf(fmaxf(p, 1.0f));
  }
  i = 0;
  while (i < w) {
    row[i] *= factor;
    i += 1;
  }
}

// RMS-normalize each `width`-long group in place, no weight.
extern "C" __global__ void ink_rms_groups(f32* x, i32 width, f32 eps, i64 groups) {
  i64 g = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  if (g >= groups) {
    return;
  }
  u64 w = (u64)width;
  f32* row = x + (u64)g * w;
  f32 sq = 0.0f;
  u64 i = 0;
  while (i < w) {
    f32 v = row[i];
    sq = fmaf(v, v, sq);
    i += 1;
  }
  f32 inv = 1.0f / sqrtf(sq / (f32)width + eps);
  i = 0;
  while (i < w) {
    row[i] *= inv;
    i += 1;
  }
}

// The relative-position bias of every distance, per row and head, with the
// row's sink logit already subtracted:
// `table[t][h][d] = bias[d] . r[t][h] - sink[t][h]` for `d < extent`, and
// `-sink[t][h]` at `d == extent` (every distance past the table).
// grid: (ceil((extent + 1) / block), heads, tokens).
extern "C" __global__ void ink_rel_table(
    const f32* bias, const f32* r, const f32* sink, f32* table, i32 n_rel, i32 extent) {
  i32 d = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
  u64 h = (u64)blockIdx.y;
  u64 t = (u64)blockIdx.z;
  u64 heads = (u64)gridDim.y;
  if (d > extent) {
    return;
  }
  u64 row = t * heads + h;
  f32 acc = 0.0f;
  if (d < extent) {
    const f32* b = bias + (u64)d * (u64)n_rel;
    const f32* rv = r + row * (u64)n_rel;
    for (u64 i = 0; i < (u64)n_rel; i += 1) {
      acc = fmaf(b[i], rv[i], acc);
    }
  }
  table[row * ((u64)extent + 1) + (u64)d] = acc - sink[row];
}

// The largest value across a 256-thread block. Leaves the block
// synchronized. Every thread of a 256-thread 1-D block participates.
__device__ __forceinline__ f32 block_max_256(f32 v) {
  __shared__ f32 RED[8];
  u32 tid = threadIdx.x;
  for (i32 off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(ALL_LANES, v, off));
  }
  if ((tid & 31u) == 0u) {
    RED[(u64)(tid >> 5)] = v;
  }
  __syncthreads();
  f32 m = RED[0];
  for (u64 w = 1; w < 8; w += 1) {
    m = fmaxf(m, RED[w]);
  }
  __syncthreads();
  return m;
}

// The sum across a 256-thread block: an xor tree per warp, then the warp
// totals in ascending order. Leaves the block synchronized. Every thread of
// a 256-thread 1-D block participates.
__device__ __forceinline__ f32 block_sum_256(f32 v) {
  __shared__ f32 RED[8];
  u32 tid = threadIdx.x;
  for (i32 off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(ALL_LANES, v, off);
  }
  if ((tid & 31u) == 0u) {
    RED[(u64)(tid >> 5)] = v;
  }
  __syncthreads();
  f32 s = RED[0];
  for (u64 w = 1; w < 8; w += 1) {
    s += RED[w];
  }
  __syncthreads();
  return s;
}

// One query head's attention over its sequence's cache, with the
// relative-position bias and a zero-logit sink:
// `p_j = exp(s_j) / (1 + sum exp(s))`,
// `s_j = q . k_j * scale + table[min(p - j, extent)]`, over cache rows
// `j <= p` (and `j > p - window` when `window > 0`), `p = pos[0] + row`.
//
// The cache is scanned 256 rows at a time with a running maximum. Position
// `j` is cache row `j & mask`. grid: (heads, tokens), 256 threads; dim <= 128
// and heads a multiple of kv_heads.
extern "C" __global__ void ink_attn(
    const f32* q, const u16* k_cache, const u16* v_cache, const f32* table, f32* out,
    const i32* pos, i32 window, i32 extent, i32 kv_heads, i32 dim, f32 scale, i32 mask) {
  __shared__ f32 P[256];
  __shared__ f32 ACC[128];
  __shared__ f32 RUN[2];
  const f32 LOWEST = -3.0e38f;
  i32 tid = (i32)threadIdx.x;
  u64 h = (u64)blockIdx.x;
  u64 t = (u64)blockIdx.y;
  u64 heads = (u64)gridDim.x;
  u64 d = (u64)dim;
  u64 kv = h / (heads / (u64)kv_heads);
  u64 stride = (u64)kv_heads * d;
  i32 p = *pos + (i32)t;
  i32 lo;
  if (window > 0 && p + 1 > window) {
    lo = p + 1 - window;
  } else {
    lo = 0;
  }
  const f32* qh = q + (t * heads + h) * d;
  const f32* tb = table + (t * heads + h) * ((u64)extent + 1);
  if ((u64)tid < d) {
    ACC[(u64)tid] = 0.0f;
  }
  if (tid == 0) {
    // The sink: logit zero, attending to nothing.
    RUN[0] = 0.0f;
    RUN[1] = 1.0f;
  }
  __syncthreads();
  i32 j0 = lo;
  while (j0 <= p) {
    i32 j = j0 + tid;
    f32 s = LOWEST;
    if (j <= p) {
      const u16* kr = k_cache + ((u64)(j & mask) * stride + kv * d);
      f32 dot = 0.0f;
      for (u64 i = 0; i < d; i += 1) {
        dot = fmaf(qh[i], h2f(kr[i]), dot);
      }
      i32 dist = min(p - j, extent);
      s = dot * scale + tb[(u64)dist];
    }
    f32 chunk_max = block_max_256(s);
    f32 old = RUN[0];
    f32 top = fmaxf(old, chunk_max);
    f32 rescale = expf(old - top);
    f32 pj = j <= p ? expf(s - top) : 0.0f;
    P[(u64)tid] = pj;
    f32 chunk_sum = block_sum_256(pj);
    if ((u64)tid < d) {
      i32 live = min(p - j0 + 1, 256);
      f32 acc = ACC[(u64)tid] * rescale;
      for (i32 jj = 0; jj < live; jj += 1) {
        u16 v = v_cache[(u64)((j0 + jj) & mask) * stride + kv * d + (u64)tid];
        acc = fmaf(P[(u64)jj], h2f(v), acc);
      }
      ACC[(u64)tid] = acc;
    }
    if (tid == 0) {
      RUN[0] = top;
      RUN[1] = RUN[1] * rescale + chunk_sum;
    }
    __syncthreads();
    j0 += 256;
  }
  if ((u64)tid < d) {
    out[(t * heads + h) * d + (u64)tid] = ACC[(u64)tid] / RUN[1];
  }
}

// Expert-sorted activations for the grouped GEMM: slot `s` of a live tile
// takes the row of the token its pair belongs to, as binary16, and records
// itself in `slot_of`; a padding slot takes zeros.
// grid: (slots, ceil(n / block)).
extern "C" __global__ void ink_gather_half(
    const f32* x, const i32* sorted, const i32* owners, u16* xs, i32* slot_of, i32 n, i32 topk,
    i32 pairs, i32 tile) {
  u64 i = (u64)(blockIdx.y * blockDim.x + threadIdx.x);
  u64 slot = (u64)blockIdx.x;
  if (i >= (u64)n) {
    return;
  }
  if (owners[slot / (u64)tile] < 0) {
    return;
  }
  i32 flat = sorted[slot];
  u16 v;
  if (flat < pairs) {
    if (i == 0) {
      slot_of[(u64)flat] = (i32)slot;
    }
    v = f2h(x[(u64)(flat / topk) * (u64)n + i]);
  } else {
    v = 0;
  }
  xs[slot * (u64)n + i] = v;
}

// The SiTU activation over the merged gate/up projection of every slot of a
// live tile, as binary16 for the down projection:
// `beta * tanh(gate / beta) * sigmoid(gate) * lb * tanh(up / lb)`.
// grid: (slots, ceil(width / block)).
extern "C" __global__ void ink_situ_half(
    const f32* gate_up, const i32* owners, u16* out, i32 width, i32 tile, f32 beta,
    f32 linear_beta) {
  u64 i = (u64)(blockIdx.y * blockDim.x + threadIdx.x);
  u64 slot = (u64)blockIdx.x;
  u64 w = (u64)width;
  if (i >= w) {
    return;
  }
  if (owners[slot / (u64)tile] < 0) {
    return;
  }
  f32 gate = gate_up[slot * 2 * w + i];
  f32 up = gate_up[slot * 2 * w + w + i];
  f32 act = beta * tanhf(gate / beta) / (1.0f + expf(-gate));
  f32 lin;
  if (linear_beta > 0.0f) {
    lin = linear_beta * tanhf(up / linear_beta);
  } else {
    lin = up;
  }
  out[slot * w + i] = f2h(act * lin);
}

// `out[t][i] = sum_j weights[t][j] * y[slot_of[t][j]][i]`, ascending j, each
// product fused into the running sum. grid: (ceil(n / block), tokens).
extern "C" __global__ void ink_moe_combine(
    const f32* y, const f32* weights, const i32* slot_of, f32* out, i32 n, i32 topk) {
  u64 i = (u64)(blockIdx.x * blockDim.x + threadIdx.x);
  u64 t = (u64)blockIdx.y;
  if (i >= (u64)n) {
    return;
  }
  f32 acc = 0.0f;
  for (u64 j = 0; j < (u64)topk; j += 1) {
    u64 pair = t * (u64)topk + j;
    u64 slot = (u64)slot_of[pair];
    acc = fmaf(weights[pair], y[slot * (u64)n + i], acc);
  }
  out[t * (u64)n + i] = acc;
}

// `x = cap * tanh(x / cap)`.
extern "C" __global__ void ink_softcap(f32* x, i64 count, f32 cap) {
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  if (i >= count) {
    return;
  }
  f32* p = x + (u64)i;
  *p = cap * tanhf(*p / cap);
}
