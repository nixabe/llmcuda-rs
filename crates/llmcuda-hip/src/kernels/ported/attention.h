// ---- attention.rs -----------------------------------------------------------
//
// Attention glue: query/gate split, RoPE in its NEOX and interleaved
// multimodal forms, KV-cache appends and the decode combine.

// Production attention RoPE, using two token groups on underfilled grids.
//
// grid: (ceil(tokens / 16), heads). block: head_dim.
extern "C" __global__ void attn_rope_partial_neox(
    const f32* input, f32* output, i32 heads, i32 head_dim, i32 rotated, const i32* position,
    f32 theta, i32 tokens) {
  i32 t0 = (i32)blockIdx.x * 16;
  // One loop bound, also valid for a partial tile at i32::MAX.
  i32 end = t0 + min(tokens - t0, 16);
  u64 h = (u64)blockIdx.y;
  i32 d = (i32)threadIdx.x;
  if (d >= rotated) {
    i32 t = t0;
    while (t < end) {
      u64 base = ((u64)t * (u64)heads + h) * (u64)head_dim;
      output[base + (u64)d] = input[base + (u64)d];
      t += 1;
    }
    return;
  }
  i32 half = rotated / 2;
  // The Rust picks the two-group form for grids of at most one block a
  // multiprocessor of its 72-SM target. Which threads write which tokens
  // changes with it and the values written do not, so the rule is kept as
  // it is written there.
  bool split_tokens = (u64)gridDim.x * (u64)gridDim.y <= 72;
  i32 stripe = d < half ? 0 : 1;
  if (stripe == 1 && !split_tokens) {
    return;
  }
  i32 step = split_tokens ? 2 : 1;
  i32 pair = d < half ? d : d - half;
  i32 u = stripe;
  i32 count = end - t0;
  if (u >= count) {
    return;
  }
  f64 freq = pow((f64)theta, -2.0 * (f64)pair / (f64)rotated);
  f64 pos = (f64)*position;
  while (u < count) {
    i32 t = t0 + u;
    u64 base = ((u64)t * (u64)heads + h) * (u64)head_dim;
    f64 angle = (pos + (f64)t) * freq;
    f32 sin_a = (f32)sin(angle);
    f32 cos_a = (f32)cos(angle);
    f32 x0 = input[base + (u64)pair];
    f32 x1 = input[base + (u64)(pair + half)];
    output[base + (u64)pair] = fmaf(x0, cos_a, -(x1 * sin_a));
    output[base + (u64)(pair + half)] = fmaf(x0, sin_a, x1 * cos_a);
    u += step;
  }
}

// De-interleave the packed query/gate projection, one head per block: a
// per-head stride of 2 * head_dim with the query first.
//
// grid: (tokens, q_heads). block: head_dim.
extern "C" __global__ void attn_split_query_gate(
    const f32* packed, f32* q, f32* gate, i32 q_heads, i32 head_dim) {
  i64 t = (i64)blockIdx.x;
  i64 h = (i64)blockIdx.y;
  i64 d = (i64)threadIdx.x;
  i64 row = t * (i64)q_heads * 2 * (i64)head_dim;
  i64 dst = (t * (i64)q_heads + h) * (i64)head_dim + d;
  q[dst] = packed[row + 2 * h * (i64)head_dim + d];
  gate[dst] = packed[row + (2 * h + 1) * (i64)head_dim + d];
}

// Row positions `position[0] + i`, on device.
extern "C" __global__ void attn_row_positions(const i32* position, i32* out, i32 n) {
  i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    out[i] = (i32)((u32)*position + (u32)i);
  }
}

// Merge the per-split partial softmaxes of one sequence's decode attention
// into this block's head and this thread's dimension.
//
// Each split carries its running maximum `m`, its normalizer `l` and its
// weighted value sum, all relative to its own maximum; they are rescaled to
// the global maximum and summed in ascending split order. A split's rescale
// is taken once a block and read from shared memory by every dimension.
//
// The block is 1-D, a multiple of 32 and at most 1024 threads.
__device__ __forceinline__ void decode_combine(
    const f32* part_acc, const f32* part_m, const f32* part_l, f32* out, i32 q_heads,
    i32 head_dim, i32 n_splits) {
  __shared__ f32 FACTOR[1024];
  __shared__ f32 WARP_MAX[32];
  u64 h = (u64)blockIdx.x;
  i32 tid = (i32)threadIdx.x;
  i32 block = (i32)blockDim.x;
  u64 d = (u64)tid;
  u64 row = (u64)q_heads;

  // The global maximum: each thread's share of the splits, then the warp,
  // then the block. A maximum does not depend on its order.
  f32 gm = __int_as_float((i32)0xff800000u);
  i32 s = tid;
  while (s < n_splits) {
    gm = fmaxf(gm, part_m[h + (u64)s * row]);
    s += block;
  }
  for (i32 off = 16; off > 0; off >>= 1) {
    gm = fmaxf(gm, __shfl_xor_sync(ALL_LANES, gm, off));
  }
  if ((tid & 31) == 0) {
    WARP_MAX[tid >> 5] = gm;
  }
  __syncthreads();
  for (i32 w = 0; w < (block >> 5); w += 1) {
    gm = fmaxf(gm, WARP_MAX[w]);
  }

  // Splits go a block-width at a time, in ascending order.
  const f32* l = part_l + h;
  const f32* acc = part_acc + (h * (u64)head_dim + d);
  u64 step = row * (u64)head_dim;
  f32 num = 0.0f;
  f32 den = 0.0f;
  i32 base = 0;
  while (base < n_splits) {
    i32 mine = base + tid;
    if (mine < n_splits) {
      f32 ms = part_m[h + (u64)mine * row];
      FACTOR[d] = ms == __int_as_float((i32)0xff800000u) ? 0.0f : expf(ms - gm);
    }
    __syncthreads();
    i32 end = min(base + block, n_splits);
    const f32* f = FACTOR;
    i32 sp = base;
    while (sp + 3 < end) {
      f32 f0 = f[0], f1 = f[1], f2 = f[2], f3 = f[3];
      f32 a0 = acc[0], a1 = acc[step], a2 = acc[2 * step], a3 = acc[3 * step];
      f32 l0 = l[0], l1 = l[row], l2 = l[2 * row], l3 = l[3 * row];
      num = fmaf(f0, a0, num);
      den = fmaf(f0, l0, den);
      num = fmaf(f1, a1, num);
      den = fmaf(f1, l1, den);
      num = fmaf(f2, a2, num);
      den = fmaf(f2, l2, den);
      num = fmaf(f3, a3, num);
      den = fmaf(f3, l3, den);
      f += 4;
      acc += 4 * step;
      l += 4 * row;
      sp += 4;
    }
    while (sp < end) {
      num = fmaf(*f, *acc, num);
      den = fmaf(*f, *l, den);
      f += 1;
      acc += step;
      l += row;
      sp += 1;
    }
    // Before the next chunk overwrites the factors.
    __syncthreads();
    base += block;
  }
  out[h * (u64)head_dim + d] = num / den;
}

// grid: (q_heads,). block: head_dim threads, one per output dimension.
extern "C" __global__ void attn_flash_decode_combine(
    const f32* part_acc, const f32* part_m, const f32* part_l, f32* out, i32 q_heads,
    i32 head_dim, i32 n_splits) {
  decode_combine(part_acc, part_m, part_l, out, q_heads, head_dim, n_splits);
}

// `attn_flash_decode_combine` for a batch: `gridDim.y` sequences, each with
// its own partials and its own output row block.
//
// grid: (q_heads, sequences). block: head_dim.
extern "C" __global__ void attn_flash_decode_combine_k2_batch(
    const f32* part_acc, const f32* part_m, const f32* part_l, f32* out, i32 q_heads,
    i32 head_dim, i32 n_splits) {
  u64 seq = (u64)blockIdx.y;
  u64 per_seq = (u64)n_splits * (u64)q_heads;
  decode_combine(part_acc + seq * per_seq * (u64)head_dim, part_m + seq * per_seq,
                 part_l + seq * per_seq, out + seq * (u64)q_heads * (u64)head_dim, q_heads,
                 head_dim, n_splits);
}

// Append this batch's roped keys and raw values to the fp16 cache, at the
// absolute position the sequence has reached, read from device memory.
//
// `span` is `n_tokens * row`. grid: (ceil(2 * span / block),).
extern "C" __global__ void attn_kv_append(
    const f32* key, const f32* value, u16* k_cache, u16* v_cache, const i32* position, i32 span,
    i32 row) {
  i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= 2 * span) {
    return;
  }
  i64 at = (i64)*position * (i64)row;
  if (i < span) {
    k_cache[at + (i64)i] = f2h(key[i]);
  } else {
    i32 j = i - span;
    v_cache[at + (i64)j] = f2h(value[j]);
  }
}

// Interleaved multimodal rotary (IMROPE) on the leading `rope_dim`
// dimensions of each head: pair `d` takes the temporal, height or width
// position by `d % 3`, the spatial ones only below their bound. The tail is
// copied.
//
// grid: (tokens, heads). block: head_dim.
extern "C" __global__ void attn_rope_partial_imrope(
    const f32* input, f32* out, i32 n_heads, i32 head_dim, i32 rope_dim, const i32* mrope_pos,
    i32 h_bound, i32 w_bound, f32 theta_base, i32 n_tokens) {
  i64 t = (i64)blockIdx.x;
  i64 h = (i64)blockIdx.y;
  i32 d = (i32)threadIdx.x;
  if (t >= (i64)n_tokens) {
    return;
  }
  i32 half = rope_dim >> 1;
  u64 base = (u64)((t * (i64)n_heads + h) * (i64)head_dim);
  if (d >= rope_dim) {
    out[base + (u64)d] = input[base + (u64)d];
    return;
  }
  if (d >= half) {
    return;
  }
  i32 c = d % 3;
  i32 component;
  if (c == 1 && d < h_bound) {
    component = mrope_pos[3 * (u64)t + 1];
  } else if (c == 2 && d < w_bound) {
    component = mrope_pos[3 * (u64)t + 2];
  } else {
    component = mrope_pos[3 * (u64)t];
  }
  // Loads before the transcendental chain, not behind it.
  f32 x0 = input[base + (u64)d];
  f32 x1 = input[base + (u64)(d + half)];
  f64 freq = pow((f64)theta_base, -2.0 * (f64)d / (f64)rope_dim);
  f64 angle = (f64)component * freq;
  f32 sin_a = (f32)sin(angle);
  f32 cos_a = (f32)cos(angle);
  out[base + (u64)d] = fmaf(x0, cos_a, -(x1 * sin_a));
  out[base + (u64)(d + half)] = fmaf(x0, sin_a, x1 * cos_a);
}

// `attn_kv_append` with either half of the cache in q8_0. One thread per
// element, so with `row` a multiple of 32 and 256-thread blocks each warp
// holds exactly one 32-element block of one half of one position.
//
// A q8_0 row of n elements is n int8 codes followed by n / 32 binary16
// scales.
extern "C" __global__ void attn_kv_append_kv8(
    const f32* key, const f32* value, u16* k_cache, u16* v_cache, const i32* position, i32 span,
    i32 row, i32 kq8, i32 vq8) {
  i32 i = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= 2 * span) {
    return;
  }
  bool is_k = i < span;
  i32 j = is_k ? i : i - span;
  f32 x = is_k ? key[j] : value[j];
  u16* cache = is_k ? k_cache : v_cache;
  i64 pos = (i64)*position + (i64)(j / row);
  i32 e = j % row;
  if ((is_k ? kq8 : vq8) == 0) {
    cache[pos * (i64)row + (i64)e] = f2h(x);
    return;
  }
  u32 code;
  u16 d;
  kvq8_quantize(x, &code, &d);
  i64 row_bytes = (i64)row + (i64)(row >> 4);
  u8* dst = (u8*)cache + pos * row_bytes;
  dst[e] = (u8)code;
  if ((e & 31) == 0) {
    *(u16*)(dst + (row + 2 * (e >> 5))) = d;
  }
}

// One decode token for up to eight sequences: rotate the query and key rows
// and append the rotated key and the raw value to each sequence's fp16
// cache at its own position, in one launch. Positions and cache addresses
// ride in as pointer slots.
//
// grid: (q_heads + kv_heads, sequences <= 8). block: head_dim.
extern "C" __global__ void attn_decode_rope_append_batch(
    const f32* q_in, f32* q_out, const f32* k_in, f32* k_out, const f32* v_in,
    u64 rp0, u64 rp1, u64 rp2, u64 rp3, u64 rp4, u64 rp5, u64 rp6, u64 rp7,
    u64 ap0, u64 ap1, u64 ap2, u64 ap3, u64 ap4, u64 ap5, u64 ap6, u64 ap7,
    u64 kc0, u64 kc1, u64 kc2, u64 kc3, u64 kc4, u64 kc5, u64 kc6, u64 kc7,
    u64 vc0, u64 vc1, u64 vc2, u64 vc3, u64 vc4, u64 vc5, u64 vc6, u64 vc7,
    i32 q_heads, i32 kv_heads, i32 head_dim, i32 rope_dim, f32 theta_base) {
  i32 seq = (i32)blockIdx.y;
  i32 h = (i32)blockIdx.x;
  i32 d = (i32)threadIdx.x;
  const u64 rp[8] = {rp0, rp1, rp2, rp3, rp4, rp5, rp6, rp7};
  const u64 ap[8] = {ap0, ap1, ap2, ap3, ap4, ap5, ap6, ap7};
  const u64 kc[8] = {kc0, kc1, kc2, kc3, kc4, kc5, kc6, kc7};
  const u64 vc[8] = {vc0, vc1, vc2, vc3, vc4, vc5, vc6, vc7};
  // The Rust's `match seq { 0 => .., _ => slot 7 }`.
  i32 slot = (seq >= 0 && seq < 7) ? seq : 7;
  const i32* rope_pos = (const i32*)rp[slot];
  bool is_q = h < q_heads;
  const f32* input = is_q ? q_in : k_in;
  f32* out = is_q ? q_out : k_out;
  i32 heads = is_q ? q_heads : kv_heads;
  i32 hh = is_q ? h : h - q_heads;
  u64 base = (u64)(((i64)seq * (i64)heads + (i64)hh) * (i64)head_dim);
  u16* k_cache = nullptr;
  u16* v_cache = nullptr;
  u64 at = 0;
  if (!is_q) {
    const i32* pos = (const i32*)ap[slot];
    k_cache = (u16*)kc[slot];
    v_cache = (u16*)vc[slot];
    at = (u64)((i64)*pos * (i64)kv_heads * (i64)head_dim + (i64)hh * (i64)head_dim);
  }
  i32 half = rope_dim >> 1;
  u64 du = (u64)d;
  if (d >= rope_dim) {
    f32 x = input[base + du];
    out[base + du] = x;
    if (!is_q) {
      k_cache[at + du] = f2h(x);
      v_cache[at + du] = f2h(v_in[base + du]);
    }
    return;
  }
  if (d >= half) {
    return;
  }
  // Every load before the transcendental chain, not behind it.
  u64 hu = (u64)half;
  i32 position = *rope_pos;
  f32 x0 = input[base + du];
  f32 x1 = input[base + du + hu];
  f32 v0 = 0.0f;
  f32 v1 = 0.0f;
  if (!is_q) {
    v0 = v_in[base + du];
    v1 = v_in[base + du + hu];
  }
  f64 freq = pow((f64)theta_base, -2.0 * (f64)d / (f64)rope_dim);
  f64 angle = ((f64)position + 0.0) * freq;
  f32 sin_a = (f32)sin(angle);
  f32 cos_a = (f32)cos(angle);
  f32 y0 = fmaf(x0, cos_a, -(x1 * sin_a));
  f32 y1 = fmaf(x0, sin_a, x1 * cos_a);
  out[base + du] = y0;
  out[base + du + hu] = y1;
  if (!is_q) {
    k_cache[at + du] = f2h(y0);
    k_cache[at + du + hu] = f2h(y1);
    v_cache[at + du] = f2h(v0);
    v_cache[at + du + hu] = f2h(v1);
  }
}
