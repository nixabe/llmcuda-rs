// ---- gdn.rs -----------------------------------------------------------------
//
// Gated DeltaNet: the prelude's splits, gates and normalizers, the fp32
// projection and the recurrent decode step.

// `out = silu(x)`, elementwise: `x / (1 + exp(-x))`.
extern "C" __global__ void gdn_silu(const f32* x, f32* out, i64 n) {
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  while (i < n) {
    f32 v = x[(u64)i];
    out[(u64)i] = v / (1.0f + expf(-v));
    i += stride;
  }
}

// Split a convolved Gated DeltaNet row `[q | k | v]` into its three per-head
// tensors. grid: (value_heads, tokens). block: head_dim.
extern "C" __global__ void gdn_split_qkv(
    const f32* conv, f32* q, f32* k, f32* v, i32 head_dim_, i32 qk_heads, i32 value_heads) {
  i64 h = (i64)blockIdx.x;
  i64 t = (i64)blockIdx.y;
  i64 d = (i64)threadIdx.x;
  i64 head_dim = (i64)head_dim_;
  i64 key_dim = (i64)qk_heads * head_dim;
  i64 conv_dim = 2 * key_dim + (i64)value_heads * head_dim;
  const f32* c = conv + (u64)(t * conv_dim);
  v[(u64)((t * (i64)value_heads + h) * head_dim + d)] = c[(u64)(2 * key_dim + h * head_dim + d)];
  if (h < (i64)qk_heads) {
    u64 o = (u64)((t * (i64)qk_heads + h) * head_dim + d);
    q[o] = c[(u64)(h * head_dim + d)];
    k[o] = c[(u64)(key_dim + h * head_dim + d)];
  }
}

// The per-head decay and write gates: `softplus(alpha + dt_bias)`, its
// product with the stored (already negated) `ssm_a`, and `sigmoid(beta)`.
extern "C" __global__ void gdn_gates(
    const f32* alpha, const f32* beta_raw, const f32* dt_bias, const f32* ssm_a, f32* a_softplus,
    f32* log_decay, f32* beta, i32 heads, i64 n) {
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  while (i < n) {
    u64 h = (u64)(i % (i64)heads);
    f32 a = alpha[(u64)i] + dt_bias[h];
    f32 sp = a > 20.0f ? a : logf(1.0f + expf(a));
    a_softplus[(u64)i] = sp;
    log_decay[(u64)i] = sp * ssm_a[h];
    beta[(u64)i] = 1.0f / (1.0f + expf(-beta_raw[(u64)i]));
    i += stride;
  }
}

// `exp(log_decay)` for the whole pass, once.
extern "C" __global__ void gdn_scan_decay(const f32* log_decay, f32* decay, i64 n) {
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  while (i < n) {
    decay[(u64)i] = expf(log_decay[(u64)i]);
    i += stride;
  }
}

// `gdn_silu` and `gdn_split_qkv` in one launch: the activated row is written
// whole to `silu` and its three slices to q, k and v.
// grid: (value_heads, tokens). block: head_dim.
extern "C" __global__ void gdn_silu_split_qkv(
    const f32* conv, f32* silu, f32* q, f32* k, f32* v, i32 head_dim_, i32 qk_heads,
    i32 value_heads) {
  i64 h = (i64)blockIdx.x;
  i64 t = (i64)blockIdx.y;
  i64 d = (i64)threadIdx.x;
  i64 head_dim = (i64)head_dim_;
  i64 key_dim = (i64)qk_heads * head_dim;
  i64 conv_dim = 2 * key_dim + (i64)value_heads * head_dim;
  const f32* c = conv + (u64)(t * conv_dim);
  f32* sr = silu + (u64)(t * conv_dim);
  u64 iv = (u64)(2 * key_dim + h * head_dim + d);
  f32 vv = c[iv];
  vv = vv / (1.0f + expf(-vv));
  sr[iv] = vv;
  v[(u64)((t * (i64)value_heads + h) * head_dim + d)] = vv;
  if (h < (i64)qk_heads) {
    u64 iq = (u64)(h * head_dim + d);
    u64 ik = (u64)(key_dim + h * head_dim + d);
    f32 qv = c[iq];
    f32 kv = c[ik];
    qv = qv / (1.0f + expf(-qv));
    kv = kv / (1.0f + expf(-kv));
    sr[iq] = qv;
    sr[ik] = kv;
    u64 o = (u64)((t * (i64)qk_heads + h) * head_dim + d);
    q[o] = qv;
    k[o] = kv;
  }
}

// The decode step's convolution, SiLU and q/k/v split in one launch for up
// to eight sequences, each with its own convolution cache.
// grid: (value_heads, sequences <= 8). block: head_dim.
extern "C" __global__ void gdn_conv_silu_split_step_batch(
    const f32* x, const f32* weight, u64 s0, u64 s1, u64 s2, u64 s3, u64 s4, u64 s5, u64 s6,
    u64 s7, f32* conv_raw, f32* silu, f32* q, f32* k, f32* v, i32 head_dim, i32 qk_heads,
    i32 value_heads, i32 conv_kernel) {
  i32 h = (i32)blockIdx.x;
  i32 t = (i32)blockIdx.y;
  i32 d = (i32)threadIdx.x;
  u64 slot;
  switch (t) {
    case 0: slot = s0; break;
    case 1: slot = s1; break;
    case 2: slot = s2; break;
    case 3: slot = s3; break;
    case 4: slot = s4; break;
    case 5: slot = s5; break;
    case 6: slot = s6; break;
    default: slot = s7; break;
  }
  f32* state = (f32*)slot;
  i32 key_dim = qk_heads * head_dim;
  i32 conv_dim = 2 * key_dim + value_heads * head_dim;
  i32 carry = conv_kernel - 1;
  const f32* xt = x + (u64)(t * conv_dim);
  f32* cr = conv_raw + (u64)(t * conv_dim);
  f32* sr = silu + (u64)(t * conv_dim);
  i32 iv = 2 * key_dim + h * head_dim + d;
  f32 vv = conv_step_channel(
      xt[(u64)iv], weight + (u64)(iv * conv_kernel), state + (u64)(iv * carry), carry);
  cr[(u64)iv] = vv;
  vv = vv / (1.0f + expf(-vv));
  sr[(u64)iv] = vv;
  v[(u64)((t * value_heads + h) * head_dim + d)] = vv;
  if (h < qk_heads) {
    i32 iq = h * head_dim + d;
    i32 ik = key_dim + iq;
    f32 qv = conv_step_channel(
        xt[(u64)iq], weight + (u64)(iq * conv_kernel), state + (u64)(iq * carry), carry);
    f32 kv = conv_step_channel(
        xt[(u64)ik], weight + (u64)(ik * conv_kernel), state + (u64)(ik * carry), carry);
    cr[(u64)iq] = qv;
    cr[(u64)ik] = kv;
    qv = qv / (1.0f + expf(-qv));
    kv = kv / (1.0f + expf(-kv));
    sr[(u64)iq] = qv;
    sr[(u64)ik] = kv;
    u64 o = (u64)((t * qk_heads + h) * head_dim + d);
    q[o] = qv;
    k[o] = kv;
  }
}

// L2-normalize one head's query and key rows; the query is also scaled.
// `1 / sqrt(sum + eps)`, the epsilon added to the sum of squares.
__device__ __forceinline__ void normalize_qk_row(
    const f32* q_in, const f32* k_in, f32* q_out, f32* k_out, i64 base, f32 eps, f32 scale) {
  u64 at = (u64)(base + (i64)threadIdx.x);
  f32 qv = q_in[at];
  f32 kv = k_in[at];
  f32 q_sq = block_reduce_sum(qv * qv);
  // The next reduction overwrites the slot this one returned from.
  __syncthreads();
  f32 k_sq = block_reduce_sum(kv * kv);
  __syncthreads();
  q_out[at] = qv * (1.0f / sqrtf(q_sq + eps)) * scale;
  k_out[at] = kv * (1.0f / sqrtf(k_sq + eps));
}

// `normalize_qk_row` over one token's heads, for the recurrent step.
// grid: (heads,). block: head_dim, with a float of dynamic shared memory per
// warp.
extern "C" __global__ void gdn_normalize_qk(
    const f32* q_in, const f32* k_in, f32* q_out, f32* k_out, i32 head_dim, f32 eps,
    f32 scale) {
  i64 base = (i64)((i32)blockIdx.x * head_dim);
  normalize_qk_row(q_in, k_in, q_out, k_out, base, eps, scale);
}

// `normalize_qk_row` over every head of every token of a chunk.
// grid: (tokens * heads,). block: head_dim, with a float of dynamic shared
// memory per warp.
extern "C" __global__ void gdn_chunk_normalize_qk(
    const f32* q_in, const f32* k_in, f32* q_out, f32* k_out, i32 head_dim, f32 eps,
    f32 scale) {
  i64 base = (i64)blockIdx.x * (i64)head_dim;
  normalize_qk_row(q_in, k_in, q_out, k_out, base, eps, scale);
}

// A dense fp32 projection for the Gated DeltaNet gates: one warp per output
// row, each lane contracting every 32nd element in ascending order, then an
// xor shuffle tree.
// grid: (ceil(n_rows / blockDim.y), tokens). block: (32, rows per block).
extern "C" __global__ void gdn_proj_f32(
    const f32* weight, const f32* x, f32* out, i32 k_dim, i32 n_rows) {
  i32 lane = (i32)threadIdx.x;
  i32 n = (i32)(blockIdx.x * blockDim.y + threadIdx.y);
  if (n >= n_rows) {
    return;
  }
  i64 t = (i64)blockIdx.y;
  const f32* row = weight + (u64)((i64)n * (i64)k_dim);
  const f32* xr = x + (u64)(t * (i64)k_dim);
  f32 acc = strided_dot(row, xr, lane, k_dim);
  acc = warp_xor_sum(acc);
  if (lane == 0) {
    out[(u64)(t * (i64)n_rows + (i64)n)] = acc;
  }
}

// `strided_dot(a, x)` and `strided_dot(b, x)` in one pass over `x`, written
// to `*out_a` and `*out_b`. Each chain is fused in ascending order exactly
// as the single form.
__device__ __forceinline__ void strided_dot2(
    const f32* a, const f32* b, const f32* x, i32 first, i32 len, f32* out_a, f32* out_b) {
  f32 aa = 0.0f;
  f32 bb = 0.0f;
  i32 i = first;
  const f32* pa = a + first;
  const f32* pb = b + first;
  const f32* px = x + first;
  while (i + 480 < len) {
    f32 va[16];
    f32 vb[16];
    f32 vx[16];
    for (i32 s = 0; s < 16; s += 1) va[s] = pa[32 * s];
    for (i32 s = 0; s < 16; s += 1) vb[s] = pb[32 * s];
    for (i32 s = 0; s < 16; s += 1) vx[s] = px[32 * s];
    for (i32 s = 0; s < 16; s += 1) aa = fmaf(va[s], vx[s], aa);
    for (i32 s = 0; s < 16; s += 1) bb = fmaf(vb[s], vx[s], bb);
    pa += 512;
    pb += 512;
    px += 512;
    i += 512;
  }
  while (i < len) {
    aa = fmaf(*pa, *px, aa);
    bb = fmaf(*pb, *px, bb);
    pa += 32;
    pb += 32;
    px += 32;
    i += 32;
  }
  *out_a = aa;
  *out_b = bb;
}

// The Gated DeltaNet gate prelude in one launch: RMSNorm of the token's
// hidden row, the alpha and beta projections of the normalized row for one
// head, and that head's gates. Block 0 of each token also writes the
// normalized row.
//
// grid: (heads, tokens). block: 256, with k_dim + 32 floats of dynamic
// shared memory. k_dim is at most 4096.
extern "C" __global__ void gdn_norm_alpha_beta_gates(
    const f32* w_alpha, const f32* w_beta, const f32* x, const f32* dt_bias, const f32* ssm_a,
    f32* alpha, f32* beta_raw, f32* a_softplus, f32* log_decay, f32* beta, i32 k_dim,
    i32 heads, i32 _tokens, const f32* norm_weight, f32* normed, f32 eps) {
  extern __shared__ f32 gdn_norm_data[];
  i32 tid = (i32)threadIdx.x;
  i32 lane = tid & 31;
  i64 n = (i64)blockIdx.x;
  i64 t = (i64)blockIdx.y;
  f32* data = gdn_norm_data;
  f32* scratch = data + (u64)k_dim;
  const f32* xr = x + (u64)(t * (i64)k_dim);
  // Eight loads issued together, then the stores.
  i32 i = tid;
  const f32* xp = xr + (u64)tid;
  f32* dp = data + (u64)tid;
  while (i + 1792 < k_dim) {
    f32 v0 = xp[0], v1 = xp[256], v2 = xp[512], v3 = xp[768];
    f32 v4 = xp[1024], v5 = xp[1280], v6 = xp[1536], v7 = xp[1792];
    dp[0] = v0;
    dp[256] = v1;
    dp[512] = v2;
    dp[768] = v3;
    dp[1024] = v4;
    dp[1280] = v5;
    dp[1536] = v6;
    dp[1792] = v7;
    xp += 2048;
    dp += 2048;
    i += 2048;
  }
  while (i < k_dim) {
    *dp = *xp;
    xp += 256;
    dp += 256;
    i += 256;
  }
  __syncthreads();
  i32 band = 0;
  while (band < 4) {
    f32 partial = 0.0f;
    i32 j = tid + band * 256;
    while (j < k_dim) {
      f32 v = data[(u64)j];
      partial = fmaf(v, v, partial);
      j += 1024;
    }
    i32 off = 16;
    while (off > 0) {
      partial += __shfl_down_sync(ALL_LANES, partial, (u32)off);
      off >>= 1;
    }
    if (lane == 0) {
      scratch[(u64)(band * 8 + (tid >> 5))] = partial;
    }
    band += 1;
  }
  __syncthreads();
  if (tid == 0) {
    f32 sum_sq = 0.0f;
    u64 w = 0;
    while (w < 32) {
      sum_sq += scratch[w];
      w += 1;
    }
    *scratch = 1.0f / sqrtf(sum_sq / (f32)k_dim + eps);
  }
  __syncthreads();
  f32 inv_rms = *scratch;
  i32 j = tid;
  dp = data + (u64)tid;
  const f32* wp = norm_weight + (u64)tid;
  f32* np = normed + ((u64)(t * (i64)k_dim) + (u64)tid);
  while (j + 1792 < k_dim) {
    f32 w0 = wp[0], w1 = wp[256], w2 = wp[512], w3 = wp[768];
    f32 w4 = wp[1024], w5 = wp[1280], w6 = wp[1536], w7 = wp[1792];
    f32 d0 = dp[0], d1 = dp[256], d2 = dp[512], d3 = dp[768];
    f32 d4 = dp[1024], d5 = dp[1280], d6 = dp[1536], d7 = dp[1792];
    f32 y0 = d0 * inv_rms * w0;
    f32 y1 = d1 * inv_rms * w1;
    f32 y2 = d2 * inv_rms * w2;
    f32 y3 = d3 * inv_rms * w3;
    f32 y4 = d4 * inv_rms * w4;
    f32 y5 = d5 * inv_rms * w5;
    f32 y6 = d6 * inv_rms * w6;
    f32 y7 = d7 * inv_rms * w7;
    dp[0] = y0;
    dp[256] = y1;
    dp[512] = y2;
    dp[768] = y3;
    dp[1024] = y4;
    dp[1280] = y5;
    dp[1536] = y6;
    dp[1792] = y7;
    if (n == 0) {
      np[0] = y0;
      np[256] = y1;
      np[512] = y2;
      np[768] = y3;
      np[1024] = y4;
      np[1280] = y5;
      np[1536] = y6;
      np[1792] = y7;
    }
    dp += 2048;
    wp += 2048;
    np += 2048;
    j += 2048;
  }
  while (j < k_dim) {
    f32 normalized = *dp * inv_rms * *wp;
    *dp = normalized;
    if (n == 0) {
      *np = normalized;
    }
    dp += 256;
    wp += 256;
    np += 256;
    j += 256;
  }
  __syncthreads();
  if (tid >= 32) {
    return;
  }
  u64 row = (u64)(n * (i64)k_dim);
  f32 aa, bb;
  strided_dot2(w_alpha + row, w_beta + row, data, lane, k_dim, &aa, &bb);
  f32 a_sum = warp_xor_sum(aa);
  f32 b_sum = warp_xor_sum(bb);
  if (lane == 0) {
    u64 at = (u64)(t * (i64)heads + n);
    alpha[at] = a_sum;
    beta_raw[at] = b_sum;
    f32 a = a_sum + dt_bias[(u64)n];
    f32 sp = a > 20.0f ? a : logf(1.0f + expf(a));
    a_softplus[at] = sp;
    log_decay[at] = sp * ssm_a[(u64)n];
    beta[at] = 1.0f / (1.0f + expf(-b_sum));
  }
}

// Four adjacent floats in one 128-bit load. p is 16-byte aligned.
__device__ __forceinline__ float4 load4(const f32* p) { return *(const float4*)p; }

// Four adjacent floats in one 128-bit store. p is 16-byte aligned.
__device__ __forceinline__ void store4(f32* p, float4 v) { *(float4*)p = v; }

// One Gated DeltaNet decode step for up to eight sequences: decay the state,
// read the prediction, write the delta-rule correction and produce the
// output, one warp per state row.
//
//   S    = S * exp(log_decay)
//   pred = S k
//   S    = S + beta * (v - pred) k^T
//   out  = S q
//
// A lane owns four adjacent columns of each 128-column chunk. The Rust
// spells the four chunks out with a macro so the row is carried between the
// passes in registers; here each pass is a loop over the chunks that is
// unrolled, which indexes the same registers by constants.
//
// grid: (ceil(head_dim / rows per block), value heads, sequences <= 8).
// block: 32 threads per row. head_dim is a multiple of 128, at most 512.
extern "C" __global__ void gdn_recurrent_step(
    u64 s0, u64 s1, u64 s2, u64 s3, u64 s4, u64 s5, u64 s6, u64 s7, const f32* q, const f32* k,
    const f32* v, const f32* log_decay, const f32* beta, f32* out, i32 head_dim,
    i32 qk_heads) {
  u32 tid = threadIdx.x;
  i32 lane = (i32)(tid & 31u);
  i32 vi = (i32)(blockIdx.x * (blockDim.x >> 5) + (tid >> 5));
  i32 h = (i32)blockIdx.y;
  i32 z = (i32)blockIdx.z;
  if (vi >= head_dim) {
    return;
  }
  u64 slot;
  switch (z) {
    case 0: slot = s0; break;
    case 1: slot = s1; break;
    case 2: slot = s2; break;
    case 3: slot = s3; break;
    case 4: slot = s4; break;
    case 5: slot = s5; break;
    case 6: slot = s6; break;
    default: slot = s7; break;
  }
  f32* state = (f32*)slot;
  i32 n_v_heads = (i32)gridDim.y;
  u64 qk_base = (u64)((z * qk_heads + h % qk_heads) * head_dim);
  u64 v_base = (u64)((z * n_v_heads + h) * head_dim);
  u64 g_at = (u64)(z * n_v_heads + h);
  i32 chunks = head_dim >> 7;
  u64 j0 = (u64)(4 * lane);
  f32 decay = expf(log_decay[g_at]);
  f32* row = state + (u64)(((i64)h * (i64)head_dim + (i64)vi) * (i64)head_dim);
  const f32* kq = k + qk_base;
  const f32* qq = q + qk_base;
  float4 s[4];
  float4 kc[4];
  for (i32 c = 0; c < 4; c += 1) {
    s[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    kc[c] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  f32 partial = 0.0f;
#pragma unroll
  for (i32 c = 0; c < 4; c += 1) {
    if (c < chunks) {
      u64 j = ((u64)c << 7) + j0;
      float4 kv = load4(kq + j);
      float4 sv = load4(row + j);
      sv = make_float4(sv.x * decay, sv.y * decay, sv.z * decay, sv.w * decay);
      partial = fmaf(sv.x, kv.x, partial);
      partial = fmaf(sv.y, kv.y, partial);
      partial = fmaf(sv.z, kv.z, partial);
      partial = fmaf(sv.w, kv.w, partial);
      kc[c] = kv;
      s[c] = sv;
    }
  }
  f32 predicted = warp_xor_sum(partial);
  f32 vcorr = beta[g_at] * (v[v_base + (u64)vi] - predicted);

  partial = 0.0f;
#pragma unroll
  for (i32 c = 0; c < 4; c += 1) {
    if (c < chunks) {
      u64 j = ((u64)c << 7) + j0;
      float4 sv = s[c];
      float4 kv = kc[c];
      sv = make_float4(fmaf(vcorr, kv.x, sv.x), fmaf(vcorr, kv.y, sv.y), fmaf(vcorr, kv.z, sv.z),
                       fmaf(vcorr, kv.w, sv.w));
      store4(row + j, sv);
      float4 qv = load4(qq + j);
      partial = fmaf(sv.x, qv.x, partial);
      partial = fmaf(sv.y, qv.y, partial);
      partial = fmaf(sv.z, qv.z, partial);
      partial = fmaf(sv.w, qv.w, partial);
    }
  }
  f32 o = warp_xor_sum(partial);
  if (lane == 0) {
    out[v_base + (u64)vi] = o;
  }
}
