// ---- inkling_decode.rs ------------------------------------------------------
//
// `inkling2_loop` decode glue: what a layer does between its GEMMs when a
// pass is a handful of rows, each the next position of its own sequence.
//
// Per-row state (cache and convolution carries) is reached through a pointer
// table, `[rows][6]`: key cache, value cache, then the key, value,
// attention-output and feed-forward carries. A cache holds position `j` at
// row `j & mask`.
//
// A step may hold several consecutive positions of one sequence: `woff[t]`
// is how many rows before row `t` belong to the same sequence. The kernels
// that read a carry then take a tap from an earlier row of the step where
// that is what the carry would have held, leave the carry alone and save
// each row's raw input for `ink_dec_commit`. `woff` and `save` are both null
// on an ordinary step.
//
// `block_max_256` and `block_sum_256` are inkling.rs's.
//
// One thing here is not the Rust's statement order: where a loop reads a
// run of elements and folds them into a sum, or reads, computes and stores
// element by element, the loads of several iterations are issued before the
// arithmetic that consumes them (`DEC_AHEAD` at a time). A wave waits for a
// load only when it first uses the value, so loads issued together overlap
// their latencies, and these kernels are a block a row: that latency is
// their bound. The arithmetic, its order and its fusing are unchanged, so
// the results are the same bits. Every pointer a kernel is handed names a
// buffer of its own, which is what makes reading ahead of a store sound.

// The most states a row's mix blends.
static constexpr u64 DEC_MIX_STATES = 8;
static constexpr f32 DEC_LOWEST = -3.0e38f;
// Iterations whose loads are issued together.
static constexpr i32 DEC_AHEAD = 8;

// Slot of a row's pointer table.
static constexpr u64 P_K_CACHE = 0;
static constexpr u64 P_V_CACHE = 1;
static constexpr u64 P_K_CARRY = 2;
static constexpr u64 P_ATTN_CARRY = 4;
static constexpr u64 P_FFN_CARRY = 5;

// Where element `i` goes in byte order: pair `i & 7` of its 16-element
// group, half `(i & 15) >> 3`.
__device__ __forceinline__ u64 byte_order(u64 i) {
  return (i & ~(u64)15) + ((i & (u64)7) << 1) + ((i & (u64)15) >> 3);
}

// Two adjacent floats in one load. p is 8-byte aligned.
__device__ __forceinline__ void pair(const f32* p, f32* first, f32* second) {
  u64 w = *(const u64*)p;
  *first = __uint_as_float((u32)w);
  *second = __uint_as_float((u32)(w >> 32));
}

// One channel's one-row step of a short convolution, before the residual
// and any input-dependent taps: `sum_i carry[i] * w[i] + x * w[taps - 1]`.
__device__ __forceinline__ f32 conv_row(f32 x, const f32* w, const f32* carry, i32 taps) {
  u64 n = (u64)(taps - 1);
  f32 sum = 0.0f;
  u64 i = 0;
  while (i < n) {
    sum += carry[i] * w[i];
    i += 1;
  }
  return sum + x * w[n];
}

// Shift a carry by one and append `x`.
__device__ __forceinline__ void carry_push(f32 x, f32* carry, i32 taps) {
  u64 n = (u64)(taps - 1);
  u64 i = 0;
  while (i + 1 < n) {
    carry[i] = carry[i + 1];
    i += 1;
  }
  carry[n - 1] = x;
}

// Depth mixing of one row over `states` stacked planes plus `cur`, for
// `n_queries` queries, into `out[q]` planes. The sums are taken a warp a
// state: the block is at least `32 * (states + 1)` threads.
//
// Every thread of the block calls this together; states + 1 <= 8 and
// n_queries <= 4.
__device__ __forceinline__ void mix_row(
    const f32* stack, const f32* cur, const f32* queries, f32* out, u64 row, i32 n, i32 states,
    i32 n_queries, i64 plane, i64 out_plane) {
  __shared__ f32 INV[DEC_MIX_STATES];
  __shared__ f32 COEF[DEC_MIX_STATES * 4];
  i32 tid = (i32)threadIdx.x;
  i32 step = (i32)blockDim.x;
  i32 total = states + 1;
  i32 warp_id = tid >> 5;
  i32 lane = tid & 31;
  u64 base = row * (u64)n;
  // A warp a state: its sum of squares and its product with every query in
  // one walk of the row, reduced by shuffle.
  if (warp_id < total) {
    const f32* src;
    if (warp_id < states) {
      src = stack + ((u64)((i64)warp_id * plane) + base);
    } else {
      src = cur + base;
    }
    u64 nn = (u64)n;
    f32 sq = 0.0f;
    f32 d0 = 0.0f;
    f32 d1 = 0.0f;
    f32 d2 = 0.0f;
    f32 d3 = 0.0f;
    u64 i = (u64)lane;
    while (i + 32 * (u64)(DEC_AHEAD - 1) < nn) {
      f32 v[DEC_AHEAD], q0[DEC_AHEAD], q1[DEC_AHEAD], q2[DEC_AHEAD], q3[DEC_AHEAD];
      for (i32 b = 0; b < DEC_AHEAD; b += 1) {
        v[b] = src[i + 32 * (u64)b];
        q0[b] = queries[i + 32 * (u64)b];
        q1[b] = n_queries > 1 ? queries[nn + i + 32 * (u64)b] : 0.0f;
        q2[b] = n_queries > 2 ? queries[2 * nn + i + 32 * (u64)b] : 0.0f;
        q3[b] = n_queries > 3 ? queries[3 * nn + i + 32 * (u64)b] : 0.0f;
      }
      for (i32 b = 0; b < DEC_AHEAD; b += 1) {
        sq = fmaf(v[b], v[b], sq);
        d0 = fmaf(v[b], q0[b], d0);
        if (n_queries > 1) {
          d1 = fmaf(v[b], q1[b], d1);
        }
        if (n_queries > 2) {
          d2 = fmaf(v[b], q2[b], d2);
        }
        if (n_queries > 3) {
          d3 = fmaf(v[b], q3[b], d3);
        }
      }
      i += 32 * (u64)DEC_AHEAD;
    }
    while (i < nn) {
      f32 v = src[i];
      sq = fmaf(v, v, sq);
      d0 = fmaf(v, queries[i], d0);
      if (n_queries > 1) {
        d1 = fmaf(v, queries[nn + i], d1);
      }
      if (n_queries > 2) {
        d2 = fmaf(v, queries[2 * nn + i], d2);
      }
      if (n_queries > 3) {
        d3 = fmaf(v, queries[3 * nn + i], d3);
      }
      i += 32;
    }
    u32 offset = 16u;
    while (offset > 0u) {
      sq += __shfl_xor_sync(ALL_LANES, sq, (i32)offset);
      d0 += __shfl_xor_sync(ALL_LANES, d0, (i32)offset);
      d1 += __shfl_xor_sync(ALL_LANES, d1, (i32)offset);
      d2 += __shfl_xor_sync(ALL_LANES, d2, (i32)offset);
      d3 += __shfl_xor_sync(ALL_LANES, d3, (i32)offset);
      offset >>= 1;
    }
    if (lane == 0) {
      u64 s = (u64)warp_id;
      f32 inv = 1.0f / sqrtf(sq / (f32)n + 1e-6f);
      f32 scale = inv / sqrtf((f32)n);
      INV[s] = inv;
      COEF[s] = d0 * scale;
      COEF[DEC_MIX_STATES + s] = d1 * scale;
      COEF[2 * DEC_MIX_STATES + s] = d2 * scale;
      COEF[3 * DEC_MIX_STATES + s] = d3 * scale;
    }
  }
  __syncthreads();
  if (tid == 0) {
    u64 q = 0;
    while (q < (u64)n_queries) {
      f32 top = COEF[q * DEC_MIX_STATES];
      u64 s = 1;
      while (s < (u64)total) {
        top = fmaxf(top, COEF[q * DEC_MIX_STATES + s]);
        s += 1;
      }
      f32 sum = 0.0f;
      s = 0;
      while (s < (u64)total) {
        f32 e = expf(COEF[q * DEC_MIX_STATES + s] - top);
        COEF[q * DEC_MIX_STATES + s] = e;
        sum += e;
        s += 1;
      }
      s = 0;
      while (s < (u64)total) {
        COEF[q * DEC_MIX_STATES + s] = COEF[q * DEC_MIX_STATES + s] / sum * INV[s];
        s += 1;
      }
      q += 1;
    }
  }
  __syncthreads();
  i32 q = 0;
  while (q < n_queries) {
    f32* dst = out + ((u64)((i64)q * out_plane) + base);
    i32 i = tid;
    while (i < n) {
      f32 vs[DEC_MIX_STATES];
      for (i32 s = 0; s < total; s += 1) {
        vs[s] = s < states ? stack[(u64)((i64)s * plane) + base + (u64)i] : cur[base + (u64)i];
      }
      f32 acc = 0.0f;
      for (i32 s = 0; s < total; s += 1) {
        acc = fmaf(COEF[(u64)q * DEC_MIX_STATES + (u64)s], vs[s], acc);
      }
      dst[(u64)i] = acc;
      i += step;
    }
    q += 1;
  }
  __syncthreads();
}

// RMS-normalize a row in place with a weight, and write it as binary16, in
// byte order when `nv != 0`. Every thread of the block calls this together.
__device__ __forceinline__ void norm_row(
    f32* x, const f32* weight, u16* out, i32 n, f32 eps, i32 nv) {
  i32 tid = (i32)threadIdx.x;
  i32 step = (i32)blockDim.x;
  f32 partial = 0.0f;
  i32 i = tid;
  while (i + (DEC_AHEAD - 1) * step < n) {
    f32 v[DEC_AHEAD];
    for (i32 b = 0; b < DEC_AHEAD; b += 1) v[b] = x[(u64)(i + b * step)];
    for (i32 b = 0; b < DEC_AHEAD; b += 1) partial = fmaf(v[b], v[b], partial);
    i += DEC_AHEAD * step;
  }
  while (i < n) {
    f32 v = x[(u64)i];
    partial = fmaf(v, v, partial);
    i += step;
  }
  f32 inv = 1.0f / sqrtf(block_reduce_sum(partial) / (f32)n + eps);
  i = tid;
  while (i + (DEC_AHEAD - 1) * step < n) {
    f32 xv[DEC_AHEAD];
    f32 wv[DEC_AHEAD];
    for (i32 b = 0; b < DEC_AHEAD; b += 1) {
      xv[b] = x[(u64)(i + b * step)];
      wv[b] = weight[(u64)(i + b * step)];
    }
    for (i32 b = 0; b < DEC_AHEAD; b += 1) {
      u64 e = (u64)(i + b * step);
      f32 v = xv[b] * inv * wv[b];
      x[e] = v;
      out[nv != 0 ? byte_order(e) : e] = f2h(v);
    }
    i += DEC_AHEAD * step;
  }
  while (i < n) {
    f32 v = x[(u64)i] * inv * weight[(u64)i];
    x[(u64)i] = v;
    u64 at;
    if (nv != 0) {
      at = byte_order((u64)i);
    } else {
      at = (u64)i;
    }
    out[at] = f2h(v);
    i += step;
  }
  __syncthreads();
}

// The inverse RMS of a row of `x` and of `msg`, written to `inv[0..2]`.
// Every thread of the block calls this together.
__device__ __forceinline__ void pair_inv(const f32* x, const f32* msg, f32* inv, i32 n) {
  i32 tid = (i32)threadIdx.x;
  i32 step = (i32)blockDim.x;
  f32 sq = 0.0f;
  f32 mq = 0.0f;
  i32 i = tid;
  while (i + (DEC_AHEAD - 1) * step < n) {
    f32 av[DEC_AHEAD];
    f32 bv[DEC_AHEAD];
    for (i32 b = 0; b < DEC_AHEAD; b += 1) {
      av[b] = x[(u64)(i + b * step)];
      bv[b] = msg[(u64)(i + b * step)];
    }
    for (i32 b = 0; b < DEC_AHEAD; b += 1) {
      sq = fmaf(av[b], av[b], sq);
      mq = fmaf(bv[b], bv[b], mq);
    }
    i += DEC_AHEAD * step;
  }
  while (i < n) {
    f32 a = x[(u64)i];
    f32 b = msg[(u64)i];
    sq = fmaf(a, a, sq);
    mq = fmaf(b, b, mq);
    i += step;
  }
  f32 inv_x = 1.0f / sqrtf(block_reduce_sum(sq) / (f32)n + 1e-6f);
  f32 inv_m = 1.0f / sqrtf(block_reduce_sum(mq) / (f32)n + 1e-6f);
  if (tid == 0) {
    inv[0] = inv_x;
    inv[1] = inv_m;
  }
}

// A layer's attention inputs for every row: depth mixing over the residual
// blocks, then either the input norms (binary16 planes `[3][rows][n]`) or,
// when loop messages are given, the three inputs laid out for the
// controllers with `inv[row][3][2]`.
//
// grid: (rows), 256 threads, one f32 of dynamic shared memory per warp.
extern "C" __global__ void ink_dec_inputs(
    const f32* cur, const f32* stack, const f32* queries, const f32* msgs, const f32* norms,
    f32* work, u16* out, f32* inv, i32 n, i32 states, i32 n_queries, i32 n_norms, f32 eps) {
  i32 tid = (i32)threadIdx.x;
  i32 step = (i32)blockDim.x;
  u64 t = (u64)blockIdx.x;
  i64 rows = (i64)gridDim.x;
  i64 plane = rows * (i64)n;
  u64 nu = (u64)n;
  i32 mixed;
  if (queries == nullptr) {
    i32 i = tid;
    while (i < n) {
      work[t * nu + (u64)i] = cur[t * nu + (u64)i];
      i += step;
    }
    __syncthreads();
    mixed = 1;
  } else {
    mix_row(stack, cur, queries, work, t, n, states, n_queries, plane, plane);
    mixed = n_queries;
  }
  if (msgs == nullptr) {
    i32 j = 0;
    while (j < mixed) {
      i32 w = j < n_norms ? j : n_norms - 1;
      norm_row(
          work + ((u64)((i64)j * plane) + t * nu), norms + (u64)w * nu,
          out + ((u64)((i64)j * plane) + t * nu), n, eps, 0);
      j += 1;
    }
  } else {
    // Descending, so the plane the others copy is read before it could be
    // anything else.
    i32 j = 2;
    while (j >= 0) {
      f32* dst = work + ((u64)((i64)j * plane) + t * nu);
      i32 src_plane = j < mixed ? j : mixed - 1;
      if (src_plane != j) {
        f32* src = work + ((u64)((i64)src_plane * plane) + t * nu);
        i32 i = tid;
        while (i < n) {
          dst[(u64)i] = src[(u64)i];
          i += step;
        }
        __syncthreads();
      }
      pair_inv(dst, msgs + ((u64)((i64)j * plane) + t * nu), inv + (t * 3 + (u64)j) * 2, n);
      j -= 1;
    }
  }
}

// One gate value of a loop controller: row `r` of `down` against the
// RMS-normalized pair `[x, msg]`.
//
// grid: (rank, rows * ctrls), 256 threads, dynamic shared memory for the
// reduction. Block y is `row * ctrls + controller`. n is even.
extern "C" __global__ void ink_dec_gate(
    const f32* x, const f32* msg, const f32* inv, const f32* down, f32* gate, i32 n, i32 rank,
    i32 ctrls) {
  i32 tid = (i32)threadIdx.x;
  i32 step = (i32)blockDim.x;
  u64 r = (u64)blockIdx.x;
  u64 y = (u64)blockIdx.y;
  u64 j = y % (u64)ctrls;
  u64 t = y / (u64)ctrls;
  u64 rows = (u64)gridDim.y / (u64)ctrls;
  u64 nu = (u64)n;
  u64 at = (j * rows + t) * nu;
  f32 inv_x = inv[y * 2];
  f32 inv_m = inv[y * 2 + 1];
  const f32* row = down + (j * (u64)rank + r) * 2 * nu;
  // A thread takes pairs 2 * tid, 2 * tid + 2 * step, ..: a pair is on one
  // side of the [x, msg] seam.
  f32 acc = 0.0f;
  i32 i = 2 * tid;
  while (i + 2 * (DEC_AHEAD - 1) * step < 2 * n) {
    f32 v0[DEC_AHEAD], v1[DEC_AHEAD], r0[DEC_AHEAD], r1[DEC_AHEAD], sc[DEC_AHEAD];
    for (i32 b = 0; b < DEC_AHEAD; b += 1) {
      i32 e = i + 2 * b * step;
      if (e < n) {
        pair(x + (at + (u64)e), &v0[b], &v1[b]);
        sc[b] = inv_x;
      } else {
        pair(msg + (at + (u64)(e - n)), &v0[b], &v1[b]);
        sc[b] = inv_m;
      }
      pair(row + (u64)e, &r0[b], &r1[b]);
    }
    for (i32 b = 0; b < DEC_AHEAD; b += 1) {
      acc = fmaf(r0[b], v0[b] * sc[b], acc);
      acc = fmaf(r1[b], v1[b] * sc[b], acc);
    }
    i += 2 * DEC_AHEAD * step;
  }
  while (i < 2 * n) {
    f32 v0;
    f32 v1;
    f32 s;
    if (i < n) {
      pair(x + (at + (u64)i), &v0, &v1);
      s = inv_x;
    } else {
      pair(msg + (at + (u64)(i - n)), &v0, &v1);
      s = inv_m;
    }
    f32 r0;
    f32 r1;
    pair(row + (u64)i, &r0, &r1);
    acc = fmaf(r0, v0 * s, acc);
    acc = fmaf(r1, v1 * s, acc);
    i += 2 * step;
  }
  f32 sum = block_reduce_sum(acc);
  if (tid == 0) {
    gate[y * (u64)rank + r] = sum;
  }
}

// The loop controller applied in place:
// `x = x - tanh(forget . gate) * x + tanh(gain . gate) * msg`.
//
// grid: (ceil(n / 256), rows * ctrls), 256 threads; a thread a channel.
// rank <= 64.
extern "C" __global__ void ink_dec_ctrl(
    f32* x, const f32* msg, const f32* gate, const f32* gain, const f32* forget, i32 n, i32 rank,
    i32 ctrls) {
  __shared__ f32 GATE[64];
  u64 tid = (u64)threadIdx.x;
  u64 i = (u64)blockIdx.x * (u64)blockDim.x + tid;
  u64 y = (u64)blockIdx.y;
  u64 j = y % (u64)ctrls;
  u64 t = y / (u64)ctrls;
  u64 rows = (u64)gridDim.y / (u64)ctrls;
  u64 nu = (u64)n;
  u64 ru = (u64)rank;
  if (tid < ru) {
    GATE[tid] = gate[y * ru + tid];
  }
  __syncthreads();
  if (i < nu) {
    const f32* gr = gain + (j * nu + i) * ru;
    const f32* fr = forget + (j * nu + i) * ru;
    f32 g = 0.0f;
    f32 f = 0.0f;
    u64 k = 0;
    // The row and the message are read here, ahead of the gate products.
    u64 at = (j * rows + t) * nu + i;
    f32 a = x[at];
    f32 m = msg[at];
    while ((ru & 1) == 0 && k + 2 * (u64)DEC_AHEAD <= ru) {
      f32 g0[DEC_AHEAD], g1[DEC_AHEAD], f0[DEC_AHEAD], f1[DEC_AHEAD];
      for (i32 b = 0; b < DEC_AHEAD; b += 1) {
        pair(gr + k + 2 * (u64)b, &g0[b], &g1[b]);
        pair(fr + k + 2 * (u64)b, &f0[b], &f1[b]);
      }
      for (i32 b = 0; b < DEC_AHEAD; b += 1) {
        f32 a0 = GATE[k + 2 * (u64)b];
        f32 a1 = GATE[k + 2 * (u64)b + 1];
        g = fmaf(g0[b], a0, g);
        f = fmaf(f0[b], a0, f);
        g = fmaf(g1[b], a1, g);
        f = fmaf(f1[b], a1, f);
      }
      k += 2 * (u64)DEC_AHEAD;
    }
    while ((ru & 1) == 0 && k + 1 < ru) {
      f32 g0;
      f32 g1;
      pair(gr + k, &g0, &g1);
      f32 f0;
      f32 f1;
      pair(fr + k, &f0, &f1);
      f32 a0 = GATE[k];
      f32 a1 = GATE[k + 1];
      g = fmaf(g0, a0, g);
      f = fmaf(f0, a0, f);
      g = fmaf(g1, a1, g);
      f = fmaf(f1, a1, f);
      k += 2;
    }
    if (k < ru) {
      g = fmaf(gr[k], GATE[k], g);
      f = fmaf(fr[k], GATE[k], f);
    }
    x[at] = a - tanhf(f) * a + tanhf(g) * m;
  }
}

// RMS-normalize planes of rows in place and write them as binary16 (in byte
// order when `nv != 0`); plane j takes weight `min(j, n_norms - 1)`.
//
// grid: (planes, rows), 256 threads, dynamic shared memory for the
// reduction.
extern "C" __global__ void ink_dec_norm(
    f32* x, const f32* weights, u16* out, i32 n, i32 n_norms, f32 eps, i32 nv) {
  u64 j = (u64)blockIdx.x;
  u64 t = (u64)blockIdx.y;
  u64 rows = (u64)gridDim.y;
  u64 nu = (u64)n;
  u64 w = (i32)j < n_norms ? j : (u64)n_norms - 1;
  u64 at = (j * rows + t) * nu;
  norm_row(x + at, weights + w * nu, out + at, n, eps, nv);
}

// Keys and values of every row: the short convolution over the row's carry
// (with input-dependent taps when the tap offset is non-negative), the key
// clip or the value norm, and the append to the row's cache at its position.
//
// grid: (2 * kv_heads, rows), `dim` threads: block x is the head, keys
// first. dim is a multiple of 32 and at most 128.
extern "C" __global__ void ink_dec_kv(
    const f32* proj, const u64* ptrs, const i32* pos, const f32* k_conv, const f32* v_conv,
    i32 ldo, i32 k_off, i32 v_off, i32 k_taps, i32 v_taps, i32 kv_heads, i32 taps, f32 clip,
    f32 eps, i32 mask, const i32* woff, f32* save, i32 save_width) {
  __shared__ f32 RED[4];
  u64 tid = (u64)threadIdx.x;
  u64 dim = (u64)blockDim.x;
  u64 which = (u64)blockIdx.x / (u64)kv_heads;
  u64 head = (u64)blockIdx.x % (u64)kv_heads;
  u64 t = (u64)blockIdx.y;
  u64 c = head * dim + tid;
  const f32* row = proj + t * (u64)ldo;
  i32 off;
  i32 tap_off;
  const f32* weight;
  if (which == 0) {
    off = k_off;
    tap_off = k_taps;
    weight = k_conv;
  } else {
    off = v_off;
    tap_off = v_taps;
    weight = v_conv;
  }
  f32 x = row[(u64)off + c];
  f32* carry = (f32*)ptrs[t * 6 + P_K_CARRY + which] + c * ((u64)taps - 1);
  u64 r = woff == nullptr ? (u64)0 : (u64)woff[t];
  u64 n = (u64)taps - 1;
  const f32* w = weight + c * (u64)taps;
  i32 span = taps;
  f32 sum;
  if (r == 0) {
    sum = conv_row(x, w, carry, taps);
    if (tap_off >= 0) {
      const f32* tap = row + ((u64)tap_off + head * (u64)taps);
      sum += x * tap[0];
      i32 lag = 1;
      while (lag < taps) {
        sum += carry[(u64)(taps - 1 - lag)] * tap[(u64)lag];
        lag += 1;
      }
      span = 2 * taps;
    }
  } else {
    // Carry element i as a step a row would find it: the carry shifted by
    // the r rows before this one, their inputs behind it.
    sum = 0.0f;
    u64 i = 0;
    while (i < n) {
      f32 held;
      if (i + r < n) {
        held = carry[i + r];
      } else {
        held = proj[(t + i - n) * (u64)ldo + (u64)off + c];
      }
      sum += held * w[i];
      i += 1;
    }
    sum = sum + x * w[n];
    if (tap_off >= 0) {
      const f32* tap = row + ((u64)tap_off + head * (u64)taps);
      sum += x * tap[0];
      u64 lag = 1;
      while (lag <= n) {
        u64 e = n - lag;
        f32 held;
        if (e + r < n) {
          held = carry[e + r];
        } else {
          held = proj[(t + e - n) * (u64)ldo + (u64)off + c];
        }
        sum += held * tap[lag];
        lag += 1;
      }
      span = 2 * taps;
    }
  }
  f32 v = (x + sum) / sqrtf((f32)(span + 1));
  if (save == nullptr) {
    carry_push(x, carry, taps);
  } else {
    save[t * (u64)save_width + which * (u64)kv_heads * dim + c] = x;
  }

  f32 sq = v * v;
  for (i32 shift = 16; shift > 0; shift >>= 1) {
    sq += __shfl_xor_sync(ALL_LANES, sq, shift);
  }
  if ((tid & 31) == 0) {
    RED[tid >> 5] = sq;
  }
  __syncthreads();
  f32 total = 0.0f;
  u64 wi = 0;
  while (wi < dim / 32) {
    total += RED[wi];
    wi += 1;
  }
  f32 factor;
  if (which == 0) {
    factor = fminf(clip / (sqrtf(total) + 1e-6f), 1.0f);
  } else {
    factor = 1.0f / sqrtf(total / (f32)dim + eps);
  }
  u16* cache = (u16*)ptrs[t * 6 + P_K_CACHE + which];
  u64 at = (u64)(pos[t] & mask) * (u64)kv_heads * dim + c;
  cache[at] = f2h(v * factor);
}

