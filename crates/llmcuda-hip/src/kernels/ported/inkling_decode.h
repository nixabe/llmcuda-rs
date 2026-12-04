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

// One query head of one row over a share of the row's cache: the query and
// relative-position clips (with the logarithmic position scale when
// `alpha >= 0`) and attention with the bias computed per distance, as an
// unnormalized partial for `ink_dec_attn_merge`:
// `part[row][head][z] = [max logit, sum exp(logit - max), dim sums of
// exp(logit - max) * value]`.
//
// Block z of a (head, row) takes the 256-position chunks z, z + Z, z + 2Z ..
// of the visible span, Z = gridDim.z, and one with no chunk writes the empty
// partial (lowest max, zero sums).
//
// grid: (heads, rows, Z), 256 threads. dim is a multiple of 4 and at most
// 128, n_rel <= 32.
extern "C" __global__ void ink_dec_attn(
    const f32* proj, const u64* ptrs, const i32* pos, const f32* q_clip, const f32* rel_clip,
    const f32* rel_bias, f32* part, i32 ldo, i32 q_off, i32 rel_off, i32 sink_off, i32 kv_heads,
    i32 dim, i32 n_rel, i32 window, i32 extent, f32 qk_clip, f32 rel_bound, f32 alpha, f32 floor,
    i32 mask) {
  __shared__ f32 Q[128];
  __shared__ f32 R[32];
  __shared__ f32 P[256];
  __shared__ f32 ACC[128];
  __shared__ f32 PV[1024];
  __shared__ f32 RUN[2];
  i32 tid = (i32)threadIdx.x;
  u64 h = (u64)blockIdx.x;
  u64 t = (u64)blockIdx.y;
  u64 heads = (u64)gridDim.x;
  u64 z = (u64)blockIdx.z;
  u64 nz = (u64)gridDim.z;
  u64 d = (u64)dim;
  u64 kv = h / (heads / (u64)kv_heads);
  u64 stride = (u64)kv_heads * d;
  const f32* row = proj + t * (u64)ldo;
  i32 p = pos[t];
  i32 lo;
  if (window > 0 && p + 1 > window) {
    lo = p + 1 - window;
  } else {
    lo = 0;
  }
  f32* result = part + ((t * heads + h) * nz + z) * (d + 2);
  i32 first = lo + 256 * (i32)z;
  if (first > p) {
    if ((u64)tid < d + 2) {
      result[(u64)tid] = tid == 0 ? DEC_LOWEST : 0.0f;
    }
    return;
  }
  f32 tau;
  if (alpha >= 0.0f) {
    tau = 1.0f + alpha * logf(fmaxf(((f32)(p + 1)) / floor, 1.0f));
  } else {
    tau = 1.0f;
  }
  f32 qv = 0.0f;
  if ((u64)tid < d) {
    qv = row[(u64)q_off + h * d + (u64)tid] * q_clip[h * d + (u64)tid];
  }
  f32 q_norm = sqrtf(block_sum_256(qv * qv));
  f32 rv = 0.0f;
  if (tid < n_rel) {
    rv = row[(u64)rel_off + h * (u64)n_rel + (u64)tid] * rel_clip[h * (u64)n_rel + (u64)tid];
  }
  f32 r_norm = sqrtf(block_sum_256(rv * rv));
  if ((u64)tid < d) {
    Q[(u64)tid] = qv * (fminf(qk_clip / (q_norm + 1e-6f), 1.0f) * tau);
    ACC[(u64)tid] = 0.0f;
  }
  if (tid < n_rel) {
    R[(u64)tid] = rv * (fminf(rel_bound / (r_norm + 1e-6f), 1.0f) * tau);
  }
  if (tid == 0) {
    RUN[0] = DEC_LOWEST;
    RUN[1] = 0.0f;
  }
  __syncthreads();

  f32 sink = row[(u64)sink_off + h];
  f32 scale = 1.0f / sqrtf((f32)dim);
  const u16* k_cache = (const u16*)ptrs[t * 6 + P_K_CACHE];
  const u16* v_cache = (const u16*)ptrs[t * 6 + P_V_CACHE];
  // A lane keeps four channels of the query and one feature of the relative
  // vector in registers.
  u64 lane = (u64)(tid & 31);
  i32 wp = tid >> 5;
  u64 q4i = lane * 4;
  f32 q0 = 0.0f;
  f32 q1 = 0.0f;
  f32 q2 = 0.0f;
  f32 q3 = 0.0f;
  if (q4i < d) {
    q0 = Q[q4i];
    q1 = Q[q4i + 1];
    q2 = Q[q4i + 2];
    q3 = Q[q4i + 3];
  }
  f32 rl = (i32)lane < n_rel ? R[lane] : 0.0f;
  i32 j0 = first;
  while (j0 <= p) {
    // Logits. Warp w takes the keys j = w mod 8 of the chunk, a lane four
    // channels of each: one 8-byte load a lane a key, the lane's share of
    // the bias beside it, and the warp's sum by shuffle.
    f32 warp_max = DEC_LOWEST;
    i32 i = 0;
    while (i < 32) {
      i32 jj = wp + 8 * i;
      i32 j = j0 + jj;
      f32 s = DEC_LOWEST;
      if (j <= p) {
        f32 v = 0.0f;
        if (q4i < d) {
          u64 w = *(const u64*)(k_cache + ((u64)(j & mask) * stride + kv * d + q4i));
          f32 a0 = q0 * h2f((u16)w);
          f32 a1 = q1 * h2f((u16)(w >> 16));
          a0 = fmaf(q2, h2f((u16)(w >> 32)), a0);
          a1 = fmaf(q3, h2f((u16)(w >> 48)), a1);
          v = (a0 + a1) * scale;
        }
        i32 dist = p - j;
        if (dist < extent && (i32)lane < n_rel) {
          v = fmaf(rel_bias[(u64)dist * (u64)n_rel + lane], rl, v);
        }
        for (i32 off = 16; off > 0; off >>= 1) {
          v += __shfl_xor_sync(ALL_LANES, v, off);
        }
        s = v - sink;
      }
      if (lane == 0) {
        P[(u64)jj] = s;
      }
      warp_max = fmaxf(warp_max, s);
      i += 1;
    }
    f32 chunk_max = block_max_256(warp_max);
    i32 j = j0 + tid;
    f32 s = P[(u64)tid];

    f32 old = RUN[0];
    f32 top = fmaxf(old, chunk_max);
    f32 rescale = expf(old - top);
    f32 pj = j <= p ? expf(s - top) : 0.0f;
    P[(u64)tid] = pj;
    f32 chunk_sum = block_sum_256(pj);
    // Values: thread (class c, quad q) sums four channels over the keys
    // j = c mod 8, so every thread reads and a read is four channels wide;
    // the eight classes are added in order after.
    i32 cls = tid >> 5;
    u64 q4 = (u64)((tid & 31) * 4);
    if (q4 < d) {
      i32 live = min(p - j0 + 1, 256);
      f32 v0 = 0.0f;
      f32 v1 = 0.0f;
      f32 v2 = 0.0f;
      f32 v3 = 0.0f;
      i32 jj = cls;
      while (jj < live) {
        u64 w = *(const u64*)(v_cache + ((u64)((j0 + jj) & mask) * stride + kv * d + q4));
        f32 pk = P[(u64)jj];
        v0 = fmaf(pk, h2f((u16)w), v0);
        v1 = fmaf(pk, h2f((u16)(w >> 16)), v1);
        v2 = fmaf(pk, h2f((u16)(w >> 32)), v2);
        v3 = fmaf(pk, h2f((u16)(w >> 48)), v3);
        jj += 8;
      }
      u64 at = (u64)cls * 128 + q4;
      PV[at] = v0;
      PV[at + 1] = v1;
      PV[at + 2] = v2;
      PV[at + 3] = v3;
    }
    __syncthreads();
    if ((u64)tid < d) {
      f32 acc = ACC[(u64)tid] * rescale;
      u64 c = 0;
      while (c < 8) {
        acc += PV[c * 128 + (u64)tid];
        c += 1;
      }
      ACC[(u64)tid] = acc;
    }
    if (tid == 0) {
      RUN[0] = top;
      RUN[1] = RUN[1] * rescale + chunk_sum;
    }
    __syncthreads();
    j0 += 256 * (i32)nz;
  }
  if ((u64)tid < d) {
    result[2 + (u64)tid] = ACC[(u64)tid];
  }
  if (tid < 2) {
    result[(u64)tid] = RUN[(u64)tid];
  }
}

// The partials of `ink_dec_attn` joined: the zero-logit sink, the softmax
// normalization and the output gate. Partials are added in z order. The
// result is binary16, `[rows][heads][dim]`.
//
// grid: (heads, rows), `dim` threads.
extern "C" __global__ void ink_dec_attn_merge(
    const f32* part, const f32* proj, u16* out, i32 ldo, i32 gate_off, i32 dim, i32 nz) {
  u64 tid = (u64)threadIdx.x;
  u64 h = (u64)blockIdx.x;
  u64 t = (u64)blockIdx.y;
  u64 heads = (u64)gridDim.x;
  u64 d = (u64)dim;
  if (tid >= d) {
    return;
  }
  const f32* base = part + (t * heads + h) * (u64)nz * (d + 2);
  f32 top = 0.0f;
  u64 z = 0;
  while (z < (u64)nz) {
    top = fmaxf(top, base[z * (d + 2)]);
    z += 1;
  }
  f32 total = expf(-top);
  f32 acc = 0.0f;
  z = 0;
  while (z < (u64)nz) {
    const f32* b = base + z * (d + 2);
    f32 w = expf(b[0] - top);
    total = fmaf(b[1], w, total);
    acc = fmaf(b[2 + tid], w, acc);
    z += 1;
  }
  f32 g = proj[t * (u64)ldo + (u64)gate_off + h * d + tid];
  out[(t * heads + h) * d + tid] = f2h(acc / total / (1.0f + expf(-g)));
}

// From the attention output projection to the feed-forward input, for every
// row: the output convolution and residual (or the start of a new residual
// block, whose input joins the stack), depth mixing into `work`, then either
// the norm (in place, and binary16 into `out`) or, when a loop message is
// given, `inv[row][2]` for the controller kernels to finish.
//
// grid: (rows), 256 threads, one f32 of dynamic shared memory per warp.
extern "C" __global__ void ink_dec_ffn_in(
    const f32* o_raw, const f32* input, const f32* conv_w, const u64* ptrs, f32* stack,
    const f32* query, const f32* msg, const f32* norm_w, f32* ffn_inp, f32* work, u16* out,
    f32* inv, i32 n, i32 states, i32 opens, i32 taps, i32 nv, f32 eps, const i32* woff,
    f32* save, i32 save_width, i32 save_off) {
  i32 tid = (i32)threadIdx.x;
  i32 step = (i32)blockDim.x;
  u64 t = (u64)blockIdx.x;
  i64 rows = (i64)gridDim.x;
  i64 plane = rows * (i64)n;
  u64 nu = (u64)n;
  f32* carry = (f32*)ptrs[t * 6 + P_ATTN_CARRY];
  f32 norm = 1.0f / sqrtf((f32)(taps + 1));
  u64 r = woff == nullptr ? (u64)0 : (u64)woff[t];
  u64 held = (u64)(taps - 1);
  i32 i = tid;
  while (i < n) {
    u64 iu = (u64)i;
    f32 x = o_raw[t * nu + iu];
    f32* c = carry + iu * ((u64)taps - 1);
    const f32* w = conv_w + iu * (u64)taps;
    f32 conv;
    if (r == 0) {
      conv = conv_row(x, w, c, taps);
    } else {
      f32 sum = 0.0f;
      u64 k = 0;
      while (k < held) {
        f32 v;
        if (k + r < held) {
          v = c[k + r];
        } else {
          v = o_raw[(t + k - held) * nu + iu];
        }
        sum += v * w[k];
        k += 1;
      }
      conv = sum + x * w[held];
    }
    f32 a = (x + conv) * norm;
    if (save == nullptr) {
      carry_push(x, c, taps);
    } else {
      save[t * (u64)save_width + (u64)save_off + iu] = x;
    }
    f32 inp = input[t * nu + iu];
    if (opens != 0) {
      stack[(u64)((i64)states * plane) + t * nu + iu] = inp;
      ffn_inp[t * nu + iu] = a;
    } else {
      ffn_inp[t * nu + iu] = inp + a;
    }
    i += step;
  }
  __syncthreads();
  i32 live = states + opens;
  mix_row(stack, ffn_inp, query, work, t, n, live, 1, plane, plane);
  f32* x = work + t * nu;
  if (msg == nullptr) {
    norm_row(x, norm_w, out + t * nu, n, eps, nv);
  } else {
    pair_inv(x, msg + t * nu, inv + t * 2, n);
  }
}

// Router logits, fp32: `logits[row][e] = router[e] . x[row]`.
//
// grid: (experts / 8, rows), 256 threads: a block owns eight experts, a
// thread one expert over one of 32 spans of the row.
extern "C" __global__ void ink_dec_router(
    const f32* x, const f32* router, f32* logits, i32 n, i32 experts) {
  __shared__ f32 PART[256];
  u64 tid = (u64)threadIdx.x;
  u64 t = (u64)blockIdx.y;
  u64 e = (u64)blockIdx.x * 8 + (tid & 7);
  u64 part = tid >> 3;
  u64 nu = (u64)n;
  u64 span = nu / 32;
  u64 first = part * span;
  u64 last = part == 31 ? nu : first + span;
  const f32* wr = router + e * nu;
  const f32* xr = x + t * nu;
  f32 acc = 0.0f;
  u64 i = first;
  if (((first | nu) & 1) == 0) {
    while (i + 1 < last) {
      f32 w0;
      f32 w1;
      pair(wr + i, &w0, &w1);
      f32 x0;
      f32 x1;
      pair(xr + i, &x0, &x1);
      acc = fmaf(w0, x0, acc);
      acc = fmaf(w1, x1, acc);
      i += 2;
    }
  }
  while (i < last) {
    acc = fmaf(wr[i], xr[i], acc);
    i += 1;
  }
  PART[tid] = acc;
  __syncthreads();
  if (tid < 8) {
    f32 logit = 0.0f;
    u64 p = 0;
    while (p < 32) {
      logit += PART[tid + p * 8];
      p += 1;
    }
    logits[t * (u64)experts + e] = logit;
  }
}

// Sigmoid top-k routing of every row from its logits, with normalized,
// scaled weights. Selection adds `bias`; the lower expert wins a tie.
//
// grid: (rows), 256 threads. experts <= 256, topk <= 32.
extern "C" __global__ void ink_dec_route(
    const f32* logits, const f32* bias, i32* ids, f32* weights, i32 experts, i32 topk,
    f32 weight_scale) {
  __shared__ f32 PROB[256];
  __shared__ f32 BV[8];
  __shared__ i32 BI[8];
  __shared__ i32 PICK[1];
  __shared__ f32 CHOSEN[32];
  i32 tid = (i32)threadIdx.x;
  u64 t = (u64)blockIdx.x;
  f32 sel = DEC_LOWEST;
  if (tid < experts) {
    f32 prob = 1.0f / (1.0f + expf(-logits[t * (u64)experts + (u64)tid]));
    PROB[(u64)tid] = prob;
    sel = prob + bias[(u64)tid];
  }
  __syncthreads();
  i32 round = 0;
  while (round < topk) {
    f32 bv = sel;
    i32 bi = tid;
    for (i32 off = 16; off > 0; off >>= 1) {
      f32 ov = __shfl_xor_sync(ALL_LANES, bv, off);
      i32 oi = (i32)__shfl_xor_sync(ALL_LANES, (u32)bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if ((tid & 31) == 0) {
      BV[(u64)(tid >> 5)] = bv;
      BI[(u64)(tid >> 5)] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      u64 w = 1;
      while (w < 8) {
        if (BV[w] > bv || (BV[w] == bv && BI[w] < bi)) {
          bv = BV[w];
          bi = BI[w];
        }
        w += 1;
      }
      PICK[0] = bi;
      ids[t * (u64)topk + (u64)round] = bi;
      CHOSEN[(u64)round] = PROB[(u64)bi];
    }
    __syncthreads();
    if (tid == PICK[0]) {
      sel = DEC_LOWEST;
    }
    __syncthreads();
    round += 1;
  }
  if (tid == 0) {
    f32 sum = 0.0f;
    u64 j = 0;
    while (j < (u64)topk) {
      sum += CHOSEN[j];
      j += 1;
    }
    j = 0;
    while (j < (u64)topk) {
      weights[t * (u64)topk + j] = CHOSEN[j] / (sum + 1e-20f) * weight_scale;
      j += 1;
    }
  }
}

// The end of a layer for every row: the weighted expert outputs summed in
// pair order, the feed-forward convolution over the row's carry, and the
// residual.
//
// grid: (ceil(n / block), rows).
extern "C" __global__ void ink_dec_ffn_out(
    const f32* partial, const f32* ffn_inp, const f32* conv_w, const u64* ptrs, f32* h, i32 n,
    i32 topk, i32 taps, const i32* woff, f32* save, i32 save_width, i32 save_off) {
  u64 i = (u64)(blockIdx.x * blockDim.x + threadIdx.x);
  u64 t = (u64)blockIdx.y;
  u64 nu = (u64)n;
  if (i >= nu) {
    return;
  }
  f32 x = 0.0f;
  u64 j = 0;
  while (j < (u64)topk) {
    x += partial[(t * (u64)topk + j) * nu + i];
    j += 1;
  }
  f32* carry = (f32*)ptrs[t * 6 + P_FFN_CARRY] + i * ((u64)taps - 1);
  u64 r = woff == nullptr ? (u64)0 : (u64)woff[t];
  const f32* w = conv_w + i * (u64)taps;
  f32 conv;
  if (r == 0) {
    conv = conv_row(x, w, carry, taps);
  } else {
    // An earlier row's input is its own sum of the same pairs.
    u64 held = (u64)(taps - 1);
    f32 sum = 0.0f;
    u64 k = 0;
    while (k < held) {
      f32 value;
      if (k + r < held) {
        value = carry[k + r];
      } else {
        u64 row = t + k - held;
        f32 earlier = 0.0f;
        u64 je = 0;
        while (je < (u64)topk) {
          earlier += partial[(row * (u64)topk + je) * nu + i];
          je += 1;
        }
        value = earlier;
      }
      sum += value * w[k];
      k += 1;
    }
    conv = sum + x * w[held];
  }
  f32 v = (x + conv) / sqrtf((f32)(taps + 1));
  if (save == nullptr) {
    carry_push(x, carry, taps);
  } else {
    save[t * (u64)save_width + (u64)save_off + i] = x;
  }
  h[t * nu + i] = ffn_inp[t * nu + i] + v;
}

// The carries of a window's sequence advanced by the rows that were kept:
// each of a slot's four carries takes the saved inputs of rows
// `t .. t + keep[t]` in order, as that many steps a row would have pushed
// them.
//
// grid: (slots, rows), 256 threads. `ptrs` is `[slots][rows][6]` and `save`
// `[slots][rows][width]`, a row's fields being its key, value,
// attention-output and feed-forward inputs (`kv`, `kv`, `n`, `n` wide).
extern "C" __global__ void ink_dec_commit(
    const u64* ptrs, const f32* save, const i32* keep, i32 kv, i32 n, i32 taps) {
  u64 tid = (u64)threadIdx.x;
  u64 step = (u64)blockDim.x;
  u64 slot = (u64)blockIdx.x;
  u64 t = (u64)blockIdx.y;
  u64 rows = (u64)gridDim.y;
  u64 width = 2 * (u64)(kv + n);
  u64 kept = (u64)keep[t];
  if (kept == 0) {
    return;
  }
  const u64* table = ptrs + ((slot * rows + t) * 6 + P_K_CARRY);
  u64 c = tid;
  while (c < width) {
    // Which carry this channel is in, and where in it.
    u64 field;
    u64 at;
    if (c < (u64)kv) {
      field = 0;
      at = c;
    } else if (c < 2 * (u64)kv) {
      field = 1;
      at = c - (u64)kv;
    } else if (c < (u64)(2 * kv + n)) {
      field = 2;
      at = c - 2 * (u64)kv;
    } else {
      field = 3;
      at = c - (u64)(2 * kv + n);
    }
    f32* carry = (f32*)table[field] + at * ((u64)taps - 1);
    u64 j = 0;
    while (j < kept) {
      carry_push(save[(slot * rows + t + j) * width + c], carry, taps);
      j += 1;
    }
    c += step;
  }
}
