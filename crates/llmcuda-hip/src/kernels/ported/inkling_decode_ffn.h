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
