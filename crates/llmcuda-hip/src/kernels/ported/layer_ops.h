// ---- layer_ops.rs -----------------------------------------------------------
//
// Residual add, SwiGLU, sigmoid gating, RMSNorm and its fused forms,
// softplus, standalone RoPE and the causal depthwise convolution.

// `out = a + b`, elementwise, grid-stride over a fixed grid.
extern "C" __global__ void tensor_add(const f32* a, const f32* b, f32* out, i64 n) {
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  while (i < n) {
    out[i] = a[i] + b[i];
    i += stride;
  }
}

// SwiGLU in the reference operand order. Four elements are read ahead of
// the exponentials; each is still read before it is written.
extern "C" __global__ void swiglu_mul(const f32* gate, const f32* up, f32* out, i64 n) {
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  i64 st = stride;
  while (i + 3 * stride < n) {
    const f32* gp = gate + i;
    const f32* up_p = up + i;
    f32* op = out + i;
    f32 g0 = gp[0], g1 = gp[st], g2 = gp[2 * st], g3 = gp[3 * st];
    f32 u0 = up_p[0], u1 = up_p[st], u2 = up_p[2 * st], u3 = up_p[3 * st];
    op[0] = (g0 / (1.0f + expf(-g0))) * u0;
    op[st] = (g1 / (1.0f + expf(-g1))) * u1;
    op[2 * st] = (g2 / (1.0f + expf(-g2))) * u2;
    op[3 * st] = (g3 / (1.0f + expf(-g3))) * u3;
    i += 4 * stride;
  }
  while (i < n) {
    f32 g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
    i += stride;
  }
}

// Elementwise or per-row sigmoid gating, preserving the sigmoid waypoint.
// With `broadcast`, row `i / width` gates every element of its row and its
// sigmoid is stored once, by the thread holding the row's first element.
extern "C" __global__ void sigmoid_gate_mul(
    const f32* x, const f32* gate, f32* sig, f32* out, i64 n, i32 width_, i32 broadcast) {
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  if (broadcast == 0) {
    while (i < n) {
      f32 s = 1.0f / (1.0f + expf(-gate[i]));
      sig[i] = s;
      out[i] = s * x[i];
      i += stride;
    }
  } else {
    i64 width = (i64)width_;
    i64 row_step = stride / width;
    i64 col_step = stride - row_step * width;
    i64 row = i / width;
    i64 col = i - row * width;
    while (i < n) {
      f32 s = 1.0f / (1.0f + expf(-gate[row]));
      if (col == 0) {
        sig[row] = s;
      }
      out[i] = s * x[i];
      i += stride;
      row += row_step;
      col += col_step;
      if (col >= width) {
        col -= width;
        row += 1;
      }
    }
  }
}

// `out = log(1 + exp(x))`, with a passthrough above 20.
extern "C" __global__ void softplus_elementwise(const f32* x, f32* out, i64 n) {
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 i = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  while (i < n) {
    f32 v = x[i];
    out[i] = v > 20.0f ? v : logf(1.0f + expf(v));
    i += stride;
  }
}

// Partial rotary embedding, NEOX pairing. The tail is copied, not computed.
// Angles are double precision because the reference's are. The first
// product of each output is fused and the second rounded on its own.
extern "C" __global__ void rope_partial(
    const f32* x, const u32* positions, f32* out, i32 heads, i32 head_dim, i32 rope_dim,
    f32 theta_base) {
  u64 h = (u64)blockIdx.x;
  u64 t = (u64)blockIdx.y;
  i32 j = (i32)threadIdx.x;
  u64 base = (t * (u64)heads + h) * (u64)head_dim;
  if (j >= rope_dim) {
    out[base + (u64)j] = x[base + (u64)j];
  } else if (j < rope_dim / 2) {
    i32 half = rope_dim / 2;
    f64 freq = pow((f64)theta_base, -2.0 * (f64)j / (f64)rope_dim);
    f64 angle = (f64)positions[t] * freq;
    f32 sin_a = (f32)sin(angle);
    f32 cos_a = (f32)cos(angle);
    f32 x0 = x[base + (u64)j];
    f32 x1 = x[base + (u64)(j + half)];
    out[base + (u64)j] = fmaf(x0, cos_a, -(x1 * sin_a));
    out[base + (u64)(j + half)] = fmaf(x0, sin_a, x1 * cos_a);
  }
}

// `y = x / sqrt(mean(x^2) + eps) * weight`, one row a block.
extern "C" __global__ void rms_norm_rows(
    const f32* x, const f32* weight, f32* out, i32 width, f32 eps) {
  f32 inv = inverse_rms(x, width, eps);
  u64 base = (u64)blockIdx.x * (u64)width;
  i32 j = (i32)threadIdx.x;
  while (j < width) {
    out[base + (u64)j] = x[base + (u64)j] * inv * weight[j];
    j += (i32)blockDim.x;
  }
}

// RMSNorm and the SwiGLU multiply that consumes it, in one launch.
extern "C" __global__ void rms_norm_swiglu_rows(
    const f32* x, const f32* weight, const f32* gate, f32* normed, f32* out, i32 width,
    f32 eps) {
  f32 inv = inverse_rms(x, width, eps);
  u64 base = (u64)blockIdx.x * (u64)width;
  i32 j = (i32)threadIdx.x;
  while (j < width) {
    f32 nv = x[base + (u64)j] * inv * weight[j];
    normed[base + (u64)j] = nv;
    f32 g = gate[base + (u64)j];
    out[base + (u64)j] = (g / (1.0f + expf(-g))) * nv;
    j += (i32)blockDim.x;
  }
}

// `rms_norm_swiglu_rows` handing its output straight on as int8 quants and
// one scale per 32 elements. blockDim.x == width, a multiple of 32.
extern "C" __global__ void rms_norm_swiglu_q8_rows(
    const f32* x, const f32* weight, const f32* gate, i8* q, f32* scales, i32 width, f32 eps) {
  u64 j = (u64)threadIdx.x;
  u64 base = (u64)blockIdx.x * (u64)width;
  f32 v = x[base + j];
  f32 sum_sq = block_reduce_sum(v * v);
  f32 inv_rms = 1.0f / sqrtf(sum_sq / (f32)width + eps);
  f32 nv = v * inv_rms * weight[j];
  f32 g = gate[base + j];
  f32 o = (g / (1.0f + expf(-g))) * nv;

  f32 a = fabsf(o);
  for (i32 off = 16; off > 0; off >>= 1) {
    a = fmaxf(a, __shfl_xor_sync(ALL_LANES, a, off));
  }
  f32 d = a > 0.0f ? a / 127.0f : 1.0f;
  f32 inv = a > 0.0f ? 127.0f / a : 0.0f;
  i32 qi = f32_as_i32(rintf(o * inv));
  qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
  q[base + j] = (i8)qi;
  if ((j & 31u) == 0u) {
    scales[(base + j) >> 5] = d;
  }
}

// Causal depthwise convolution over `[tokens][channels]`, reading the
// carried cache for positions before this batch. Taps accumulate in
// ascending order, each product rounded before it is added.
extern "C" __global__ void conv1d_causal_depthwise(
    const f32* x, const f32* weight, const f32* state, f32* out, i32 channels,
    i32 conv_kernel) {
  i32 ch = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
  if (ch >= channels) {
    return;
  }
  i32 t = (i32)blockIdx.y;
  i32 carry = conv_kernel - 1;
  i32 first = t - carry;
  // Walked, not indexed: a pointer below the start of `x` is formed for a
  // tap that reads the cache instead, and never dereferenced.
  i64 xi = (i64)first * (i64)channels + (i64)ch;
  const f32* sp = state + ((i64)ch * (i64)carry + (i64)t);
  const f32* wp = weight + ((i64)ch * (i64)conv_kernel);
  f32 acc = 0.0f;
  for (i32 i = 0; i < conv_kernel; i += 1) {
    f32 xv = first + i >= 0 ? x[xi] : *sp;
    acc += xv * *wp;
    xi += (i64)channels;
    sp += 1;
    wp += 1;
  }
  out[(i64)t * (i64)channels + (i64)ch] = acc;
}

// The whole convolution for a one-token step, cache advanced in place.
extern "C" __global__ void conv1d_step(
    const f32* x, const f32* weight, f32* state, f32* out, i32 channels, i32 conv_kernel) {
  i32 ch = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
  if (ch >= channels) {
    return;
  }
  i32 carry = conv_kernel - 1;
  out[ch] = conv_step_channel(
      x[ch], weight + (i64)ch * (i64)conv_kernel, state + (i64)ch * (i64)carry, carry);
}

// `conv1d_step` over up to eight sequences, one grid.y slice each; the
// per-sequence caches arrive as eight address slots.
extern "C" __global__ void conv1d_step_batch(
    const f32* x, const f32* weight, u64 s0, u64 s1, u64 s2, u64 s3, u64 s4, u64 s5, u64 s6,
    u64 s7, f32* out, i32 channels, i32 conv_kernel) {
  i32 ch = (i32)(blockIdx.x * blockDim.x + threadIdx.x);
  if (ch >= channels) {
    return;
  }
  i32 z = (i32)blockIdx.y;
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
  i32 carry = conv_kernel - 1;
  i64 at = (i64)z * (i64)channels + (i64)ch;
  out[at] = conv_step_channel(
      x[at], weight + (i64)ch * (i64)conv_kernel, state + (i64)ch * (i64)carry, carry);
}

// Advance the convolution cache to the last conv_kernel - 1 inputs. Safe in
// place without staging: slot j takes a value of `x` or a later cache slot.
extern "C" __global__ void conv1d_update_state(
    const f32* x, f32* state, i32 seq_len, i32 channels, i32 conv_kernel) {
  i32 carry = conv_kernel - 1;
  i64 stride = (i64)blockDim.x * (i64)gridDim.x;
  i64 ch = (i64)blockIdx.x * (i64)blockDim.x + (i64)threadIdx.x;
  while (ch < (i64)channels) {
    f32* row = state + ch * (i64)carry;
    for (i32 j = 0; j < carry; j += 1) {
      i32 u = seq_len - carry + j;
      row[j] = u >= 0 ? x[(i64)u * (i64)channels + ch] : row[u + carry];
    }
    ch += stride;
  }
}
