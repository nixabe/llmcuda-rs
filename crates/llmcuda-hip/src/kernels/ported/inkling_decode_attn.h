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

