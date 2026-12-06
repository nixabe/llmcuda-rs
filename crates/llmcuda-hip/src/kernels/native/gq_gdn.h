// The Gated DeltaNet's glue around the recurrence, for `gq.h`'s set.

// ---- Gated DeltaNet glue ----------------------------------------------------

// The causal depthwise convolution over a pass's `qkv` channels, then SiLU,
// split into `q` `[T][key_dim]`, `k` `[T][key_dim]` and `v`
// `[T][value_dim]`. Channel `c` of position `t` is `qkvz[t * stride + c]`;
// the weight is `[channels][K]` and the carried state `[channels][K - 1]`,
// position -1 last, advanced to the pass's last `K - 1` inputs —
// `llmcuda_kernels::conv::causal_depthwise_conv1d`. A thread a channel.
extern "C" __global__ void gq_gdn_conv(const float* __restrict__ qkvz, long long stride,
                                       int key_dim, int value_dim,
                                       const float* __restrict__ weight, float* __restrict__ state,
                                       float* __restrict__ q, float* __restrict__ k,
                                       float* __restrict__ v, int T, int K) {
  const int channels = 2 * key_dim + value_dim;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  float w[8], hist[8];
  for (int i = 0; i < K; ++i) w[i] = weight[(long long)c * K + i];
  for (int i = 0; i < K - 1; ++i) hist[i] = state[(long long)c * (K - 1) + i];
  for (int t = 0; t < T; ++t) {
    const float x = qkvz[(long long)t * stride + c];
    float acc = w[K - 1] * x;
    for (int i = 0; i < K - 1; ++i) acc = fmaf(w[i], hist[i], acc);
    for (int i = 0; i + 1 < K - 1; ++i) hist[i] = hist[i + 1];
    if (K > 1) hist[K - 2] = x;
    const float y = gq_silu(acc);
    if (c < key_dim) q[(long long)t * key_dim + c] = y;
    else if (c < 2 * key_dim) k[(long long)t * key_dim + c - key_dim] = y;
    else v[(long long)t * value_dim + c - 2 * key_dim] = y;
  }
  for (int i = 0; i < K - 1; ++i) state[(long long)c * (K - 1) + i] = hist[i];
}

// `beta = sigmoid(ba[t][v])`, `log_decay = softplus(ba[t][vh + v] + dt[v]) *
// a[v]`, each `[T][vh]`.
extern "C" __global__ void gq_gdn_gates(const float* __restrict__ ba, const float* __restrict__ dt,
                                        const float* __restrict__ a, float* __restrict__ beta,
                                        float* __restrict__ log_decay, int T, int vh) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * vh) return;
  const int t = i / vh, h = i % vh;
  beta[i] = gq_sigmoid(ba[t * 2 * vh + h]);
  const float x = ba[t * 2 * vh + vh + h] + dt[h];
  const float sp = x > 20.0f ? x : log1pf(expf(x));
  log_decay[i] = sp * a[h];
}

// `gated[t][h][j] = rms(out[t][h])[j] * norm[j] * sigmoid(z[t][h][j])`, the
// gate `z` at `qkvz[t * stride + z_offset + h * D + j]`. One block a
// (position, head), `D` threads (at most 1,024).
extern "C" __global__ void gq_gdn_norm_gate(const float* __restrict__ out,
                                            const float* __restrict__ qkvz, long long stride,
                                            int z_offset, const float* __restrict__ norm,
                                            float* __restrict__ gated, int vh, int D, float eps) {
  __shared__ float red[32];
  const int t = blockIdx.x, h = blockIdx.y, j = threadIdx.x;
  const long long at = ((long long)t * vh + h) * D + j;
  const float x = out[at];
  float s = gq_wave_sum(x * x);
  if ((j & 31) == 0) red[j >> 5] = s;
  __syncthreads();
  if (j < 32) {
    float r = j < (D >> 5) ? red[j] : 0.0f;
    r = gq_wave_sum(r);
    if (j == 0) red[0] = r;
  }
  __syncthreads();
  const float scale = 1.0f / sqrtf(red[0] / (float)D + eps);
  const float z = qkvz[(long long)t * stride + z_offset + h * D + j];
  gated[at] = x * scale * norm[j] * gq_sigmoid(z);
}
