__global__ void gdn_chunk_solve_and_apply(
    float* __restrict__ uprime,
    float* __restrict__ lambda_last,
    const float* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ beta,
    const float* __restrict__ k_norm,
    const float* __restrict__ kk,
    const float* __restrict__ kq,
    const float* __restrict__ sik,
    const float* __restrict__ oint,
    float* __restrict__ out,
    int head_dim,
    int value_heads,
    int qk_heads,
    int chunk_start,
    int c
) {
    extern __shared__ float shared[];
    float* u     = shared;                              // [c][VB], holds U'
    float* gcum  = shared + (long long)c * VB;          // [c], log space
    float* decay = gcum + c;                            // [SOLVE_TT][c]

    int h = blockIdx.x;
    // `vl` is the value index within the band and `tsub` the output section's
    // token lane. Sections 1, 2 and 4a use `vl` alone and idle the rest.
    int vl = threadIdx.x & (VB - 1);
    int tsub = threadIdx.x / VB;
    int vi = blockIdx.y * VB + vl;
    // Modulo, not division. See `super::gdn`'s module docs.
    int hq = h % qk_heads;

    // Cumulative in-chunk log-decay, in log space. One thread, sequential, in
    // the reference's exact order: a parallel prefix scan would associate the
    // sum differently and give a different decay, on a quantity that
    // multiplies every output in the chunk.
    //
    // `lambda[t] = expf(running)` here is unusable: `running` reaches -91.58
    // on this model, so `lambda[t]` underflows and `v_t / lambda[t]` goes to
    // inf and then NaN. Everything below exponentiates a *difference* of two
    // gcum entries, bounded above by 1 for non-positive log-decays.
    if (threadIdx.x == 0) {
        float running = 0.0f;
        for (int t = 0; t < c; ++t) {
            running += log_decay[(long long)(chunk_start + t) * value_heads + h];
            gcum[t] = running;
        }
    }
    __syncthreads();

    // --- 1/2. Forward substitution for U', one row per iteration. ----------
    //
    // u'_t = W'_t - beta_t * sum_{i<t} (k_i . k_t) exp(gcum_t - gcum_i) u'_i,
    // W'_t = beta_t * (v_t - exp(gcum_t) * (S_in k_t)).
    //
    // Thread vi owns column vi of U' throughout, so the inner reduction is a
    // per-thread sequential loop over i; the only cross-thread step is the
    // __syncthreads() that publishes row t before row t+1 reads it.
    // u[i * VB + vl] is bank-conflict free: consecutive vl land in
    // consecutive banks.
    for (int t = 0; t < c; ++t) {
        long long ht = (long long)(chunk_start + t) * value_heads + h;
        float beta_t = beta[ht];
        const float* kk_row = kk + ((long long)hq * c + t) * c;

        // The whole block fills `decay`, with the whole coefficient rather
        // than the exponential alone: `beta_t * kk_row[i] * decay[i]` does
        // not depend on `vl`, and the row is shared by every thread. That
        // leaves the inner loop one shared read and one multiply-add, on
        // this kernel's critical path (sequential in `t`, one VB-wide row).
        //
        // Bit-identical. `acc -= beta_t * kk_row[i] * decay[i] * u[...]`
        // associates left to right, so `(beta_t * kk_row[i]) * expf(...)` is
        // the same product in the same order, formed once instead of VB
        // times.
        for (int i = threadIdx.x; i < t; i += blockDim.x) {
            decay[i] = beta_t * kk_row[i] * expf(gcum[t] - gcum[i]);
        }
        __syncthreads();

        if (tsub == 0) {
        float v_t = v[ht * head_dim + vi];

        float acc = beta_t * (v_t - expf(gcum[t]) * sik[((long long)h * c + t) * head_dim + vi]);

        for (int i = 0; i < t; ++i) {
            acc -= decay[i] * u[i * VB + vl];
        }

        u[t * VB + vl] = acc;
        }
        // Publishes row t, and holds every thread until the whole block is
        // done reading `decay` before the next iteration overwrites it.
        __syncthreads();
    }

    // --- 3. Per-token output, from the state *including* token t's update. --
    for (int t0 = 0; t0 < c; t0 += SOLVE_TT) {
        int t = t0 + tsub;
        // One `decay` row per token lane, so the SOLVE_TT tokens in flight do
        // not overwrite each other's.
        float* dec = decay + tsub * c;
        if (t < c) {
            // As in sections 1 and 2: `kq_row[i]` is folded into the row.
            // `kq_row[i] * dec[i] * u[...]` associates left to right, so
            // this is the same product in the same order.
            const float* kq_row = kq + ((long long)hq * c + t) * c;
            for (int i = vl; i <= t; i += VB) {
                dec[i] = kq_row[i] * expf(gcum[t] - gcum[i]);
            }
        }
        __syncthreads();

        if (t < c) {
        float o_intra = 0.0f;
        for (int i = 0; i <= t; ++i) {
            o_intra += dec[i] * u[i * VB + vl];
        }
        float o_inter = expf(gcum[t]) * oint[((long long)h * c + t) * head_dim + vi];
        long long ht = (long long)(chunk_start + t) * value_heads + h;
        out[ht * head_dim + vi] = o_inter + o_intra;
        }
        __syncthreads();
    }

    // --- 4a. Publish U' with the chunk-end decay folded in. ---------------
    //
    // `r_i = exp(gcum_{c-1} - gcum_i)` is llama.cpp's `g_diff = g_last -
    // g_cum` exactly (`delta-net-base.cpp:201-227`). Folding it here rather
    // than inside the state update costs `c` multiplies per column instead
    // of `c * head_dim`.
    //
    // The state update is `gdn_chunk_state_update`, a separate launch, for
    // occupancy. This kernel has one thread per (head, vi) -- 4,096 threads,
    // 128 warps, about 5% of what 72 SMs can hold -- because `vi` is the
    // only axis sections 1 through 3 are parallel over. The state update is
    // parallel over (head, vi, j): 524,288 independent outputs. Here it
    // would run two thirds of this kernel's arithmetic at a twentieth of the
    // machine.
    for (int i = threadIdx.x; i < c; i += blockDim.x) {
        decay[i] = expf(gcum[c - 1] - gcum[i]);
    }
    __syncthreads();

    // Every `i` is independent, so this walks the token lanes as well.
    for (int i = tsub; i < c; i += SOLVE_TT) {
        uprime[((long long)h * c + i) * head_dim + vi] = u[i * VB + vl] * decay[i];
    }
    if (threadIdx.x == 0 && blockIdx.y == 0) lambda_last[h] = expf(gcum[c - 1]);
}

// The chunk-end state update, split out of the solve for occupancy:
//
//   S[h][vi][j] = lambda_last[h] * S[h][vi][j] + sum_i U'[h][i][vi] k[i][j]
//
// grid: (value_heads, head_dim / STATE_VB, head_dim / STATE_JB), one thread
// per 4x4 tile of (vi, j) cells. Every output is independent.
//
// The `i` loop runs ascending and the update is a single fused
// `lambda * S + acc`: reassociating the sum, or splitting the fused
// multiply-add into a scale pass and an accumulate pass, would round
// differently on a value that is carried into every later chunk.
#define STATE_VT 4
// State columns one thread owns; `STATE_VT` is its value indices. Both 4, so
// the two operands of the outer product are one `float4` each.
//
// One `(vi, j)` cell per thread, looping `i`, is one global load and one
// shared load per FMA: two memory instructions per multiply-add, on a part
// that issues 4 of the former and 64 of the latter per SM per clock. Neither
// operand of `S[vi][j] += sum_i u[i][vi] * k[i][j]` depends on the other's
// index, so a 4x4 register tile reads two `float4`s and does sixteen
// multiply-adds: sixteen times the arithmetic per instruction.
#define STATE_JT 4
// Threads spanning the block's value band and its column band. The `j` lanes
// are the fast axis so that a warp's 32 `float4` column loads are 512
// contiguous bytes -- four full transactions -- while its `su` load is one
// address broadcast to all 32.
#define STATE_VLANES 8
#define STATE_JLANES 32
// The bands themselves. `STATE_JB` is the whole 128-wide state row: the
// block covers 32x128 cells with 256 threads and `grid.z` is 1, so `uprime`
// is staged once per value band.
#define STATE_VB (STATE_VLANES * STATE_VT)
#define STATE_JB (STATE_JLANES * STATE_JT)

__global__ void gdn_chunk_state_update(
    float* __restrict__ state,
    const float* __restrict__ uprime,
    const float* __restrict__ k_norm,
    const float* __restrict__ lambda_last,
    int head_dim,
    int qk_heads,
    int chunk_start,
    int c
) {
    extern __shared__ float su[];                       // [c][STATE_VB]

    int h  = blockIdx.x;
    int v0 = blockIdx.y * STATE_VB;
    int j0 = blockIdx.z * STATE_JB;
    int hq = h % qk_heads;

    // `j` is the fast axis; see `STATE_JLANES`.
    int jl = threadIdx.x & (STATE_JLANES - 1);
    int vl = threadIdx.x / STATE_JLANES;
    int vi = v0 + vl * STATE_VT;
    int j  = j0 + jl * STATE_JT;

    // Staged once per block and read `c` times by each of its `j` lanes. A
    // row past `head_dim` stages zeros, so the inner loop needs no guard.
    for (int idx = threadIdx.x; idx < c * STATE_VB; idx += blockDim.x) {
        int i = idx / STATE_VB;
        int lv = idx % STATE_VB;
        su[idx] = v0 + lv < head_dim
            ? uprime[((long long)h * c + i) * head_dim + v0 + lv]
            : 0.0f;
    }
    __syncthreads();

    // `head_dim` is a multiple of 32 and `vi` and `j` are multiples of 4, so
    // one bound checked here covers all four cells and both `float4` loads.
    int live = vi < head_dim && j < head_dim;

    float acc[STATE_VT][STATE_JT];
    #pragma unroll
    for (int a = 0; a < STATE_VT; ++a) {
        #pragma unroll
        for (int b = 0; b < STATE_JT; ++b) acc[a][b] = 0.0f;
    }

    if (live) {
        for (int i = 0; i < c; ++i) {
            float4 uu = *(const float4*)(su + i * STATE_VB + vl * STATE_VT);
            float4 kk = *(const float4*)(
                k_norm + ((long long)(chunk_start + i) * qk_heads + hq) * head_dim + j);
            const float* up = (const float*)&uu;
            const float* kp = (const float*)&kk;
            #pragma unroll
            for (int a = 0; a < STATE_VT; ++a) {
                #pragma unroll
                for (int b = 0; b < STATE_JT; ++b) acc[a][b] += up[a] * kp[b];
            }
        }

        float lam = lambda_last[h];
        #pragma unroll
        for (int a = 0; a < STATE_VT; ++a) {
            float* cell = state + ((long long)h * head_dim + vi + a) * head_dim + j;
            #pragma unroll
            for (int b = 0; b < STATE_JT; ++b) cell[b] = lam * cell[b] + acc[a][b];
        }
    }
}

}
