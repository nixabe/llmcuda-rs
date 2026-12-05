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

    // Cumulative in-chunk log-decay, kept in log space. One thread,
    // accumulated sequentially in the reference's exact order: a parallel
    // prefix scan would sum the log-decays in a different association and give
    // a different decay for the same input, which is a gratuitous divergence
    // on a quantity that multiplies every output in the chunk.
    //
    // Exponentiating here — `lambda[t] = expf(running)` — is unusable:
    // `running` reaches -91.58 on this model, so `lambda[t]` underflows and
    // a `v_t / lambda[t]` overflows to inf and then NaN. Everything below
    // exponentiates a *difference* of two gcum entries instead, which is
    // bounded above by 1 for non-positive log-decays.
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
    // per-thread sequential loop over i with no cross-thread communication —
    // only the __syncthreads() that publishes row t before row t+1 reads it.
    // u[i * VB + vl] is bank-conflict free: consecutive vl land in
    // consecutive banks.
    //
    // decay[i] is rebuilt cooperatively each iteration rather than recomputed
    // per thread: the row is `c` exponentials shared by all `head_dim` threads,
    // so computing it once costs 1/head_dim of the alternative on a kernel
    // whose inner loop is otherwise pure multiply-add.
    for (int t = 0; t < c; ++t) {
        long long ht = (long long)(chunk_start + t) * value_heads + h;
        float beta_t = beta[ht];
        const float* kk_row = kk + ((long long)hq * c + t) * c;

        // The whole block fills `decay`, and it fills the *whole* coefficient
        // rather than the exponential alone.
        //
        // `beta_t * kk_row[i] * decay[i]` does not depend on `vl`, so in
        // the inner loop below all VB lanes would recompute the same two
        // products and reload the same `kk_row[i]` from global. Hoisting them
        // here leaves that loop one shared read and one multiply-add, which
        // matters more than the arithmetic saved: sections 1 and 2 are a
        // forward substitution, sequential in `t`, running on one VB-wide row
        // of threads, and they are this kernel's critical path.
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
            // As in sections 1 and 2: `kq_row[i]` does not depend on `vl`, so
            // it is folded into the row here instead of being reloaded from
            // global by all VB lanes. `kq_row[i] * dec[i] * u[...]` associates
            // left to right, so this is the same product in the same order.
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
    // g_cum` exactly (`delta-net-base.cpp:201-227`), reached from the
    // substitution above rather than transcribed. Folding it here rather than
    // inside the state update costs `c` multiplies per column instead of
    // `c * head_dim`.
    //
    // The state update itself is `gdn_chunk_state_update`, a separate launch,
    // and the reason is occupancy. This kernel has one thread per (head, vi)
    // — 4,096 threads, 128 warps, about 5% of what 72 SMs can hold — because
    // `vi` is the only axis sections 1 through 3 are parallel over. The state
    // update is parallel over (head, vi, j) as well: 524,288 independent
    // outputs. Leaving it here would run two thirds of this kernel's
    // arithmetic at a twentieth of the machine.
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
// per 4x4 tile of (vi, j) cells. Every output is independent, so this
// saturates where the solve could not.
//
// The `i` loop runs ascending and the update is a single fused
// `lambda * S + acc`: reassociating the sum or
// splitting the fused multiply-add into a scale pass and an accumulate pass
// would round differently on a value that is carried into every later chunk.
#define STATE_VT 4
// State columns one thread owns, and value indices it owns. Both 4, so the
// two operands of the outer product are one `float4` each and the thread does
// sixteen multiply-adds with them.
//
// One `(vi, j)` cell per thread, looping `i`, is:
//
//   float kv = k_norm[...j];              // one global load
//   acc += su[i * STATE_VB + vl] * kv;    // one shared load, one FMA
//
// Two memory instructions per multiply-add, on a part that issues 4 of the
// former and 64 of the latter per SM per clock. The state update is a rank-`c`
// outer product -- `S[vi][j] += sum_i u[i][vi] * k[i][j]` -- and neither
// operand depends on the other's index, so a 4x4 register tile reads two
// `float4`s and does sixteen multiply-adds with them. Sixteen times the
// arithmetic per instruction.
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

    // `j` is the fast axis: consecutive threads take consecutive columns, so
    // a warp's column loads are contiguous and its `su` load is a broadcast.
    int jl = threadIdx.x & (STATE_JLANES - 1);
    int vl = threadIdx.x / STATE_JLANES;
    int vi = v0 + vl * STATE_VT;
    int j  = j0 + jl * STATE_JT;

    // Staged once per block and read `c` times by every one of the block's
    // `j` lanes. A row past `head_dim` stages zeros, which contribute exactly
    // nothing rather than needing a guard in the inner loop.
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
