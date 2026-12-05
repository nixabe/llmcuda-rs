// grid.z is the sequence: batched prefill runs equal-length chunks whose
// activations are sequence-major slices of one flattened buffer, so a z
// slice is a fixed stride, and only the recurrent state -- one allocation
// per sequence -- needs the eight scalar pointer slots, selected by a
// warp-uniform switch exactly as `gdn_recurrent_step` selects its own. Each
// sequence's scan touches only its own z slice and its own state, so a
// batch's scans are bit-identical to serial launches.
__global__ void gdn_scan_prefill(
    unsigned long long s0, unsigned long long s1,
    unsigned long long s2, unsigned long long s3,
    unsigned long long s4, unsigned long long s5,
    unsigned long long s6, unsigned long long s7,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v,
    const float* __restrict__ log_decay,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int head_dim,
    int value_heads,
    int qk_heads,
    int seq_len
) {
    int h  = blockIdx.x;
    int vi0 = (blockIdx.y * SCAN_WARPS + threadIdx.y) * SCAN_COLS;
    if (vi0 >= head_dim) return;
    int z = blockIdx.z;
    float* state;
    switch (z) {
        case 0: state = (float*)s0; break;
        case 1: state = (float*)s1; break;
        case 2: state = (float*)s2; break;
        case 3: state = (float*)s3; break;
        case 4: state = (float*)s4; break;
        case 5: state = (float*)s5; break;
        case 6: state = (float*)s6; break;
        default: state = (float*)s7; break;
    }
    q_norm    += (long long)z * seq_len * qk_heads * head_dim;
    k_norm    += (long long)z * seq_len * qk_heads * head_dim;
    v         += (long long)z * seq_len * value_heads * head_dim;
    log_decay += (long long)z * seq_len * value_heads;
    beta      += (long long)z * seq_len * value_heads;
    out       += (long long)z * seq_len * value_heads * head_dim;
    int lane = threadIdx.x;
    int nr = head_dim >> 5;

    // Modulo, not division. See `super::gdn`'s module docs.
    int hq = h % qk_heads;

    float sreg[SCAN_COLS][SCAN_MAXR];
    #pragma unroll
    for (int c = 0; c < SCAN_COLS; ++c) {
        long long sbase = ((long long)h * head_dim + vi0 + c) * head_dim;
        #pragma unroll
        for (int r = 0; r < SCAN_MAXR; ++r) {
            sreg[c][r] = (r < nr) ? state[sbase + r * 32 + lane] : 0.0f;
        }
    }

    for (int t = 0; t < seq_len; ++t) {
        long long ht = (long long)t * value_heads + h;
        long long qk = ((long long)t * qk_heads + hq) * head_dim;

        float kj[SCAN_MAXR], qj[SCAN_MAXR];
        #pragma unroll
        for (int r = 0; r < SCAN_MAXR; ++r) {
            if (r < nr) {
                kj[r] = k_norm[qk + r * 32 + lane];
                qj[r] = q_norm[qk + r * 32 + lane];
            } else {
                kj[r] = 0.0f;
                qj[r] = 0.0f;
            }
        }

        // `expf`, not `__expf`: the decay multiplies the whole state every
        // token, so a systematic bias compounds over the context rather than
        // averaging out. Same choice, and same reasoning, as the decode step.
        float decay = expf(log_decay[ht]);

        // 1. Decay, held in registers rather than written and re-read.
        // 2. Delta correction against the *decayed* state.
        float predicted[SCAN_COLS] = {};
        #pragma unroll
        for (int c = 0; c < SCAN_COLS; ++c) {
            #pragma unroll
            for (int r = 0; r < SCAN_MAXR; ++r) {
                sreg[c][r] *= decay;
                predicted[c] += sreg[c][r] * kj[r];
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int c = 0; c < SCAN_COLS; ++c) {
                predicted[c] += __shfl_xor_sync(0xffffffff, predicted[c], off);
            }
        }
        float b = beta[ht];
        float vcorr[SCAN_COLS];
        #pragma unroll
        for (int c = 0; c < SCAN_COLS; ++c) {
            vcorr[c] = b * (v[ht * head_dim + vi0 + c] - predicted[c]);
        }

        // 3. Outer-product update, and 4. the output from the *updated* state,
        //    in one pass: the freshly written state is consumed for the output
        //    while it is still in the register.
        float o[SCAN_COLS] = {};
        #pragma unroll
        for (int c = 0; c < SCAN_COLS; ++c) {
            #pragma unroll
            for (int r = 0; r < SCAN_MAXR; ++r) {
                sreg[c][r] += vcorr[c] * kj[r];
                o[c] += sreg[c][r] * qj[r];
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int c = 0; c < SCAN_COLS; ++c) {
                o[c] += __shfl_xor_sync(0xffffffff, o[c], off);
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int c = 0; c < SCAN_COLS; ++c) out[ht * head_dim + vi0 + c] = o[c];
        }
    }

    #pragma unroll
    for (int c = 0; c < SCAN_COLS; ++c) {
        long long sbase = ((long long)h * head_dim + vi0 + c) * head_dim;
        #pragma unroll
        for (int r = 0; r < SCAN_MAXR; ++r) {
            if (r < nr) state[sbase + r * 32 + lane] = sreg[c][r];
        }
    }
}


// Four per-lane partial sums to four warp totals in six shuffles.
//
// A lane of the scan carries a partial for each of its warp's `SCAN_COLS`
// columns, and reducing each across the warp on its own is five shuffles and
// five adds a column. Nothing needs all four totals in every lane at the
// *end* of the reduction, only somewhere: so the first exchange keeps two
// columns in each half of the warp and sends the other two across, the second
// keeps one in each quarter, and the last three reduce one value inside eight
// lanes. Lane `l` finishes holding the total of column `l >> 3`.
//
// Each total is still the `16, 8, 4, 2, 1` xor tree over the same 32
// partials, so it is the bits the column-by-column reduction produced:
// only which lane ends up holding it changed.
__device__ __forceinline__ float scan_fold4(float p0, float p1, float p2, float p3, int lane) {
    bool half = (lane & 16) != 0;
    float keep_a = half ? p2 : p0;
    float keep_b = half ? p3 : p1;
    float send_a = half ? p0 : p2;
    float send_b = half ? p1 : p3;
    keep_a += __shfl_xor_sync(0xffffffff, send_a, 16);
    keep_b += __shfl_xor_sync(0xffffffff, send_b, 16);
    bool quarter = (lane & 8) != 0;
    float keep = quarter ? keep_b : keep_a;
    float send = quarter ? keep_a : keep_b;
    keep += __shfl_xor_sync(0xffffffff, send, 8);
    keep += __shfl_xor_sync(0xffffffff, keep, 4);
    keep += __shfl_xor_sync(0xffffffff, keep, 2);
    keep += __shfl_xor_sync(0xffffffff, keep, 1);
    return keep;
}

// `gdn_scan_prefill` with fewer instructions a token, and the same floats.
//
// The scan is a sequential walk with every warp resident, so what a token
// costs is what a warp issues for it, and the arithmetic proper -- sixteen
// state elements a lane, four operations each -- was a third of that. The
// rest was two column-by-column warp reductions (forty shuffles and forty
// adds) and an `expf` every lane took of a scalar its whole head shares.
// Here the reductions fold (`scan_fold4`), the correction is computed in the
// eight lanes that hold a column's prediction and handed to the rest in four
// shuffles, and the decay arrives precomputed (`gdn_scan_decay`).
//
// Every float is produced by the operation that produced it in
// `gdn_scan_prefill`, on the same operands, in the same order; the
// differential test holds the two kernels to equal bits. `SCAN_COLS` is
// four here by construction, not by tuning: the fold is written for it.
//
// grid, block and the sequence axis: as `gdn_scan_prefill`.
__global__ void gdn_scan_prefill_fold(
    unsigned long long s0, unsigned long long s1,
    unsigned long long s2, unsigned long long s3,
    unsigned long long s4, unsigned long long s5,
    unsigned long long s6, unsigned long long s7,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ v,
    const float* __restrict__ decay_in,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int head_dim,
    int value_heads,
    int qk_heads,
    int seq_len
) {
    int h  = blockIdx.x;
    int vi0 = (blockIdx.y * SCAN_WARPS + threadIdx.y) * SCAN_COLS;
    if (vi0 >= head_dim) return;
    int z = blockIdx.z;
    float* state;
    switch (z) {
        case 0: state = (float*)s0; break;
        case 1: state = (float*)s1; break;
        case 2: state = (float*)s2; break;
        case 3: state = (float*)s3; break;
        case 4: state = (float*)s4; break;
        case 5: state = (float*)s5; break;
        case 6: state = (float*)s6; break;
        default: state = (float*)s7; break;
    }
    int lane = threadIdx.x;
    int nr = head_dim >> 5;
    // The column whose totals this lane holds after a fold.
    int col = lane >> 3;

    // Modulo, not division. See `super::gdn`'s module docs.
    int hq = h % qk_heads;

    // Everything a token reads, as pointers that advance by a stride.
    const float* kp = k_norm + ((long long)z * seq_len * qk_heads + hq) * head_dim + lane;
    const float* qp = q_norm + ((long long)z * seq_len * qk_heads + hq) * head_dim + lane;
    const float* vp = v + ((long long)z * seq_len * value_heads + h) * head_dim + vi0 + col;
    const float* dp = decay_in + (long long)z * seq_len * value_heads + h;
    const float* bp = beta + (long long)z * seq_len * value_heads + h;
    float*       op = out + ((long long)z * seq_len * value_heads + h) * head_dim + vi0 + col;
    long long qk_stride = (long long)qk_heads * head_dim;
    long long v_stride  = (long long)value_heads * head_dim;

    float sreg[SCAN_COLS][SCAN_MAXR];
    #pragma unroll
    for (int c = 0; c < SCAN_COLS; ++c) {
        long long sbase = ((long long)h * head_dim + vi0 + c) * head_dim;
        #pragma unroll
        for (int r = 0; r < SCAN_MAXR; ++r) {
            sreg[c][r] = (r < nr) ? state[sbase + r * 32 + lane] : 0.0f;
        }
    }

    for (int t = 0; t < seq_len; ++t) {
        float kj[SCAN_MAXR], qj[SCAN_MAXR];
        #pragma unroll
        for (int r = 0; r < SCAN_MAXR; ++r) {
            if (r < nr) {
                kj[r] = kp[r * 32];
                qj[r] = qp[r * 32];
            } else {
                kj[r] = 0.0f;
                qj[r] = 0.0f;
            }
        }
        float decay = *dp;

        // 1. Decay, held in registers rather than written and re-read.
        // 2. Delta correction against the *decayed* state.
        float predicted[SCAN_COLS] = {};
        #pragma unroll
        for (int c = 0; c < SCAN_COLS; ++c) {
            #pragma unroll
            for (int r = 0; r < SCAN_MAXR; ++r) {
                sreg[c][r] *= decay;
                predicted[c] += sreg[c][r] * kj[r];
            }
        }
        float pred = scan_fold4(predicted[0], predicted[1], predicted[2], predicted[3], lane);
        float mine = (*bp) * (*vp - pred);
        float vcorr[SCAN_COLS];
        #pragma unroll
        for (int c = 0; c < SCAN_COLS; ++c) {
            vcorr[c] = __shfl_sync(0xffffffff, mine, c * 8);
        }

        // 3. Outer-product update, and 4. the output from the *updated* state,
        //    in one pass: the freshly written state is consumed for the output
        //    while it is still in the register.
        float o[SCAN_COLS] = {};
        #pragma unroll
        for (int c = 0; c < SCAN_COLS; ++c) {
            #pragma unroll
            for (int r = 0; r < SCAN_MAXR; ++r) {
                sreg[c][r] += vcorr[c] * kj[r];
                o[c] += sreg[c][r] * qj[r];
            }
        }
        float total = scan_fold4(o[0], o[1], o[2], o[3], lane);
        if ((lane & 7) == 0) *op = total;

        kp += qk_stride;
        qp += qk_stride;
        vp += v_stride;
        op += v_stride;
        dp += value_heads;
        bp += value_heads;
    }

    #pragma unroll
    for (int c = 0; c < SCAN_COLS; ++c) {
        long long sbase = ((long long)h * head_dim + vi0 + c) * head_dim;
        #pragma unroll
        for (int r = 0; r < SCAN_MAXR; ++r) {
            if (r < nr) state[sbase + r * 32 + lane] = sreg[c][r];
        }
    }
}


