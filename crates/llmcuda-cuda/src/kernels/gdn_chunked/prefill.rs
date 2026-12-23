//! The rule a chunk at a time.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::error::GdnChunkedError;
use super::kernels::{
    GdnChunkedKernels, GdnChunkedScratch, INTER_TT, SOLVE_TT, SOLVE_VB, STATE_JB, STATE_JLANES,
    STATE_VB, STATE_VLANES, shared_bytes_for_solve,
};
use crate::dev::{Cuda, CudaSlice, CudaStream};

impl GdnChunkedKernels {
    /// Run the chunked form over `seq_len` tokens, advancing `state`.
    ///
    /// This is the chunked-parallel reference. [`Self::scan`] is what a
    /// forward pass runs; both are held to the same differential gate against
    /// the same two host forms, because neither is a reference for the other.
    ///
    /// `q` and `k` are `[seq_len][qk_heads][head_dim]` raw — not normalized,
    /// not scaled; this does both. `v` is `[seq_len][value_heads][head_dim]`,
    /// `log_decay` and `beta` are `[seq_len][value_heads]`, and `out` is
    /// `[seq_len][value_heads][head_dim]`.
    ///
    /// `state` is `[value_heads][head_dim][head_dim]` and is updated in place,
    /// so passing a non-zero state resumes from a prefix-cache hit and passing
    /// zeros starts a fresh sequence. On return it holds the state after the
    /// final token — the same value the recurrent form would have reached.
    ///
    /// Ten plain arguments rather than a config struct, for the same reason
    /// `chunked_forward` takes eight: every one is a distinct per-call tensor,
    /// not related configuration.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut GdnChunkedScratch,
        state: &mut CudaSlice<f32>,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        log_decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<(), GdnChunkedError> {
        if seq_len > scratch.max_seq_len {
            return Err(GdnChunkedError::SequenceTooLong {
                seq_len,
                capacity: scratch.max_seq_len,
            });
        }
        if seq_len == 0 {
            return Ok(());
        }

        let head_dim = self.head_dim as i32;
        let value_heads = self.value_heads as i32;
        let qk_heads = self.qk_heads as i32;

        self.normalize_sequence(stream, scratch, q, k, seq_len)?;

        // --- chunks, in order: they are dependent through the state -------
        let staged_shared = (2 * self.head_dim * size_of::<f32>()) as u32;
        // `gdn_chunk_inter` stages INTER_TT tokens' key and query vectors, not
        // one of each.
        let inter_shared = (2 * INTER_TT as usize * self.head_dim * size_of::<f32>()) as u32;
        let mut start = 0usize;
        while start < seq_len {
            let c = (start + self.chunk_len).min(seq_len) - start;
            let chunk_start = start as i32;
            let c_i32 = c as i32;

            let gram_cfg = LaunchDims {
                grid_dim: (c as u32, self.qk_heads as u32, 1),
                block_dim: (c as u32, 1, 1),
                shared_mem_bytes: staged_shared,
            };
            let mut builder = Cuda::launch(stream, &self.gram);
            builder
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&mut scratch.kk)
                .arg(&mut scratch.kq)
                .arg(&head_dim)
                .arg(&qk_heads)
                .arg(&chunk_start)
                .arg(&c_i32);
            // SAFETY: the grid is (c, qk_heads) and the block is c threads, so
            // the Gram index `(hq * c + t) * c + i` stays inside
            // `qk_heads * chunk_len * chunk_len`, and the token index
            // `chunk_start + t` stays below `seq_len` by the loop bound.
            // Shared memory holds the two staged head vectors.
            unsafe { builder.launch(gram_cfg) }?;

            let inter_cfg = LaunchDims {
                grid_dim: ((c as u32).div_ceil(INTER_TT), self.value_heads as u32, 1),
                block_dim: (self.head_dim as u32, 1, 1),
                shared_mem_bytes: inter_shared,
            };
            let mut builder = Cuda::launch(stream, &self.inter);
            builder
                .arg(&*state)
                .arg(&scratch.q_norm)
                .arg(&scratch.k_norm)
                .arg(&mut scratch.sik)
                .arg(&mut scratch.oint)
                .arg(&head_dim)
                .arg(&qk_heads)
                .arg(&chunk_start)
                .arg(&c_i32);
            // SAFETY: the grid is (ceil(c / INTER_TT), value_heads) and the
            // block is head_dim threads, so the state index `(h * head_dim + vi) * head_dim + j`
            // stays inside `value_heads * head_dim * head_dim` and the output
            // index `(h * c + t) * head_dim + vi` inside
            // `value_heads * chunk_len * head_dim`.
            unsafe { builder.launch(inter_cfg) }?;

            let solve_cfg = LaunchDims {
                grid_dim: (
                    self.value_heads as u32,
                    (self.head_dim as u32).div_ceil(SOLVE_VB),
                    1,
                ),
                block_dim: (SOLVE_VB * SOLVE_TT, 1, 1),
                shared_mem_bytes: shared_bytes_for_solve(c) as u32,
            };
            let mut builder = Cuda::launch(stream, &self.solve);
            builder
                .arg(&mut scratch.uprime)
                .arg(&mut scratch.lambda_last)
                .arg(v)
                .arg(log_decay)
                .arg(beta)
                .arg(&scratch.k_norm)
                .arg(&scratch.kk)
                .arg(&scratch.kq)
                .arg(&scratch.sik)
                .arg(&scratch.oint)
                .arg(&mut *out)
                .arg(&head_dim)
                .arg(&value_heads)
                .arg(&qk_heads)
                .arg(&chunk_start)
                .arg(&c_i32);
            // SAFETY: one block per (value head, SOLVE_VB-wide band of value
            // indices), SOLVE_VB * SOLVE_TT threads per block, and shared
            // memory sized for exactly the `c * SOLVE_VB` entries of U' this
            // band holds plus the `c` cumulative log-decays and the
            // `SOLVE_TT * c` decay ratios the kernel indexes. `uprime` is `value_heads * chunk_len * head_dim`
            // and `lambda_last` is `value_heads`. Every other global index is
            // bounded by the same reasoning as the two kernels above, and
            // `c >= 1` inside the loop so `gcum[c - 1]` is in range.
            unsafe { builder.launch(solve_cfg) }?;

            let update_cfg = LaunchDims {
                grid_dim: (
                    self.value_heads as u32,
                    (self.head_dim as u32).div_ceil(STATE_VB),
                    (self.head_dim as u32).div_ceil(STATE_JB),
                ),
                block_dim: (STATE_VLANES * STATE_JLANES, 1, 1),
                shared_mem_bytes: (c * STATE_VB as usize * size_of::<f32>()) as u32,
            };
            let mut builder = Cuda::launch(stream, &self.state_update);
            builder
                .arg(&mut *state)
                .arg(&scratch.uprime)
                .arg(&scratch.k_norm)
                .arg(&scratch.lambda_last)
                .arg(&head_dim)
                .arg(&qk_heads)
                .arg(&chunk_start)
                .arg(&c_i32);
            // SAFETY: one thread per 4x4 tile of (value index, state column)
            // pairs, so the state index `(h * head_dim + vi) * head_dim + j` covers
            // `value_heads * head_dim * head_dim` exactly once. Shared memory
            // holds the `c * STATE_VB` slice of `uprime` this block reads.
            unsafe { builder.launch(update_cfg) }?;

            start += c;
        }
        Ok(())
    }
}
