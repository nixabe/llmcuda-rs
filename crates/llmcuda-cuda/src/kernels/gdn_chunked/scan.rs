//! The rule a position at a time.

use std::sync::Arc;

use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};

use super::super::gdn::L2_EPS;
use super::error::GdnChunkedError;
use super::kernels::{
    GdnChunkedKernels, GdnChunkedScratch, PRELUDE_TT, SCAN_COLS, SCAN_MAXR, SCAN_WARPS,
};
use crate::dev::{Cuda, CudaSlice, CudaStream};

impl GdnChunkedKernels {
    /// L2-normalize the whole sequence's queries and keys into the scratch.
    ///
    /// Shared by [`Self::prefill`] and [`Self::scan`]; the query is also
    /// pre-scaled by `1/sqrt(head_dim)` here, which is why neither mixer
    /// applies an output scale of its own.
    pub(super) fn normalize_sequence(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut GdnChunkedScratch,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<(), GdnChunkedError> {
        // One float per warp, which is all `block_reduce_sum` stores.
        let reduce_shared = (self.head_dim.div_ceil(32) * size_of::<f32>()) as u32;
        let norm_cfg = LaunchDims {
            grid_dim: ((seq_len * self.qk_heads) as u32, 1, 1),
            block_dim: (self.head_dim as u32, 1, 1),
            shared_mem_bytes: reduce_shared,
        };
        let head_dim = self.head_dim as i32;
        let eps = L2_EPS;
        let scale = self.output_scale();
        let mut builder = Cuda::launch(stream, &self.normalize);
        builder
            .arg(q)
            .arg(k)
            .arg(&mut scratch.q_norm)
            .arg(&mut scratch.k_norm)
            .arg(&head_dim)
            .arg(&eps)
            .arg(&scale);
        // SAFETY: one block per (token, qk head) pair and one thread per head
        // element, over inputs and outputs of `seq_len * qk_heads * head_dim`.
        // Shared memory covers one float per warp, all the reduction writes.
        unsafe { builder.launch(norm_cfg) }?;
        Ok(())
    }

    /// Run the sequential scan over one sequence, advancing `state`.
    ///
    /// [`Self::scan_batch_raw`] at a batch of one — same kernel, so a
    /// sequence scans identically alone and in a batch.
    #[allow(clippy::too_many_arguments)]
    pub fn scan(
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
        let ptr = Cuda::address(state, stream).raw();
        // SAFETY: `ptr` is `state`'s own base address, held mutably for the
        // duration of this call; the batch of one touches nothing else.
        unsafe {
            self.scan_batch_raw(
                stream,
                scratch,
                &[ptr],
                q,
                k,
                v,
                log_decay,
                beta,
                out,
                seq_len,
            )
        }
    }

    /// Run `states.len()` sequences' scans in one launch, one grid.z slice
    /// each, advancing every state.
    ///
    /// The scan is a whole-chunk sequential walk at 1,024 resident warps —
    /// 44% of the card — and the sequences' walks share no data, so one
    /// launch runs them concurrently. `q`/`k`/`v`, the gates and `out`
    /// are the flattened sequence-major batch buffers
    /// (`[n][seq_len][...]`); the per-sequence states ride in as
    /// `STEP_MAX_BATCH`-style scalar pointer slots.
    ///
    /// # Safety
    ///
    /// Each entry of `states` must be the base address of a live
    /// `[value_heads][head_dim][head_dim]` f32 state allocation, exclusively
    /// held by the caller for this call, all distinct.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn scan_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut GdnChunkedScratch,
        states: &[u64],
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        log_decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<(), GdnChunkedError> {
        const MAX_BATCH: usize = 8;
        let n = states.len();
        assert!(
            (1..=MAX_BATCH).contains(&n),
            "scan batch of {n} outside 1..={MAX_BATCH}"
        );
        let total = n * seq_len;
        if total > scratch.max_seq_len {
            return Err(GdnChunkedError::SequenceTooLong {
                seq_len: total,
                capacity: scratch.max_seq_len,
            });
        }
        if seq_len == 0 {
            return Ok(());
        }
        if self.head_dim > 32 * SCAN_MAXR {
            return Err(GdnChunkedError::UnsupportedHeadDim {
                head_dim: self.head_dim,
            });
        }

        // The flattened buffers are contiguous over `n * seq_len` tokens, so
        // one normalization pass covers every sequence.
        self.normalize_sequence(stream, scratch, q, k, total)?;
        if self.fold {
            let n = (total * self.value_heads) as i64;
            let decay_cfg = LaunchDims {
                grid_dim: (
                    (total * self.value_heads).div_ceil(256).min(4096) as u32,
                    1,
                    1,
                ),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = Cuda::launch(stream, &self.scan_decay);
            builder.arg(log_decay).arg(&mut scratch.decay).arg(&n);
            // SAFETY: a grid-stride loop over `n = total * value_heads`
            // elements; `log_decay` holds that many by this function's
            // contract and `scratch.decay` holds `max_seq_len * value_heads`,
            // which `total <= max_seq_len` above bounds.
            unsafe { builder.launch(decay_cfg) }?;
        }
        // SAFETY: the caller's contract, passed through; the scratch was
        // filled for these `n * seq_len` tokens just above.
        unsafe { self.launch_scan(stream, scratch, states, v, log_decay, beta, out, seq_len) }
    }

    /// The scan launch itself, over a scratch already holding the normalized
    /// q and k (and, for the folded kernel, the decay) of these tokens.
    ///
    /// # Safety
    ///
    /// As [`Self::scan_batch_raw`]; additionally the scratch must have been
    /// filled for exactly these `states.len() * seq_len` tokens.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_scan(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &GdnChunkedScratch,
        states: &[u64],
        v: &CudaSlice<f32>,
        log_decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<(), GdnChunkedError> {
        const MAX_BATCH: usize = 8;
        let n = states.len();
        let head_dim = self.head_dim as i32;
        let value_heads = self.value_heads as i32;
        let qk_heads = self.qk_heads as i32;

        let mut slots = [states[0]; MAX_BATCH];
        slots[..n].copy_from_slice(states);
        let cfg = LaunchDims {
            grid_dim: (
                self.value_heads as u32,
                (self.head_dim as u32).div_ceil(SCAN_WARPS * SCAN_COLS),
                n as u32,
            ),
            block_dim: (32, SCAN_WARPS, 1),
            shared_mem_bytes: 0,
        };
        let seq_i32 = seq_len as i32;
        let mut builder = Cuda::launch(
            stream,
            if self.fold {
                &self.scan_fold
            } else {
                &self.scan
            },
        );
        for slot in &slots {
            builder.arg(slot);
        }
        builder.arg(&scratch.q_norm).arg(&scratch.k_norm).arg(v);
        if self.fold {
            builder.arg(&scratch.decay);
        } else {
            builder.arg(log_decay);
        }
        builder
            .arg(beta)
            .arg(&mut *out)
            .arg(&head_dim)
            .arg(&value_heads)
            .arg(&qk_heads)
            .arg(&seq_i32);
        // SAFETY: one warp per (value head, value index) per sequence, all
        // covered by the grid and the `vi >= head_dim` guard; `grid.z = n`
        // bounds the pointer slots to the caller-asserted live states, each
        // indexed inside `value_heads * head_dim * head_dim`. Every token
        // index stays below `seq_len` within a z slice whose stride the
        // kernel derives from the same `seq_len`, and `n * seq_len` was
        // checked against the scratch capacity, which bounds every flattened
        // buffer access. No shared memory is requested and none is indexed.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }

    /// The convolution, SiLU, q/k/v split, q/k normalization and decay of a
    /// batched prefill in one launch, followed by the scan.
    ///
    /// [`Self::scan_batch_raw`] with everything upstream of it folded in:
    /// `x` is the q/k/v projection's output, `[states.len()][seq_len]
    /// [conv_dim]`, and `conv_weight` the depthwise kernel, `[conv_dim]
    /// [conv_kernel]`. `conv_caches` are the sequences' carried conv windows,
    /// `[conv_dim][conv_kernel - 1]` each; they are read and **not**
    /// advanced, which stays the caller's launch. `v` receives the activated
    /// value stream, `[states.len()][seq_len][value_heads][head_dim]`.
    ///
    /// The bits are the three-launch form's followed by
    /// [`Self::scan_batch_raw`]'s. Requires the folded scan, which is the
    /// kernel that reads the decay this writes.
    ///
    /// # Safety
    ///
    /// As [`Self::scan_batch_raw`] for `states` and the flattened buffers.
    /// Each `conv_caches` pointer must be a live `[conv_dim][conv_kernel -
    /// 1]` float buffer, one per state, not written during the call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn prelude_scan_batch_raw(
        &self,
        stream: &Arc<CudaStream>,
        scratch: &mut GdnChunkedScratch,
        states: &[u64],
        conv_caches: &[u64],
        x: &CudaSlice<f32>,
        conv_weight: &CudaSlice<f32>,
        conv_kernel: usize,
        v: &mut CudaSlice<f32>,
        log_decay: &CudaSlice<f32>,
        beta: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        seq_len: usize,
    ) -> Result<(), GdnChunkedError> {
        const MAX_BATCH: usize = 8;
        /// Mirrors `PRELUDE_MAX_CONV_KERNEL`.
        const MAX_CONV_KERNEL: usize = 8;
        let n = states.len();
        assert!(
            (1..=MAX_BATCH).contains(&n),
            "scan batch of {n} outside 1..={MAX_BATCH}"
        );
        assert_eq!(conv_caches.len(), n, "one conv cache per state");
        assert!(self.fold, "the fused prelude feeds the folded scan only");
        assert!(
            (1..=MAX_CONV_KERNEL).contains(&conv_kernel),
            "conv kernel of {conv_kernel} outside 1..={MAX_CONV_KERNEL}"
        );
        let total = n * seq_len;
        if total > scratch.max_seq_len {
            return Err(GdnChunkedError::SequenceTooLong {
                seq_len: total,
                capacity: scratch.max_seq_len,
            });
        }
        if seq_len == 0 {
            return Ok(());
        }
        if self.head_dim > 32 * SCAN_MAXR {
            return Err(GdnChunkedError::UnsupportedHeadDim {
                head_dim: self.head_dim,
            });
        }
        let conv_dim = (2 * self.qk_heads + self.value_heads) * self.head_dim;
        assert_eq!(x.len(), total * conv_dim, "prelude x");
        assert_eq!(conv_weight.len(), conv_dim * conv_kernel, "prelude weight");
        assert_eq!(
            v.len(),
            total * self.value_heads * self.head_dim,
            "prelude v"
        );
        assert_eq!(log_decay.len(), total * self.value_heads, "prelude decay");

        let mut slots = [conv_caches[0]; MAX_BATCH];
        slots[..n].copy_from_slice(conv_caches);
        let cfg = LaunchDims {
            grid_dim: (
                self.value_heads as u32,
                (n * seq_len.div_ceil(PRELUDE_TT)) as u32,
                1,
            ),
            block_dim: (self.head_dim as u32, 1, 1),
            shared_mem_bytes: (2 * PRELUDE_TT * self.head_dim.div_ceil(32) * size_of::<f32>())
                as u32,
        };
        let head_dim = self.head_dim as i32;
        let qk_heads = self.qk_heads as i32;
        let value_heads = self.value_heads as i32;
        let seq_i32 = seq_len as i32;
        let conv_kernel_i32 = conv_kernel as i32;
        let eps = L2_EPS;
        let scale = self.output_scale();
        let mut builder = Cuda::launch(stream, &self.prelude);
        builder.arg(x).arg(conv_weight);
        for slot in &slots {
            builder.arg(slot);
        }
        builder
            .arg(log_decay)
            .arg(&mut scratch.q_norm)
            .arg(&mut scratch.k_norm)
            .arg(&mut *v)
            .arg(&mut scratch.decay)
            .arg(&head_dim)
            .arg(&qk_heads)
            .arg(&value_heads)
            .arg(&seq_i32)
            .arg(&conv_kernel_i32)
            .arg(&eps)
            .arg(&scale);
        // SAFETY: one block per (value head, tile of `PRELUDE_TT` tokens of
        // one sequence) and one thread per head element. A thread reads `x`
        // at tokens `[t0 - conv_kernel + 1, t0 + PRELUDE_TT)` of its own
        // sequence's slice, clamped above by `seq_len` and below by the cache
        // it reads at `[ch * carry, ch * carry + carry)`, and the weight at
        // `[ch * conv_kernel, ...)`; all three lengths were asserted above or
        // are the caller's contract. It writes `v` and the scratch at its own
        // (token, head, element) for tokens below `seq_len` only, inside
        // `total` tokens, which the capacity check bounds. Shared memory
        // covers `2 * PRELUDE_TT` floats per warp, which is what the tile's
        // reductions store.
        unsafe { builder.launch(cfg) }?;
        // SAFETY: the caller's contract; the scratch was filled just above.
        unsafe { self.launch_scan(stream, scratch, states, v, log_decay, beta, out, seq_len) }
    }
}
