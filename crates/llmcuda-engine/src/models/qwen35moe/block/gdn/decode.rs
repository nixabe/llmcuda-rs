//! One row of each of several sequences.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gdn_chunked::GdnChunkedError;

use super::block::{GdnBlock, check_len};
use super::error::GdnBlockError;
use super::scratch::Scratch;
use super::state::GdnState;
use super::weights::{GdnLayerInt8, GdnLayerWeights};

impl GdnBlock {
    /// Batched decode: `states.len()` independent one-token sequences,
    /// advanced by amortizing every weight-bound projection across all of
    /// them and looping only the two steps that are intrinsically
    /// per-sequence.
    ///
    /// # Why this is a different method rather than `forward` at `tokens > 1`
    ///
    /// [`Self::forward`] treats every token beyond the first as a
    /// *continuation of the same sequence*: the causal convolution slides one
    /// window across all of them and the delta rule folds them in temporal
    /// order into one recurrent matrix (the chunked form, dispatched by
    /// [`Self::mix`]). That is correct for a prefill and wrong here — a
    /// four-token batch of four different sequences' next token is not four
    /// consecutive positions of one sequence, and folding them through one
    /// state would answer sequence 1's query with sequence 0's history.
    ///
    /// What *is* shared across sequences is every weight: the norm, the qkv
    /// and gate projections, the alpha/beta gate projections and the output
    /// projection contract the same matrices against every token regardless
    /// of which sequence it belongs to, and have no notion of state at all.
    /// Those run once over the whole `[states.len()][hidden]` batch, taking
    /// the same tiled kernel a `states.len()`-token prefill chunk would (see
    /// `GDN_PROJ_TILED` in the module source) — the weight is read once
    /// instead of once per sequence, which is the entire win batched decode
    /// was built for.
    ///
    /// The causal convolution and the delta-rule update are the two steps
    /// that read and write a *sequence's own* state, so they cannot be
    /// batched into one kernel call without a device-side index into
    /// `states` that no kernel in this workspace has (see
    /// `crate::device::cuda::viewslice`). They loop instead, one call per sequence, each
    /// over a **one-token** slice of the batch buffer — [`GdnKernels::step`](llmcuda_cuda::kernels::gdn::GdnKernels::step)
    /// is a fixed-size `O(value_heads * head_dim^2)` update with no weight
    /// traffic at all, so the loop costs `states.len()` small launches, not
    /// `states.len()` weight re-reads. Every call in the loop is captured
    /// into the same CUDA graph as the batched calls around it when this
    /// runs inside [`crate::models::qwen35moe::forward::Forward::capture_batch_step`], so the
    /// loop's *host* overhead — issuing `states.len()` launches instead of
    /// one — is paid once, at capture time, not on every replay.
    ///
    /// `hidden` and `out` are `[states.len()][hidden]`; token `i` belongs to
    /// `states[i]` and both must be the same length. Every state must already
    /// carry that sequence's Gated DeltaNet history, exactly as
    /// [`Self::forward`] expects — a fresh or [`GdnState`]-reset state starts
    /// that sequence cold.
    pub fn forward_batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        weights: &GdnLayerWeights,
        int8: Option<&GdnLayerInt8>,
        states: &mut [&mut GdnState],
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let tokens = states.len();
        check_len("batch decode hidden", tokens * g.hidden, hidden.len())?;
        check_len("batch decode out", tokens * g.hidden, out.len())?;
        if tokens == 0 {
            return Ok(());
        }
        if tokens > g.max_tokens {
            return Err(GdnBlockError::Chunked(GdnChunkedError::SequenceTooLong {
                seq_len: tokens,
                capacity: g.max_tokens,
            }));
        }

        if self.scratch.as_ref().map(|s| s.tokens) != Some(tokens) {
            self.scratch = Some(Scratch::new(stream, &g, tokens)?);
        }
        let mut scratch = self.scratch.take().expect("scratch was just installed");
        let result =
            self.run_batch_decode(stream, weights, int8, states, hidden, out, &mut scratch);
        self.scratch = Some(scratch);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        tc: Option<&GdnLayerInt8>,
        states: &mut [&mut GdnState],
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        s: &mut Scratch,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let tokens = states.len();

        // 1. attn_norm-N, over every sequence's row.
        let gates_ready = self.normalize_input(stream, hidden, w, s, tokens)?;

        // 2. linear_attn_qkv_mixed-N and z-N. No state, so this is exactly
        //    the batched form `run` already has for a multi-token prefill —
        //    the weight is read once for the whole batch regardless of how
        //    many distinct sequences the tokens belong to.
        self.project_qkv_gate(stream, w, tc, hidden, s, tokens)?;

        // 3. conv_output_raw-N. The short causal convolution reads and
        //    advances *each sequence's own* window, so it cannot batch over
        //    the token axis the projections batch over — but it can batch
        //    over the *launch*: one grid.y slice per sequence, per-sequence
        //    conv caches as pointer slots. Above the kernel's slot count it
        //    falls back to one launch per sequence, same arithmetic.
        //
        //    Under the slot count, step 4's SiLU and split ride in the same
        //    launch: the thread that convolves a channel gates its own
        //    accumulator, so `conv_raw` is written for the trace and never
        //    read back. See `gdn_conv_silu_split_step_batch`.
        let conv_dim = g.conv_dim();
        if tokens <= llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH {
            let conv_ptrs: Vec<u64> = states
                .iter()
                .map(|state| Cuda::address(&state.conv, stream).raw())
                .collect();
            // SAFETY: each pointer is a live `[conv_dim][conv_kernel - 1]`
            // conv cache held mutably through `states` for this call, all
            // distinct sequences; `s.qkv` and `s.conv_raw` are
            // `[tokens][conv_dim]`, checked by `Scratch::new`.
            unsafe {
                self.conv_silu_split_step_batch_raw(
                    stream,
                    &s.qkv,
                    &w.conv1d,
                    &conv_ptrs,
                    &mut s.conv_raw,
                    &mut s.conv_silu,
                    &mut s.q,
                    &mut s.k,
                    &mut s.v,
                )?;
            }
        } else {
            for (i, state) in states.iter_mut().enumerate() {
                // SAFETY: `i < tokens` and `conv_dim` is `s.qkv`'s and
                // `s.conv_raw`'s per-token width, checked by `Scratch::new`
                // against the same `tokens * conv_dim` this loop covers.
                let x = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &s.qkv, i * conv_dim, conv_dim)
                };
                let mut y = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.conv_raw,
                        i * conv_dim,
                        conv_dim,
                    )
                };
                self.layer_ops.conv1d(
                    stream,
                    &x,
                    &w.conv1d,
                    &mut state.conv,
                    &mut y,
                    1,
                    conv_dim,
                    g.conv_kernel,
                )?;
            }

            // 4. conv_output_silu-N and the q/k/v split, for the widths the
            //    fused launch above does not cover. No state: every element
            //    of `s.conv_raw` — now correctly one sequence's own window
            //    per token, from step 3 — is read exactly once, so this
            //    batches over every sequence in one launch.
            self.silu_split_qkv(
                stream,
                &s.conv_raw,
                &mut s.conv_silu,
                &mut s.q,
                &mut s.k,
                &mut s.v,
                tokens,
            )?;
        }

        // 5. alpha-N / a_softplus-N / gate-N and beta-N / beta_sigmoid-N. No
        //    state, batches the same way step 2 does.
        if !gates_ready {
            self.alpha_beta_gates(
                stream,
                &w.alpha,
                &w.beta,
                w.normed(hidden, &s.normed),
                &w.dt_bias,
                &w.a,
                &mut s.alpha,
                &mut s.beta_raw,
                &mut s.a_softplus,
                &mut s.log_decay,
                &mut s.beta,
                tokens,
            )?;
        }

        // 6. The delta rule — the other half of what step 3 could not batch
        //    over the token axis, batched over the launch the same way: the
        //    q/k/v/gate/core buffers are already `[tokens][width]`
        //    sequence-major, so one launch pair normalizes and advances every
        //    sequence, each against its own state pointer slot. Above the
        //    slot count, one launch pair per sequence, same arithmetic.
        let key_dim = g.key_dim();
        let value_dim = g.value_dim();
        let value_heads = g.value_heads;
        if tokens <= llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH {
            let state_ptrs: Vec<u64> = states
                .iter()
                .map(|state| Cuda::address(&state.recurrent, stream).raw())
                .collect();
            // SAFETY: each pointer is a live
            // `[value_heads][head_dim][head_dim]` recurrent state held
            // mutably through `states` for this call, all distinct; every
            // batch buffer is `[tokens][width]` per `Scratch::new`.
            unsafe {
                self.recurrent.step_batch_raw(
                    stream,
                    &mut self.recurrent_scratch,
                    &state_ptrs,
                    &s.q,
                    &s.k,
                    &s.v,
                    &s.log_decay,
                    &s.beta,
                    &mut s.core,
                )?;
            }
        } else {
            for (i, state) in states.iter_mut().enumerate() {
                // SAFETY: as the convolution fallback above, with each
                // buffer's own per-token width, all checked by
                // `Scratch::new` against `tokens * width`.
                let q = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &s.q, i * key_dim, key_dim)
                };
                let k = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &s.k, i * key_dim, key_dim)
                };
                let v = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &s.v, i * value_dim, value_dim)
                };
                let log_decay = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.log_decay,
                        i * value_heads,
                        value_heads,
                    )
                };
                let beta = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.beta,
                        i * value_heads,
                        value_heads,
                    )
                };
                let mut core_out = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.core,
                        i * value_dim,
                        value_dim,
                    )
                };
                self.recurrent.step(
                    stream,
                    &mut self.recurrent_scratch,
                    &mut state.recurrent,
                    &q,
                    &k,
                    &v,
                    &log_decay,
                    &beta,
                    &mut core_out,
                )?;
            }
        }

        // 7. final_output-N = ssm_norm(core) * silu(z). No state: batches
        //    over every sequence's now-correct `core` row from step 6.
        self.output_gate(stream, w, s, tokens)?;

        // 8/9. linear_attn_out-N, then attn_residual-N. No state, batches the
        //      same way step 2 does.
        self.project_out_residual(stream, w, tc, hidden, out, s, tokens, false, true)?;
        Ok(())
    }
}
