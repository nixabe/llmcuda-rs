//! A piece of one prompt, and pieces of several in one pass.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::gdn_chunked::GdnChunkedError;

use super::block::{GdnBlock, Mixer, check_len};
use super::error::GdnBlockError;
use super::scratch::Scratch;
use super::state::GdnState;
use super::weights::{GdnLayerInt8, GdnLayerWeights};

impl GdnBlock {
    /// Run the whole block: `out = mixer(rmsnorm(hidden)) + hidden`.
    ///
    /// `hidden` and `out` are `[tokens][hidden]` and their length fixes the
    /// token count. `state` is advanced in place — both the convolution cache
    /// and the recurrent state — so calling this once with 19 tokens and
    /// calling it nineteen times with one token each must produce the same
    /// outputs, which is what `gdn_block.rs` checks.
    ///
    /// A single token takes the recurrent form and anything longer takes the
    /// chunked form, which is the same dispatch `build_delta_net` makes.
    pub fn forward(
        &mut self,
        stream: &Arc<CudaStream>,
        weights: &GdnLayerWeights,
        int8: Option<&GdnLayerInt8>,
        state: &mut GdnState,
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<Mixer, GdnBlockError> {
        let g = self.geometry;
        if !hidden.len().is_multiple_of(g.hidden) || hidden.is_empty() {
            return Err(GdnBlockError::ShapeMismatch {
                what: "forward hidden",
                expected: g.hidden,
                got: hidden.len(),
            });
        }
        let tokens = hidden.len() / g.hidden;
        check_len("forward out", tokens * g.hidden, out.len())?;
        if tokens > g.max_tokens {
            return Err(GdnBlockError::Chunked(GdnChunkedError::SequenceTooLong {
                seq_len: tokens,
                capacity: g.max_tokens,
            }));
        }

        // A pass may run fewer rows than its scratch was built for
        // (`Forward::run_prefix`): it then runs on exact-length views of that
        // scratch rather than reallocating it on every piece.
        if self.scratch.as_ref().is_none_or(|s| s.tokens < tokens) {
            self.scratch = Some(Scratch::new(stream, &g, tokens)?);
        }
        // Split the borrow: the scratch is `&mut` for the whole body while the
        // kernels are `&`, and the launch helpers below take `&self`.
        let mut scratch = self.scratch.take().expect("scratch was just installed");
        if scratch.tokens > tokens {
            // SAFETY: `tokens < scratch.tokens`, and the view is dropped (as a
            // `ManuallyDrop`, freeing nothing) before `scratch` is put back.
            let mut view = unsafe { scratch.view(stream, tokens) };
            let result = self.run(stream, weights, int8, state, hidden, out, &mut view, tokens);
            self.scratch = Some(scratch);
            result?;
            return Ok(self.mixer);
        }

        let result = self.run(
            stream,
            weights,
            int8,
            state,
            hidden,
            out,
            &mut scratch,
            tokens,
        );
        self.scratch = Some(scratch);
        result?;
        Ok(self.mixer)
    }

    /// Batched prefill over equal-length, sequence-major chunks.
    ///
    /// `hidden` and `out` are
    /// `[states.len()][chunk_tokens][hidden]`. Every projection, norm and
    /// elementwise operation runs once over the flattened row axis, while the
    /// causal convolution and delta-rule scan run once per contiguous
    /// sequence chunk against that sequence's independent state. Thus no
    /// weight-bound projection is repeated merely because the rows belong to
    /// different sequences.
    ///
    /// `chunk_tokens` is explicit because a flat device allocation carries no
    /// sequence-boundary metadata. It may be one (equivalent in meaning to
    /// batched decode), although prefill callers normally provide a longer
    /// chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_prefill(
        &mut self,
        stream: &Arc<CudaStream>,
        weights: &GdnLayerWeights,
        int8: Option<&GdnLayerInt8>,
        states: &mut [&mut GdnState],
        chunk_tokens: usize,
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let tokens =
            states
                .len()
                .checked_mul(chunk_tokens)
                .ok_or(GdnBlockError::ShapeMismatch {
                    what: "batch prefill hidden",
                    expected: usize::MAX,
                    got: hidden.len(),
                })?;
        check_len("batch prefill hidden", tokens * g.hidden, hidden.len())?;
        check_len("batch prefill out", tokens * g.hidden, out.len())?;
        if states.is_empty() {
            return Ok(());
        }
        if chunk_tokens == 0 {
            return Err(GdnBlockError::ShapeMismatch {
                what: "batch prefill chunk tokens",
                expected: 1,
                got: 0,
            });
        }
        if chunk_tokens > g.max_tokens {
            return Err(GdnBlockError::Chunked(GdnChunkedError::SequenceTooLong {
                seq_len: chunk_tokens,
                capacity: g.max_tokens,
            }));
        }

        if self.scratch.as_ref().map(|s| s.tokens) != Some(tokens) {
            self.scratch = Some(Scratch::new(stream, &g, tokens)?);
        }
        let mut scratch = self.scratch.take().expect("scratch was just installed");
        let result = self.run_batch_prefill(
            stream,
            weights,
            int8,
            states,
            chunk_tokens,
            hidden,
            out,
            &mut scratch,
        );
        self.scratch = Some(scratch);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch_prefill(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        tc: Option<&GdnLayerInt8>,
        states: &mut [&mut GdnState],
        chunk_tokens: usize,
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        s: &mut Scratch,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let tokens = states.len() * chunk_tokens;
        let wide = self.takes_tensor_cores(tokens);

        let gates_ready = self.normalize_input(stream, hidden, w, s, tokens)?;
        self.project_qkv_gate(stream, w, tc, hidden, s, tokens)?;

        // At prefill width the convolution, the SiLU with its split, the q/k
        // normalization and the scan's decay are one launch
        // (`gdn_scan_prelude`): three walks over the 8,192-wide stream become
        // one. It leaves `conv_raw`, `conv_silu`, `q` and `k` unwritten, which
        // only a trace of [`Self::forward`] reads, and feeds the folded scan.
        let fused_prelude = self.fused_prelude
            && self.chunked.scan_fold()
            && chunk_tokens > 1
            && states.len() <= llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH;
        if fused_prelude {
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
            let conv_dim = g.conv_dim();
            let conv_chunk = chunk_tokens * conv_dim;
            check_len(
                "prelude conv weight",
                conv_dim * g.conv_kernel,
                w.conv1d.len(),
            )?;
            let state_ptrs: Vec<u64> = states
                .iter()
                .map(|state| Cuda::address(&state.recurrent, stream).raw())
                .collect();
            let cache_ptrs: Vec<u64> = states
                .iter()
                .map(|state| {
                    check_len("prelude conv cache", g.conv_state_len(), state.conv.len())
                        .map(|()| Cuda::address(&state.conv, stream).raw())
                })
                .collect::<Result<_, _>>()?;
            // SAFETY: each recurrent pointer is a live
            // `[value_heads][head_dim][head_dim]` state and each cache
            // pointer a live `[conv_dim][conv_kernel - 1]` window, length-
            // checked just above, all held mutably through `states` for this
            // call and distinct. The flattened buffers are
            // `[states.len()][chunk_tokens][width]` per `Scratch::new`.
            unsafe {
                self.chunked.prelude_scan_batch_raw(
                    stream,
                    &mut self.chunked_scratch,
                    &state_ptrs,
                    &cache_ptrs,
                    &s.qkv,
                    &w.conv1d,
                    g.conv_kernel,
                    &mut s.v,
                    &s.log_decay,
                    &s.beta,
                    &mut s.core,
                    chunk_tokens,
                )?;
            }
            // The caches advance after the launch that read them old.
            for (seq, state) in states.iter_mut().enumerate() {
                // SAFETY: sequence-major layout partitions the flattened
                // projection into `states.len()` disjoint chunks.
                let x = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.qkv,
                        seq * conv_chunk,
                        conv_chunk,
                    )
                };
                self.layer_ops.conv1d_advance_state(
                    stream,
                    &x,
                    &mut state.conv,
                    chunk_tokens,
                    conv_dim,
                    g.conv_kernel,
                )?;
            }
        } else {
            let conv_dim = g.conv_dim();
            let conv_chunk = chunk_tokens * conv_dim;
            for (seq, state) in states.iter_mut().enumerate() {
                let offset = seq * conv_chunk;
                // SAFETY: sequence-major layout partitions both flattened buffers
                // into `states.len()` disjoint chunks of `conv_chunk` elements.
                let x = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &s.qkv, offset, conv_chunk)
                };
                let mut y = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &s.conv_raw,
                        offset,
                        conv_chunk,
                    )
                };
                self.layer_ops.conv1d(
                    stream,
                    &x,
                    &w.conv1d,
                    &mut state.conv,
                    &mut y,
                    chunk_tokens,
                    conv_dim,
                    g.conv_kernel,
                )?;
            }
            self.silu_split_qkv(
                stream,
                &s.conv_raw,
                &mut s.conv_silu,
                &mut s.q,
                &mut s.k,
                &mut s.v,
                tokens,
            )?;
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

            // The scans share no data across sequences, and each is a 44%-
            // occupancy whole-chunk sequential walk — serializing them on one
            // stream was pure wall time. One launch runs every sequence's scan
            // concurrently; above the kernel's pointer-slot count, or at a
            // one-token chunk (where `mix` routes to the recurrent kernel and
            // must keep doing so), the per-sequence path below is the same
            // arithmetic.
            let key_chunk = chunk_tokens * g.key_dim();
            let value_chunk = chunk_tokens * g.value_dim();
            let heads_chunk = chunk_tokens * g.value_heads;
            if chunk_tokens > 1 && states.len() <= llmcuda_cuda::kernels::gdn::STEP_MAX_BATCH {
                let state_ptrs: Vec<u64> = states
                    .iter()
                    .map(|state| Cuda::address(&state.recurrent, stream).raw())
                    .collect();
                // SAFETY: each pointer is a live
                // `[value_heads][head_dim][head_dim]` recurrent state held
                // mutably through `states` for this call, all distinct; the
                // flattened buffers are `[states.len()][chunk_tokens][width]`
                // per `Scratch::new` and the length checks above.
                unsafe {
                    self.chunked.scan_batch_raw(
                        stream,
                        &mut self.chunked_scratch,
                        &state_ptrs,
                        &s.q,
                        &s.k,
                        &s.v,
                        &s.log_decay,
                        &s.beta,
                        &mut s.core,
                        chunk_tokens,
                    )?;
                }
            } else {
                for (seq, state) in states.iter_mut().enumerate() {
                    // SAFETY: each offset and length describes the corresponding
                    // sequence's disjoint contiguous chunk in the flattened
                    // scratch.
                    let q = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.q,
                            seq * key_chunk,
                            key_chunk,
                        )
                    };
                    let k = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.k,
                            seq * key_chunk,
                            key_chunk,
                        )
                    };
                    let v = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.v,
                            seq * value_chunk,
                            value_chunk,
                        )
                    };
                    let decay = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.log_decay,
                            seq * heads_chunk,
                            heads_chunk,
                        )
                    };
                    let beta = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.beta,
                            seq * heads_chunk,
                            heads_chunk,
                        )
                    };
                    let mut core = unsafe {
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &s.core,
                            seq * value_chunk,
                            value_chunk,
                        )
                    };
                    self.mix(
                        stream,
                        state,
                        &q,
                        &k,
                        &v,
                        &decay,
                        &beta,
                        &mut core,
                        chunk_tokens,
                    )?;
                }
            }
        }

        // At tensor-core width the norm writes the output projection's int8
        // operand itself and `core_norm` and `final_output` are not written:
        // see `rms_norm_swiglu_q8_rows`.
        let staged = wide
            && tc.and_then(|t| t.out_opt()).is_some()
            && self.norm_swiglu_staged(stream, w, s, tokens)?;
        if !staged {
            self.output_gate(stream, w, s, tokens)?;
        }
        self.project_out_residual(stream, w, tc, hidden, out, s, tokens, staged, false)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        stream: &Arc<CudaStream>,
        w: &GdnLayerWeights,
        tc: Option<&GdnLayerInt8>,
        state: &mut GdnState,
        hidden: &CudaSlice<f32>,
        out: &mut CudaSlice<f32>,
        s: &mut Scratch,
        tokens: usize,
    ) -> Result<(), GdnBlockError> {
        let g = self.geometry;
        let wide = self.takes_tensor_cores(tokens);

        // 1. attn_norm-N
        let gates_ready = self.normalize_input(stream, hidden, w, s, tokens)?;

        // 2. linear_attn_qkv_mixed-N, and the output gate z-N alongside it.
        self.project_qkv_gate(stream, w, tc, hidden, s, tokens)?;

        // 3-7 in two launches at more than one token: `gdn_scan_prelude`
        // convolves, activates, splits and normalizes, and the scan follows.
        // See `run_batch_prefill`, which is this with more than one state.
        // `conv_raw`, `conv_silu`, `q` and `k` are not written on this path;
        // a caller that wants them traced turns it off
        // ([`Self::set_fused_prelude`]).
        if self.fused_prelude && self.chunked.scan_fold() && tokens > 1 {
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
            check_len(
                "prelude conv weight",
                g.conv_dim() * g.conv_kernel,
                w.conv1d.len(),
            )?;
            check_len("prelude conv cache", g.conv_state_len(), state.conv.len())?;
            check_len(
                "prelude recurrent state",
                g.recurrent_state_len(),
                state.recurrent.len(),
            )?;
            let state_ptr = [Cuda::address(&state.recurrent, stream).raw()];
            let cache_ptr = [Cuda::address(&state.conv, stream).raw()];
            // SAFETY: both pointers are live allocations of the geometry's
            // lengths, checked just above and held mutably through `state`
            // for this call; the scratch buffers are `[tokens][width]` per
            // `Scratch::new`.
            unsafe {
                self.chunked.prelude_scan_batch_raw(
                    stream,
                    &mut self.chunked_scratch,
                    &state_ptr,
                    &cache_ptr,
                    &s.qkv,
                    &w.conv1d,
                    g.conv_kernel,
                    &mut s.v,
                    &s.log_decay,
                    &s.beta,
                    &mut s.core,
                    tokens,
                )?;
            }
            self.layer_ops.conv1d_advance_state(
                stream,
                &s.qkv,
                &mut state.conv,
                tokens,
                g.conv_dim(),
                g.conv_kernel,
            )?;
            self.mixer = Mixer::Chunked;
        } else {
            // 3/4. conv_output_raw-N, then conv_output_silu-N. The convolution
            // advances the cache, which is why it must run once per batch and not
            // once per comparison.
            self.layer_ops.conv1d(
                stream,
                &s.qkv,
                &w.conv1d,
                &mut state.conv,
                &mut s.conv_raw,
                tokens,
                g.conv_dim(),
                g.conv_kernel,
            )?;
            // 5. conv_output_silu-N and q/k/v in one launch: the split reads every
            //    element of the SiLU's output exactly once, so it can apply the
            //    nonlinearity on the way through.
            self.silu_split_qkv(
                stream,
                &s.conv_raw,
                &mut s.conv_silu,
                &mut s.q,
                &mut s.k,
                &mut s.v,
                tokens,
            )?;

            // 6. alpha-N / a_softplus-N / gate-N and beta-N / beta_sigmoid-N.
            //    One launch: both projections read the same `normed` and the
            //    gates read nothing but their outputs.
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

            // 7. The delta rule.
            self.mixer = self.mix(
                stream,
                state,
                &s.q,
                &s.k,
                &s.v,
                &s.log_decay,
                &s.beta,
                &mut s.core,
                tokens,
            )?;
        }

        // 8. final_output-N = ssm_norm(core) * silu(z). One launch: the norm's
        //    grid is one block per head-row and the multiply is elementwise
        //    over the same rows, so it rides along in the norm's second pass.
        // At tensor-core width the norm writes the output projection's int8
        // operand itself and `core_norm` and `final_output` are not written:
        // see `rms_norm_swiglu_q8_rows`.
        let staged = wide
            && tc.and_then(|t| t.out_opt()).is_some()
            && self.norm_swiglu_staged(stream, w, s, tokens)?;
        if !staged {
            self.output_gate(stream, w, s, tokens)?;
        }

        // 9/10. linear_attn_out-N, then attn_residual-N.
        //
        // This contracts over `value_dim`, not `hidden`, and reads the gated
        // core output rather than the normed input — so it re-quantizes rather
        // than reusing what step 2 produced.
        self.project_out_residual(stream, w, tc, hidden, out, s, tokens, staged, true)?;
        Ok(())
    }
}
