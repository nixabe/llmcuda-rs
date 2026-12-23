//! One row of each of several sequences.

use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::layer_ops::GateShape;

use super::block::{GatedAttentionBlock, expect_len};
use super::cache::KvCache;
use super::error::AttentionBlockError;
use super::project::Proj;
use super::scratch::{AttnScratch, ScratchPick};
use super::sparse::SparseBatch;

impl GatedAttentionBlock {
    /// Batched decode: `caches.len()` independent one-token sequences,
    /// advanced by amortizing every weight-bound projection across all of
    /// them and looping only the steps that read a **position** or a
    /// **sequence's own cache** — [`Self::forward`]'s steps 7, 8 and 9.
    ///
    /// # Why this split, and not [`Self::forward`] called `caches.len()` times
    ///
    /// Steps 1, 2, 4, 5, 6, 10, 11 and 12 have no notion of position or
    /// state at all: the input norm, the four Q8_0 projections, the
    /// deinterleave and the two per-head norms are a pure function of that
    /// token's own activations, contracting the same weight regardless of
    /// which sequence the token belongs to or where in its sequence it sits.
    /// Batching them the way a multi-token prefill chunk already does reads
    /// `w_qgate`, `w_k`, `w_v` and `w_out` once for the whole batch instead
    /// of once per sequence — measured, calling [`Self::forward`] per
    /// sequence instead paid the full ~29 MB per-layer weight read
    /// `caches.len()` times over, which was the largest single cost the
    /// batched-decode benchmark found. See
    /// `docs/BENCHMARKS.md`.
    ///
    /// Rotary position, the key/value append and the causal attention read
    /// cannot batch the same way: rotary needs each token's own absolute
    /// position and the mixer kernels' `positions` argument is one scalar a
    /// launch rotates *every* token in the call by (correct for a prefill
    /// chunk, where every token is a later position of the *same* sequence,
    /// and wrong for `N` different sequences at `N` unrelated positions).
    /// Those three steps loop once per sequence instead, each a one-token
    /// call against that sequence's own cache and its own device-resident
    /// position — exactly [`Self::forward`]'s own decode shape, just run
    /// `caches.len()` times rather than folded into the batch. None of the
    /// three touches a weight, so the loop costs small fixed-size launches,
    /// not weight re-reads.
    ///
    /// `hidden_state` and `out` are `[caches.len()][hidden]`, token `i`
    /// belonging to `caches[i]`. `pos_offsets[i]` and `positions[i]` are that
    /// sequence's own absolute position, host value and device scalar
    /// respectively — see [`Self::forward`]'s docs on what each is for.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        secondary_streams: &[Arc<CudaStream>],
        fork: &CudaEvent,
        joins: &[CudaEvent],
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        caches: &mut [&mut KvCache],
        pos_offsets: &[usize],
        positions: &[&CudaSlice<i32>],
        rope_positions: &[&CudaSlice<i32>],
        out: &mut CudaSlice<f32>,
    ) -> Result<(), AttentionBlockError> {
        self.batch_decode(
            stream,
            secondary_streams,
            Some(fork),
            joins,
            sc,
            hidden_state,
            caches,
            pos_offsets,
            positions,
            rope_positions,
            out,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        secondary_streams: &[Arc<CudaStream>],
        fork: Option<&CudaEvent>,
        joins: &[CudaEvent],
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        caches: &mut [&mut KvCache],
        pos_offsets: &[usize],
        positions: &[&CudaSlice<i32>],
        rope_positions: &[&CudaSlice<i32>],
        out: &mut CudaSlice<f32>,
        mut sparse: Option<SparseBatch<'_>>,
    ) -> Result<(), AttentionBlockError> {
        let n = caches.len();
        let t = self.tokens;
        if t != n {
            return Err(AttentionBlockError::BufferShape {
                what: "batch decode caches",
                expected: t,
                actual: n,
            });
        }
        if pos_offsets.len() != n || positions.len() != n {
            return Err(AttentionBlockError::BufferShape {
                what: "batch decode positions",
                expected: n,
                actual: pos_offsets.len().min(positions.len()),
            });
        }
        let hidden_elems = t * self.hidden;
        let q_dim = self.q_heads * self.head_dim;
        let kv_dim = self.kv_heads * self.head_dim;
        expect_len("block input", hidden_state.len(), hidden_elems)?;
        expect_len("block output", out.len(), hidden_elems)?;
        for (i, cache) in caches.iter().enumerate() {
            if pos_offsets[i] + 1 > cache.max_seq {
                return Err(AttentionBlockError::CacheExhausted {
                    position: pos_offsets[i],
                    tokens: 1,
                    max_seq: cache.max_seq,
                });
            }
        }

        let k = Arc::clone(&self.kernels);

        // 1. RMSNorm over the residual stream. No position, no state: batches
        //    over every sequence's row in one launch.
        self.normalize_input(&k, stream, hidden_state, &mut sc.normed, t)?;

        // 2. The packed query+gate projection. See the method docs: this is
        //    the weight read batching exists to amortize.
        if self.stages_normed(sc) {
            self.stage_activations(stream, sc, ScratchPick::Normed, t, self.hidden)?;
        }
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::QGate,
            &mut sc.packed,
            t,
        )?;

        // 3. Deinterleave. No position, no state: batches.
        k.mixer
            .split_query_and_gate(stream, &sc.packed, &mut sc.query, &mut sc.gate, t)?;

        // 4. Per-head RMSNorm on the query. Batches.
        k.ops.rms_norm(
            stream,
            &sc.query,
            &self.weights.w_q_norm,
            &mut sc.query_normed,
            t * self.q_heads,
            self.head_dim,
            self.rms_eps,
        )?;

        // 5. Key and value projections. The other half of the weight read
        //    batching exists to amortize.
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::K,
            &mut sc.key,
            t,
        )?;
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.normed,
            Proj::V,
            &mut sc.value,
            t,
        )?;

        // 6. Per-head RMSNorm on the key. Batches.
        k.ops.rms_norm(
            stream,
            &sc.key,
            &self.weights.w_k_norm,
            &mut sc.key_normed,
            t * self.kv_heads,
            self.head_dim,
            self.rms_eps,
        )?;

        // 7. Rotary on the query and the key, and the cache append, for
        //    every sequence in one launch — three launches per sequence
        //    become one per step, on the main stream before the fork. Each
        //    sequence's positions and caches ride in as pointer slots, the
        //    idiom the GDN step kernels use, so the captured graph sees
        //    stable pointers. Above the slot count the per-sequence launches
        //    below carry it, same arithmetic.
        let batched_rope_append = n <= llmcuda_cuda::kernels::attention::STEP_SLOTS;
        if batched_rope_append {
            let row = kv_dim;
            for cache in caches.iter() {
                if cache.k.len() < cache.max_seq * row || cache.v.len() < cache.max_seq * row {
                    return Err(AttentionBlockError::BufferShape {
                        what: "batch decode kv cache",
                        expected: cache.max_seq * row,
                        actual: cache.k.len().min(cache.v.len()),
                    });
                }
            }
            let rope_ptrs: Vec<u64> = rope_positions
                .iter()
                .map(|p| Cuda::address(p, stream).raw())
                .collect();
            let pos_ptrs: Vec<u64> = positions
                .iter()
                .map(|p| Cuda::address(p, stream).raw())
                .collect();
            let k_ptrs: Vec<u64> = caches
                .iter()
                .map(|c| Cuda::address(&c.k, stream).raw())
                .collect();
            let v_ptrs: Vec<u64> = caches
                .iter()
                .map(|c| Cuda::address(&c.v, stream).raw())
                .collect();
            // SAFETY: each position pointer is a live one-element `i32`
            // buffer held by the caller for this call; each cache pointer is
            // a live `max_seq * kv_dim` cache checked just above, held
            // mutably through `caches` and distinct per sequence; the
            // activation buffers are `[t][width]` with `t == n`, checked by
            // `AttnScratch::new`.
            unsafe {
                k.mixer.rope_append_batch_raw(
                    stream,
                    &sc.query_normed,
                    &mut sc.query_roped,
                    &sc.key_normed,
                    &mut sc.key_roped,
                    &sc.value,
                    &rope_ptrs,
                    &pos_ptrs,
                    &k_ptrs,
                    &v_ptrs,
                    self.rope_dim,
                    self.rope_theta,
                )?;
            }
        }

        // 9, for `qwen4exp`'s batched step: every sequence's read in one
        // launch and their merges in another, each sequence a plane of the
        // grid reading its own cache through its block list. A gather and a
        // read a sequence, one after another, is what follows otherwise;
        // the partials and so the output are the same.
        let mut read_all = false;
        if let Some(sp) = sparse.as_mut()
            && let Some(read) = sp.read.as_mut()
        {
            let geometry = self
                .batch_read_geometry(sp.indexer)
                .filter(|_| batched_rope_append && secondary_streams.is_empty())
                .ok_or(AttentionBlockError::BufferShape {
                    what: "sequences the one-launch read carries",
                    expected: llmcuda_cuda::kernels::attention::STEP_SLOTS,
                    actual: n,
                })?;
            let k_ptrs: Vec<u64> = caches
                .iter()
                .map(|c| Cuda::address(&c.k, stream).raw())
                .collect();
            let v_ptrs: Vec<u64> = caches
                .iter()
                .map(|c| Cuda::address(&c.v, stream).raw())
                .collect();
            let (acc, m, l) = read.partials.partials_mut();
            // SAFETY: each cache pointer is a live binary16 cache of
            // `max_seq` rows, held mutably through `caches` for this call
            // and checked above; the caller's shapes and block lists name
            // rows up to the sequence's position, which the step's append
            // has just written.
            unsafe {
                read.kernels.read_batch_raw(
                    stream,
                    sp.indexer,
                    geometry,
                    &sc.query_roped,
                    acc,
                    m,
                    l,
                    sp.blocks,
                    read.shape,
                    &k_ptrs,
                    &v_ptrs,
                )
            }
            .map_err(AttentionBlockError::Sparse)?;
            k.mixer.decode_combine_batch(
                stream,
                read.partials,
                &mut sc.pregate,
                n,
                geometry.splits,
            )?;
            read_all = true;
        }

        debug_assert!(secondary_streams.is_empty() || secondary_streams.len() == n - 1);
        debug_assert_eq!(joins.len(), secondary_streams.len());
        if let Some(fork) = fork.filter(|_| !secondary_streams.is_empty() && !read_all) {
            Cuda::record_event(fork, stream)?;
            for secondary in secondary_streams {
                Cuda::wait_event(secondary, fork)?;
            }
        }

        // Queue auxiliary rows first so they are ready to issue as soon as
        // the main stream reaches the fork. Row zero is submitted last on
        // the already-busy main stream.
        for i in (0..if read_all { 0 } else { n }).rev() {
            let sequence_stream = if i == 0 || secondary_streams.is_empty() {
                stream
            } else {
                &secondary_streams[i - 1]
            };
            // SAFETY: `i < n = t`; `self.q_heads * self.head_dim` and
            // `self.kv_heads * self.head_dim` are `sc.query_normed`'s/
            // `sc.query_roped`'s and `sc.key_normed`'s/`sc.key_roped`'s own
            // per-token widths, and `kv_dim` is `sc.value`'s, all checked by
            // `AttnScratch::new` against `tokens * width`.
            let mut q_roped_i = unsafe {
                crate::device::cuda::viewslice::subslice(
                    sequence_stream,
                    &sc.query_roped,
                    i * q_dim,
                    q_dim,
                )
            };
            if !batched_rope_append {
                let q_normed_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        sequence_stream,
                        &sc.query_normed,
                        i * q_dim,
                        q_dim,
                    )
                };
                k.mixer.rope(
                    sequence_stream,
                    &q_normed_i,
                    &mut q_roped_i,
                    1,
                    self.q_heads,
                    self.rope_dim,
                    rope_positions[i],
                    self.rope_theta,
                )?;

                let k_normed_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        sequence_stream,
                        &sc.key_normed,
                        i * kv_dim,
                        kv_dim,
                    )
                };
                let mut k_roped_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        sequence_stream,
                        &sc.key_roped,
                        i * kv_dim,
                        kv_dim,
                    )
                };
                k.mixer.rope(
                    sequence_stream,
                    &k_normed_i,
                    &mut k_roped_i,
                    1,
                    self.kv_heads,
                    self.rope_dim,
                    rope_positions[i],
                    self.rope_theta,
                )?;

                let value_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        sequence_stream,
                        &sc.value,
                        i * kv_dim,
                        kv_dim,
                    )
                };
                k.mixer.append_kv(
                    sequence_stream,
                    &k_roped_i,
                    &value_i,
                    &mut caches[i].k,
                    &mut caches[i].v,
                    1,
                    caches[i].max_seq,
                    positions[i],
                )?;
            }

            let mut pregate_i = unsafe {
                crate::device::cuda::viewslice::subslice(
                    sequence_stream,
                    &sc.pregate,
                    i * q_dim,
                    q_dim,
                )
            };
            if let Some(sp) = sparse.as_mut().filter(|sp| sp.sparse[i]) {
                let ix = sp.indexer;
                let p = pos_offsets[i];
                let (blocks, rows) = (ix.blocks_read(p), ix.rows_read(p));
                // SAFETY: row `i` of `[n][keep]` and of `[n]`, both sized by
                // the caller for `n` sequences.
                let chosen = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        sequence_stream,
                        sp.blocks,
                        i * ix.keep,
                        ix.keep,
                    )
                };
                let last = unsafe {
                    crate::device::cuda::viewslice::subslice(sequence_stream, sp.last_row, i, 1)
                };
                for (src, dst, words) in [
                    (&caches[i].k, &mut *sp.keys, caches[i].k_row),
                    (&caches[i].v, &mut *sp.values, caches[i].v_row),
                ] {
                    sp.kernels
                        .gather_rows(
                            sequence_stream,
                            src,
                            dst,
                            &chosen,
                            words,
                            blocks,
                            ix.block,
                            ix.tail_start(p),
                            rows,
                        )
                        .map_err(AttentionBlockError::Sparse)?;
                }
                // The query is the last row of its own gathered run.
                k.mixer.forward(
                    sequence_stream,
                    &mut sc.decode[i],
                    &q_roped_i,
                    sp.keys,
                    sp.values,
                    &mut pregate_i,
                    1,
                    ix.max_rows_read(),
                    rows,
                    &last,
                )?;
            } else {
                k.mixer.forward(
                    sequence_stream,
                    &mut sc.decode[i],
                    &q_roped_i,
                    &caches[i].k,
                    &caches[i].v,
                    &mut pregate_i,
                    1,
                    caches[i].max_seq,
                    pos_offsets[i] + 1,
                    positions[i],
                )?;
            }
            if !secondary_streams.is_empty() && i > 0 {
                Cuda::record_event(&joins[i - 1], sequence_stream)?;
            }
        }
        for join in joins.iter().filter(|_| !read_all) {
            Cuda::wait_event(stream, join)?;
        }

        // 10. The output gate. No position, no state: batches.
        k.ops.sigmoid_gate(
            stream,
            &sc.pregate,
            &sc.gate,
            &mut sc.gate_sigmoid,
            &mut sc.gated,
            t,
            q_dim,
            GateShape::Elementwise,
        )?;

        // 11. Output projection. The third weight read batching amortizes.
        if self.stages_gated(sc) {
            self.stage_activations(stream, sc, ScratchPick::Gated, t, q_dim)?;
        }
        self.project_one(
            &k,
            stream,
            sc.half.as_mut(),
            sc.xq.as_ref(),
            &sc.gated,
            Proj::Out,
            &mut sc.projected,
            t,
        )?;

        // 12. Residual. Batches.
        k.ops
            .add(stream, hidden_state, &sc.projected, out, hidden_elems)?;

        Ok(())
    }
}
