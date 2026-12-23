//! One row of each of several sequences.

use std::sync::Arc;

use cudarc::driver::{CudaEvent, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::STEP_SLOTS;
use llmcuda_cuda::kernels::qwen4::Indexer;
use llmcuda_cuda::kernels::qwen4_step::ReadGeometry;

use super::attend::gather_row;
use super::block::{AttentionKernelSet, GatedAttentionBlock, expect_len};
use super::cache::KvCache;
use super::error::AttentionBlockError;
use super::scratch::AttnScratch;
use super::sparse::{BatchRead, SparseBatch};
use crate::device::cuda::viewslice::subslice;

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

        // Steps 1 to 6, which read no position and no state: over every
        // sequence's row in one launch each. See the method docs: their
        // weight reads are what batching exists to amortize.
        self.project_inputs(&k, stream, sc, hidden_state, t)?;

        // Steps 7 and 8 for every sequence in one launch, on the main stream
        // before the fork. Above the slot count each sequence's own launches
        // below carry them, same arithmetic.
        let batched_rope_append = n <= STEP_SLOTS;
        if batched_rope_append {
            self.rope_and_append_batch(&k, stream, sc, caches, positions, rope_positions)?;
        }

        // Step 9 in one launch, where the caller built it.
        let mut read_all = false;
        if let Some(sp) = sparse.as_mut()
            && let Some(read) = sp.read.as_mut()
        {
            let geometry = self
                .batch_read_geometry(sp.indexer)
                .filter(|_| batched_rope_append && secondary_streams.is_empty())
                .ok_or(AttentionBlockError::BufferShape {
                    what: "sequences the one-launch read carries",
                    expected: STEP_SLOTS,
                    actual: n,
                })?;
            self.read_batch(
                &k,
                stream,
                sc,
                caches,
                (sp.indexer, sp.blocks, read),
                geometry,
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
            self.attend_sequence(
                &k,
                sequence_stream,
                sc,
                i,
                &mut *caches[i],
                pos_offsets[i],
                positions[i],
                (!batched_rope_append).then_some(rope_positions[i]),
                sparse.as_mut(),
            )?;
            if !secondary_streams.is_empty() && i > 0 {
                Cuda::record_event(&joins[i - 1], sequence_stream)?;
            }
        }
        for join in joins.iter().filter(|_| !read_all) {
            Cuda::wait_event(stream, join)?;
        }

        // Steps 10 to 12, the third weight read batching amortizes.
        self.project_output(&k, stream, sc, hidden_state, out, t)
    }

    /// Rotary on the query and the key, and the cache append, for every
    /// sequence in one launch — three launches per sequence become one per
    /// step. Each sequence's positions and caches ride in as pointer slots,
    /// the idiom the GDN step kernels use, so the captured graph sees stable
    /// pointers.
    fn rope_and_append_batch(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        caches: &mut [&mut KvCache],
        positions: &[&CudaSlice<i32>],
        rope_positions: &[&CudaSlice<i32>],
    ) -> Result<(), AttentionBlockError> {
        let row = self.kv_heads * self.head_dim;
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
        Ok(())
    }

    /// `qwen4exp`'s batched step: every sequence's read in one launch and
    /// their merges in another, each sequence a plane of the grid reading its
    /// own cache through its block list. A gather and a read a sequence, one
    /// after another, is what [`Self::attend_sequence`] does otherwise; the
    /// partials and so the output are the same.
    fn read_batch(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        caches: &mut [&mut KvCache],
        (indexer, blocks, read): (Indexer, &CudaSlice<i32>, &mut BatchRead<'_>),
        geometry: ReadGeometry,
    ) -> Result<(), AttentionBlockError> {
        let n = caches.len();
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
                indexer,
                geometry,
                &sc.query_roped,
                acc,
                m,
                l,
                blocks,
                read.shape,
                &k_ptrs,
                &v_ptrs,
            )
        }
        .map_err(AttentionBlockError::Sparse)?;
        k.mixer
            .decode_combine_batch(stream, read.partials, &mut sc.pregate, n, geometry.splits)?;
        Ok(())
    }

    /// Step 9 of sequence `i`, over its own cache. `rope_position` is given
    /// when steps 7 and 8 were not batched, and they run first.
    #[allow(clippy::too_many_arguments)]
    fn attend_sequence(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        i: usize,
        cache: &mut KvCache,
        pos_offset: usize,
        position: &CudaSlice<i32>,
        rope_position: Option<&CudaSlice<i32>>,
        sparse: Option<&mut SparseBatch<'_>>,
    ) -> Result<(), AttentionBlockError> {
        let q_dim = self.q_heads * self.head_dim;
        // SAFETY: `i < n = t`; `self.q_heads * self.head_dim` and
        // `self.kv_heads * self.head_dim` are `sc.query_normed`'s/
        // `sc.query_roped`'s and `sc.key_normed`'s/`sc.key_roped`'s own
        // per-token widths, and `kv_dim` is `sc.value`'s, all checked by
        // `AttnScratch::new` against `tokens * width`.
        let mut q_roped_i = unsafe { subslice(stream, &sc.query_roped, i * q_dim, q_dim) };
        if let Some(rope_position) = rope_position {
            self.rope_and_append_one(
                k,
                stream,
                sc,
                i,
                cache,
                position,
                rope_position,
                &mut q_roped_i,
            )?;
        }

        let mut pregate_i = unsafe { subslice(stream, &sc.pregate, i * q_dim, q_dim) };
        if let Some(sp) = sparse.filter(|sp| sp.sparse[i]) {
            let ix = sp.indexer;
            let last = gather_row(
                stream,
                sp.kernels,
                ix,
                (sp.blocks, sp.last_row, i),
                cache,
                pos_offset,
                (&mut *sp.keys, &mut *sp.values),
            )?;
            // The query is the last row of its own gathered run.
            k.mixer.forward(
                stream,
                &mut sc.decode[i],
                &q_roped_i,
                sp.keys,
                sp.values,
                &mut pregate_i,
                1,
                ix.max_rows_read(),
                ix.rows_read(pos_offset),
                &last,
            )?;
        } else {
            k.mixer.forward(
                stream,
                &mut sc.decode[i],
                &q_roped_i,
                &cache.k,
                &cache.v,
                &mut pregate_i,
                1,
                cache.max_seq,
                pos_offset + 1,
                position,
            )?;
        }
        Ok(())
    }

    /// Steps 7 and 8 of sequence `i`, its rotated query into `q_roped_i`.
    #[allow(clippy::too_many_arguments)]
    fn rope_and_append_one(
        &self,
        k: &AttentionKernelSet,
        stream: &Arc<CudaStream>,
        sc: &AttnScratch,
        i: usize,
        cache: &mut KvCache,
        position: &CudaSlice<i32>,
        rope_position: &CudaSlice<i32>,
        q_roped_i: &mut CudaSlice<f32>,
    ) -> Result<(), AttentionBlockError> {
        let q_dim = self.q_heads * self.head_dim;
        let kv_dim = self.kv_heads * self.head_dim;
        // SAFETY (every view): as in [`Self::attend_sequence`].
        let q_normed_i = unsafe { subslice(stream, &sc.query_normed, i * q_dim, q_dim) };
        k.mixer.rope(
            stream,
            &q_normed_i,
            q_roped_i,
            1,
            self.q_heads,
            self.rope_dim,
            rope_position,
            self.rope_theta,
        )?;

        let k_normed_i = unsafe { subslice(stream, &sc.key_normed, i * kv_dim, kv_dim) };
        let mut k_roped_i = unsafe { subslice(stream, &sc.key_roped, i * kv_dim, kv_dim) };
        k.mixer.rope(
            stream,
            &k_normed_i,
            &mut k_roped_i,
            1,
            self.kv_heads,
            self.rope_dim,
            rope_position,
            self.rope_theta,
        )?;

        let value_i = unsafe { subslice(stream, &sc.value, i * kv_dim, kv_dim) };
        k.mixer.append_kv(
            stream,
            &k_roped_i,
            &value_i,
            &mut cache.k,
            &mut cache.v,
            1,
            cache.max_seq,
            position,
        )?;
        Ok(())
    }
}
