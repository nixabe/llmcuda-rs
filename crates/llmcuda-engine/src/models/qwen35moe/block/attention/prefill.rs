//! A piece of one prompt.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::layer_ops::GateShape;

use super::block::{GatedAttentionBlock, expect_len};
use super::cache::KvCache;
use super::error::AttentionBlockError;
use super::project::Proj;
use super::scratch::{AttnScratch, ROW_DECODE_MAX_QUERY, ScratchPick};
use super::sparse::SparseRead;

/// Where the rotary angle for one chunk comes from.
///
/// The cache-slot / causal position stays a scalar in every case — only the
/// *rotary* position ever needs three components, and only on prefill
/// chunks that overlap an image span. Text sequences and every decode step
/// use `Scalar`, whose value equals the slot position plus the sequence's
/// rope delta (0 for text-only — the byte-identical path).
#[derive(Clone, Copy)]
pub enum RopeSource<'a> {
    /// One device scalar; token `i` rotates by `*base + i`.
    Scalar(&'a CudaSlice<i32>),
    /// `(t, h, w)` i32 triples, one per token of the chunk — interleaved
    /// M-RoPE per `llmcuda_kernels::mrope::apply_imrope`, sections
    /// [`llmcuda_kernels::mrope::QWEN3_6_SECTIONS`].
    PerToken(&'a CudaSlice<i32>),
}

impl GatedAttentionBlock {
    /// Run the block over one self-contained window of `tokens` positions.
    ///
    /// `hidden_state` and `out` are both `[tokens][hidden]`, token-major, and
    /// may not alias — the residual add reads `hidden_state` after every
    /// projection has run, but `out` is written by a separate launch and
    /// aliasing would make the ordering a race rather than a dependency.
    ///
    /// `pos_offset` is the absolute position of token 0, which is what the
    /// rotary embedding rotates by and where this batch's keys and values are
    /// appended to `cache`. Query row `i` therefore attends to every key in
    /// `[0, pos_offset + i]` — this batch's own keys and every key the cache
    /// already held. `pos_offset == 0` is a cold prefill and `n_query == 1`
    /// with `pos_offset == n - 1` is a decode step; they are the same code.
    ///
    /// The keys written to the cache are the *roped* keys, and the values are
    /// the raw projections. That asymmetry is not an oversight: rotary is a
    /// function of absolute position, so a key rotated once at write time is
    /// correct for every later query, whereas rotating on read would redo the
    /// same work for the whole window on every step. Values are never rotated
    /// at all.
    /// Eight plain arguments rather than a config struct, for the reason the
    /// rest of this workspace gives: every one is a distinct per-call tensor or
    /// position, not related configuration.
    ///
    /// # Fewer rows than the block was built for
    ///
    /// `hidden_state` may hold fewer than [`Self::tokens`] rows — a prompt
    /// piece run through a wider pass (`Forward::run_prefix`). The block runs
    /// over exactly those rows, with `sc` narrowed to them for the call, so
    /// every length check below stays exact.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        rope: RopeSource<'_>,
        out: &mut CudaSlice<f32>,
    ) -> Result<(), AttentionBlockError> {
        let t = hidden_state.len() / self.hidden;
        if t == 0 || t > self.tokens {
            expect_len("block input", hidden_state.len(), self.tokens * self.hidden)?;
        }
        if t == self.tokens || sc.tokens != self.tokens {
            return self.forward_rows(
                stream,
                sc,
                hidden_state,
                cache,
                pos_offset,
                positions,
                rope,
                out,
                t,
                None,
            );
        }
        let mut narrowed = sc.narrowed(stream, t);
        self.forward_rows(
            stream,
            narrowed.scratch(),
            hidden_state,
            cache,
            pos_offset,
            positions,
            rope,
            out,
            t,
            None,
        )
    }

    /// The cache half of [`Self::forward`] alone: the rows' keys and values
    /// projected, the keys normed and rotated, and both appended to `cache`
    /// at the rows' positions — steps 1, 5, 6, 7 (for the key) and 8, each
    /// the launch [`Self::forward`] makes for it, so the rows written are
    /// the rows it would write. Nothing is read from the cache and no
    /// output is made.
    ///
    /// For a layer whose output over these rows nothing reads and whose
    /// cache something later does: `qwen4exp`'s draft block given the
    /// positions its trunk has kept (`qwen4exp/cuda/mtp.rs`).
    ///
    /// `hidden_state` may hold fewer than [`Self::tokens`] rows, as
    /// [`Self::forward`]'s may.
    #[allow(clippy::too_many_arguments)]
    pub fn write_cache(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        rope: RopeSource<'_>,
    ) -> Result<(), AttentionBlockError> {
        let t = hidden_state.len() / self.hidden;
        if t == 0 || t > self.tokens {
            expect_len("block input", hidden_state.len(), self.tokens * self.hidden)?;
        }
        if t == self.tokens || sc.tokens != self.tokens {
            return self.write_cache_rows(
                stream,
                sc,
                hidden_state,
                cache,
                pos_offset,
                positions,
                rope,
                t,
            );
        }
        let mut narrowed = sc.narrowed(stream, t);
        self.write_cache_rows(
            stream,
            narrowed.scratch(),
            hidden_state,
            cache,
            pos_offset,
            positions,
            rope,
            t,
        )
    }

    /// [`Self::write_cache`] over `t` rows, against scratch sized for
    /// exactly `t`.
    #[allow(clippy::too_many_arguments)]
    fn write_cache_rows(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        rope: RopeSource<'_>,
        t: usize,
    ) -> Result<(), AttentionBlockError> {
        expect_len("block input", hidden_state.len(), t * self.hidden)?;
        if pos_offset + t > cache.max_seq {
            return Err(AttentionBlockError::CacheExhausted {
                position: pos_offset,
                tokens: t,
                max_seq: cache.max_seq,
            });
        }
        let k = Arc::clone(&self.kernels);
        self.normalize_input(&k, stream, hidden_state, &mut sc.normed, t)?;
        if self.stages_normed(sc) {
            self.stage_activations(stream, sc, ScratchPick::Normed, t, self.hidden)?;
        }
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
        k.ops.rms_norm(
            stream,
            &sc.key,
            &self.weights.w_k_norm,
            &mut sc.key_normed,
            t * self.kv_heads,
            self.head_dim,
            self.rms_eps,
        )?;
        match rope {
            RopeSource::Scalar(base) => k.mixer.rope(
                stream,
                &sc.key_normed,
                &mut sc.key_roped,
                t,
                self.kv_heads,
                self.rope_dim,
                base,
                self.rope_theta,
            )?,
            RopeSource::PerToken(mrope) => k.mixer.rope_imrope(
                stream,
                &sc.key_normed,
                &mut sc.key_roped,
                t,
                self.kv_heads,
                self.rope_dim,
                mrope,
                llmcuda_kernels::mrope::QWEN3_6_SECTIONS,
                self.rope_theta,
            )?,
        }
        k.mixer.append_kv(
            stream,
            &sc.key_roped,
            &sc.value,
            &mut cache.k,
            &mut cache.v,
            t,
            cache.max_seq,
            positions,
        )?;
        Ok(())
    }

    /// [`Self::forward`] over `t` rows, against scratch sized for exactly
    /// `t`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_rows(
        &mut self,
        stream: &Arc<CudaStream>,
        sc: &mut AttnScratch,
        hidden_state: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
        rope: RopeSource<'_>,
        out: &mut CudaSlice<f32>,
        t: usize,
        sparse: Option<SparseRead<'_>>,
    ) -> Result<(), AttentionBlockError> {
        let hidden_elems = t * self.hidden;
        let q_dim = self.q_heads * self.head_dim;
        expect_len("block input", hidden_state.len(), hidden_elems)?;
        expect_len("block output", out.len(), hidden_elems)?;
        if pos_offset + t > cache.max_seq {
            return Err(AttentionBlockError::CacheExhausted {
                position: pos_offset,
                tokens: t,
                max_seq: cache.max_seq,
            });
        }

        // Cloned rather than borrowed: `quantize_activations` needs `&mut
        // self`, and an outstanding `&self.kernels` would make that a conflict
        // for the whole pass. The clone is one atomic increment on an `Arc`.
        let k = Arc::clone(&self.kernels);

        // 1. RMSNorm over the residual stream.
        self.normalize_input(&k, stream, hidden_state, &mut sc.normed, t)?;

        // 2. The packed query+gate projection.
        //
        // Steps 2 and 5 all read `normed` and all contract over `hidden`, so
        // one quantization serves three projections.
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

        // 3. Deinterleave. See the module docs: this is the step that is a
        //    different model if it is done as a halves split.
        k.mixer
            .split_query_and_gate(stream, &sc.packed, &mut sc.query, &mut sc.gate, t)?;

        // 4. Per-head RMSNorm on the query.
        k.ops.rms_norm(
            stream,
            &sc.query,
            &self.weights.w_q_norm,
            &mut sc.query_normed,
            t * self.q_heads,
            self.head_dim,
            self.rms_eps,
        )?;

        // 5. Key and value projections, off the same normed input — and off
        //    the same quantization of it that step 2 already paid for.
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

        // 6. Per-head RMSNorm on the key. The value is not normed.
        k.ops.rms_norm(
            stream,
            &sc.key,
            &self.weights.w_k_norm,
            &mut sc.key_normed,
            t * self.kv_heads,
            self.head_dim,
            self.rms_eps,
        )?;

        // 7. Partial rotary, on the query and the key only, before the GQA
        //    broadcast — hence two head counts.
        for (src, dst, heads) in [
            (&sc.query_normed, &mut sc.query_roped, self.q_heads),
            (&sc.key_normed, &mut sc.key_roped, self.kv_heads),
        ] {
            match rope {
                RopeSource::Scalar(base) => k.mixer.rope(
                    stream,
                    src,
                    dst,
                    t,
                    heads,
                    self.rope_dim,
                    base,
                    self.rope_theta,
                )?,
                RopeSource::PerToken(mrope) => k.mixer.rope_imrope(
                    stream,
                    src,
                    dst,
                    t,
                    heads,
                    self.rope_dim,
                    mrope,
                    llmcuda_kernels::mrope::QWEN3_6_SECTIONS,
                    self.rope_theta,
                )?,
            }
        }

        // 8. Append this batch's keys and values to the cache, at the absolute
        //    positions they belong to. One kernel for both halves, reading the
        //    position from the device — two `cuMemcpyDtoDAsync` calls into
        //    host-computed slices would be the same traffic but bake a
        //    host-chosen destination address into the launch, which cannot be
        //    replayed from a CUDA graph.
        k.mixer.append_kv(
            stream,
            &sc.key_roped,
            &sc.value,
            &mut cache.k,
            &mut cache.v,
            t,
            cache.max_seq,
            positions,
        )?;

        // 9. Causal GQA attention over the whole cached window, not just this
        //    batch. `n_keys` is the filled length; the cache buffer itself is
        //    longer and the kernel reads none of the tail.
        //
        //    A few query rows go one at a time through the flash-decode
        //    split instead of together through a prefill tile. The prefill
        //    kernels take their parallelism from the query axis: at twelve
        //    rows the GQA-shared kernel launches `kv_heads` blocks — two, on
        //    a 72-SM card — and scans the whole window with them, measuring
        //    433 us a layer where twelve decode launches take about 13 us
        //    each. The split shape carries its own parallelism in the key
        //    axis, which is the axis a verify pass actually has.
        //
        //    Row `i` sits at `pos_offset + i` and attends to `pos_offset + i
        //    + 1` keys, which is the same causal bound the tiled kernels
        //    apply; step 8 has already appended every row's K and V, so the
        //    window each row reads is complete.
        let masked = sparse.as_ref().is_some_and(|s| {
            use llmcuda_cuda::kernels::qwen4_attn::{MIN_ROWS, MaskedAttention};
            s.masked.is_some()
                && t >= MIN_ROWS
                && MaskedAttention::serves(s.indexer)
                && !self.exact_decode_regime
        });
        if masked {
            // One launch for the pass: every row scans the window the dense
            // kernel scans and keeps the blocks its bitmap names.
            let sparse = sparse.expect("checked above");
            let read = sparse.masked.expect("checked above");
            read.kernels.build_mask(
                stream,
                sparse.indexer,
                sparse.blocks,
                read.mask,
                positions,
                t,
                read.words,
                read.walk,
            )?;
            read.kernels.forward(
                stream,
                sparse.indexer,
                &sc.query_roped,
                &cache.k,
                &cache.v,
                &mut sc.pregate,
                read.mask,
                read.words,
                t,
                cache.max_seq,
                positions,
                read.walk,
            )?;
        } else if let Some(SparseRead {
            indexer,
            blocks,
            read: Some(read),
            ..
        }) = sparse
        {
            // A launch for as many rows as it carries, each reading this
            // cache through its own block list, and one for their merges.
            use llmcuda_cuda::kernels::qwen4_step::BATCH_SLOTS;
            let ix = indexer;
            let geometry =
                self.batch_read_geometry(ix)
                    .ok_or(AttentionBlockError::BufferShape {
                        what: "attention geometry for the one-launch read",
                        expected: 0,
                        actual: self.head_dim,
                    })?;
            let (k_at, v_at) = (
                Cuda::address(&cache.k, stream).raw(),
                Cuda::address(&cache.v, stream).raw(),
            );
            for first in (0..t).step_by(BATCH_SLOTS) {
                let n = (t - first).min(BATCH_SLOTS);
                // SAFETY: rows `first..first + n` of the `[t][q_dim]` query
                // and output, of `[t][keep]` and of `[t][3]`, which the
                // scratch sizes or the kernel's own length checks cover.
                let (q_n, mut pregate_n, blocks_n, shape_n) = unsafe {
                    (
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &sc.query_roped,
                            first * q_dim,
                            n * q_dim,
                        ),
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            &sc.pregate,
                            first * q_dim,
                            n * q_dim,
                        ),
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            blocks,
                            first * ix.keep,
                            n * ix.keep,
                        ),
                        crate::device::cuda::viewslice::subslice(
                            stream,
                            read.shape,
                            first * 3,
                            n * 3,
                        ),
                    )
                };
                let (acc, m, l) = read.partials.partials_mut();
                // SAFETY: the one cache, live and binary16, a slot a row;
                // the rows its shapes and block lists name are at or below
                // the pass's own positions, appended above.
                unsafe {
                    read.kernels.read_batch_raw(
                        stream,
                        ix,
                        geometry,
                        &q_n,
                        acc,
                        m,
                        l,
                        &blocks_n,
                        &shape_n,
                        &[k_at; BATCH_SLOTS][..n],
                        &[v_at; BATCH_SLOTS][..n],
                    )
                }
                .map_err(AttentionBlockError::Sparse)?;
                k.mixer.decode_combine_batch(
                    stream,
                    read.partials,
                    &mut pregate_n,
                    n,
                    geometry.splits,
                )?;
            }
        } else if let Some(sparse) = sparse {
            let ix = sparse.indexer;
            for i in 0..t {
                let p = pos_offset + i;
                let (blocks, rows) = (ix.blocks_read(p), ix.rows_read(p));
                // SAFETY: row `i` of `[t][keep]`, of `[t]`, and of the
                // `[t][q_dim]` query and output, all checked by the kernels'
                // own length checks or sized by the scratch.
                let chosen = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        sparse.blocks,
                        i * ix.keep,
                        ix.keep,
                    )
                };
                let last = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, sparse.last_row, i, 1)
                };
                for (src, dst, words) in [
                    (&cache.k, &mut *sparse.keys, cache.k_row),
                    (&cache.v, &mut *sparse.values, cache.v_row),
                ] {
                    sparse
                        .kernels
                        .gather_rows(
                            stream,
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
                let q_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &sc.query_roped,
                        i * q_dim,
                        q_dim,
                    )
                };
                let mut pregate_i = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &sc.pregate, i * q_dim, q_dim)
                };
                // The query is the last row of its own run: it attends to
                // `rows` keys, as a decode step at position `rows - 1`.
                k.mixer.forward(
                    stream,
                    &mut sc.decode[0],
                    &q_i,
                    sparse.keys,
                    sparse.values,
                    &mut pregate_i,
                    1,
                    ix.max_rows_read(),
                    rows,
                    &last,
                )?;
            }
        } else if t > 1
            && (self.exact_decode_regime
                || (t <= ROW_DECODE_MAX_QUERY && k.mixer.decode_split_is_available()))
        {
            k.mixer
                .row_positions(stream, positions, &mut sc.row_positions, t)?;
            for i in 0..t {
                let q_i = unsafe {
                    crate::device::cuda::viewslice::subslice(
                        stream,
                        &sc.query_roped,
                        i * q_dim,
                        q_dim,
                    )
                };
                let pos_i = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &sc.row_positions, i, 1)
                };
                let mut pregate_i = unsafe {
                    crate::device::cuda::viewslice::subslice(stream, &sc.pregate, i * q_dim, q_dim)
                };
                k.mixer.forward(
                    stream,
                    &mut sc.decode[0],
                    &q_i,
                    &cache.k,
                    &cache.v,
                    &mut pregate_i,
                    1,
                    cache.max_seq,
                    pos_offset + i + 1,
                    &pos_i,
                )?;
            }
        } else {
            k.mixer.forward(
                stream,
                &mut sc.decode[0],
                &sc.query_roped,
                &cache.k,
                &cache.v,
                &mut sc.pregate,
                t,
                cache.max_seq,
                pos_offset + t,
                positions,
            )?;
        }

        // 10. The output gate.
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

        // 11. Output projection. Contracts over `q_dim`, not `hidden`, and
        //     reads the gated core output — so it re-quantizes rather than
        //     reusing what step 2 produced.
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

        // 12. Residual.
        k.ops
            .add(stream, hidden_state, &sc.projected, out, hidden_elems)?;

        Ok(())
    }
}
