//! A piece of one prompt.

use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream};

use super::block::{GatedAttentionBlock, expect_len};
use super::cache::KvCache;
use super::error::AttentionBlockError;
use super::scratch::{AttnScratch, ScratchPick};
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
        self.project_keys_and_values(&k, stream, sc, t)?;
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
        expect_len("block input", hidden_state.len(), hidden_elems)?;
        expect_len("block output", out.len(), hidden_elems)?;
        if pos_offset + t > cache.max_seq {
            return Err(AttentionBlockError::CacheExhausted {
                position: pos_offset,
                tokens: t,
                max_seq: cache.max_seq,
            });
        }

        let k = Arc::clone(&self.kernels);
        // Steps 1 to 6.
        self.project_inputs(&k, stream, sc, hidden_state, t)?;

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
        //    batch.
        self.attend(&k, stream, sc, cache, pos_offset, positions, t, sparse)?;

        // Steps 10 to 12.
        self.project_output(&k, stream, sc, hidden_state, out, t)
    }
}
