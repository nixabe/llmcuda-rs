//! [`AttentionKernels`] causal prefill attention.

use super::*;

impl AttentionKernels {
    /// Causal grouped-query attention over a key window.
    ///
    /// - `q`, `out`: `[n_query][q_heads][head_dim]`
    /// - `k`, `v`: `[n_keys][kv_heads][head_dim]`
    ///
    /// Query row `i` sits at absolute position `positions[0] + i` and attends
    /// to keys `[0, positions[0] + i]`. A position of 0 with `n_query` equal
    /// to the filled window is a full prefill; `n_query == 1` at the window's
    /// last position is a decode step against a cached window.
    ///
    /// **`positions` is a one-element device scalar** — see [`Self::rope`] for
    /// why. The consequence here is that the "query rows run past the key
    /// window" check cannot live in this function any more: the position is
    /// not a number this side of the launch. `max_keys` is the caller's
    /// promise about the cache's *capacity*, which is checked against the
    /// buffers, and the caller owns the promise that the position stays inside
    /// it. In this engine that is `GatedAttentionBlock::forward`, which holds
    /// both the host position and `KvCache::max_seq` and returns
    /// [`AttentionError::QueryPastKeys`] itself.
    ///
    /// `k` and `v` may be **longer** than the filled window. A KV cache is
    /// allocated once for the longest sequence the worker admits and then
    /// filled a token at a time. The kernel indexes keys by absolute position
    /// and reads nothing above `positions[0] + n_query - 1`, so the tail is
    /// untouched rather than merely unused. `q` and `out` stay exact: those
    /// are indexed by the launch geometry, so a wrong length there is a wrong
    /// launch.
    ///
    /// `key_depth` is the caller's host-side `positions[0] + n_query` -- the
    /// number of keys this call actually reads, not `max_keys`'s cache
    /// *capacity*. It plays no part in correctness (the launch geometry and
    /// the device-side `positions` already cover that, per the note above on
    /// why the bound check itself cannot live here) and is used only to pick
    /// among decode's kernels by depth; see `Self::decode` and
    /// `DECODE_MMA_DEPTH_THRESHOLD`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        stream: &Arc<CudaStream>,
        dec: &mut AttnDecodeScratch,
        q: &CudaSlice<f32>,
        k: &CudaSlice<u16>,
        v: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        n_query: usize,
        max_keys: usize,
        key_depth: usize,
        positions: &CudaSlice<i32>,
    ) -> Result<(), AttentionError> {
        self.forward_impl(
            stream, dec, q, k, v, out, n_query, max_keys, key_depth, positions, false,
        )
    }

    /// K2 uses one compensated query tile at every prefill width, including
    /// single-token shallow chunks. Deep single-token calls use decode splits.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_k2(
        &self,
        stream: &Arc<CudaStream>,
        dec: &mut AttnDecodeScratch,
        q: &CudaSlice<f32>,
        k: &CudaSlice<u16>,
        v: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        n_query: usize,
        max_keys: usize,
        key_depth: usize,
        positions: &CudaSlice<i32>,
    ) -> Result<(), AttentionError> {
        self.forward_impl(
            stream, dec, q, k, v, out, n_query, max_keys, key_depth, positions, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_impl(
        &self,
        stream: &Arc<CudaStream>,
        dec: &mut AttnDecodeScratch,
        q: &CudaSlice<f32>,
        k: &CudaSlice<u16>,
        v: &CudaSlice<u16>,
        out: &mut CudaSlice<f32>,
        n_query: usize,
        max_keys: usize,
        key_depth: usize,
        positions: &CudaSlice<i32>,
        canonical_shallow: bool,
    ) -> Result<(), AttentionError> {
        Self::expect_len("attention position", positions.len(), 1)?;
        let q_elems = n_query * self.q_heads * self.head_dim;
        let row = self.kv_heads * self.head_dim;
        Self::expect_len("query", q.len(), q_elems)?;
        Self::expect_at_least("key", k.len(), max_keys * self.kv.k.row_words(row))?;
        Self::expect_at_least("value", v.len(), max_keys * self.kv.v.row_words(row))?;
        Self::expect_len("output", out.len(), q_elems)?;
        // A q8_0 cache is read only by K2's compensated kernels; the
        // single-tile oracle lever and every other shape read binary16.
        if self.kv.is_quantized()
            && (!canonical_shallow
                || self
                    .k2_single_tile
                    .load(std::sync::atomic::Ordering::Relaxed))
        {
            return Err(AttentionError::UnsupportedKvFormat {
                kv: self.kv,
                what: "q8_0 is read only by K2's staged prefill and compensated decode",
            });
        }

        // Decode gets its own two-pass shape. See the kernel comment: a single
        // query row cannot be tiled, so `attn_flash_causal_t1` could only ever
        // launch `q_heads` blocks, and this splits the key axis instead.
        if n_query == 1
            && self.decode_split_is_available()
            && !(canonical_shallow && key_depth <= 32)
        {
            return self.decode(
                stream,
                dec,
                q,
                k,
                v,
                out,
                key_depth,
                positions,
                canonical_shallow,
            );
        }

        // Three shapes, narrowest first.
        //
        // Below one query tile the tiled kernels cost their empty rows in full
        // — the score loop runs a multiply-add and a shuffle reduction per row
        // per key whether or not the row exists — so decode, which is
        // `n_query == 1`, takes the one-row instantiation.
        //
        // Above it the GQA-shared kernel is the default, because it reads K and
        // V once per KV head instead of once per query head. It cannot service
        // every geometry; `attn_flash_causal` can, and is the fallback.
        let (f, grid, block, shared) = if canonical_shallow
            && self.gqa_ratio() == 4
            && self.head_dim == 128
            && self
                .k2_single_tile
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            (
                &self.flash_mma_k2,
                (
                    (n_query as u32).div_ceil(MMA_QUERY_TILE as u32),
                    (self.q_heads / 4) as u32,
                    1,
                ),
                128,
                self.shared_bytes_mma(),
            )
        } else if canonical_shallow && self.gqa_ratio() == 4 && self.head_dim == 128 {
            // One arithmetic path for every K2 prefill width, including
            // masked short chunks. Changing its precision at sixteen queries
            // perturbs the recurrently reused KV inputs and can change routes.
            (
                &self.flash_mma_k2s,
                (
                    (n_query as u32).div_ceil(2 * MMA_QUERY_TILE as u32),
                    (self.q_heads / 4) as u32,
                    1,
                ),
                256,
                K2_STAGED_SHARED_BYTES,
            )
        } else if n_query < GQA_QUERY_TILE {
            (
                &self.flash_t1,
                (n_query as u32, self.q_heads as u32, 1),
                self.head_dim as u32,
                self.shared_bytes_t1(),
            )
        } else if let Some(hpb) = self
            .mma_heads_per_block()
            .filter(|_| n_query >= MMA_QUERY_TILE)
        {
            // One warp a head, so the block is as wide as its heads.
            (
                if hpb == MMA_HEADS_PER_BLOCK {
                    &self.flash_mma
                } else {
                    &self.flash_mma_h4
                },
                (
                    (n_query as u32).div_ceil(MMA_QUERY_TILE as u32),
                    (self.q_heads / hpb) as u32,
                    1,
                ),
                (32 * hpb) as u32,
                self.shared_bytes_mma(),
            )
        } else if self.gqa_shared_is_available() {
            (
                &self.flash_gqa,
                (
                    (n_query as u32).div_ceil(GQA_QUERY_TILE as u32),
                    self.kv_heads as u32,
                    1,
                ),
                (self.gqa_ratio() * 32) as u32,
                self.shared_bytes_gqa(),
            )
        } else {
            (
                &self.flash,
                (
                    (n_query as u32).div_ceil(QUERY_TILE as u32),
                    self.q_heads as u32,
                    1,
                ),
                self.head_dim as u32,
                self.shared_bytes(),
            )
        };
        let cfg = LaunchDims {
            grid_dim: grid,
            block_dim: (block, 1, 1),
            shared_mem_bytes: shared as u32,
        };
        let q_heads = self.q_heads as i32;
        let kv_heads = self.kv_heads as i32;
        let head_dim = self.head_dim as i32;
        let n_query_i32 = n_query as i32;
        let scale = self.scale();
        let mut builder = Cuda::launch(stream, f);
        builder
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(out)
            .arg(&q_heads)
            .arg(&kv_heads)
            .arg(&head_dim)
            .arg(positions)
            .arg(&scale)
            .arg(&n_query_i32);
        // SAFETY: each of the three shapes covers the whole query range with a
        // grid and block chosen just above, and every one is passed `n_query`
        // so the kernel masks the rows a partial tile does not have — it
        // neither reads `q` nor writes `out` for them. The deepest key index
        // any block reads is `positions[0] + n_query - 1`, which the caller
        // promised is below `max_keys`, and all four buffers were checked
        // against it. Each shape's shared request is computed by the method
        // named beside it and covers everything that shape indexes: the two
        // softmax scratch tiles for `flash`, `q_sh` plus scratch for
        // `flash_t1`, and the staged K/V tiles plus a per-warp weight tile for
        // `flash_gqa`. `gqa_shared_is_available` has already established that
        // the GQA block is at most 1024 threads and its shared request at most
        // the 48 KiB a block gets without opting in.
        unsafe { builder.launch(cfg) }?;
        Ok(())
    }
}
