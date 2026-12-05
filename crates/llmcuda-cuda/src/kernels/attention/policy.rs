//! [`AttentionKernels`] path selection: which kernel serves which shape, and its shared memory.

use super::*;

impl AttentionKernels {
    /// Whether the tensor-core decode kernel can service this geometry at the
    /// given occupancy width.
    ///
    /// The design packs exactly 8 real query heads into one `m16n8k8` M
    /// dimension's first half (the second half carries their fp16 residual,
    /// not a ninth through sixteenth head), so `gqa_ratio()` above 8 has
    /// nowhere to go. `head_dim` must divide into whole key-octets per warp
    /// (`8 * wpo`) for `P V`'s output-dimension split and into whole `nthr`-
    /// wide stripes for `V`'s staging loop -- both hold for this model's 256
    /// at wpo 2 and 4, and are checked rather than assumed for any other.
    pub(super) fn decode_mma_is_available(&self, wpo: usize) -> bool {
        self.gqa_ratio() >= 1
            && self.gqa_ratio() <= 8
            && self.head_dim.is_multiple_of(8 * wpo)
            && self.head_dim.is_multiple_of(32 * wpo)
            && Self::dmma_shared_bytes(self.head_dim, wpo) <= MMA_SHARED_CEILING
    }

    /// Run K2 prefill attention on the original one-tile kernel, which
    /// stages eight keys per barrier pair. The staged kernel reproduces it bit
    /// for bit; this is the oracle and A/B lever for that claim.
    pub fn use_k2_single_tile_prefill(&self, on: bool) {
        self.k2_single_tile
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Force decode off the tensor-core kernel and onto
    /// `attn_flash_decode_warp`'s per-key online softmax at every depth,
    /// overriding the default `Auto` dispatch.
    ///
    /// `&self`, not `&mut self`: see the atomic note on the field. Meant for
    /// a benchmark process to pick one configuration and measure it, not to
    /// flip back and forth mid-pass.
    pub fn disable_decode_mma(&self) {
        self.decode_mma
            .store(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Force the tensor-core decode kernel on at a fixed occupancy width at
    /// every depth, overriding the default `Auto` dispatch. `wpo` must be 2
    /// or 4; anything else is a no-op. Exists for `bench_attention`'s
    /// `LLMCUDA_DECODE_MMA_WPO` A/B lever.
    pub fn set_decode_mma_wpo(&self, wpo: usize) {
        if wpo == 2 || wpo == 4 {
            self.decode_mma
                .store(wpo as u8, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Set how many blocks the tensor-core decode launches over its logical
    /// splits — `0` restores one block per split. Pure scheduling: the
    /// kernel grid-strides its splits and the partials are bit-identical at
    /// any value, so this only reshapes the wave the N=3 serving shape's
    /// three concurrent calls form. The engine calls it right before each
    /// graph capture so single-stream and batched captures bake different
    /// block counts; the `LLMCUDA_DEC_MMA_BLOCKS` setup switch, when
    /// present, still wins for whole-process A/B runs.
    pub fn set_decode_mma_blocks(&self, blocks: usize) {
        self.decode_mma_blocks
            .store(blocks, std::sync::atomic::Ordering::Relaxed);
    }

    /// Whether `Self::decode` will take the tensor-core kernel this call,
    /// and if so at which occupancy width.
    ///
    /// `depth` is the number of keys the call will actually read (the
    /// caller's `pos_offset + n_query`, host-side and known before launch --
    /// not `max_keys`, which is only the cache's allocated capacity). It
    /// drives the `Auto` lever's choice against
    /// `DECODE_MMA_DEPTH_THRESHOLD`; a forced lever ignores it.
    ///
    /// Exposed so a differential test can pick the tolerance the arithmetic
    /// actually warrants without hardcoding the dispatch rule. Unlike
    /// [`Self::uses_tensor_cores`] (prefill's `n_query >= MMA_QUERY_TILE`
    /// gate) this kernel's `Q K^T` is not a single fp16 rounding of `Q` --
    /// the `q_hi`/`q_lo` split is designed to land back inside the same
    /// tight tolerance the scalar decode kernels hold to, not `MMA_GATE` --
    /// so this returns `None` rather than a wider gate when it is in use;
    /// `attention_differential.rs` gates it identically to
    /// `attn_flash_decode_warp` either way.
    pub(super) fn active_decode_mma(&self, depth: usize) -> Option<usize> {
        let lever = self.decode_mma.load(std::sync::atomic::Ordering::Relaxed) as usize;
        let wpo = match lever {
            0 if depth >= DECODE_MMA_DEPTH_THRESHOLD => 2,
            0 | 1 => return None,
            forced => forced,
        };
        if self.decode_mma_is_available(wpo) {
            Some(wpo)
        } else {
            None
        }
    }

    /// Query heads sharing each KV head.
    pub fn gqa_ratio(&self) -> usize {
        self.q_heads / self.kv_heads
    }

    /// Keys scored per tile: one per warp, so `head_dim / 32`.
    ///
    /// Exposed so a test can pick a sequence length that is deliberately not a
    /// multiple of it and exercise the ragged final tile.
    pub fn keys_per_tile(&self) -> usize {
        (self.head_dim / 32) * KEYS_PER_WARP
    }

    /// Dynamic shared memory one block requests: the score and weight tiles,
    /// which are `QUERY_TILE` rows deep, plus the three per-row softmax
    /// scalars. The query tile itself is in registers. See the module docs.
    pub fn shared_bytes(&self) -> usize {
        (2 * QUERY_TILE * self.keys_per_tile() + 3 * QUERY_TILE) * size_of::<f32>()
    }

    /// Dynamic shared memory the GQA-shared kernel requests: the staged key
    /// and value tiles, plus one weight tile per warp. Unlike the kernel above
    /// it stages K and V rather than only the softmax scratch, which is the
    /// whole point — see that kernel's comment.
    pub fn shared_bytes_gqa(&self) -> usize {
        (2 * GQA_KEY_TILE * self.head_dim + self.gqa_ratio() * GQA_QUERY_TILE * GQA_KEY_TILE)
            * size_of::<f32>()
    }

    /// Dynamic shared memory the flash-decoding split pass requests: the staged
    /// key and value tiles plus one score tile per warp.
    pub fn shared_bytes_decode(&self) -> usize {
        (2 * DECODE_KEY_TILE * self.head_dim + self.gqa_ratio() * DECODE_KEY_TILE)
            * size_of::<f32>()
    }

    /// Dynamic shared memory the tensor-core kernel requests.
    ///
    /// The staged K and V tiles in fp16; see `mma_shared_bytes`. The kernel
    /// comment has why their strides are what make every fragment read
    /// conflict-free.
    pub fn shared_bytes_mma(&self) -> usize {
        mma_shared_bytes(self.head_dim)
    }

    /// Whether the tensor-core kernel can service this geometry.
    ///
    /// The warps of a head group split the output head dimension, so it must
    /// divide into whole `m16n8k8` n-tiles of 8 per warp, and that share must
    /// fit [`MMA_MAX_TILES`]. The head group must exist — the heads a block
    /// serves have to share a KV head — and the staged tiles must fit the
    /// carveout the function opts in to.
    fn mma_is_available(&self) -> bool {
        self.mma_heads_per_block().is_some()
    }

    /// Query heads one block of the tensor-core prefill kernel serves at this
    /// geometry, or `None` where it cannot run.
    ///
    /// Eight where a KV head has a multiple of eight query heads
    /// ([`MMA_HEADS_PER_BLOCK`], Qwen3.6-35B-A3B). Four where it has a
    /// multiple of four at head_dim 256 (Qwen3.5-9B and Clef, 16 over 4):
    /// the same kernel body in a four-warp block. Head_dim 128 with four is
    /// K2's, which has its own compensated kernels and is left on them.
    pub(super) fn mma_heads_per_block(&self) -> Option<usize> {
        let per_warp = 8 * MMA_WARPS_PER_HEAD;
        let fits = self.head_dim.is_multiple_of(per_warp)
            && self.head_dim / per_warp <= MMA_MAX_TILES
            && self.shared_bytes_mma() <= MMA_SHARED_CEILING;
        let serves =
            |hpb: usize| self.gqa_ratio().is_multiple_of(hpb) && self.q_heads.is_multiple_of(hpb);
        if !fits {
            None
        } else if serves(MMA_HEADS_PER_BLOCK) {
            Some(MMA_HEADS_PER_BLOCK)
        } else if self.mma_h4 && self.head_dim == 256 && serves(MMA_HEADS_PER_BLOCK / 2) {
            Some(MMA_HEADS_PER_BLOCK / 2)
        } else {
            None
        }
    }

    /// Whether [`Self::forward`] will take the tensor-core path at this query
    /// count.
    ///
    /// Exposed so a differential test can pick the tolerance the arithmetic
    /// actually warrants — the tensor-core path rounds its operands to fp16 —
    /// instead of hardcoding the dispatch rule and silently drifting from it.
    pub fn uses_tensor_cores(&self, n_query: usize) -> bool {
        n_query >= MMA_QUERY_TILE && self.mma_is_available()
    }

    /// Query rows one block of [`Self::forward`] covers at this query count.
    ///
    /// Together with [`Self::blocks_per_launch`] this pins down the launch's
    /// traffic exactly: the grid is `ceil(n_query / this)` tiles by
    /// `blocks / tiles` heads, and a tile at query offset `o` streams
    /// `key_offset + o + rows` keys rather than the whole window. Exposed for
    /// `bench_attention`, which would otherwise have to approximate the causal
    /// bound and would overstate the shallow rows by a factor of two.
    pub fn query_tile(&self, n_query: usize) -> usize {
        // Decode and the one-row kernel both carry a single query row, by
        // different routes: the first splits the key axis instead of the query
        // axis, the second has fewer rows than a tile to begin with.
        if n_query < GQA_QUERY_TILE {
            1
        } else if self.uses_tensor_cores(n_query) {
            MMA_QUERY_TILE
        } else if self.gqa_shared_is_available() {
            GQA_QUERY_TILE
        } else {
            QUERY_TILE
        }
    }

    /// Whether [`Self::forward`] partitions the key axis across blocks rather
    /// than replicating it.
    ///
    /// The prefill kernels give every block the whole visible window, so their
    /// traffic is `blocks * window`. Flash decoding does the opposite: the
    /// blocks split the key range between them and each reads its slice once,
    /// so the traffic is `kv_heads * window` however many blocks there are.
    /// Exposed because a benchmark that applies the prefill model to the decode
    /// path reports a bandwidth many times the card's.
    pub fn splits_the_key_axis(&self, n_query: usize) -> bool {
        n_query == 1 && self.decode_split_is_available()
    }

    /// Blocks [`Self::forward`] would launch at this query count.
    ///
    /// Each block streams the whole visible key window for itself, so this is
    /// the multiplier on the launch's DRAM traffic over the one pass per KV
    /// head the problem actually needs. Exposed so `bench_attention` can report
    /// that redundancy from the dispatch rule rather than from a copy of it
    /// that would quietly go stale the next time the block shape moves.
    pub fn blocks_per_launch(&self, n_query: usize) -> usize {
        if n_query == 1 && self.decode_split_is_available() {
            DECODE_SPLITS * self.kv_heads
        } else if n_query < GQA_QUERY_TILE {
            n_query * self.q_heads
        } else if self.uses_tensor_cores(n_query) {
            let hpb = self.mma_heads_per_block().expect("uses_tensor_cores");
            n_query.div_ceil(MMA_QUERY_TILE) * (self.q_heads / hpb)
        } else if self.gqa_shared_is_available() {
            n_query.div_ceil(GQA_QUERY_TILE) * self.kv_heads
        } else {
            n_query.div_ceil(QUERY_TILE) * self.q_heads
        }
    }

    /// Whether the warp-per-split decode kernel can service this geometry.
    ///
    /// A lane holds `head_dim / 32` dimensions and they must be a whole number
    /// of packed pairs, and one warp carries every query head of its KV head,
    /// which bounds the register arrays at `DEC_MAXG`.
    pub(super) fn decode_warp_is_available(&self) -> bool {
        self.gqa_ratio() >= 2
            && self.gqa_ratio() <= DECODE_MAX_GQA
            && self.head_dim.is_multiple_of(64)
            && self.head_dim / 32 <= ATTN_MAXD
    }

    /// Whether flash decoding can service this geometry.
    ///
    /// Same three conditions as the GQA-shared kernel — it is the same block
    /// shape with one query row instead of four.
    pub fn decode_split_is_available(&self) -> bool {
        self.gqa_ratio() >= 2
            && self.gqa_ratio() * 32 <= 1024
            && self.shared_bytes_decode() <= 48 * 1024
    }

    /// Whether the GQA-shared kernel can service this geometry at all.
    ///
    /// Three things have to hold, and none of them do for every model: there
    /// must be sharing to exploit, one warp per query head has to fit in a
    /// block, and the staged tiles have to fit in the 48 KiB a block gets
    /// without opting in. When any fails the launch falls back to
    /// `attn_flash_causal`, which needs none of them.
    pub(super) fn gqa_shared_is_available(&self) -> bool {
        self.gqa_ratio() >= 2
            && self.gqa_ratio() * 32 <= 1024
            && self.shared_bytes_gqa() <= 48 * 1024
    }

    /// Dynamic shared memory the one-row kernel requests: `q_sh` plus the two
    /// tile-wide scratch arrays. It stages the query rather than holding it in
    /// registers, so its budget is the pre-tiling one and not a `QUERY_TILE`
    /// of 1 in the formula above.
    pub(super) fn shared_bytes_t1(&self) -> usize {
        (self.head_dim + 2 * self.keys_per_tile()) * size_of::<f32>()
    }

    /// The `1/sqrt(head_dim)` score scale.
    pub fn scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    pub(super) fn expect_len(
        what: &'static str,
        buf_len: usize,
        expected: usize,
    ) -> Result<(), AttentionError> {
        if buf_len != expected {
            return Err(AttentionError::BufferShape {
                what,
                expected,
                actual: buf_len,
            });
        }
        Ok(())
    }

    /// Like [`Self::expect_len`], for the buffers a cache is allowed to
    /// over-allocate. Too small is still fatal — that is the read-past-the-end
    /// case — but too large is the ordinary steady state of a KV cache.
    pub(super) fn expect_at_least(
        what: &'static str,
        buf_len: usize,
        needed: usize,
    ) -> Result<(), AttentionError> {
        if buf_len < needed {
            return Err(AttentionError::BufferShape {
                what,
                expected: needed,
                actual: buf_len,
            });
        }
        Ok(())
    }
}
