//! [`AttentionKernels`] construction.

use super::*;

impl AttentionKernels {
    /// Compile for a specific head geometry.
    ///
    /// Fixed at construction rather than per launch, matching `GdnKernels`:
    /// the geometry is a property of the model, and validating it once leaves
    /// the launch path with only per-call shapes to reject.
    pub fn new(
        ctx: &Arc<CudaContext>,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self, AttentionError> {
        Self::with_kv_formats(ctx, q_heads, kv_heads, head_dim, KvFormats::F16)
    }

    /// [`Self::new`] for a cache whose halves may be q8_0.
    ///
    /// Binary16 on both halves compiles exactly [`ATTENTION_SRC`], so it
    /// shares the PTX cache entry with every other kernel set. A q8_0 half
    /// prepends `KV_KQ8`/`KV_VQ8`, which only K2's compensated kernels read:
    /// `attn_flash_causal_mma_k2s`, the head_dim-128 decode tensor-core and
    /// warp kernels and their batched forms. Every other path either keeps
    /// reading binary16 or is refused at launch, so q8_0 needs that geometry:
    /// head_dim 128 and four query heads per KV head.
    pub fn with_kv_formats(
        ctx: &Arc<CudaContext>,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        kv: KvFormats,
    ) -> Result<Self, AttentionError> {
        if head_dim == 0 || !head_dim.is_multiple_of(32) || head_dim > 32 * ATTN_MAXD {
            return Err(AttentionError::UnsupportedHeadDim { head_dim });
        }
        if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
            return Err(AttentionError::UnevenGqaGrouping { q_heads, kv_heads });
        }
        if kv.is_quantized() && (head_dim != 128 || q_heads != 4 * kv_heads) {
            return Err(AttentionError::UnsupportedKvFormat {
                kv,
                what: "a q8_0 cache needs head_dim 128 and four query heads per KV head",
            });
        }
        let attention_src = crate::dev::source("attention", ATTENTION_SRC);
        let source = if kv.is_quantized() {
            std::borrow::Cow::Owned(format!(
                "#define KV_KQ8 {}\n#define KV_VQ8 {}\n{attention_src}",
                u8::from(kv.k == KvFormat::Q8_0),
                u8::from(kv.v == KvFormat::Q8_0),
            ))
        } else {
            std::borrow::Cow::Borrowed(attention_src)
        };
        let ptx = Cuda::compile(ctx, &source, "attention").map_err(AttentionError::Compile)?;
        let module = Cuda::load(ctx, &ptx)?;
        let rust = super::super::load_rust_kernels(ctx)?;
        Ok(Self {
            split: Cuda::kernel(&rust, "attn_split_query_gate")?,
            rope: Cuda::kernel(&rust, "attn_rope_partial_neox")?,
            rope_imrope: Cuda::kernel(&rust, "attn_rope_partial_imrope")?,
            flash: crate::dev::kernel(&module, "attn_flash_causal")?,
            flash_gqa: crate::dev::kernel(&module, "attn_flash_causal_gqa")?,
            row_positions: Cuda::kernel(&rust, "attn_row_positions")?,
            flash_mma: {
                let f = crate::dev::kernel(&module, "attn_flash_causal_mma")?;
                // Ask for the >48 KiB carveout before the first launch. Turing
                // caps a block at 64 KiB and refuses the launch outright
                // without this, so it is done here rather than hopefully.
                Cuda::reserve_dynamic_shared_memory(&f, MMA_SHARED_CEILING as u32)?;
                f
            },
            flash_mma_h4: {
                let f = crate::dev::kernel(&module, "attn_flash_causal_mma_h4")?;
                Cuda::reserve_dynamic_shared_memory(&f, MMA_SHARED_CEILING as u32)?;
                f
            },
            mma_h4: std::env::var("LLMCUDA_ATTN_MMA_H4").as_deref() != Ok("0"),
            decode_mma_k2_batch_wpo2: crate::dev::kernel(
                &module,
                "attn_flash_decode_mma_k2_batch_wpo2",
            )?,
            decode_mma_k2_batch_wpo4: crate::dev::kernel(
                &module,
                "attn_flash_decode_mma_k2_batch_wpo4",
            )?,
            k2_mma_decode_splits: std::env::var("LLMCUDA_DEC_MMA_SPLITS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&s| (1..=DECODE_SPLITS).contains(&s))
                .unwrap_or(32),
            decode_mma_k2_128_wpo2: crate::dev::kernel(
                &module,
                "attn_flash_decode_mma_k2_128_wpo2",
            )?,
            decode_mma_k2_128_wpo4: crate::dev::kernel(
                &module,
                "attn_flash_decode_mma_k2_128_wpo4",
            )?,
            decode_mma_k2_wpo2: crate::dev::kernel(&module, "attn_flash_decode_mma_k2_wpo2")?,
            decode_mma_k2_wpo4: crate::dev::kernel(&module, "attn_flash_decode_mma_k2_wpo4")?,
            flash_mma_k2: crate::dev::kernel(&module, "attn_flash_causal_mma_k2")?,
            flash_mma_k2s: crate::dev::kernel(&module, "attn_flash_causal_mma_k2s")?,
            decode_split: crate::dev::kernel(&module, "attn_flash_decode_split")?,
            decode_warp: crate::dev::kernel(&module, "attn_flash_decode_warp")?,
            decode_warp_k2_128: crate::dev::kernel(&module, "attn_flash_decode_warp_k2_128")?,
            decode_warp_k2_128_batch: crate::dev::kernel(
                &module,
                "attn_flash_decode_warp_k2_128_batch",
            )?,
            decode_warp_k2_batch: crate::dev::kernel(&module, "attn_flash_decode_warp_k2_batch")?,
            decode_combine_k2_batch: Cuda::kernel(&rust, "attn_flash_decode_combine_k2_batch")?,
            decode_mma_wpo4: {
                let f = crate::dev::kernel(&module, "attn_flash_decode_mma_wpo4")?;
                Cuda::reserve_dynamic_shared_memory(&f, MMA_SHARED_CEILING as u32)?;
                f
            },
            decode_mma_wpo2: {
                let f = crate::dev::kernel(&module, "attn_flash_decode_mma_wpo2")?;
                // WPO=2 fits under the default 48 KiB carveout, but opting in
                // anyway costs nothing and is what buys the third resident
                // block per SM the occupancy experiment is measuring --
                // without it the driver would cap the block scheduler at the
                // default ceiling's math, not the opted-in one.
                Cuda::reserve_dynamic_shared_memory(&f, MMA_SHARED_CEILING as u32)?;
                f
            },
            decode_combine: Cuda::kernel(&rust, "attn_flash_decode_combine")?,
            flash_t1: crate::dev::kernel(&module, "attn_flash_causal_t1")?,
            append: Cuda::kernel(&rust, "attn_kv_append")?,
            append_kv8: Cuda::kernel(&rust, "attn_kv_append_kv8")?,
            rope_append_batch: Cuda::kernel(&rust, "attn_decode_rope_append_batch")?,
            kv,
            q_heads,
            kv_heads,
            head_dim,
            decode_mma: std::sync::atomic::AtomicU8::new(0),
            k2_single_tile: std::sync::atomic::AtomicBool::new(false),
            decode_mma_blocks: std::sync::atomic::AtomicUsize::new(0),
            mma_decode_splits: std::env::var("LLMCUDA_DEC_MMA_SPLITS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&s| (1..=DECODE_SPLITS).contains(&s))
                .unwrap_or(MMA_DECODE_SPLITS),
            mma_decode_blocks: std::env::var("LLMCUDA_DEC_MMA_BLOCKS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&b| b >= 1)
                .unwrap_or(0),
        })
    }

    /// Dynamic shared memory `attn_flash_decode_mma_wpo{4,2}` requests: the
    /// aliased K/V tile at `8 * wpo` keys, plus the 8-real-row score, maximum,
    /// normalizer and correction scratch. Q K^T has stopped reading K before
    /// P V stages V into the same arena.
    pub(super) const fn dmma_shared_bytes(head_dim: usize, wpo: usize) -> usize {
        let qstride = head_dim / 2 + 4;
        let vstride = 4 + 8 * ((4 * wpo + 3) / 8);
        let kt = 8 * wpo;
        let k_words = kt * qstride;
        let v_words = head_dim * vstride;
        let words = if k_words > v_words { k_words } else { v_words };
        let floats = 8 * kt + 24; // s_sh + m_sh/l_sh/corr_sh, 8 rows each
        (words + floats) * size_of::<u32>()
    }
}
