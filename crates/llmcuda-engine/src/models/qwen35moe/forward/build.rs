//! Building a pass over loaded weights, and reshaping one to another width.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::AttentionError;
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::lm_head::{ARGMAX_BLOCKS, HeadFormat, LmHeadGeometry, LmHeadKernels};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::K2Config;
use llmcuda_model::config::{LayerKind, ModelConfig};
use llmcuda_model::weights::{Directory, Role};
use smallvec::SmallVec;

use super::alias::{
    BLOCK_Q6_K_BYTES, BLOCK_Q8_0_BYTES, QK_K, QK8_0, alias_gdn_layer, alias_projection,
    attention_bytes, repack_gdn_layer,
};
use super::error::ForwardError;
use super::model::Forward;
use super::placement::ForwardReport;
use crate::models::qwen35moe::block::attention::AttnScratch;
use crate::models::qwen35moe::block::ffn::{FfnBlock, FfnLayerWeights};
use crate::models::qwen35moe::block::gdn::{GdnBlock, GdnGeometry, GdnLayerInt8};
use crate::models::qwen35moe::block::mixer::{
    MixerBlock as GatedAttentionBlock, MixerKernelSet as AttentionKernelSet,
    MixerLayerWeights as AttentionLayerWeights,
};
use crate::models::qwen35moe::weights::DeviceWeights;

/// Grouped-GEMM tile width the MoE dispatch tables pad to, for a pass of
/// `tokens` positions.
///
/// `llmcuda_cuda::kernels::moe::MoeKernels` compiles two widths of
/// `moe_expert_ffn_mma`/`moe_expert_down_mma` -- `MMA_M_NARROW` (32) at
/// three blocks/SM, `MMA_M` (64) at two -- and picks between them by
/// `block_size` at construction. A wider dispatch tile means more routed
/// tokens share one staged weight tile before it is re-fetched, which is
/// where these kernels' traffic actually goes, but it costs occupancy to
/// fit the wider tile in shared memory. `bench_moe_mma` measured where
/// that trade crosses over, two interleaved rounds each: at 896 tokens the
/// narrow tile is ~22% faster, at 1,024 and 1,152 the two are within noise
/// of each other (narrow a hair ahead on both), and only at 1,280 does the
/// wide tile pull clearly ahead (~6%). 1,152 is the boundary this returns
/// -- the top of the measured wash rather than the middle of it, so a
/// token count landing in the noisy band never picks the tile that
/// measured behind.
pub fn moe_block_size(tokens: usize) -> usize {
    if tokens <= 1152 { 32 } else { 64 }
}

/// The GGUF keys that are not in [`ModelConfig`] and must not be guessed.
pub(crate) const RMS_EPS_SUFFIX: &str = "attention.layer_norm_rms_epsilon";

pub(crate) const ROPE_FREQ_BASE_SUFFIX: &str = "rope.freq_base";

impl Forward {
    /// Build the whole stack for exactly `tokens` positions.
    ///
    /// `weights` must have been loaded with [`arena_holds_model_entry`](super::placement::arena_holds_model_entry) (or
    /// the role-only [`arena_holds`](super::placement::arena_holds)) as the filter, and `directory` must be
    /// the one it was loaded from, resolved against `file`. The token count
    /// is fixed here rather than per call because every kernel in the chain
    /// validates its buffer lengths against the declared geometry exactly.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        directory: &Directory<'_>,
        weights: &DeviceWeights,
        config: ModelConfig,
        tokens: usize,
    ) -> Result<Self, ForwardError> {
        Self::build(
            ctx, stream, file, directory, weights, config, tokens, None, None, None,
        )
    }

    /// Build a second pass over the **same resident weights**, for a different
    /// token count.
    ///
    /// This is what makes decode possible at all. Every kernel in the chain
    /// validates its buffer lengths against the declared geometry exactly, so
    /// a pass is built for one token count and cannot serve another — but the
    /// 28.3 GiB of MoE weights cannot be uploaded twice on a 48 GiB card, and
    /// re-uploading them per shape would cost more than the generation.
    ///
    /// So the shapes are separate and the weights are not. The returned pass
    /// shares this one's MoE weights by reference count and re-derives every
    /// other weight as a fresh alias into the same arena; only the scratch and
    /// the ten attention blocks' copies are genuinely new, which at `tokens =
    /// 1` is a few hundred MiB rather than thirty gigabytes.
    ///
    /// The two passes are still separate objects with separate buffers, so
    /// they must be driven over one [`SequenceState`](super::super::state::SequenceState) to be one sequence.
    ///
    /// [`ForwardReport::moe_bytes`] on the result is zero: the weights are
    /// real but they are not this pass's, and counting them twice would make
    /// the sum of two reports claim more VRAM than the card has.
    pub fn reshape(
        &self,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        directory: &Directory<'_>,
        weights: &DeviceWeights,
        tokens: usize,
    ) -> Result<Self, ForwardError> {
        Self::build(
            ctx,
            stream,
            file,
            directory,
            weights,
            self.config.clone(),
            tokens,
            Some(Arc::clone(&self.moe_weights)),
            Some(Arc::clone(&self.gdn_int8)),
            Some(Arc::clone(&self.attention_weights)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        directory: &Directory<'_>,
        weights: &DeviceWeights,
        config: ModelConfig,
        tokens: usize,
        shared_moe: Option<Arc<Vec<FfnLayerWeights>>>,
        gdn_int8: Option<Arc<Vec<Option<GdnLayerInt8>>>>,
        shared_attention: Option<Arc<Vec<Arc<AttentionLayerWeights>>>>,
    ) -> Result<Self, ForwardError> {
        // Only K2's attention kernels read a q8_0 cache. Every other
        // architecture's kernels would read its rows as binary16, so the
        // combination is refused here rather than at the first launch.
        if config.kv_cache.is_quantized() && !config.has::<K2Config>() {
            return Err(ForwardError::Mixer(AttentionError::UnsupportedKvFormat {
                kv: crate::models::qwen35moe::block::attention::kv_formats(&config),
                what: "a q8_0 KV cache is implemented for k2-horizon only",
            }));
        }
        let hidden = config.hidden_size as usize;
        let owns_attention_weights = shared_attention.is_none();
        let vocab = config.vocab_size as usize;
        let (free_before, _) = llmcuda_cuda::arena::memory_info(ctx)?;

        // Scoped to the file's own architecture. `qwen35moe.rope.freq_base`
        // does not exist in a `qwen35` file and vice versa, and reading the
        // wrong one is not an error, it is an absent key — which is why this
        // is derived rather than spelled.
        let rms_eps_key = config.hparam_key(RMS_EPS_SUFFIX);
        let rope_key = config.hparam_key(ROPE_FREQ_BASE_SUFFIX);
        let rms_eps = file
            .get_f32(&rms_eps_key)
            .ok_or_else(|| ForwardError::MissingMetadata {
                key: rms_eps_key.clone(),
            })?;
        let rope_theta = file
            .get_f32(&rope_key)
            .ok_or(ForwardError::MissingMetadata { key: rope_key })?;

        let rust = llmcuda_cuda::kernels::load_rust_kernels(ctx)?;
        let embed_q8_0 = Cuda::kernel(&rust, "embed_q8_0")?;
        let embed_quant = Cuda::kernel(&rust, "fwd_embed_quant")?;

        let layer_ops = LayerOpsKernels::new(ctx)?;

        // --- the three global tensors, by alias ---------------------------
        //
        // Both tables are checked against `vocab * hidden` here rather than
        // trusted, because the embedding gather below indexes by a token id
        // and has no other bound to check against: a short table would read
        // past its own end for a high-numbered token.
        //
        // Their *sizes* differ by format, though, and only by format: both
        // files store the embedding Q8_0, while `output.weight` is Q8_0 in
        // `qwen35moe` and bf16 in `qwen35`, and a uniform community quant
        // stores both Q6_K. Checking either against the Q8_0 figure would
        // reject a file for holding exactly the bytes it should.
        let (w_token_embd, embd_format) =
            alias_projection(weights, stream, Role::TokenEmbedding, None)?;
        let (w_lm_head, lm_head_format) = alias_projection(weights, stream, Role::LmHead, None)?;
        let q8_0_table_bytes = vocab * hidden / QK8_0 * BLOCK_Q8_0_BYTES;
        // Both tables are sized by their own format. They need not agree:
        // the head is untied from the embedding, and a mixed file can quantize
        // them differently.
        let table_bytes = |format: HeadFormat| match format {
            HeadFormat::Q8_0 => q8_0_table_bytes,
            HeadFormat::Bf16 => vocab * hidden * 2,
            HeadFormat::Q6K => vocab * hidden / QK_K * BLOCK_Q6_K_BYTES,
            HeadFormat::F16 => vocab * hidden * 2,
            HeadFormat::Q4_0 => vocab * hidden / 32 * 18,
            HeadFormat::Q4K => vocab * hidden / QK_K * 144,
            HeadFormat::Q5K => vocab * hidden / QK_K * 176,
        };
        // `fwd_embed_quant`'s format codes, as its Rust source matches on
        // them. bf16 is the one format with no gather body: no file seen
        // so far stores the *embedding* that way, and an untested path is
        // worse than a refusal that names the format.
        let (embed_fn, embed_code) = match embd_format {
            HeadFormat::Q8_0 => (embed_q8_0, -1i32),
            HeadFormat::Q6K => (embed_quant, 0),
            HeadFormat::Q4_0 => (embed_quant, 1),
            HeadFormat::Q4K => (embed_quant, 2),
            HeadFormat::Q5K => (embed_quant, 3),
            HeadFormat::F16 => (embed_quant, 4),
            HeadFormat::Bf16 => {
                return Err(ForwardError::WrongQuant {
                    role: Role::TokenEmbedding,
                    layer: None,
                    found: GgmlType::Bf16,
                    expected: GgmlType::Q8_0,
                });
            }
        };
        for (role, len, expected) in [
            (
                Role::TokenEmbedding,
                w_token_embd.len(),
                table_bytes(embd_format),
            ),
            (Role::LmHead, w_lm_head.len(), table_bytes(lm_head_format)),
        ] {
            if len != expected {
                return Err(ForwardError::WrongTableSize {
                    role,
                    expected,
                    got: len,
                });
            }
        }
        let w_output_norm = ManuallyDrop::new(
            // SAFETY: sealed in a `ManuallyDrop` that lives in `self` and is
            // never taken out, and `self` cannot outlive `weights` because the
            // caller holds both for the pass's lifetime.
            unsafe {
                weights
                    .f32_of(stream, Role::OutputNorm, None)
                    .ok_or(ForwardError::MissingWeight {
                        role: Role::OutputNorm,
                        layer: None,
                    })?
                    .into_aliasing_slice()
            },
        );

        // --- the 30 Gated DeltaNet layers, by alias -----------------------
        let gdn_geometry = GdnGeometry::from_config(&config, tokens, rms_eps);
        let mut gdn = GdnBlock::new(ctx, gdn_geometry)?;
        // The dense models' prefill projections run on the fp16 tensor cores;
        // see `crate::models::qwen35moe::block::half` for why the MoE target does not, yet.
        let half_gemm =
            crate::models::qwen35moe::block::half::enabled_for(config.dense_ffn().is_some());
        if half_gemm {
            gdn.enable_half_gemm(ctx)?;
        }
        let mut gdn_weights = Vec::new();
        let mut gdn_layers = Vec::new();
        for layer in 0..config.num_layers {
            if config.layer_kind(layer) != LayerKind::GatedDeltaNet {
                continue;
            }
            gdn_weights.push(ManuallyDrop::new(alias_gdn_layer(
                weights, directory, stream, layer,
            )?));
            gdn_layers.push(layer);
        }

        // The repack serves three paths: the tensor cores above the
        // threshold, a one-token GEMV that wants the split layout for its
        // *alignment* rather than its arithmetic — Q8_0's 34-byte block stride
        // makes an in-place read straddle a sector boundary fifteen times in
        // sixteen — and the same GEMV tiled over `1 < tokens < MMA_SPLIT_
        // TOKENS` so batch decode and single-stream share a reduction order.
        // See `gdn_proj_split_gemv` / `gdn_proj_split_t*`.
        //
        // Shared through `reshape` like the MoE weights, and for the same
        // reason: a prefill pass and the decode pass driven over the same
        // sequence would otherwise hold two copies of 1.13 GiB.
        // **Sharing is conditional on the donor having built it.** A pass that
        // wants none of the three paths builds an empty vector, and `reshape`
        // hands that empty vector to the shape it spawns. Every width has
        // a consumer, so every width builds it.
        //
        // A Q8_0 projection is repacked from a transient upload of the file's
        // bytes rather than from the arena, which does not carry it
        // (`arena_holds_entry`): the repack is the only resident form, and
        // the upload is dropped as soon as the kernel has read it. Where the
        // arena *does* carry it — a load filtered by `arena_holds` — the
        // repack reads the alias and nothing is uploaded.
        let gdn_int8 = match gdn_int8 {
            Some(shared) if !shared.is_empty() => shared,
            _ => {
                let mut built = Vec::with_capacity(gdn_weights.len());
                for (w, &layer) in gdn_weights.iter().zip(&gdn_layers) {
                    built.push(repack_gdn_layer(&gdn, stream, file, directory, w, layer)?);
                }
                Arc::new(built)
            }
        };

        // --- the 10 Gated Attention layers, shared across shapes ----------
        let attn_kernels = Arc::new(AttentionKernelSet::new(ctx, &config, tokens)?);
        let k2_ops = attn_kernels.k2_ops();
        let mut attention = Vec::new();
        let mut shared_index = 0;
        for layer in 0..config.num_layers {
            if config.layer_kind(layer) != LayerKind::GatedAttention {
                continue;
            }
            let block = match &shared_attention {
                Some(shared) => {
                    let layer_weights = shared
                        .get(shared_index)
                        .expect("reshape attention weights match the model config");
                    GatedAttentionBlock::from_shared(
                        Arc::clone(&attn_kernels),
                        stream,
                        Arc::clone(layer_weights),
                        &config,
                        layer,
                        tokens,
                        rms_eps,
                        rope_theta,
                    )?
                }
                None => GatedAttentionBlock::new(
                    Arc::clone(&attn_kernels),
                    stream,
                    weights,
                    file,
                    directory,
                    &config,
                    layer,
                    tokens,
                    rms_eps,
                    rope_theta,
                )?,
            };
            attention.push(block);
            shared_index += 1;
        }
        debug_assert!(
            shared_attention
                .as_ref()
                .is_none_or(|shared| shared_index == shared.len())
        );
        let attention_weights = shared_attention.unwrap_or_else(|| {
            Arc::new(
                attention
                    .iter()
                    .map(GatedAttentionBlock::shared_weights)
                    .collect(),
            )
        });

        // One scratch for all ten of them: they run in sequence and nothing
        // crosses a layer boundary. Ten private copies cost 1.68 MB of VRAM
        // per token of context against this one's 0.17 MB.
        let mut attn_scratch = AttnScratch::new(stream, &config, tokens)?;
        if half_gemm {
            attn_scratch.enable_half_gemm(ctx, &config)?;
        }

        // --- the feed-forward block, on every block -------------------------
        let moe_geometry = FfnBlock::geometry_for(&config, moe_block_size(tokens), tokens).ok_or(
            ForwardError::UnsupportedArchitecture {
                architecture: config.architecture,
            },
        )?;
        let moe = FfnBlock::new(ctx, stream, &config, moe_geometry, rms_eps)?;
        let (moe_weights, mut moe_bytes) = match shared_moe {
            // Already on the card, uploaded by the pass this one was reshaped
            // from. Reported as zero bytes because they are not this pass's to
            // account for — see `reshape`.
            Some(shared) => (shared, 0u64),
            None => {
                let mut uploaded = Vec::with_capacity(config.num_layers as usize);
                let mut bytes = 0u64;
                for layer in 0..config.num_layers {
                    let w = FfnLayerWeights::upload(
                        stream,
                        file,
                        directory,
                        layer,
                        &config,
                        &moe_geometry,
                    )?;
                    bytes += w.bytes() as u64;
                    uploaded.push(w);
                }
                (Arc::new(uploaded), bytes)
            }
        };

        if owns_attention_weights {
            moe_bytes += attention
                .iter()
                .map(|b| b.owned_k2_bytes() as u64)
                .sum::<u64>();
        }
        let lm_head = LmHeadKernels::new(
            ctx,
            LmHeadGeometry {
                hidden,
                vocab,
                // One position: llama.cpp applies `get_rows(cur, inp_out_ids)`
                // before the head and a plain prefill asks for the last token
                // only, which is what `result_output` is.
                max_tokens: 1,
            },
        )?;

        let attention_duplicate_bytes = if owns_attention_weights {
            attention_bytes(weights, &config)
        } else {
            0
        };
        Cuda::synchronize(stream)?;
        let (free_after, _) = llmcuda_cuda::arena::memory_info(ctx)?;

        Ok(Self {
            config,
            tokens,
            active: tokens,
            hidden,
            vocab,
            rms_eps,
            embed_fn,
            embed_code,
            layer_ops,
            k2_ops,
            gdn,
            attention,
            attention_weights,
            attn_scratch,
            moe,
            lm_head,
            w_token_embd,
            w_output_norm,
            w_lm_head,
            lm_head_format,
            gdn_weights,
            gdn_int8,
            moe_weights,
            d_tokens: Cuda::alloc_zeros::<i32>(stream, tokens)?,
            hidden_state: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            mixer_out: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            ffn_out: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            final_norm: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            last_hidden: Cuda::alloc_zeros::<f32>(stream, hidden)?,
            logits: Cuda::alloc_zeros::<f32>(stream, vocab)?,
            argmax_values: Cuda::alloc_zeros::<f32>(stream, ARGMAX_BLOCKS)?,
            argmax_indices: Cuda::alloc_zeros::<i32>(stream, ARGMAX_BLOCKS)?,
            argmax_out: Cuda::alloc_zeros::<i32>(stream, 1)?,
            profile: None,
            batch_lm_head: None,
            batch_logits: None,
            batch_argmax_values: None,
            batch_argmax_indices: None,
            batch_argmax_out: None,
            batch_positions: None,
            batch_positions_host: Vec::new(),
            d_mrope: Cuda::alloc_zeros::<i32>(stream, 3 * tokens)?,
            mrope_active: false,
            image_stage: None,
            staged_rows: SmallVec::new(),
            stage_used: 0,
            batch_zero_tokens: Vec::new(),
            batch_attention: None,
            verify_scratch: None,
            report: ForwardReport {
                arena_bytes: weights.arena().capacity() as u64,
                moe_bytes,
                attention_duplicate_bytes,
                free_before,
                free_after,
            },
        })
    }
}
