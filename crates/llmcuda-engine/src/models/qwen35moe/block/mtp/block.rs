//! The block: its weights and scratch.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::{Backend, EventKind};
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::lm_head::{ARGMAX_BLOCKS, HeadFormat, LmHeadGeometry, LmHeadKernels};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::config::ModelConfig;
use llmcuda_model::weights::{Directory, Role};

use super::error::MtpBlockError;
use crate::models::qwen35moe::block::attention::{
    AttentionKernelSet, AttnScratch, GatedAttentionBlock,
};
use crate::models::qwen35moe::block::ffn::{FfnBlock, FfnLayerWeights};
use crate::models::qwen35moe::weights::DeviceWeights;

/// Block 40, wired up as a self-contained one-layer forward pass.
///
/// Owns its own copy of block 40's attention weights (cheap — about 20 MiB,
/// the same duplication [`GatedAttentionBlock`] already accepts for the other
/// ten layers) and, unless [`Self::reshape`] shares them, its own upload of
/// block 40's MoE weights (~0.75 GiB, the expensive part).
pub struct MtpBlock {
    pub(super) hidden: usize,
    pub(super) tokens: usize,
    pub(super) rms_eps: f32,

    pub(super) embed_fn: CudaFunction,
    /// `fwd_embed_quant`'s format code, or `-1` for the Q8_0 entry point.
    pub(super) embed_code: i32,
    pub(super) concat_fn: CudaFunction,
    pub(super) layer_ops: LayerOpsKernels,
    pub(super) attn: GatedAttentionBlock,
    pub(super) attn_scratch: AttnScratch,
    /// A fork marker [`Self::forward_batch_decode`] hands the attention
    /// block. Drafting batches are 1-3 tokens, so the per-sequence chains
    /// run serially on the main stream (no side lanes) — the event is
    /// required by the signature and never recorded.
    pub(super) batch_fork: CudaEvent,
    pub(super) moe: FfnBlock,
    pub(super) moe_weights: Arc<FfnLayerWeights>,
    pub(super) eh_proj: LmHeadKernels,

    /// `None` for the wide catch-up geometry: nothing samples during
    /// catch-up, so building a `max_tokens`-wide LM head and logits buffer
    /// for it would allocate gigabytes that are never read.
    pub(super) lm_head: Option<LmHeadKernels>,

    pub(super) w_token_embd: ManuallyDrop<CudaSlice<u8>>,
    pub(super) w_lm_head: ManuallyDrop<CudaSlice<u8>>,
    pub(super) w_eh_proj: ManuallyDrop<CudaSlice<u8>>,
    /// How the file stored the two projections this block reads through the
    /// LM-head GEMV. Both are Q8_0 on `qwen35moe` and bf16 on `qwen35`.
    pub(super) eh_proj_format: HeadFormat,
    pub(super) lm_head_format: HeadFormat,
    pub(super) w_enorm: ManuallyDrop<CudaSlice<f32>>,
    pub(super) w_hnorm: ManuallyDrop<CudaSlice<f32>>,
    pub(super) w_shared_head_norm: ManuallyDrop<CudaSlice<f32>>,

    pub(super) d_tokens: CudaSlice<i32>,
    pub(super) tok_embd: CudaSlice<f32>,
    pub(super) e_norm: CudaSlice<f32>,
    pub(super) h_norm: CudaSlice<f32>,
    pub(super) concat: CudaSlice<f32>,
    pub(super) eh_out: CudaSlice<f32>,
    pub(super) attn_out: CudaSlice<f32>,
    pub(super) ffn_out: CudaSlice<f32>,
    pub(super) post_ffn: CudaSlice<f32>,
    /// `h_nextn`: `shared_head_norm(post_ffn)`, `[tokens][hidden]`. What the
    /// caller feeds back in as the next step's `h` — see the module docs.
    pub(super) h_nextn: CudaSlice<f32>,

    pub(super) logits: Option<CudaSlice<f32>>,
    pub(super) argmax_values: Option<CudaSlice<f32>>,
    pub(super) argmax_indices: Option<CudaSlice<i32>>,
    pub(super) argmax_out: Option<CudaSlice<i32>>,
    argmax_probs: Option<CudaSlice<f32>>,
}

impl MtpBlock {
    /// Build the draft head for exactly `tokens` positions, uploading block
    /// 40's MoE weights fresh.
    ///
    /// `needs_lm_head` should be `false` for a catch-up pass over a whole
    /// prompt (nothing samples during catch-up) and `true` for a one-token
    /// draft step.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        directory: &Directory<'_>,
        weights: &DeviceWeights,
        config: &ModelConfig,
        tokens: usize,
        rms_eps: f32,
        rope_theta: f32,
        needs_lm_head: bool,
    ) -> Result<Self, MtpBlockError> {
        let mtp_layer = config.num_layers;
        let moe_geometry = FfnBlock::geometry_for(
            config,
            crate::models::qwen35moe::forward::moe_block_size(tokens),
            tokens,
        )
        .ok_or(MtpBlockError::UnsupportedArchitecture {
            architecture: config.architecture,
        })?;
        let moe_weights = Arc::new(FfnLayerWeights::upload(
            stream,
            file,
            directory,
            mtp_layer,
            config,
            &moe_geometry,
        )?);
        Self::build(
            ctx,
            stream,
            file,
            directory,
            weights,
            config,
            tokens,
            rms_eps,
            rope_theta,
            needs_lm_head,
            moe_weights,
        )
    }

    /// Build a second geometry over the **same** uploaded MoE weights — the
    /// draft-step-shaped pass over a prompt that has already paid for
    /// catch-up's upload. See the module docs.
    #[allow(clippy::too_many_arguments)]
    pub fn reshape(
        &self,
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        directory: &Directory<'_>,
        weights: &DeviceWeights,
        config: &ModelConfig,
        tokens: usize,
        rms_eps: f32,
        rope_theta: f32,
        needs_lm_head: bool,
    ) -> Result<Self, MtpBlockError> {
        Self::build(
            ctx,
            stream,
            file,
            directory,
            weights,
            config,
            tokens,
            rms_eps,
            rope_theta,
            needs_lm_head,
            Arc::clone(&self.moe_weights),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        file: &GgufFile,
        directory: &Directory<'_>,
        weights: &DeviceWeights,
        config: &ModelConfig,
        tokens: usize,
        rms_eps: f32,
        rope_theta: f32,
        needs_lm_head: bool,
        moe_weights: Arc<FfnLayerWeights>,
    ) -> Result<Self, MtpBlockError> {
        let hidden = config.hidden_size as usize;
        let vocab = config.vocab_size as usize;
        let mtp_layer = config.num_layers;

        let rust = llmcuda_cuda::kernels::load_rust_kernels(ctx)?;
        let concat_fn = Cuda::kernel(&rust, "mtp_concat_eh")?;
        let layer_ops = LayerOpsKernels::new(ctx)?;

        let batch_fork = Cuda::new_event(ctx, EventKind::Marker)?;
        let attn_kernels = Arc::new(AttentionKernelSet::new(ctx, config, tokens)?);
        let attn = GatedAttentionBlock::new(
            attn_kernels,
            stream,
            weights,
            file,
            directory,
            config,
            mtp_layer,
            tokens,
            rms_eps,
            rope_theta,
        )?;
        let attn_scratch = AttnScratch::new(stream, config, tokens)?;

        let moe_geometry = FfnBlock::geometry_for(
            config,
            crate::models::qwen35moe::forward::moe_block_size(tokens),
            tokens,
        )
        .ok_or(MtpBlockError::UnsupportedArchitecture {
            architecture: config.architecture,
        })?;
        let moe = FfnBlock::new(ctx, stream, config, moe_geometry, rms_eps)?;

        let (w_token_embd, embd_format) =
            alias_projection(weights, stream, Role::TokenEmbedding, None)?;
        // The gather for the table's own format, as `Forward` chooses it:
        // Q8_0 has its own entry point, the rest go through
        // `fwd_embed_quant` with its format code, and bf16 has no gather.
        let (embed_fn, embed_code) = match embd_format {
            HeadFormat::Q8_0 => (Cuda::kernel(&rust, "embed_q8_0")?, -1i32),
            HeadFormat::Q6K => (Cuda::kernel(&rust, "fwd_embed_quant")?, 0),
            HeadFormat::F16 => (Cuda::kernel(&rust, "fwd_embed_quant")?, 4),
            // `alias_projection` yields nothing else.
            _ => {
                return Err(MtpBlockError::WrongQuant {
                    role: Role::TokenEmbedding,
                    layer: None,
                    found: GgmlType::Bf16,
                });
            }
        };
        let (w_lm_head, lm_head_format) = alias_projection(weights, stream, Role::LmHead, None)?;
        let (w_eh_proj, eh_proj_format) =
            alias_projection(weights, stream, Role::MtpEhProj, Some(mtp_layer))?;
        let w_enorm = alias_f32(weights, stream, Role::MtpENorm, Some(mtp_layer))?;
        let w_hnorm = alias_f32(weights, stream, Role::MtpHNorm, Some(mtp_layer))?;
        let w_shared_head_norm =
            alias_f32(weights, stream, Role::MtpSharedHeadNorm, Some(mtp_layer))?;

        let eh_proj = LmHeadKernels::new(
            ctx,
            LmHeadGeometry {
                hidden: 2 * hidden,
                vocab: hidden,
                max_tokens: tokens,
            },
        )?;

        let (lm_head, logits, argmax_values, argmax_indices, argmax_out, argmax_probs) =
            if needs_lm_head {
                let lm_head = LmHeadKernels::new(
                    ctx,
                    LmHeadGeometry {
                        hidden,
                        vocab,
                        max_tokens: tokens,
                    },
                )?;
                (
                    Some(lm_head),
                    Some(Cuda::alloc_zeros::<f32>(stream, tokens * vocab)?),
                    Some(Cuda::alloc_zeros::<f32>(stream, tokens * ARGMAX_BLOCKS)?),
                    Some(Cuda::alloc_zeros::<i32>(stream, tokens * ARGMAX_BLOCKS)?),
                    Some(Cuda::alloc_zeros::<i32>(stream, tokens)?),
                    Some(Cuda::alloc_zeros::<f32>(stream, tokens)?),
                )
            } else {
                (None, None, None, None, None, None)
            };

        Ok(Self {
            hidden,
            tokens,
            rms_eps,
            embed_fn,
            embed_code,
            concat_fn,
            layer_ops,
            attn,
            attn_scratch,
            batch_fork,
            moe,
            moe_weights,
            eh_proj,
            lm_head,
            w_token_embd,
            w_lm_head,
            w_eh_proj,
            eh_proj_format,
            lm_head_format,
            w_enorm,
            w_hnorm,
            w_shared_head_norm,
            d_tokens: Cuda::alloc_zeros::<i32>(stream, tokens)?,
            tok_embd: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            e_norm: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            h_norm: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            concat: Cuda::alloc_zeros::<f32>(stream, tokens * 2 * hidden)?,
            eh_out: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            attn_out: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            ffn_out: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            post_ffn: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            h_nextn: Cuda::alloc_zeros::<f32>(stream, tokens * hidden)?,
            logits,
            argmax_values,
            argmax_indices,
            argmax_out,
            argmax_probs,
        })
    }

    /// Positions this pass was built for.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// `h_nextn` from the most recent [`Self::forward`]: `[tokens][hidden]`,
    /// what the caller feeds back in as the next call's `h`.
    pub fn h_nextn(&self) -> &CudaSlice<f32> {
        &self.h_nextn
    }

    /// Softmax probabilities of the most recent pass's per-row argmaxes —
    /// the confidence a greedy `p_min` gate compares against. One reduction
    /// per row plus a host read; call it only when a gate is configured.
    /// Requires an instance built with the LM head.
    pub fn last_argmax_probs(
        &mut self,
        stream: &Arc<CudaStream>,
    ) -> Result<Vec<f32>, MtpBlockError> {
        let lm_head = self.lm_head.as_ref().expect("built with lm_head");
        let logits = self.logits.as_ref().expect("built with lm_head");
        let probs = self.argmax_probs.as_ref().expect("built with lm_head");
        let vocab = lm_head.geometry().vocab;
        for i in 0..self.tokens {
            let row = unsafe {
                crate::device::cuda::viewslice::subslice(stream, logits, i * vocab, vocab)
            };
            let mut out = unsafe { crate::device::cuda::viewslice::subslice(stream, probs, i, 1) };
            lm_head.argmax_prob(stream, &row, vocab, &mut out)?;
        }
        let host = Cuda::download(stream, probs)?;
        Cuda::synchronize(stream)?;
        Ok(host)
    }
}

/// Alias one resident projection tensor, with the format the file stored it
/// in; a format the LM-head GEMV does not read is rejected.
fn alias_projection(
    weights: &DeviceWeights,
    stream: &Arc<CudaStream>,
    role: Role,
    layer: Option<u32>,
) -> Result<(ManuallyDrop<CudaSlice<u8>>, HeadFormat), MtpBlockError> {
    let placement = weights
        .find(role, layer)
        .ok_or(MtpBlockError::MissingWeight { role, layer })?;
    let format = match placement.ggml_type {
        GgmlType::Q8_0 => HeadFormat::Q8_0,
        GgmlType::Bf16 => HeadFormat::Bf16,
        GgmlType::Q6K => HeadFormat::Q6K,
        GgmlType::F16 => HeadFormat::F16,
        found => {
            return Err(MtpBlockError::WrongQuant { role, layer, found });
        }
    };
    let alias = weights
        .bytes_of(stream, role, layer)
        .ok_or(MtpBlockError::MissingWeight { role, layer })?;
    // SAFETY: the result is sealed in a `ManuallyDrop` that the caller stores
    // in `MtpBlock` and never takes out of, and `MtpBlock` is used only while
    // the `DeviceWeights` it was built from is alive.
    Ok((
        ManuallyDrop::new(unsafe { alias.into_aliasing_slice() }),
        format,
    ))
}

/// Alias one resident f32 tensor, rejecting any other stored format.
fn alias_f32(
    weights: &DeviceWeights,
    stream: &Arc<CudaStream>,
    role: Role,
    layer: Option<u32>,
) -> Result<ManuallyDrop<CudaSlice<f32>>, MtpBlockError> {
    let placement = weights
        .find(role, layer)
        .ok_or(MtpBlockError::MissingWeight { role, layer })?;
    if placement.ggml_type != GgmlType::F32 {
        return Err(MtpBlockError::WrongQuant {
            role,
            layer,
            found: placement.ggml_type,
        });
    }
    let alias = weights
        .f32_of(stream, role, layer)
        .ok_or(MtpBlockError::MissingWeight { role, layer })?;
    // SAFETY: as `alias_projection`.
    Ok(ManuallyDrop::new(unsafe { alias.into_aliasing_slice() }))
}
