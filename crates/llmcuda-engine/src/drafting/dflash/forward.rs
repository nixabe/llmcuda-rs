//! The drafter: its kernels, its scratch, and what it keeps of a sequence.

use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream};
use llmcuda_backend::Backend;
use llmcuda_cuda::Cuda;
use llmcuda_cuda::kernels::attention::{AttentionKernels, AttnDecodeScratch};
use llmcuda_cuda::kernels::layer_ops::LayerOpsKernels;
use llmcuda_cuda::kernels::lm_head::{ARGMAX_BLOCKS, LmHeadGeometry, LmHeadKernels};
use llmcuda_gguf::GgmlType;
use llmcuda_model::dflash::DFlashConfig;
use llmcuda_model::weights::Role;

use super::error::DFlashError;
use super::weights::DFlashWeights;
use crate::models::qwen35moe::block::attention::KvCache;
use crate::models::qwen35moe::weights::DeviceWeights;

/// One sequence's drafter-side KV caches: one [`KvCache`] per drafter
/// layer, at the drafter's own kv width. Positions mirror the target's —
/// slot `p` holds the projection of the target's features at position `p`
/// (or, transiently, a query block's own K/V, overwritten by the next
/// injection; see [`DFlashForward::draft`]).
pub struct DFlashDraftCache {
    pub(super) layers: Vec<KvCache>,
}

/// The drafter's execution state: kernels, projections, and step scratch.
/// One per device runtime, shared by every sequence (per-sequence state is
/// only the [`DFlashDraftCache`]).
pub struct DFlashForward {
    pub(super) config: DFlashConfig,
    pub(super) weights: DFlashWeights,
    pub(super) attn: AttentionKernels,
    pub(super) ops: LayerOpsKernels,
    pub(super) dec: AttnDecodeScratch,

    // One GEMM instance per (in, out) shape, each serving every layer's
    // tensor of that shape.
    pub(super) fc_proj: LmHeadKernels,
    pub(super) q_proj: LmHeadKernels,
    pub(super) kv_proj_ctx: LmHeadKernels,
    pub(super) kv_proj_q: LmHeadKernels,
    pub(super) o_proj: LmHeadKernels,
    pub(super) gu_proj: LmHeadKernels,
    pub(super) down_proj: LmHeadKernels,
    pub(super) lm_head: LmHeadKernels,

    /// The target's token embedding table and LM head, aliased from its
    /// resident weights — the drafter ships neither (see the schema docs).
    pub(super) w_token_embd: ManuallyDrop<CudaSlice<u8>>,
    pub(super) w_lm_head: ManuallyDrop<CudaSlice<u8>>,

    pub(super) embed_fn: CudaFunction,
    pub(super) tap_fn: CudaFunction,

    /// Concatenated target features, `[ctx_tokens][taps * hidden]` — filled
    /// tap by tap from the target pass's waypoints, consumed by
    /// [`Self::inject_context`].
    pub(super) aux: CudaSlice<f32>,

    pub(super) ctx_g: CudaSlice<f32>,
    pub(super) ctx_g_normed: CudaSlice<f32>,
    pub(super) ctx_k: CudaSlice<f32>,
    pub(super) ctx_k_normed: CudaSlice<f32>,
    pub(super) ctx_k_roped: CudaSlice<f32>,
    pub(super) ctx_v: CudaSlice<f32>,

    /// Query-pass capacity (the trained block size) and its buffers.
    pub(super) q_tokens: usize,
    pub(super) d_tokens: CudaSlice<i32>,
    pub(super) x: CudaSlice<f32>,
    pub(super) normed: CudaSlice<f32>,
    pub(super) q_buf: CudaSlice<f32>,
    pub(super) q_normed: CudaSlice<f32>,
    pub(super) q_roped: CudaSlice<f32>,
    pub(super) k_buf: CudaSlice<f32>,
    pub(super) k_normed: CudaSlice<f32>,
    pub(super) k_roped: CudaSlice<f32>,
    pub(super) v_buf: CudaSlice<f32>,
    pub(super) attn_out: CudaSlice<f32>,
    pub(super) proj_out: CudaSlice<f32>,
    pub(super) gate: CudaSlice<f32>,
    pub(super) up: CudaSlice<f32>,
    pub(super) act: CudaSlice<f32>,
    pub(super) logits: CudaSlice<f32>,
    pub(super) argmax_values: CudaSlice<f32>,
    pub(super) argmax_indices: CudaSlice<i32>,
    pub(super) argmax_out: CudaSlice<i32>,
    pub(super) argmax_probs: CudaSlice<f32>,

    /// Reused position/depth scalars: element 0 is the pass's base
    /// position; elements `1..=q_tokens` are per-row deepest-key scalars
    /// for the decode attention calls.
    pub(super) positions: CudaSlice<i32>,
    pub(super) pos_host: Vec<i32>,
}

impl DFlashForward {
    /// Build for one device. `ctx_tokens` bounds one injection call (the
    /// runtime passes its prefill chunk); the query capacity is the
    /// trained block size from the config.
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        target_weights: &DeviceWeights,
        weights: DFlashWeights,
        ctx_tokens: usize,
        aux_slack_rows: usize,
        vocab: usize,
    ) -> Result<Self, DFlashError> {
        let config = weights.config.clone();
        let hidden = config.hidden_size as usize;
        let q_dim = config.q_dim() as usize;
        let kv_dim = config.kv_dim() as usize;
        let ffn = config.ffn_size as usize;
        let q_tokens = config.block_size as usize;
        let fc_in = config.fc_input_dim() as usize;
        let heads = config.num_q_heads as usize;
        let kv_heads = config.num_kv_heads as usize;
        let head_dim = config.head_dim as usize;

        let attn = AttentionKernels::new(ctx, heads, kv_heads, head_dim)?;
        let ops = LayerOpsKernels::new(ctx)?;
        let dec = AttnDecodeScratch::new(stream, heads, head_dim)?;

        let geom = |input: usize, output: usize, max_tokens: usize| LmHeadGeometry {
            hidden: input,
            vocab: output,
            max_tokens,
        };
        let big = ctx_tokens.max(q_tokens);
        // `LmHeadKernels::forward` checks its buffers at the geometry's full
        // capacity, so every call below passes whole buffers — which is why
        // the K/V projection needs two geometries (context chunks and query
        // blocks read differently-sized inputs) and why `aux` carries
        // `aux_slack_rows` of slack: a verify-pass injection reads from a row
        // offset, and the capacity-length view from that offset must stay in
        // bounds.
        let fc_proj = LmHeadKernels::new(ctx, geom(fc_in, hidden, big))?;
        let q_proj = LmHeadKernels::new(ctx, geom(hidden, q_dim, q_tokens))?;
        let kv_proj_ctx = LmHeadKernels::new(ctx, geom(hidden, kv_dim, big))?;
        let kv_proj_q = LmHeadKernels::new(ctx, geom(hidden, kv_dim, q_tokens))?;
        let o_proj = LmHeadKernels::new(ctx, geom(q_dim, hidden, q_tokens))?;
        let gu_proj = LmHeadKernels::new(ctx, geom(hidden, ffn, q_tokens))?;
        let down_proj = LmHeadKernels::new(ctx, geom(ffn, hidden, q_tokens))?;
        let lm_head = LmHeadKernels::new(ctx, geom(hidden, vocab, q_tokens))?;

        let alias = |role: Role| -> Result<ManuallyDrop<CudaSlice<u8>>, DFlashError> {
            let placement = target_weights
                .find(role, None)
                .ok_or_else(|| DFlashError::TargetWeight(format!("{role} not resident")))?;
            if placement.ggml_type != GgmlType::Q8_0 {
                return Err(DFlashError::TargetWeight(format!(
                    "{role} is {:?}, not Q8_0",
                    placement.ggml_type
                )));
            }
            let alias = target_weights
                .bytes_of(stream, role, None)
                .ok_or_else(|| DFlashError::TargetWeight(format!("{role} not resident")))?;
            // SAFETY: sealed in a ManuallyDrop stored in Self and never taken
            // out; Self is used only while the target DeviceWeights lives —
            // the same contract block/mtp.rs's aliases rely on.
            Ok(ManuallyDrop::new(unsafe { alias.into_aliasing_slice() }))
        };
        let w_token_embd = alias(Role::TokenEmbedding)?;
        let w_lm_head = alias(Role::LmHead)?;

        let rust = llmcuda_cuda::kernels::load_rust_kernels(ctx)?;
        let embed_fn = Cuda::kernel(&rust, "embed_q8_0")?;
        let tap_fn = Cuda::kernel(&rust, "dflash_tap")?;
        let taps = config.target_layers.len();

        Ok(Self {
            attn,
            ops,
            dec,
            fc_proj,
            q_proj,
            kv_proj_ctx,
            kv_proj_q,
            o_proj,
            gu_proj,
            down_proj,
            lm_head,
            w_token_embd,
            w_lm_head,
            embed_fn,
            tap_fn,
            aux: Cuda::alloc_zeros::<f32>(stream, (big + aux_slack_rows) * taps * hidden)?,
            ctx_g: Cuda::alloc_zeros::<f32>(stream, big * hidden)?,
            ctx_g_normed: Cuda::alloc_zeros::<f32>(stream, big * hidden)?,
            ctx_k: Cuda::alloc_zeros::<f32>(stream, big * kv_dim)?,
            ctx_k_normed: Cuda::alloc_zeros::<f32>(stream, big * kv_dim)?,
            ctx_k_roped: Cuda::alloc_zeros::<f32>(stream, big * kv_dim)?,
            ctx_v: Cuda::alloc_zeros::<f32>(stream, big * kv_dim)?,
            q_tokens,
            d_tokens: Cuda::alloc_zeros::<i32>(stream, q_tokens)?,
            x: Cuda::alloc_zeros::<f32>(stream, q_tokens * hidden)?,
            normed: Cuda::alloc_zeros::<f32>(stream, q_tokens * hidden)?,
            q_buf: Cuda::alloc_zeros::<f32>(stream, q_tokens * q_dim)?,
            q_normed: Cuda::alloc_zeros::<f32>(stream, q_tokens * q_dim)?,
            q_roped: Cuda::alloc_zeros::<f32>(stream, q_tokens * q_dim)?,
            k_buf: Cuda::alloc_zeros::<f32>(stream, q_tokens * kv_dim)?,
            k_normed: Cuda::alloc_zeros::<f32>(stream, q_tokens * kv_dim)?,
            k_roped: Cuda::alloc_zeros::<f32>(stream, q_tokens * kv_dim)?,
            v_buf: Cuda::alloc_zeros::<f32>(stream, q_tokens * kv_dim)?,
            attn_out: Cuda::alloc_zeros::<f32>(stream, q_tokens * q_dim)?,
            proj_out: Cuda::alloc_zeros::<f32>(stream, q_tokens * hidden)?,
            gate: Cuda::alloc_zeros::<f32>(stream, q_tokens * ffn)?,
            up: Cuda::alloc_zeros::<f32>(stream, q_tokens * ffn)?,
            act: Cuda::alloc_zeros::<f32>(stream, q_tokens * ffn)?,
            logits: Cuda::alloc_zeros::<f32>(stream, q_tokens * vocab)?,
            argmax_values: Cuda::alloc_zeros::<f32>(stream, q_tokens * ARGMAX_BLOCKS)?,
            argmax_indices: Cuda::alloc_zeros::<i32>(stream, q_tokens * ARGMAX_BLOCKS)?,
            argmax_out: Cuda::alloc_zeros::<i32>(stream, q_tokens)?,
            argmax_probs: Cuda::alloc_zeros::<f32>(stream, q_tokens)?,
            positions: Cuda::alloc_zeros::<i32>(stream, 2 + q_tokens)?,
            pos_host: vec![0; 2 + q_tokens],
            config,
            weights,
        })
    }

    /// A fresh per-sequence draft cache covering `max_seq` positions.
    pub fn new_cache(
        &self,
        stream: &Arc<CudaStream>,
        max_seq: usize,
    ) -> Result<DFlashDraftCache, DFlashError> {
        let kv_dim = self.config.kv_dim() as usize;
        let mut layers = Vec::with_capacity(self.config.num_layers as usize);
        for _ in 0..self.config.num_layers {
            layers.push(
                KvCache::with_kv_dim(stream, kv_dim, max_seq)
                    .map_err(|e| DFlashError::TargetWeight(e.to_string()))?,
            );
        }
        Ok(DFlashDraftCache { layers })
    }
}
