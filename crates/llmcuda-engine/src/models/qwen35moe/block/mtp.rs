//! The MTP (multi-token-prediction) draft head: block 40 of the GGUF.
//!
//! The reference is llama.cpp's `graph_mtp`
//! (`src/models/qwen35moe.cpp:553-742`): `hnorm(h) ++ enorm(embed(tok))`,
//! concatenated and projected through `eh_proj` down to `hidden`, then one
//! ordinary dense-attention + MoE decoder block — this GGUF's block 40,
//! loaded exactly like the other ten attention layers (see
//! [`llmcuda_model::weights::WeightSchema::with_mtp`]) — then
//! `shared_head_norm` and the same LM head the main trunk uses. This file's
//! GGUF ships no `nextn.embed_tokens` / `nextn.shared_head_head`, so both are
//! shared with the main trunk; `crates/llmcuda-model/src/weights.rs` only
//! defines the four `Mtp*` roles that are actually present
//! (`gguf-dump`-confirmed against
//! `Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf`).
//!
//! # The self-referential chain
//!
//! Only the *first* draft position can use the target model's own hidden
//! state as `h` — the target has not run the second or third draft position
//! yet. Every later draft step feeds back the previous step's own emitted
//! `h_nextn` (post `shared_head_norm`, the same row the LM head reads)
//! instead. [`MtpBlock::forward`] returns that row for exactly this reason;
//! the caller is what decides which `h` to feed the next call.
//!
//! # Two geometries, one set of MoE weights
//!
//! Drafting is single-token, but the draft head's own attention layer needs
//! its **own** KV cache filled over the whole prompt before it can draft
//! anything — an empty draft KV does not error, it drafts garbage, which is
//! exactly the kind of quietly-wrong failure `AGENTS.md` warns about. That is
//! a wide, `tokens = prompt_len`-shaped pass (catch-up), while drafting
//! itself is `tokens = 1` — [`crate::models::qwen35moe::forward::Forward`]'s prefill/decode
//! split again. [`MtpBlock::reshape`] builds the second geometry sharing the
//! first's upload of block 40's ~0.75 GiB of MoE weights, the same way
//! [`crate::models::qwen35moe::forward::Forward::reshape`] shares the main trunk's.

use llmcuda_backend::{Backend, EventKind, KernelLaunch, LaunchDims, PushArg};
use llmcuda_cuda::Cuda;
use std::mem::ManuallyDrop;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DriverError};

use llmcuda_cuda::kernels::layer_ops::{LayerOpsError, LayerOpsKernels};
use llmcuda_cuda::kernels::lm_head::{
    ARGMAX_BLOCKS, HeadFormat, HeadTensor, LmHeadError, LmHeadGeometry, LmHeadKernels,
};
use llmcuda_gguf::{GgmlType, GgufFile};
use llmcuda_model::config::ModelConfig;
use llmcuda_model::weights::{Directory, Role};

use crate::models::qwen35moe::block::attention::{
    AttentionBlockError, AttentionKernelSet, AttnScratch, GatedAttentionBlock, KvCache,
};
use crate::models::qwen35moe::block::ffn::{FfnBlock, FfnLayerWeights};
use crate::models::qwen35moe::block::moe::MoeBlockError;
use crate::models::qwen35moe::weights::DeviceWeights;

const EMBED_THREADS: u32 = 256;

/// Something went wrong building or running the MTP draft head.
#[derive(Debug)]
pub enum MtpBlockError {
    /// The driver failed.
    Driver(DriverError),
    /// The dense-attention half of block 40 failed.
    Attention(AttentionBlockError),
    /// Block 40's MoE failed.
    Moe(MoeBlockError),
    /// A norm or the concat failed.
    LayerOps(LayerOpsError),
    /// `eh_proj` or the LM head GEMM failed.
    LmHead(LmHeadError),
    /// A tensor the draft head needs is not resident.
    MissingWeight { role: Role, layer: Option<u32> },
    /// A resident tensor is not the element type this block unpacks.
    WrongQuant {
        role: Role,
        layer: Option<u32>,
        found: GgmlType,
    },
    /// The batch is not the size this instance was built for.
    WrongTokenCount { expected: usize, got: usize },
    /// The model config names an architecture no feed-forward block serves.
    UnsupportedArchitecture { architecture: &'static str },
}

impl std::fmt::Display for MtpBlockError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedArchitecture { architecture } => write!(
                f,
                "no feed-forward block is implemented for architecture `{architecture}`",
            ),
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Attention(e) => write!(f, "{e}"),
            Self::Moe(e) => write!(f, "{e}"),
            Self::LayerOps(e) => write!(f, "{e}"),
            Self::LmHead(e) => write!(f, "{e}"),
            Self::MissingWeight { role, layer } => match layer {
                Some(l) => write!(f, "block {l} has no resident `{role}`"),
                None => write!(f, "`{role}` is not resident"),
            },
            Self::WrongQuant { role, layer, found } => {
                let where_ = match layer {
                    Some(l) => format!("blk.{l}."),
                    None => String::new(),
                };
                write!(f, "`{where_}{role}` is {}, expected Q8_0", found.name())
            }
            Self::WrongTokenCount { expected, got } => write!(
                f,
                "this MTP pass was built for {expected} tokens and was given {got}",
            ),
        }
    }
}

impl std::error::Error for MtpBlockError {}

impl From<DriverError> for MtpBlockError {
    fn from(e: DriverError) -> Self {
        Self::Driver(e)
    }
}
impl From<AttentionBlockError> for MtpBlockError {
    fn from(e: AttentionBlockError) -> Self {
        Self::Attention(e)
    }
}
impl From<MoeBlockError> for MtpBlockError {
    fn from(e: MoeBlockError) -> Self {
        Self::Moe(e)
    }
}
impl From<LayerOpsError> for MtpBlockError {
    fn from(e: LayerOpsError) -> Self {
        Self::LayerOps(e)
    }
}
impl From<LmHeadError> for MtpBlockError {
    fn from(e: LmHeadError) -> Self {
        Self::LmHead(e)
    }
}

/// Block 40, wired up as a self-contained one-layer forward pass.
///
/// Owns its own copy of block 40's attention weights (cheap — about 20 MiB,
/// the same duplication [`GatedAttentionBlock`] already accepts for the other
/// ten layers) and, unless [`Self::reshape`] shares them, its own upload of
/// block 40's MoE weights (~0.75 GiB, the expensive part).
pub struct MtpBlock {
    hidden: usize,
    tokens: usize,
    rms_eps: f32,

    embed_fn: CudaFunction,
    /// `fwd_embed_quant`'s format code, or `-1` for the Q8_0 entry point.
    embed_code: i32,
    concat_fn: CudaFunction,
    layer_ops: LayerOpsKernels,
    attn: GatedAttentionBlock,
    attn_scratch: AttnScratch,
    /// A fork marker [`Self::forward_batch_decode`] hands the attention
    /// block. Drafting batches are 1-3 tokens, so the per-sequence chains
    /// run serially on the main stream (no side lanes) — the event is
    /// required by the signature and never recorded.
    batch_fork: CudaEvent,
    moe: FfnBlock,
    moe_weights: Arc<FfnLayerWeights>,
    eh_proj: LmHeadKernels,

    /// `None` for the wide catch-up geometry: nothing samples during
    /// catch-up, so building a `max_tokens`-wide LM head and logits buffer
    /// for it would allocate gigabytes that are never read.
    lm_head: Option<LmHeadKernels>,

    w_token_embd: ManuallyDrop<CudaSlice<u8>>,
    w_lm_head: ManuallyDrop<CudaSlice<u8>>,
    w_eh_proj: ManuallyDrop<CudaSlice<u8>>,
    /// How the file stored the two projections this block reads through the
    /// LM-head GEMV. Both are Q8_0 on `qwen35moe` and bf16 on `qwen35`.
    eh_proj_format: HeadFormat,
    lm_head_format: HeadFormat,
    w_enorm: ManuallyDrop<CudaSlice<f32>>,
    w_hnorm: ManuallyDrop<CudaSlice<f32>>,
    w_shared_head_norm: ManuallyDrop<CudaSlice<f32>>,

    d_tokens: CudaSlice<i32>,
    tok_embd: CudaSlice<f32>,
    e_norm: CudaSlice<f32>,
    h_norm: CudaSlice<f32>,
    concat: CudaSlice<f32>,
    eh_out: CudaSlice<f32>,
    attn_out: CudaSlice<f32>,
    ffn_out: CudaSlice<f32>,
    post_ffn: CudaSlice<f32>,
    /// `h_nextn`: `shared_head_norm(post_ffn)`, `[tokens][hidden]`. What the
    /// caller feeds back in as the next step's `h` — see the module docs.
    h_nextn: CudaSlice<f32>,

    logits: Option<CudaSlice<f32>>,
    argmax_values: Option<CudaSlice<f32>>,
    argmax_indices: Option<CudaSlice<i32>>,
    argmax_out: Option<CudaSlice<i32>>,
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

    /// One MTP forward pass: `token_ids` and `h` in, `h_nextn` (and, if this
    /// instance was built with a LM head, one sampled id per position) out.
    ///
    /// `h` is `[tokens][hidden]` — the target's own `h_nextn` for the first
    /// draft position after a verify, or this block's own previous
    /// [`Self::h_nextn`] for every later position in the chain. `cache` is
    /// this draft head's own key/value cache, entirely separate from the
    /// target model's; `pos_offset` is the absolute position of `token_ids[0]`
    /// in *that* cache.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        stream: &Arc<CudaStream>,
        token_ids: &[i32],
        h: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
    ) -> Result<Option<Vec<i32>>, MtpBlockError> {
        self.embed_tokens(stream, token_ids)?;
        self.finish_forward(stream, h, cache, pos_offset, positions)
    }

    /// One MTP step for `caches.len()` independent decoding sequences at
    /// once — one drafted token per sequence, each against its own draft
    /// KV cache and position scalar. The row layout matches the target's
    /// batch decode: row `i` belongs to sequence `i` everywhere.
    ///
    /// The weight-bound projections (`eh_proj`, the attention projections,
    /// the MoE, the LM head) batch across sequences; only rope, the cache
    /// append and the attention mix loop per sequence — the same split
    /// [`GatedAttentionBlock::forward_batch_decode`] makes for the target.
    /// `positions` serves as both the cache-slot scalar and the rope
    /// position, matching the single-sequence path's `RopeSource::Scalar`
    /// (the draft head never applies an M-RoPE delta; see
    /// `finish_forward` on why that cannot affect exactness).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_decode(
        &mut self,
        stream: &Arc<CudaStream>,
        token_ids: &[i32],
        h: &CudaSlice<f32>,
        caches: &mut [&mut KvCache],
        pos_offsets: &[usize],
        positions: &[&CudaSlice<i32>],
    ) -> Result<Option<Vec<i32>>, MtpBlockError> {
        self.embed_tokens(stream, token_ids)?;
        self.mix_input(stream, h)?;

        // No side lanes: at draft widths (≤ the worker's max batch) the
        // per-sequence loop is a handful of tiny launches, and a fork/join
        // would cost more than it hides. `batch_fork` satisfies the
        // signature and is never recorded when the lane list is empty.
        let (attn, attn_scratch, eh_out, attn_out) = (
            &mut self.attn,
            &mut self.attn_scratch,
            &self.eh_out,
            &mut self.attn_out,
        );
        attn.forward_batch_decode(
            stream,
            &[],
            &self.batch_fork,
            &[],
            attn_scratch,
            eh_out,
            caches,
            pos_offsets,
            positions,
            positions,
            attn_out,
        )?;

        self.finish_output(stream)
    }

    /// Steps 1-2: upload `token_ids`, embed, `enorm` — filling
    /// `self.e_norm` for [`Self::mix_input`].
    fn embed_tokens(
        &mut self,
        stream: &Arc<CudaStream>,
        token_ids: &[i32],
    ) -> Result<(), MtpBlockError> {
        let t = self.tokens;
        if token_ids.len() != t {
            return Err(MtpBlockError::WrongTokenCount {
                expected: t,
                got: token_ids.len(),
            });
        }
        Cuda::copy_from_host(stream, token_ids, &mut self.d_tokens, 0)?;

        // 1. `model.input_embed`, one row per drafted/prompt token.
        let cfg = LaunchDims {
            grid_dim: (t as u32, 1, 1),
            block_dim: (EMBED_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let hidden_i32 = self.hidden as i32;
        let tokens_i32 = t as i32;
        let mut builder = Cuda::launch(stream, &self.embed_fn);
        builder
            .arg(&*self.w_token_embd)
            .arg(&self.d_tokens)
            .arg(&mut self.tok_embd)
            .arg(&hidden_i32)
            .arg(&tokens_i32);
        if self.embed_code >= 0 {
            builder.arg(&self.embed_code);
        }
        // SAFETY: grid covers exactly `t` rows, `d_tokens` and `tok_embd` are
        // both sized `t` (elements / `hidden`) by construction, and the token
        // embedding table was checked resident at construction, in the format
        // `embed_fn` reads.
        unsafe { builder.launch(cfg) }?;

        // 2. `mtp_enorm`.
        self.layer_ops.rms_norm(
            stream,
            &self.tok_embd,
            &self.w_enorm,
            &mut self.e_norm,
            t,
            self.hidden,
            self.rms_eps,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_forward(
        &mut self,
        stream: &Arc<CudaStream>,
        h: &CudaSlice<f32>,
        cache: &mut KvCache,
        pos_offset: usize,
        positions: &CudaSlice<i32>,
    ) -> Result<Option<Vec<i32>>, MtpBlockError> {
        self.mix_input(stream, h)?;

        // 5. block 40's dense-attention mixer, over its own KV cache.
        // The draft head rotates by the slot scalar. For image-bearing
        // sequences this ignores the M-RoPE delta, which can only cost
        // draft acceptance rate — the target pass re-scores every draft
        // token with the correct rotary positions, so exactness is
        // unaffected. Text-only sequences have delta 0 and are identical.
        let (attn, attn_scratch, eh_out, attn_out) = (
            &mut self.attn,
            &mut self.attn_scratch,
            &self.eh_out,
            &mut self.attn_out,
        );
        attn.forward(
            stream,
            attn_scratch,
            eh_out,
            cache,
            pos_offset,
            positions,
            crate::models::qwen35moe::block::attention::RopeSource::Scalar(positions),
            attn_out,
        )?;

        self.finish_output(stream)
    }

    /// Steps 2h-4 of the head: `hnorm(h)`, the e/h concat and `eh_proj`,
    /// leaving the attention input in `self.eh_out`. `self.e_norm` must
    /// already hold the embedded, normalized token rows.
    fn mix_input(
        &mut self,
        stream: &Arc<CudaStream>,
        h: &CudaSlice<f32>,
    ) -> Result<(), MtpBlockError> {
        let t = self.tokens;
        let eps = self.rms_eps;
        self.layer_ops.rms_norm(
            stream,
            h,
            &self.w_hnorm,
            &mut self.h_norm,
            t,
            self.hidden,
            eps,
        )?;

        // 3. `mtp_concat`: e_norm first, then h_norm — `ggml_concat(dim=0)`.
        let cfg = LaunchDims {
            grid_dim: (t as u32, 1, 1),
            block_dim: (EMBED_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let hidden_i32 = self.hidden as i32;
        let tokens_i32 = t as i32;
        let mut builder = Cuda::launch(stream, &self.concat_fn);
        builder
            .arg(&self.e_norm)
            .arg(&self.h_norm)
            .arg(&mut self.concat)
            .arg(&hidden_i32)
            .arg(&tokens_i32);
        // SAFETY: `e_norm`/`h_norm` are `t * hidden`, `concat` is
        // `t * 2 * hidden`, and the grid covers exactly `t` rows.
        unsafe { builder.launch(cfg) }?;

        // 4. `mtp_eh_proj`.
        self.eh_proj.forward(
            stream,
            HeadTensor {
                bytes: &self.w_eh_proj,
                format: self.eh_proj_format,
            },
            &self.concat,
            t,
            &mut self.eh_out,
        )?;
        Ok(())
    }

    /// Steps 6-7 and the LM head: everything after the attention mixer.
    /// `self.attn_out` must hold the mixer's output for all `tokens` rows.
    fn finish_output(
        &mut self,
        stream: &Arc<CudaStream>,
    ) -> Result<Option<Vec<i32>>, MtpBlockError> {
        let t = self.tokens;
        let eps = self.rms_eps;
        // 6. block 40's MoE, residual against the attention output.
        self.moe.forward(
            stream,
            &self.moe_weights,
            &self.attn_out,
            t,
            &mut self.ffn_out,
            &mut self.post_ffn,
        )?;

        // 7. `h_nextn` = `shared_head_norm(post_ffn)` — fed to the LM head
        //    below and, by the caller, back into the next chained step.
        self.layer_ops.rms_norm(
            stream,
            &self.post_ffn,
            &self.w_shared_head_norm,
            &mut self.h_nextn,
            t,
            self.hidden,
            eps,
        )?;

        let Some(lm_head) = self.lm_head.as_ref() else {
            return Ok(None);
        };
        let logits = self.logits.as_mut().expect("built with lm_head");
        lm_head.forward(
            stream,
            HeadTensor {
                bytes: &self.w_lm_head,
                format: self.lm_head_format,
            },
            &self.h_nextn,
            t,
            logits,
        )?;

        let vocab = lm_head.geometry().vocab;
        for i in 0..t {
            let row = unsafe {
                crate::device::cuda::viewslice::subslice(stream, logits, i * vocab, vocab)
            };
            let mut values = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.argmax_values.as_ref().expect("built with lm_head"),
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut indices = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.argmax_indices.as_ref().expect("built with lm_head"),
                    i * ARGMAX_BLOCKS,
                    ARGMAX_BLOCKS,
                )
            };
            let mut out_one = unsafe {
                crate::device::cuda::viewslice::subslice(
                    stream,
                    self.argmax_out.as_ref().expect("built with lm_head"),
                    i,
                    1,
                )
            };
            lm_head.argmax(stream, &row, vocab, &mut values, &mut indices, &mut out_one)?;
        }
        let host = Cuda::download(
            stream,
            self.argmax_out.as_ref().expect("built with lm_head"),
        )?;
        Cuda::synchronize(stream)?;
        Ok(Some(host))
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
