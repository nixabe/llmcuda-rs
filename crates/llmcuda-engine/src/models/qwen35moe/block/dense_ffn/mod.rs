//! The dense feed-forward block carried by every `qwen35` layer.
//!
//! Transcribed from `llama_model_qwen35::graph::build_layer_ffn`
//! (`/home/nixabe/llama.cpp/src/models/qwen35.cpp:473`), which is a single
//! call to `build_ffn(up, gate, down, LLM_FFN_SILU, LLM_FFN_PAR)` guarded by
//! `GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr)` — the assertion is
//! upstream's own statement that this architecture has no router.
//!
//! ## The block, step by step, with the graph node each step produces
//!
//! ```text
//!   input   = mixer output + residual                       `attn_residual-N`
//!   normed  = RMSNorm(input, post_attention_norm.weight)     `attn_post_norm-N`
//!   ffn_out = down(silu(gate . normed) * (up . normed))      `ffn_out-N`
//!   l_out   = ffn_out + input                                `post_ffn-N`
//! ```
//!
//! Two things are worth stating because they are the differences from
//! [`crate::models::qwen35moe::block::moe`], and both are absences rather than additions:
//!
//! 1. **There is no shared-expert gate.** The MoE block's `ffn_out` is
//!    `routed + shexp * sigmoid(ffn_gate_inp_shexp . normed)`; this one's is
//!    the MLP output unmodified. Carrying the gate over would be a plausible,
//!    fluent, wrong model.
//! 2. **The residual is still taken before the post-mixer norm** — `qwen35.cpp`
//!    line 188 saves `ffn_residual = cur` and line 199 adds it back, exactly as
//!    the MoE graph does. That much *is* shared, so it is the one place where
//!    copying the MoE block's structure is right.
//!
//! Upstream's final callback for the layer is `post_ffn` where `qwen35moe`'s
//! is `l_out`; without a control vector `build_cvec` is the identity, so the
//! two name the same tensor and this block writes it to the caller's `l_out`.
//!
//! ## Why this runs on the MoE crate's shared-expert kernels
//!
//! `down(silu(gate . x) * (up . x))` is *the same computation* the MoE block's
//! shared expert performs, and
//! [`llmcuda_cuda::kernels::moe::MoeKernels::shared_expert`] takes its widths as
//! runtime arguments rather than baking Qwen3.6's 512 into the kernel. So the
//! dense FFN is that entry point at `intermediate = 17408` instead of 512,
//! plus one residual add — not a second implementation of a SwiGLU MLP, and
//! not a new differential test surface either: `tests/moe_differential.rs`
//! already gates those kernels against the CPU reference.
//!
//! What it must *not* inherit is the routing half. A dense block allocated
//! with [`MoeKernels::buffers`](llmcuda_cuda::kernels::moe::MoeKernels::buffers) would carry dispatch tables, a routed
//! `partial`, and an `inter` sized by the dispatch-slot count — about 445 MiB
//! per worker at a 4,096-token prefill and this model's FFN width, for tables
//! no launch reads. It takes
//! [`MoeKernels::shared_only_buffers`](llmcuda_cuda::kernels::moe::MoeKernels::shared_only_buffers)
//! instead, which allocates the shared path and leaves the routed tables
//! zero-length so a stray routed launch fails rather than dispatching nothing.

mod block;
mod half;
mod split;
#[cfg(test)]
mod tests;
mod weights;

pub use block::DenseFfnBlock;
#[cfg(test)]
use block::GLUE_SRC;
pub use half::DENSE_REPACK_INT8;
#[cfg(test)]
use llmcuda_model::config::ModelConfig;
#[cfg(test)]
use split::{SPLIT_GEMV_ENTRIES, SPLIT_GEMV_MAX_TOKENS, split_entry_for};
pub use weights::DenseFfnLayerWeights;
