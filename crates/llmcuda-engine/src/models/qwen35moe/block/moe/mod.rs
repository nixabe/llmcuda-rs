//! The 256-expert mixture-of-experts feed-forward block.
//!
//! This block sits on **every one of the 40 transformer layers** — Gated
//! DeltaNet and Gated Attention alike — plus the MTP head at block 40. It is
//! transcribed from `llama_model_qwen35moe::graph::build_layer_ffn`
//! (`/home/nixabe/llama.cpp/src/models/qwen35moe.cpp`) and the
//! `llm_graph_context::build_moe_ffn` / `build_ffn` helpers it calls
//! (`src/llama-graph.cpp`), not from a description of them.
//!
//! ## The block, step by step, with the graph node each step produces
//!
//! ```text
//!   input   = mixer output + residual                       `attn_residual-N`
//!   normed  = RMSNorm(input, post_attention_norm.weight)     `attn_post_norm-N`
//!   logits  = ffn_gate_inp . normed                          (not captured)
//!   probs   = softmax(logits) over all 256 experts           (not captured)
//!   ids     = top-8 by probability, ties to the lower index  (not captured)
//!   w       = probs[ids] / sum(probs[ids])                   (not captured)
//!   routed  = sum_k w_k * down_k(silu(gate_k . normed) * (up_k . normed))
//!                                                            `ffn_moe_out-N`
//!   shexp   = down_s(silu(gate_s . normed) * (up_s . normed))
//!   g       = sigmoid(ffn_gate_inp_shexp . normed)           one scalar / token
//!   ffn_out = routed + shexp * g                             `ffn_out-N`
//!   l_out   = ffn_out + input                                `l_out-N`
//! ```
//!
//! Three details in there are load-bearing and each one is a place an
//! implementation can be plausibly, silently wrong:
//!
//! 1. **The shared expert has a sigmoid gate.** `ffn_gate_inp_shexp` is a
//!    `[hidden]` vector, so `ffn_gate_inp_shexp . normed` is *one scalar per
//!    token*; `build_layer_ffn` sigmoids it and multiplies the whole shared
//!    expert output by it before the sum. [`llmcuda_cuda::kernels::moe`] has no
//!    reference for this — its `shared_expert` entry point implements
//!    `expert_mlp` only — so the gate lives here, at the block level, and
//!    `tests/moe_block.rs` measures its form out of the golden capture rather
//!    than assuming it.
//! 2. **The renormalization is over the selected 8, not all 256.**
//!    `build_moe_ffn` is called with `norm_w = true`, which divides the
//!    gathered weights by their own sum. `w_scale` is
//!    `hparams.expert_weights_scale`, which `qwen35moe`'s
//!    `load_arch_hparams` never reads, so it keeps its `0.0f` default and the
//!    `w_scale != 0.0f && w_scale != 1.0f` guard skips the scaling entirely.
//!    There is no expert-weight scale on this model.
//! 3. **The residual is taken before the post-mixer norm.** `ffn_residual`
//!    in `build_layer_ffn`'s caller is the `attn_residual` tensor, not the
//!    normalized one. Adding the normalized state back instead produces a
//!    model that still generates text.
//!
//! `build_cvec` between `ffn_out + residual` and the `l_out` callback is the
//! identity without a loaded control vector, so `l_out-N` is exactly the sum.
//!
//! ## Mixed quantization is not optional
//!
//! `Qwen3.6-35B-A3B-UD-Q6_K_XL` stores the expert stacks in **more than one
//! format, and not uniformly per layer**:
//!
//! - `ffn_down_exps` is Q8_0 on all 41 blocks;
//! - `ffn_gate_exps` / `ffn_up_exps` are Q6_K on blocks 0–38 and 40, but
//!   **Q8_0 on block 39**.
//!
//! So the format is read per tensor out of the file's own directory and
//! carried alongside the pointer in [`llmcuda_cuda::kernels::moe::QuantTensor`].
//! Anything that decides the format once per layer — never mind once per
//! model — reads block 39's gate and up projections as garbage.
//!
//! The two router tensors have the same problem in the other direction:
//! `blk.40.ffn_gate_inp.weight` and `blk.40.ffn_gate_inp_shexp.weight` are
//! the **only two `bf16` tensors in the file** (`docs/ORACLE.md` §8.4); every
//! router on blocks 0–39 is `f32`. [`MoeLayerWeights::upload`] widens `bf16`
//! to `f32` on the host — which is exact, `bf16` being a truncated `f32` —
//! and rejects any other dense type by name rather than reading it as
//! something it is not.
//!
//! ## Why the weights are uploaded here rather than aliased out of the arena
//!
//! [`crate::DeviceWeights`] holds the whole model in one
//! [`llmcuda_cuda::DeviceArena`] and hands out [`llmcuda_cuda::Allocation`] byte
//! ranges into a single `CudaSlice<u8>`. `cudarc` 0.19 can produce a borrowed
//! `CudaView` of a sub-range but not an owned `CudaSlice`, and
//! [`llmcuda_cuda::kernels::moe::QuantTensor`] takes `&CudaSlice<u8>`. So
//! [`MoeLayerWeights`] uploads one layer's tensors into allocations of their
//! own.
//!
//! That does **not** double the model on the device: [`crate::models::qwen35moe::forward`] excludes
//! the nine roles this type uploads from the arena entirely
//! ([`crate::DeviceWeights::load_where`]), so every expert tensor is resident
//! exactly once — in 41 sets of allocations rather than in the slab. It also
//! keeps a test able to walk several layers without the model ever being
//! resident, since one layer is ~725 MiB against the model's 29.65 GiB.

mod block;
mod error;
mod router;
#[cfg(test)]
mod tests;
mod weights;

#[cfg(test)]
use block::GLUE_SRC;
pub(crate) use block::check_len;
pub use block::{COMBINE_ROW_MIN_TOKENS, DEFAULT_RMS_EPS, MoeBlock};
pub use error::MoeBlockError;
#[cfg(test)]
use llmcuda_model::config::ModelConfig;
#[cfg(test)]
use router::{ROUTER_WIDE_ET, ROUTER_WIDE_FULL_WARPS, ROUTER_WIDE_KC, ROUTER_WIDE_TT};
pub use router::{ROUTER_WIDE_FULL_MIN_TOKENS, ROUTER_WIDE_MIN_TOKENS};
pub use weights::MoeLayerWeights;
pub(crate) use weights::{dense_tensor, quantized_tensor};
