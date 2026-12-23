//! The Gated DeltaNet block: 30 of Qwen3.6's 40 layers.
//!
//! This assembles the mixer plus everything around it that turns a
//! residual-stream hidden state into the next one: the input norm, the fused
//! q/k/v projection, the short causal convolution, the gating projections, the
//! output norm-and-gate, the output projection, and the residual add.
//!
//! The mixer itself is one of two kernels, chosen by token count:
//! [`llmcuda_cuda::kernels::gdn`]'s recurrent step at `tokens == 1`, and
//! [`llmcuda_cuda::kernels::gdn_chunked`]'s sequential `scan` above it. They
//! compute the same recurrence and are gated against each other.
//!
//! The authority for every step is `src/models/qwen35moe.cpp`
//! (`llama_model_qwen35moe::graph::build_layer_attn_linear`) and
//! `src/models/delta-net-base.cpp`, not a paper. `docs/ORACLE.md` describes the
//! capture of that implementation's intermediates, and
//! `crates/llmcuda-engine/tests/gdn_block.rs` gates this file against them
//! step by step.
//!
//! # The order, and what each step is checked against
//!
//! | Step | Golden node |
//! | --- | --- |
//! | RMSNorm over `hidden` with `attn_norm` | `attn_norm-N` |
//! | `attn_qkv` projection | `linear_attn_qkv_mixed-N` |
//! | causal depthwise conv1d, width 4 | `conv_output_raw-N` |
//! | SiLU | `conv_output_silu-N` |
//! | slice q/k/v, L2-normalize q/k | `q_conv_predelta-N`, … |
//! | `ssm_alpha` -> softplus -> `* ssm_a` | `alpha-N`, `a_softplus-N`, `gate-N` |
//! | `ssm_beta` -> sigmoid | `beta-N`, `beta_sigmoid-N` |
//! | the gated delta rule | (folded into `final_output-N`) |
//! | RMSNorm over `head_dim`, times `silu(z)` | `z-N`, `final_output-N` |
//! | `ssm_out` projection | `linear_attn_out-N` |
//! | residual add | `attn_residual-N` |
//!
//! # Three things that are easy to get wrong and are pinned here
//!
//! **The query/key heads are shared by *modulo*, not by division.** There are
//! 32 value heads and 16 query/key heads. llama.cpp's fused op indexes the
//! query/key head as `fastmodulo(h_idx, n_k_heads)`
//! (`ggml/src/ggml-cuda/gated_delta_net.cu`), and its non-fused fallback
//! reaches the same mapping through `ggml_repeat_4d`, which tiles rather than
//! stretches. So value head `h` reads query/key head `h % 16`, and value heads
//! 0 and 16 share a query/key head — *not* 0 and 1.
//!
//! Both mixer kernels compute that mapping themselves, so this block hands
//! them the real 16 heads and [`GdnBlock::split_qkv`] emits a plain
//! `[tokens][qk_heads][head_dim]` slice rather than materialising the
//! broadcast. Halving the q/k buffers is the durable win — 67 MiB to 33.5 MiB
//! of scratch at 2048 tokens. `gdn_block.rs`'s
//! `the_query_key_head_broadcast_is_modulo_not_division` discriminates the two
//! mappings against the captured `final_output-N` on captured tensors only, so
//! the convention stays pinned by a measurement rather than by this paragraph.
//!
//! **`ssm_a` is stored already negated.** `gate-N = softplus(alpha + dt_bias) *
//! ssm_a` *is* the per-head log-decay; there is no second negation. Every entry
//! of `blk.N.ssm_a` is negative in the file.
//!
//! **The SiLU sits between the convolution and the q/k/v slice.** It applies to
//! the whole fused stream, so q, k and v are all convolved *and* activated
//! before anything is sliced apart.
//!
//! # Precision of the projections
//!
//! At `tokens >= MMA_SPLIT_TOKENS` the three Q8_0 projections take the integer
//! tensor-core path: the activation is quantized to int8 and the weights are
//! read from [`GdnLayerInt8`]'s repacked copy. Below that the block
//! dequantizes and accumulates in fp32.
//!
//! Neither is bit-identical to llama.cpp, which quantizes the activation to
//! Q8_1 and uses `mul_mat_q` / `mul_mat_vec_q`. That difference is the
//! dominant term in this block's disagreement with the capture, and
//! `gdn_block.rs`'s `the_projection_gap_is_llama_cpps_activation_quantization`
//! measures it against an f64 host reference rather than asserting it —
//! showing the gap to be llama.cpp's loss, not this block's.
//!
//! # Allocation
//!
//! [`LayerOpsKernels`](llmcuda_cuda::kernels::layer_ops::LayerOpsKernels) validates `rows * width == buffer.len()` exactly, so the
//! scratch cannot be sized once for a maximum and reused at a shorter length.
//! It is therefore sized to the live token count and cached: a decode loop at a
//! constant batch size allocates on its first call and never again. The
//! recurrent state and the convolution cache live in [`GdnState`] and are never
//! reallocated.

mod block;
mod decode;
mod error;
mod gates;
mod mix;
#[cfg(test)]
mod normalization_tests;
mod prefill;
mod project;
mod repack;
mod scratch;
mod state;
#[cfg(test)]
mod tests;
mod tiles;
mod weights;

#[cfg(test)]
pub(crate) use block::GDN_BLOCK_SRC;
#[cfg(test)]
use block::elementwise_cfg;
pub use block::{GdnBlock, Mixer};
pub use error::GdnBlockError;
#[cfg(test)]
use llmcuda_model::config::ModelConfig;
#[cfg(test)]
use scratch::Scratch;
pub use state::{GdnGeometry, GdnState, GdnTrace};
#[cfg(test)]
use tiles::{
    PROJ_ROWS, PROJ_TILES, PROJ_WARPS, Q6K_STAGE_BYTES, Q6K_STAGE_ELEMENTS, Q6K_STAGED_ROWS,
    QUANT_TILES, SPLIT_TILES, proj_tile_for,
};
pub use tiles::{ProjQuant, Projection, SPLIT_PROJ_EXACT_TOKENS};
pub use weights::{GateFormat, GateProjection, GdnLayerInt8, GdnLayerWeights, RepackedProjection};
