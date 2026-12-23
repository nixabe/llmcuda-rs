//! Gated Attention: 10 of Qwen3.6's 40 layers, plus the MTP head at block 40.
//!
//! Every layer whose index mod `pattern_period` equals `attention_offset` —
//! 3, 7, 11, ... 39 — is this shape. Geometry is 16 query heads against 2 KV
//! heads (GQA 8:1), head dimension 256, and **partial** rotary over the
//! leading 64 of those 256 dimensions.
//!
//! The order of operations is transcribed from
//! `llama.cpp/src/models/qwen35moe.cpp`, `llama_model_qwen35moe::graph::
//! build_layer_attn`, which comments it as *"joint QG projection, QG split, Q
//! norm, KV projection, K norm, RoPE, attention"*:
//!
//! | Step | This module | Golden node |
//! | --- | --- | --- |
//! | RMSNorm over the residual stream | [`LayerOpsKernels::rms_norm`](llmcuda_cuda::kernels::layer_ops::LayerOpsKernels::rms_norm) | `attn_norm-N` |
//! | packed query+gate projection | [`LmHeadKernels::forward`](llmcuda_cuda::kernels::lm_head::LmHeadKernels::forward) | `Qcur_full-N` |
//! | deinterleave query from gate | [`AttentionKernels::split_query_and_gate`](llmcuda_cuda::kernels::attention::AttentionKernels::split_query_and_gate) | `Qcur_reshaped-N` / `gate_reshaped-N` |
//! | per-head RMSNorm on the query | [`LayerOpsKernels::rms_norm`](llmcuda_cuda::kernels::layer_ops::LayerOpsKernels::rms_norm) | `Qcur_normed-N` |
//! | key and value projections | [`LmHeadKernels::forward`](llmcuda_cuda::kernels::lm_head::LmHeadKernels::forward) | `Kcur-N` / `Vcur-N` (first) |
//! | per-head RMSNorm on the key | [`LayerOpsKernels::rms_norm`](llmcuda_cuda::kernels::layer_ops::LayerOpsKernels::rms_norm) | `Kcur_normed-N` |
//! | partial rotary on query and key | [`AttentionKernels::rope`](llmcuda_cuda::kernels::attention::AttentionKernels::rope) | `Qcur-N` / `Kcur-N` (second) |
//! | append roped keys and raw values to the cache | [`KvCache`] | — |
//! | causal GQA attention | [`AttentionKernels::forward`](llmcuda_cuda::kernels::attention::AttentionKernels::forward) | `attn_pregate-N` |
//! | `sigmoid(gate)` and its product | [`LayerOpsKernels::sigmoid_gate`](llmcuda_cuda::kernels::layer_ops::LayerOpsKernels::sigmoid_gate) | `gate_sigmoid-N` / `attn_gated-N` |
//! | output projection | [`LmHeadKernels::forward`](llmcuda_cuda::kernels::lm_head::LmHeadKernels::forward) | `attn_output-N` |
//! | residual add | [`LayerOpsKernels::add`](llmcuda_cuda::kernels::layer_ops::LayerOpsKernels::add) | `attn_residual-N` |
//!
//! Every one of those tensors is exposed by an accessor on
//! [`GatedAttentionBlock`] after [`GatedAttentionBlock::forward`], because
//! that is what makes a wrong block *bisectable* against the capture rather
//! than merely wrong — see `crates/llmcuda-engine/tests/attention_block.rs`.
//!
//! # The trap: `attn_q.weight` is interleaved, not halved
//!
//! `blk.N.attn_q.weight` is `[2048, 8192]` — twice the query width — and
//! packs each head's query immediately followed by that head's **output
//! gate**: `[q_h0, gate_h0, q_h1, gate_h1, ...]`, per-head stride
//! `2 * head_dim`. Upstream reads the query with `ggml_view_3d(..., stride =
//! n_embd_head * 2, ...)` and the gate with the same view at byte offset
//! `n_embd_head`.
//!
//! Splitting the tensor into two contiguous halves instead is arithmetically
//! valid, produces finite plausible activations, and is a **different model**:
//! query heads 8..15 would be fed the gates of heads 0..7. The two readings
//! agree exactly on head 0, so a spot check passes. This module never does
//! the split itself — [`AttentionKernels::split_query_and_gate`](llmcuda_cuda::kernels::attention::AttentionKernels::split_query_and_gate) owns it, and
//! `docs/ORACLE.md` §6.4 proves the layout from the capture (72,960 of 77,824
//! elements disagree under the halves reading).
//!
//! # IMRoPE reduces to NEOX here, and that was checked rather than assumed
//!
//! `qwen35moe.cpp` applies `ggml_rope_multi` with `rope_type =
//! LLAMA_ROPE_TYPE_IMROPE` and the file's `rope.dimension_sections`, which is
//! `[11, 11, 10, 0]` for this model — three sections summing to 32, which is
//! `rope.dimension_count / 2`. Interleaved M-RoPE assigns pair `s` to the
//! t/h/w position channel by `s % 3`, and falls through to a **fourth**
//! channel only when `s` runs past `3 * sections[c]` for its own class. With
//! `[11, 11, 10, 0]` no pair in `0..32` falls through, and for a text batch
//! llama.cpp sets the t/h/w channels to the token position (and only the
//! unused fourth to 0, see `llm_graph_input_pos::set_input`). So every
//! rotated dimension is rotated by the token's ordinary position, at
//! `theta_base^(-2i/rope_dim)` — plain NEOX partial rotary, which is what
//! [`AttentionKernels::rope`](llmcuda_cuda::kernels::attention::AttentionKernels::rope) implements.
//!
//! That reduction is asserted from the model file's own metadata in
//! `tests/attention_block.rs`, so a model whose sections do not collapse this
//! way fails loudly instead of being silently rotated wrong.
//!
//! # Fixed token count, and the KV cache that works with it
//!
//! A block is constructed for exactly `tokens` positions per call.
//! [`LmHeadKernels::forward`](llmcuda_cuda::kernels::lm_head::LmHeadKernels::forward) and [`AttentionKernels::forward`](llmcuda_cuda::kernels::attention::AttentionKernels::forward) both validate
//! buffer lengths against the declared geometry *exactly* rather than
//! accepting a prefix, and the two disagree about what that geometry is
//! (`max_tokens` versus `n_query`), so one buffer cannot serve both at two
//! different lengths. Chunked prefill and decode therefore need either a
//! block per shape or a prefix-tolerant length check in those two kernels.
//! This is a property of their validation, not of the arithmetic here.
//!
//! **A block per shape is the option taken**, and it is the one that keeps
//! `AGENTS.md` rule 5: every launch shape stays a function of the declared
//! geometry, so a decode block built at `tokens = 1` has identical launch
//! dimensions on every step and is capturable in a CUDA graph. A prefix
//! tolerance would have made the grid depend on a host value and given that
//! up for the entire pass.
//!
//! What is *not* duplicated per shape is the state. [`KvCache`] and
//! [`GdnState`](crate::models::qwen35moe::block::gdn::GdnState) are owned by the caller and passed in, so a prefill block at
//! `tokens = 19` and a decode block at `tokens = 1` write to and read from the
//! same cache — which is what makes the second of those a continuation of the
//! first rather than a separate sequence. The weights are not duplicated
//! either: [`GatedAttentionBlock::new`] uploads a layer's four projections
//! from the file and its norms out of [`DeviceWeights`](super::super::weights::DeviceWeights) into a shared `Arc`,
//! and [`crate::models::qwen35moe::forward::Forward`] hands that same `Arc` — with its lazy
//! split-layout repack — to every shape it builds, so a second full-model
//! shape adds only shape-local kernels and scratch. The projections come
//! from the file rather than the arena so the arena need not hold them at
//! all (`crate::models::qwen35moe::forward::arena_holds_entry`); the block's copy is the only
//! one.

mod attend;
mod batch_prefill;
mod block;
mod cache;
mod decode;
mod error;
mod prefill;
mod project;
mod scratch;
mod sparse;
#[cfg(test)]
mod tests;
mod weights;

#[cfg(test)]
use crate::cache::snapshots::HostKvPrefix;
#[cfg(test)]
use block::shared_or_try_init;
#[cfg(test)]
use llmcuda_backend::Backend;
#[cfg(test)]
use llmcuda_cuda::Cuda;
#[cfg(test)]
use llmcuda_cuda::kernels::attention::{KvFormat, KvFormats};
#[cfg(test)]
use llmcuda_model::config::ModelConfig;
#[cfg(test)]
use std::sync::{Arc, Mutex};

pub use block::{AttentionKernelSet, GatedAttentionBlock};
pub use cache::{KvCache, kv_formats};
pub use error::AttentionBlockError;
pub use prefill::RopeSource;
pub use scratch::AttnScratch;
pub use sparse::{BatchRead, MaskedRead, SparseBatch, SparseRead};
pub(crate) use weights::AttentionLayerWeights;
pub use weights::attention_layers;
