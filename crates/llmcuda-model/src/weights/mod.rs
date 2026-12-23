//! The model's weight directory: which tensors Qwen3.6 needs, what shape each
//! one has, and how they resolve against a GGUF file.
//!
//! This module is the single place that knows GGUF *tensor names*. Everything
//! downstream — the CUDA loader, the VRAM budget cross-check, the differential
//! harness — asks for a [`Role`] and a layer index rather than typing
//! `"blk.7.ssm_conv1d.weight"` into a string literal of its own.
//!
//! The schema is *derived from* [`ModelConfig`](super::config::ModelConfig) rather than written out, so a
//! config that disagrees with the file cannot pass [`WeightSchema::resolve`]:
//! every expected dimension is computed from `hidden_size`, head counts, and
//! expert geometry. A wrong `hidden_size` fails on the first tensor.
//!
//! ## Where the shapes come from
//!
//! Confirmed against `src/models/qwen35moe.cpp` in llama.cpp
//! (`llama_model_qwen35moe::load_tensors`), not inferred from the file:
//!
//! - The attention `attn_q` tensor is `n_embd x (head_dim * n_head * 2)` —
//!   it packs the query **and its output gate**, interleaved per head. Upstream
//!   reads the query half with `ggml_view_3d(.., head_dim, n_head, n_tokens,
//!   stride = head_dim*2, ..)`, so the layout is
//!   `[q_h0, gate_h0, q_h1, gate_h1, ...]` — *not* two contiguous halves.
//!   Splitting it down the middle is a silent, plausible-looking corruption.
//! - The GDN `attn_qkv` tensor is `n_embd x (key_dim*2 + value_dim)`, where
//!   `key_dim = qk_heads * head_dim` and `value_dim = value_heads * head_dim`.
//! - Every layer, GDN included, carries a full 256-expert MoE block — on
//!   `qwen35moe`. On `qwen35` every layer instead carries one dense SwiGLU
//!   MLP (`ffn_gate` / `ffn_up` / `ffn_down`), with no router and no shared
//!   expert; which set of names a schema expects comes from
//!   [`ModelConfig::ffn`](super::config::ModelConfig::ffn), so the two cannot be confused for one another.

mod role;
mod schema;
#[cfg(test)]
mod tests;

pub use role::{Role, Section};
pub use schema::{Directory, Entry, TensorSpec, WeightError, WeightSchema};

#[cfg(test)]
use crate::config::{LayerKind, ModelConfig};
