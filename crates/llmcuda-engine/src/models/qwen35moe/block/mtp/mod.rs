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

mod block;
mod error;
mod pass;

pub use block::MtpBlock;
pub use error::MtpBlockError;
