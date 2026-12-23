//! The full forward pass: embedding, 40 blocks, final norm, LM head.
//!
//! This is the integration of everything in [`crate::models::qwen35moe::block`]. Each block shape
//! was gated against llama.cpp's captured intermediates on its own
//! (`docs/ORACLE.md`, `tests/{gdn,attention,moe}_block.rs`); this file chains
//! them and `tests/forward_pass.rs` gates the chain — every `l_out-N` for
//! `N` in `0..=39`, then `h_nextn`, then `result_output`, then the argmax.
//!
//! ```text
//!   token ids -> get_rows(token_embd, ids)             model.input_embed
//!   for N in 0..40:
//!       mixer   = GDN if N % 4 != 3 else Gated Attention
//!       resid   = mixer(RMSNorm(h)) + h                attn_residual-N
//!       h       = MoE(resid) + resid                   l_out-N
//!   normed = RMSNorm(h, output_norm.weight)            h_nextn
//!   logits = output.weight . normed[last]              result_output
//! ```
//!
//! # The obstacle this file exists to have solved
//!
//! [`crate::DeviceWeights`] holds the model in **one** 29.6 GiB arena and
//! hands out byte ranges into a single `CudaSlice<u8>`. Every kernel entry
//! point takes `&CudaSlice<T>` and validates its whole element count, so a
//! range could not be passed to one. Copying each layer's weights into fresh
//! allocations at construction instead is, at 725 MiB per MoE layer, 28.3 GiB
//! of duplicate over 40 layers — the model, twice, on a 48 GiB card.
//!
//! Three things keep fixed-token shapes from duplicating model weights:
//!
//! - **The embedding, the final norm, the LM head and the Gated DeltaNet
//!   layers' small tensors take [`crate::models::qwen35moe::weights::ResidentTensor`]
//!   aliases.** Zero copy: the alias is the arena's own pointer arithmetic,
//!   wrapped back into a `CudaSlice` and sealed against `Drop`. The three
//!   large GDN projections per layer are aliased the same way when the arena
//!   holds them; under the engine's own filter ([`arena_holds_entry`]) a
//!   Q8_0 one is not in the arena at all and lives only as its split int8
//!   repack, built from a transient upload. Both shipped files store all
//!   three Q8_0, so there the arena carries none of them.
//! - **The MoE owns its expert tensors, and the arena does not.**
//!   [`crate::models::qwen35moe::block::moe::MoeLayerWeights`] uploads them into allocations of
//!   its own, so the nine roles it reads are filtered out of the arena
//!   entirely ([`crate::DeviceWeights::load_where`]). There is still exactly
//!   one copy of every tensor on the device — it is simply in 40 sets of
//!   allocations rather than in the slab. All 40 layers stay resident and
//!   nothing is re-uploaded per pass.
//! - **Gated Attention weights and their split-layout int8 repacks are shared
//!   across shapes.** The first shape uploads the ten layers' projections
//!   from the file into a set of its own — which is why the arena does not
//!   hold them — and a reshape reuses that set; kernels and scratch remain
//!   shape-local. What the block copies *out of the arena* is the three norm
//!   vectors per layer, measured by
//!   [`ForwardReport::attention_duplicate_bytes`].
//!
//! # Prefill and decode are the same code
//!
//! A pass is built for a fixed token count, so a 19-token prefill and a
//! one-token decode step are two `Forward` objects — but they run the same
//! forty blocks over one [`SequenceState`](super::state::SequenceState), which owns the KV caches and the
//! recurrent states. Everything that makes a step a *continuation* lives in
//! that state and nothing lives here.
//!
//! Build the second shape with [`Forward::reshape`], never a second
//! [`Forward::new`]: the 28.3 GiB of MoE weights are shared by reference
//! count, and two copies do not fit on a 48 GiB card.
//!
//! `tests/decode.rs` gates the equivalence directly — prefilling 19 tokens,
//! prefilling 18 and decoding 1, and prefilling 12 and decoding 7 all select
//! the same token with cosine 1.000000000 between their logits.
//!
//! A pass over a fresh or [`SequenceState::reset`](super::state::SequenceState::reset) state is a cold prefill:
//! position 0, zeroed recurrent state, which is exactly what the oracle
//! captured (`state_predelta-N` is all zeros). That is what
//! `tests/forward_pass.rs` requires, and it is why the reset is the caller's
//! choice rather than something this file does unconditionally.
//!
//! # Where this pass disagrees with the capture
//!
//! llama.cpp quantizes its *activations* to `q8_1` and dots in int8, which is
//! 1,000-10,000x less accurate than accumulating in fp32 (`docs/ORACLE.md`
//! section 8 item 0). This pass takes the integer tensor cores only on wide
//! shapes — 64 tokens or more, where each block quantizes its own activations
//! — and dequantizes to fp32 below that. Neither path reproduces llama.cpp's
//! rounding, so a residual disagreement is expected on both, it accumulates
//! over 40 blocks, and `tests/forward_pass.rs` reports it as a curve rather
//! than a number.

mod alias;
mod batch_decode;
mod batch_prefill;
mod build;
mod error;
mod graph;
mod images;
mod logits;
mod model;
mod placement;
mod profile;
#[cfg(test)]
#[path = "../resident_continuation/mod.rs"]
mod resident_continuation;
mod run;
#[cfg(test)]
mod tests;
mod verify;

#[cfg(test)]
use alias::require_q8_0;
pub use build::moe_block_size;
pub(crate) use build::{RMS_EPS_SUFFIX, ROPE_FREQ_BASE_SUFFIX};
pub use error::ForwardError;
pub use graph::{BatchStepGraph, StepGraph};
#[cfg(test)]
use llmcuda_backend::{Backend, KernelLaunch, LaunchDims, PushArg};
#[cfg(test)]
use llmcuda_cuda::Cuda;
#[cfg(test)]
use llmcuda_gguf::GgmlType;
#[cfg(test)]
use llmcuda_model::config::ModelConfig;
#[cfg(test)]
use llmcuda_model::weights::Role;
pub use logits::HostLogits;
pub use model::Forward;
pub use placement::{
    DENSE_FFN_OWNED_ROLES, ForwardReport, MOE_OWNED_ROLES, arena_holds, arena_holds_entry,
    arena_holds_for, arena_holds_model_entry, host_holds,
};
pub use profile::{Stage, StageProfile, WaypointStage};
#[cfg(test)]
use run::EMBED_THREADS;
