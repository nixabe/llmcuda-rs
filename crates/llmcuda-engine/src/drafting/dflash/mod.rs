//! The DFlash drafter: block in-fill speculative drafting for the serving
//! engine.
//!
//! `llmcuda_model::dflash` owns the shape (and the module docs explaining the
//! algorithm and which upstream's reading of the checkpoint this follows);
//! this module owns execution. Three pieces:
//!
//! - [`load_dflash_weights`]: the drafter GGUF's tensors, resident on the
//!   device (Q8_0 matrices as raw bytes, f32 norms as f32).
//! - [`DFlashForward::inject_context`]: the *encoder* — concatenated
//!   target-layer features through `fc`, RMSNorm, per-layer K/V projection,
//!   K-norm and rope, written into a sequence's [`DFlashDraftCache`].
//!   Nothing here reads token ids; the drafter's picture of the context is
//!   entirely the target's hidden states.
//! - [`DFlashForward::draft`]: the *query pass* — `[id_last, MASK × n]`
//!   through the six dense blocks, non-causally, and the target's own LM
//!   head; rows `1..=n` argmax into `n` drafted tokens in **one** drafter
//!   forward regardless of `n`.
//!
//! Every heavy kernel here is a reuse of an existing, differentially-tested
//! one: `LmHeadKernels` for all nine GEMM shapes, `AttentionKernels` (built
//! at the drafter's own 32/8/128 geometry) for rope, cache append and the
//! per-row decode attention, `LayerOpsKernels` for norms and SwiGLU. The
//! only new device code is tiny glue: a Q8_0 embedding gather
//! (the same kernel `block/mtp.rs` carries) — the target's embedding table
//! and LM head are aliased, not copied, exactly as the MTP head does.
//!
//! # Non-causal attention through the decode path
//!
//! The drafter attends non-causally (see `llmcuda_model::dflash`): every query
//! row sees the whole context *and every other query row*, bounded only by
//! the sliding window on the layers that have one. The engine's flash
//! prefill kernels are causal and unusable here, but its flash-*decode*
//! path is not causal at all — it attends one query row over keys
//! `0..=positions[0]`, a device scalar the caller sets. Appending the query
//! block's K/V into the cache at its positions and then running one decode
//! call per query row with that scalar set to the *block's* last position
//! is exactly non-causal block attention. A sliding-window layer offsets
//! the K/V base pointer to the window start instead of masking. At draft
//! widths (`n + 1 ≤ 16` rows) the per-row launches are noise next to the
//! target's verify pass.

mod context;
mod draft;
mod error;
mod forward;
mod weights;

pub use error::DFlashError;
pub use forward::{DFlashDraftCache, DFlashForward};
pub use weights::{DFlashWeights, load_dflash_weights};
