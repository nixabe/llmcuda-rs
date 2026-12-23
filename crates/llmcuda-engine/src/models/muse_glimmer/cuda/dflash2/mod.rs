//! The DFlash2 drafter for `muse-glimmer`: a block of drafts a decode step
//! from a five-layer dense transformer that reads the trunk's own residual
//! stream.
//!
//! `llmcuda_model::dflash2` owns the shape and names the upstream this
//! follows; this module owns execution, as `qwen4exp/hip/dflash2.rs` does for
//! the Qwen4 drafter, whose structure this keeps. Three operations:
//!
//! - **The taps** ([`MuseDflash2::tap`]), taken as the trunk runs: the
//!   input of each tapped layer — the residual stream after the layer
//!   before it — projected by that tap's slice of the shared `fc` and
//!   summed into one feature row a position, in the order the trunk runs
//!   the layers.
//! - [`MuseDflash2::inject`]: a pass's feature rows become context keys
//!   and values in a sequence's [`MuseDraftContext`] — normalize, project
//!   with each layer's key and value matrices, norm and rotate the keys.
//! - [`MuseDflash2::draft`]: `[last token, mask x n]` through the
//!   drafter's layers over that context, each sublayer wrapped in its
//!   dynamic convolution; the trunk's own output matrix over the masked
//!   rows, unscaled and uncapped; and the selector's greedy walk over each
//!   row's largest candidates, on the host.
//!
//! The block **sees itself whole** (`dflash.attention.causal = false`): a
//! row reads every row of the block and the context its window reaches —
//! llama.cpp's mask for this file, where a key is hidden only by the window
//! (`is_masked_swa`: `query - key >= window`), never by being later.
//!
//! Drafts are proposals: the trunk verifies each in the decode step's
//! arithmetic ([`super::MusePass::verify`]), so nothing here can change
//! what is emitted, only how many rows of a step are kept.
//!
//! **Products.** The block's Q4_K matrices and the trunk's head over its
//! rows are the integer tensor-core product (`MuseKernels::mma`, at most
//! sixteen rows); the two convolution projections and the selector's gate,
//! which the file stores in bf16, and the context side (the taps and the
//! keys and values of injected rows, a prefill piece wide) are the fp16
//! GEMM. The attention is the generic decode kernel at the drafter's
//! geometry, a call a row over the keys its window holds; the glue is
//! `llmcuda_cuda::kernels::dflash2`.
//!
//! # Context windows
//!
//! Every layer's window slides: a row reads the `window - 1` positions
//! before it. A sequence's caches keep that many and a margin, sliding
//! along as it grows, so a drafter costs the same at any context length —
//! and only the last window of a prompt need be tapped at all.

mod context;
mod draft;
mod layer;
mod load;

pub use context::{Injection, MAX_RUNS, MuseDraftContext};
pub use draft::DraftBlock;
pub use load::MuseDflash2;
