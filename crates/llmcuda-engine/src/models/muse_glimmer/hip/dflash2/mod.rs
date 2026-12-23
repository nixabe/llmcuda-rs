//! The DFlash2 drafter for `muse-glimmer` on the HIP forward: a block of
//! drafts a decode step from a five-layer dense transformer that reads the
//! trunk's own residual stream.
//!
//! The CUDA forward's drafter (`muse_glimmer/cuda/dflash2.rs`) with the same API
//! and the same three operations, and the arithmetic its module notes give:
//!
//! - **The taps** ([`MuseDflash2::tap`]): the input of each tapped layer —
//!   the residual stream after the layer before it — projected by that
//!   tap's slice of the shared `fc` and summed into one feature row a
//!   position, in the order the trunk runs the layers.
//! - [`MuseDflash2::inject`]: a pass's feature rows become context keys
//!   and values in a sequence's [`MuseDraftContext`].
//! - [`MuseDflash2::draft`]: `[last token, mask x n]` through the
//!   drafter's layers over that context, each sublayer wrapped in its
//!   dynamic convolution; the trunk's own head over the masked rows,
//!   unscaled and uncapped; the selector's greedy walk on the host.
//!
//! The block **sees itself whole**: a row reads every row of its block and
//! the context its window reaches (llama.cpp's `is_masked_swa`).
//!
//! What it launches is this backend's, as `qwen4exp/hip/dflash2.rs`'s is:
//! every matrix in the file's own layout through `gq`'s products, routed
//! as the trunk's are (the vector dots for a block, the wave matrix
//! multiply for a prefill piece's taps and context), the bf16 convolution
//! projections and selector gate through the float product; the attention
//! is the generic decode kernel at the drafter's geometry, a call a row;
//! the glue is `llmcuda_hip::kernels::dflash2`.
//!
//! Drafts are proposals the trunk verifies, so nothing here changes what is
//! emitted, only how many rows of a step are kept. A verify pass gives each
//! row the bits its decode step would, in a file whose matrices are all in
//! the wide vector-dot product's formats (see the forward's notes), so a
//! drafted sequence is the undrafted one; in another file, up to near-ties.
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
