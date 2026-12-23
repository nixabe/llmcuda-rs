//! The DFlash2 drafter for Qwen4-35B-A3B: a block of drafts a decode step
//! from a small dense transformer that reads the trunk's own hidden states.
//!
//! `llmcuda_model::dflash2` owns the shape and names the upstream this
//! follows; this module owns execution. Three operations:
//!
//! - **The taps**, taken as the trunk runs (`Run::tap`): the mixed rows
//!   each tapped layer's block reads, projected by that layer's slice of
//!   the drafter's shared `fc` and summed into one feature row a position.
//!   The projection is one matrix over the taps side by side; splitting it
//!   a tap is the same products and keeps a pass from holding every tapped
//!   layer's rows until the last has run.
//! - [`Dflash2::inject`]: a pass's feature rows become context keys and
//!   values in a sequence's [`Dflash2Context`] — normalize, project with
//!   each layer's own key and value matrices, norm and rotate the keys.
//! - [`Dflash2::draft`]: `[last token, mask x n]` through the drafter's
//!   layers over that context, causally, each sublayer wrapped in its
//!   dynamic convolution; the trunk's own output matrix over the masked
//!   rows; and the selector's greedy walk over each row's largest
//!   candidates, on the host.
//!
//! Drafts are proposals: the trunk verifies each in its own window, so
//! nothing here can change what is emitted, only how many of its rows a
//! step keeps.
//!
//! The products are this forward's (`llmcuda_hip::kernels::gq`, over the
//! drafter's weights as its file stores them), the attention is the generic
//! decode kernel at the drafter's geometry, a call a row over the keys its
//! window holds, and the glue is `llmcuda_hip::kernels::dflash2`.
//!
//! # Context windows
//!
//! Every layer's window slides: a row reads the `window - 1` positions
//! before it and itself. A sequence's caches keep that many and a margin,
//! sliding along as it grows, so a drafter costs the same at any context
//! length — and only the last window of a prompt need be tapped at all.

mod context;
mod draft;
mod layer;
mod load;

pub use context::Dflash2Context;
pub use load::Dflash2;
pub(super) use load::Taps;
