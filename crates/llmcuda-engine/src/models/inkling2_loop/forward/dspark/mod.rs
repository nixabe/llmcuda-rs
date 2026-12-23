//! The DSpark drafter for Inkling 2: block in-fill speculative drafting
//! with a recurrent Markov head.
//!
//! `llmcuda_model::dspark` owns the shape and names the upstream this
//! follows; this module owns execution. Two operations:
//!
//! - [`DSpark::inject`]: rows of the target's hidden-state taps become
//!   context keys and values in a sequence's [`DSparkContext`], a layer at
//!   a time — mix the taps, normalize, project, norm and rotate the keys.
//!   It also keeps the Markov head's own mix of the last row.
//! - [`DSpark::draft`]: `[last token, mask x n]` through the drafter's
//!   layers over that context, the target's own output head, and the
//!   Markov head chained along the block, each position's token chosen
//!   greedily from logits biased by the token chosen before it.
//!
//! Drafts are proposals: the target verifies each in its own step, so
//! nothing here can change what is emitted, only how many of its rows a
//! step keeps.
//!
//! The GEMMs are the target's fp16 tensor-core GEMM over the drafter's
//! Q8_0 and bf16 matrices, the attention is the generic decode kernel at
//! the drafter's geometry (as `crate::drafting::dflash` uses it: a block's rows
//! appended to the cache, then one call a row over the keys through the
//! block's end), and the glue is `super::device::kernels::dspark`.
//!
//! # Context windows
//!
//! A sliding layer's block reads the `window - 1` positions before it, so
//! its cache keeps that many and a margin, sliding along as the sequence
//! grows. The full-attention layer reads everything, 4 KiB a position;
//! [`DSpark::new_context`] bounds it to the most recent `full_keep`
//! positions when the caller asks, which truncates what that layer sees
//! and nothing else.

mod context;
mod draft;
mod drafter;

pub use context::DSparkContext;
pub use drafter::DSpark;
