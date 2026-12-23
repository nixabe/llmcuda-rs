//! `qwen4exp`'s own operations: the stream mixers, the sigmoid-gated Gated
//! DeltaNet tail, and the n-gram hash embedding (Engram).
//!
//! Everything else a Qwen4 layer runs is a kernel Qwen3.6 already launches:
//! the projections, the delta rule, attention, the MoE. These are the nine
//! that are new, each with a scalar reference in `llmcuda_kernels::qwen4` and
//! a differential test against it
//! (`crates/llmcuda-engine/tests/qwen4_kernels_differential.rs`).
//!
//! # Shapes
//!
//! The residual is `[positions][streams][hidden]`, `streams * hidden` wide.
//! A mixer's bottleneck row is `rank + streams` long: the bottleneck, then
//! one injection weight per stream — one projection writes both, and
//! [`Qwen4Kernels::combine`] reads the weights from where it left them.
//!
//! Every buffer may be longer than the launch needs: a pass over fewer
//! positions than a buffer was sized for reads and writes its leading rows.
//!
//! # One language
//!
//! Every kernel here is Rust, compiled ahead of time
//! ([`RUST_KERNELS_PTX`](super::RUST_KERNELS_PTX)); the source is
//! `device-kernels/src/qwen4.rs`.

mod engram;
mod error;
mod index;
mod shape;
mod streams;

pub use error::Qwen4Error;
pub use shape::{EngramShape, Indexer, Streams};
pub use streams::Qwen4Kernels;
