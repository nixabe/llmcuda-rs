//! `qwen35moe` (Qwen3.6-35B-A3B), and the runtime `qwen35`, `k2-horizon` and
//! `clef` serve on as well.
//!
//! Its image input and vision tower are `qwen4exp`'s too, on either backend,
//! and are all of this module a build without `qwen` has.

#[cfg(feature = "qwen")]
pub mod block;
#[cfg(feature = "qwen")]
pub mod forward;
#[cfg(any(feature = "qwen", feature = "qwen4-hip"))]
pub(super) mod input;
#[cfg(feature = "qwen")]
pub mod runtime;
#[cfg(feature = "qwen")]
pub(super) mod spec;
#[cfg(feature = "qwen")]
pub mod state;
pub mod vision;
#[cfg(feature = "qwen")]
pub mod weights;
