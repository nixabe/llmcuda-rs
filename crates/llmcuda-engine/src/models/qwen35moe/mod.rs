//! `qwen35moe` (Qwen3.6-35B-A3B), and the runtime `qwen35`, `k2-horizon` and
//! `clef` serve on as well.
//!
//! They run on CUDA alone. Their image input and vision tower are
//! `qwen4exp`'s too, on either backend.

#[cfg(feature = "cuda")]
pub mod block;
#[cfg(feature = "cuda")]
pub mod forward;
pub(super) mod input;
#[cfg(feature = "cuda")]
pub mod runtime;
#[cfg(feature = "cuda")]
pub(super) mod spec;
#[cfg(feature = "cuda")]
pub mod state;
pub mod vision;
#[cfg(feature = "cuda")]
pub mod weights;
