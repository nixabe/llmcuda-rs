//! `hy_v4_flash` (Hy4.1-flash): latent attention over sparse and
//! sliding-window layers, routed experts in a narrower space, parallel
//! residual streams and an n-gram embedding read from host memory.
//!
//! [`llmcuda_model::hy4`] says what a layer is. It runs on CUDA alone.

pub mod cuda;
pub(super) mod input;
mod plan;
mod serve;
mod spec;

pub use plan::layer_ranges;
pub(super) use serve::HyFlashRuntime;
pub use serve::{Costs, Lengths, Step};
pub(super) use spec::HyFlash;
