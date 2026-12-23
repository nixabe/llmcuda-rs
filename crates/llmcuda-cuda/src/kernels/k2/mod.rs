//! K2-Horizon operations, following IFM's llama.cpp `src/models/k2-horizon.cpp`.
//! Routing bias affects selection only; original sigmoid scores are normalized
//! with ggml's 2^-14 floor, then scaled. Grids and buffers are fixed per shape.

mod dispatch;
mod kernels;

pub use dispatch::K2Dispatch;
pub(crate) use kernels::K2_ROUTED_TILE;
pub use kernels::{K2Kernels, quant_code};
