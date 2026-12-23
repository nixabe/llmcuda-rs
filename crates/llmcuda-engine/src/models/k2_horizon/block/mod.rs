//! K2-Horizon mixer and FFN integration. IFM llama.cpp `src/models/k2-horizon.cpp`
//! is the source for grouped norms, separate softplus gate, routed SiLU values,
//! sigmoid FFN routing and the ungated shared expert.

mod attention;
mod ffn;
mod projection;

pub(crate) use attention::{K2AttentionBlock, K2AttentionKernels, K2AttentionWeights};
pub use ffn::{K2FfnBlock, K2FfnWeights};
pub(crate) use projection::K2ValueScratch;
pub use projection::Projection;
