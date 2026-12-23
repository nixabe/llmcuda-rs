//! RMSNorm, partial rotary embedding, SwiGLU, sigmoid gating, tensor add,
//! softplus, and the GDN short convolution.
//!
//! Every operation a forward pass needs that [`super::gdn`],
//! [`super::gdn_chunked`], [`super::attention`] and [`super::moe`] do not
//! already cover. They live here, as standalone tested kernels, rather than
//! inline in the blocks that use them: an engine-side inline kernel is
//! invisible to the kernel inventory and gets no differential test against the
//! `llmcuda-kernels` oracle. Fusing one *into* a block is still legitimate — the
//! GDN gate kernel computes softplus, the log-decay and beta's sigmoid in one
//! pass — but the standalone op has to exist and be the thing a fused variant
//! is checked against.
//!
//! References: `llmcuda_kernels::norm::rms_norm`,
//! `llmcuda_kernels::rope::apply_rope`, `llmcuda_kernels::norm::swiglu`,
//! `llmcuda_kernels::norm::sigmoid_gate`, `llmcuda_kernels::norm::residual_add`,
//! `llmcuda_kernels::norm::softplus`,
//! `llmcuda_kernels::conv::causal_depthwise_conv1d`.
//!
//! # Geometry is per launch, not per instance
//!
//! [`super::gdn`] fixes its geometry at construction because the model fixes
//! it. These cannot: RMSNorm alone runs at three widths in one pass — hidden
//! 2048 for the input, post-mixer and final norms; head_dim 256 for the
//! attention layers' `attn_q_norm`/`attn_k_norm`; head_dim 128 for the GDN
//! output norm. So the width is a launch argument, validated per launch. The
//! sigmoid gate has the same problem in a sharper form: its gate is
//! elementwise for the attention output gate and **one scalar per token** for
//! the MoE shared expert, so the shape is a [`GateShape`] argument and the
//! gate buffer's length is checked against it on every launch.
//!
//! # What is exact, and what cannot be
//!
//! - **The tensor add, the rotary tail, and the convolution are bit-exact**
//!   and gated with `Tolerance::exact()`. The rotary tail is copied, not
//!   computed — partial rotary is easy to accidentally rotate, truncate or
//!   reorder past its boundary, and a tolerance would pass all three. The
//!   convolution rounds each product before adding it (the Rust PTX is built
//!   with multiply-add fusion off) because an FMA would round once where the
//!   reference rounds twice, and a tolerance can hide a reversed tap order on
//!   smooth input where exact equality cannot.
//! - **RMSNorm, SwiGLU, the sigmoid gate and softplus cannot be.** RMSNorm
//!   reduces 2048 squares in a shuffle tree where the reference sums
//!   sequentially. The other three are elementwise, so their entire
//!   disagreement is `expf` against `f32::exp` — about an ulp. All four are
//!   gated on a measured tolerance sized for that, not on a matmul-era one.
//!
//! # One language
//!
//! Every kernel here is Rust, compiled ahead of time
//! ([`RUST_KERNELS_PTX`](super::RUST_KERNELS_PTX)). The source is
//! [`RUST_KERNELS_SRC`](super::RUST_KERNELS_SRC).

mod conv;
mod error;
mod kernels;
#[cfg(test)]
mod tests;

pub use conv::MAX_CONV_KERNEL;
pub use error::LayerOpsError;
#[cfg(test)]
use error::check_len;
pub use kernels::{GateShape, LayerOpsKernels};
#[cfg(test)]
use kernels::{MAX_BLOCK, block_for_width, elementwise_cfg};
