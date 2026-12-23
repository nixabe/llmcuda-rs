//! Device kernels for Clef's joint schema head.
//!
//! The scalar oracle is `llmcuda_kernels::decision::joint_schema_head`; the
//! graph it mirrors is `llama_model_clef::graph::build_head` in llama.cpp's
//! `src/models/clef.cpp` (with `build_head_attn` and `build_head_ffn`), which
//! is itself a port of `JointSchemaHead.forward` in Cloudflare's
//! `joint_schema_model.py`. These kernels are the pieces that graph is built
//! from; `llmcuda-engine`'s `block::decision` strings them together, and its
//! `decision_differential` test checks the whole head against the oracle.
//!
//! # Precision
//!
//! Everything is fp32 — weights (dequantized once at load), activations and
//! accumulation. The head is ~34 MFLOP per prompt token against ~18 GFLOP for
//! the backbone it reads, so a SIMT fp32 GEMM costs little and buys an oracle
//! comparison with no reduced-precision term in its error budget.
//!
//! # LayerNorm is folded into the GEMM that reads it
//!
//! Every `torch.nn.LayerNorm` in the head feeds a linear projection (or a
//! span mean), so [`DecisionKernels::layer_norm`] only produces per-row
//! `(mean, 1/std)` and the GEMM applies `(x - mean) * rstd * g + b` as it
//! loads its X tile. At a 16K-token prompt the normed hidden state would be a
//! 256 MiB buffer that is read once; this way it never exists.
//!
//! # Geometry is per launch
//!
//! Prompt length, question and option counts vary per request, so every
//! launch takes its shape as arguments. The head runs once per request after
//! prefill and is never captured, so host-sized grids are sound here; rule 5
//! of `AGENTS.md` binds captured paths. The launchers take raw device
//! pointers because the engine resolves its workspace once at load and
//! addresses sub-ranges of it (the K and V halves of one projection, the
//! lexical half of the option inputs) on every call.

mod features;
mod format;
mod kernels;

pub use format::{Attention, DecisionKernelError, DevicePtr, Gemm, RowFormat, RowNorm, Scratch};
pub use kernels::{DECISION_SRC, DecisionKernels};
