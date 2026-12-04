//! `llmcuda-engine`'s Inkling decode-kernel tests, run on the HIP backend: each fused decode kernel against the CPU reference.
//!
//! The test source is the engine's own file; see `layer_ops_differential.rs`
//! for how one file serves both backends.
//!
//! Skips, and says so, with no HIP runtime.

extern crate llmcuda_hip as cudarc;
extern crate llmcuda_hip as llmcuda_cuda;

#[path = "../../llmcuda-engine/tests/inkling_decode_kernels.rs"]
mod shared;
