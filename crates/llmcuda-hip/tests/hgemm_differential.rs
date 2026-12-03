//! `llmcuda-engine`'s fp16 GEMM differential tests, run on the HIP backend:
//! the oracle that rounds exactly where the kernel's contract says it
//! rounds, against this backend's kernels on the wave matrix multiply.
//!
//! The test source is the engine's own file; see `layer_ops_differential.rs`
//! for how one file serves both backends.
//!
//! Skips, and says so, with no HIP runtime.

extern crate llmcuda_hip as cudarc;
extern crate llmcuda_hip as llmcuda_cuda;

#[path = "../../llmcuda-engine/tests/hgemm_differential.rs"]
mod shared;
