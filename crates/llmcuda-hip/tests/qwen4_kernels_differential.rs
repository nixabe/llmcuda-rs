//! `llmcuda-engine`'s `qwen4exp` kernel differential tests, run on the HIP
//! backend against the C++ renderings of `device-kernels/src/qwen4.rs`.
//!
//! The test source is the engine's own file; see `layer_ops_differential.rs`
//! for how one file serves both backends.
//!
//! Skips, and says so, with no HIP runtime.

extern crate llmcuda_hip as cudarc;
extern crate llmcuda_hip as llmcuda_cuda;

#[path = "../../llmcuda-engine/tests/qwen4_kernels_differential.rs"]
mod shared;
