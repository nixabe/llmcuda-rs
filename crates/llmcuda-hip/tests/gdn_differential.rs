//! `llmcuda-engine`'s Gated DeltaNet decode-step differential tests, run on
//! the HIP backend against the C++ renderings of `device-kernels/src/gdn.rs`.
//!
//! The test source is the engine's own file; see `layer_ops_differential.rs`
//! for how one file serves both backends.
//!
//! Skips, and says so, with no HIP runtime.

extern crate llmcuda_hip as cudarc;
extern crate llmcuda_hip as llmcuda_cuda;

#[path = "../../llmcuda-engine/tests/gdn_differential.rs"]
mod shared;
