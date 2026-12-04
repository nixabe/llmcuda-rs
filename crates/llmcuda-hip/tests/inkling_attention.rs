//! `llmcuda-engine`'s Inkling attention tests, run on the HIP backend.
//!
//! The test source is the engine's own file; see `layer_ops_differential.rs`
//! for how one file serves both backends.
//!
//! Skips, and says so, with no HIP runtime.

extern crate llmcuda_hip as cudarc;
extern crate llmcuda_hip as llmcuda_cuda;

#[path = "../../llmcuda-engine/tests/inkling_attention.rs"]
mod shared;
