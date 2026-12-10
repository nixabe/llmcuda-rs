//! `llmcuda-engine`'s DFlash2 glue-kernel differential tests, run on the
//! HIP backend, which is the one the drafter serves on. The kernels are the
//! CUDA launcher's own source, which is plain dialect and compiles here as
//! it is.
//!
//! The test source is the engine's own file; see `layer_ops_differential.rs`
//! for how one file serves both backends.
//!
//! Skips, and says so, with no HIP runtime.

extern crate llmcuda_hip as cudarc;
extern crate llmcuda_hip as llmcuda_cuda;

#[path = "../../llmcuda-engine/tests/dflash2_kernels_differential.rs"]
mod shared;
