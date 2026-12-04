//! `llmcuda-engine`'s `vision_differential` tests, run on the HIP backend.
//!
//! The test source is the engine's own file. This package is that engine's
//! source built against HIP, so the file's names for the engine, the backend
//! and the driver wrapper are all this package's.
//!
//! Skips, and says so, without a HIP runtime or the files it names.

extern crate llmcuda_cuda as cudarc;
extern crate llmcuda_engine_hip as llmcuda_engine;

#[path = "../../llmcuda-engine/tests/vision_differential.rs"]
mod shared;
