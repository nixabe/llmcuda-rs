//! `llmcuda-engine`'s layer-op differential tests, run on the HIP backend.
//!
//! The test source is the engine's own file, unmodified: it names the CUDA
//! crate and the driver wrapper, and here both names are this crate, whose
//! root carries the same paths for exactly this purpose (see the note in
//! `src/lib.rs`). So one set of references, tolerances and launch shapes
//! gates the kernels on both backends.
//!
//! Skips, and says so, with no HIP runtime.

extern crate llmcuda_hip as cudarc;
extern crate llmcuda_hip as llmcuda_cuda;

#[path = "../../llmcuda-engine/tests/layer_ops_differential.rs"]
mod shared;
