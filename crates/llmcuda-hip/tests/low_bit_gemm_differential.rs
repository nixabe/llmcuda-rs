//! `llmcuda-engine`'s low-bit GEMM differential tests, run on the HIP backend: IQ2_S, Q2_0 and NVFP4 expert stacks through the grouped and the decode GEMM, against an oracle that decodes the formats on the host.
//!
//! The test source is the engine's own file; see `layer_ops_differential.rs`
//! for how one file serves both backends.
//!
//! Skips, and says so, with no HIP runtime.

extern crate llmcuda_hip as cudarc;
extern crate llmcuda_hip as llmcuda_cuda;

#[path = "../../llmcuda-engine/tests/low_bit_gemm_differential.rs"]
mod shared;
