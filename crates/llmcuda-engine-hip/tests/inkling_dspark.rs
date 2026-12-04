//! `llmcuda-engine`'s DSpark drafter tests: the hidden states the model
//! keeps for the drafter, and sliding context caches against ones that never
//! move — run on the HIP backend.
//!
//! The test source is the engine's own file. This package is that engine's
//! source built against HIP, so the file's names for the engine, the backend
//! and the driver wrapper are all this package's.
//!
//! Needs the model (`LLMCUDA_INKLING_MODEL`) and the drafter
//! (`LLMCUDA_DSPARK`), and for the first test a llama.cpp capture; skips,
//! and says so, without them or without a HIP runtime.

extern crate llmcuda_cuda as cudarc;
extern crate llmcuda_engine_hip as llmcuda_engine;

#[path = "../../llmcuda-engine/tests/inkling_dspark.rs"]
mod shared;
