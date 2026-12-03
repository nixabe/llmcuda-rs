//! `llmcuda-engine`'s `inkling2_loop` serving tests: requests through the engine, prefix resume, and speculation against plain decoding — run on the HIP backend.
//!
//! The test source is the engine's own file. This package is that engine's
//! source built against HIP, so the file's names for the engine, the backend
//! and the driver wrapper are all this package's.
//!
//! Needs the model (`LLMCUDA_INKLING_MODEL`); skips, and says so, without
//! it or without a HIP runtime.

extern crate llmcuda_cuda as cudarc;
extern crate llmcuda_engine_hip as llmcuda_engine;

#[path = "../../llmcuda-engine/tests/inkling_serve.rs"]
mod shared;
