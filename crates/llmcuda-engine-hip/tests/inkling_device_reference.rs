//! `llmcuda-engine`'s `inkling2_loop` device forward against the CPU
//! reference, every layer application and the logits — run on the HIP
//! backend.
//!
//! The test source is the engine's own file. This package is that engine's
//! source built against HIP, so the file's names for the engine and the
//! backend are this package's.
//!
//! Needs the model (`LLMCUDA_INKLING_MODEL`); skips, and says so, without
//! it or without a HIP runtime.

extern crate llmcuda_engine_hip as llmcuda_engine;

#[path = "../../llmcuda-engine/tests/inkling_device_reference.rs"]
mod shared;
