//! `muse-glimmer` (Muse Glimmer 1.5): one model, a forward a backend.
//!
//! The forward is `cuda/` (feature `qwen`): [`MuseModel`], [`MusePass`],
//! [`MuseState`], [`MuseCheckpoint`]. It reads its matrices in Q4_K or
//! IQ4_XS, stacks a layer's input projections at load, and contracts them
//! on its own tensor-core and `dp4a` kernels (`llmcuda_cuda::kernels::muse`),
//! tuned for Turing. It carries the DFlash2 drafter.
//!
//! What does not depend on the forward is here, written against that API:
//! the serving runtime (`serve.rs`) and the error type. The CPU reference
//! is `llmcuda_kernels::muse`; `docs/MODEL.md` has the model's delta from
//! the Qwen family.

pub mod serve;

#[cfg(feature = "qwen")]
mod cuda;
#[cfg(feature = "qwen")]
pub use cuda::*;

/// Something the `muse-glimmer` forward could not do.
#[derive(Debug)]
pub struct MuseError(pub String);

impl core::fmt::Display for MuseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl core::error::Error for MuseError {}

fn err(e: impl core::fmt::Display) -> MuseError {
    MuseError(e.to_string())
}

type Res<T> = Result<T, MuseError>;
