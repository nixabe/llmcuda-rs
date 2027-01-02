//! `nemochonk` (NemoChonk Nano 95B A7B): recurrent layers of a delta rule
//! that updates three times a token, eight layers of sparse attention, and
//! routed experts in a narrow latent space, over three residual streams.
//!
//! The CPU reference is `llmcuda_kernels::nemochonk`, whose module page
//! draws a layer out. It runs on CUDA only, on one card or split by layer
//! over several.

pub mod cuda;
pub(super) mod input;
mod layers;
pub(super) mod spec;

pub use layers::{Takes, sequence_takes};

/// Something the `nemochonk` forward could not do.
#[derive(Debug)]
pub struct NemoError(pub String);

impl core::fmt::Display for NemoError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl core::error::Error for NemoError {}

impl From<NemoError> for crate::serving::runtime::RuntimeError {
    fn from(error: NemoError) -> Self {
        Self::Model(llmcuda_model::nemochonk::ARCHITECTURE, error.0)
    }
}

fn err(e: impl core::fmt::Display) -> NemoError {
    NemoError(e.to_string())
}

type Res<T> = Result<T, NemoError>;
