//! `nemochonk` (NemoChonk Nano 95B A7B): recurrent layers of a delta rule
//! that updates three times a token, eight layers of sparse attention, and
//! routed experts in a narrow latent space, over three residual streams.
//!
//! The CPU reference is `llmcuda_kernels::nemochonk`, whose module page
//! draws a layer out. It runs on CUDA only.

pub mod cuda;

/// Something the `nemochonk` forward could not do.
#[derive(Debug)]
pub struct NemoError(pub String);

impl core::fmt::Display for NemoError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl core::error::Error for NemoError {}

fn err(e: impl core::fmt::Display) -> NemoError {
    NemoError(e.to_string())
}

type Res<T> = Result<T, NemoError>;
