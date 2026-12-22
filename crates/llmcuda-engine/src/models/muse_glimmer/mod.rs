//! `muse-glimmer` (Muse Glimmer 1.5): one model, a forward a backend.
//!
//! The two forwards have one API — [`MuseModel`], [`MusePass`],
//! [`MuseState`], [`MuseCheckpoint`] — and differ in what their layers
//! launch:
//!
//! - `cuda/` (feature `qwen`) reads its matrices in Q4_K or IQ4_XS, stacks
//!   a layer's input projections at load, and contracts them on its own
//!   tensor-core and `dp4a` kernels (`llmcuda_cuda::kernels::muse`), tuned
//!   for Turing. It carries the DFlash2 drafter.
//! - `hip/` (feature `muse-hip`, on in `llmcuda-engine-hip`) reads every
//!   matrix in the file's own block layout through `llmcuda_hip`'s `gq`
//!   products, one product a projection in its own format, sized for one
//!   16 GiB card: the quants that fit one mix IQ2_S, IQ3_XXS, IQ3_S and the
//!   K formats within a layer. Its attention and row kernels are
//!   `gq::GqMuse`. Its DFlash2 drafter ([`dflash2`]) runs on the same
//!   products.
//!
//! Neither runs the other's kernels. Exactly one is built; the `cuda` one
//! if both features are on.
//!
//! What does not depend on the forward is here, written against that API:
//! the serving runtime (`serve.rs`) and the error type. The CPU reference
//! is `llmcuda_kernels::muse`; `docs/MODEL.md` has the model's delta from
//! the Qwen family.

use std::sync::Arc;

use cudarc::driver::CudaStream;

use crate::cache::{Saved, SequenceSave};

pub(super) mod input;
pub mod serve;
pub(super) mod spec;

#[cfg(feature = "qwen")]
mod cuda;
#[cfg(feature = "qwen")]
pub use cuda::*;

#[cfg(all(feature = "muse-hip", not(feature = "qwen")))]
mod hip;
#[cfg(all(feature = "muse-hip", not(feature = "qwen")))]
pub use hip::*;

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

impl SequenceSave for MuseState {
    type With<'a> = (&'a Arc<CudaStream>, &'a MuseModel);
    type Saved = MuseCheckpoint;
    type Error = MuseError;

    fn position(&self) -> usize {
        MuseState::position(self)
    }

    fn max_seq(&self) -> usize {
        MuseState::max_seq(self)
    }

    fn save(
        &self,
        (stream, model): Self::With<'_>,
        into: &mut MuseCheckpoint,
    ) -> Result<(), MuseError> {
        MuseState::save(self, stream, model, into)
    }

    fn restore(
        &mut self,
        (stream, model): Self::With<'_>,
        from: &MuseCheckpoint,
    ) -> Result<(), MuseError> {
        self.rewind(stream, model, from)
    }

    /// Within the rings' slack.
    fn go_back(&mut self, (_, model): Self::With<'_>, position: usize) -> Result<(), MuseError> {
        if self.rewind_in_place(model, position) {
            Ok(())
        } else {
            Err(err("a resume past the rings' slack"))
        }
    }
}

impl Saved for MuseCheckpoint {
    fn position(&self) -> usize {
        MuseCheckpoint::position(self)
    }
}
