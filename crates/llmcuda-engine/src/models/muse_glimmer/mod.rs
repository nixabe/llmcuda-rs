//! `muse-glimmer` (Muse Glimmer 1.5): one model, a forward a backend.
//!
//! The two forwards have one API — `MuseModel`, `MusePass`,
//! `MuseState`, `MuseCheckpoint` — and differ in what their layers
//! launch:
//!
//! - `cuda` reads its matrices in Q4_K or IQ4_XS, stacks
//!   a layer's input projections at load, and contracts them on its own
//!   tensor-core and `dp4a` kernels (`llmcuda_cuda::kernels::muse`), tuned
//!   for Turing. It carries the DFlash2 drafter.
//! - `hip` reads every matrix in the file's own block layout through `llmcuda_hip`'s `gq`
//!   products, one product a projection in its own format, sized for one
//!   16 GiB card: the quants that fit one mix IQ2_S, IQ3_XXS, IQ3_S and the
//!   K formats within a layer. Its attention and row kernels are
//!   `gq::GqMuse`. Its DFlash2 drafter runs on the same
//!   products.
//!
//! Neither runs the other's kernels.
//!
//! What does not depend on the forward is written against that API and
//! built as a child of each: the serving runtime (`serve`) and the
//! sequence's save (`save.rs`). The CPU reference
//! is `llmcuda_kernels::muse`; `docs/MODEL.md` has the model's delta from
//! the Qwen family.

pub(super) mod input;
pub(super) mod spec;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "hip")]
pub mod hip;

/// Something the `muse-glimmer` forward could not do.
#[derive(Debug)]
pub struct MuseError(pub String);

impl core::fmt::Display for MuseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.0)
    }
}

impl core::error::Error for MuseError {}

impl From<MuseError> for crate::serving::runtime::RuntimeError {
    fn from(error: MuseError) -> Self {
        Self::Model(llmcuda_model::muse::ARCHITECTURE, error.0)
    }
}

fn err(e: impl core::fmt::Display) -> MuseError {
    MuseError(e.to_string())
}

type Res<T> = Result<T, MuseError>;

/// Refuse a model of `model` tokens in a pass whose rows of logits are for
/// `pass`: they would be left, and read, at the wrong places.
fn same_vocab(pass: usize, model: usize) -> Res<()> {
    if pass != model {
        return Err(err(format!(
            "a pass for a vocabulary of {pass}, and the model's is {model}"
        )));
    }
    Ok(())
}
