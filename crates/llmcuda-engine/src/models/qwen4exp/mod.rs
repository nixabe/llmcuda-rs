//! `qwen4exp` (Qwen4-35B-A3B): one model, a forward a backend.
//!
//! The two forwards have one API — `Qwen4Model`, `Qwen4Pass`,
//! `Qwen4State` — and differ in what their layers launch:
//!
//! - `cuda` reaches its projections, attention and
//!   experts through the engine's blocks (`models::qwen35moe::block`), tuned for
//!   Turing.
//! - `hip` reads every
//!   weight in the file's own block layout through `llmcuda_hip`'s `gq`
//!   products, sized for one 16 GiB card.
//!
//! Neither runs the other's kernels: each backend lacks the other's kernel
//! sets, and the two serve different quants.
//!
//! What does not depend on the forward is written against that API and
//! built as a child of each: the serving runtime (`serve`), a sequence's
//! host checkpoint (`checkpoint.rs`), its MTP state and the draft window's
//! copy of it (`mtp_state.rs`), the checks its images pass
//! (`placements.rs`), and the vision tower (`tower.rs`). The forwards give these
//! the few fields they read `pub(super)`.

#[cfg(any(feature = "cuda", feature = "hip"))]
mod left;
#[cfg(any(feature = "cuda", feature = "hip"))]
mod recent;
pub(super) mod spec;

#[cfg(feature = "cuda")]
pub mod cuda;
#[cfg(feature = "hip")]
pub mod hip;

/// Something went wrong loading or running Qwen4.
#[derive(Debug)]
pub struct Qwen4Error(pub String);

impl std::fmt::Display for Qwen4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Qwen4Error {}

impl From<Qwen4Error> for crate::serving::runtime::RuntimeError {
    fn from(error: Qwen4Error) -> Self {
        Self::Model(llmcuda_model::qwen4::ARCHITECTURE, error.0)
    }
}

fn err(e: impl std::fmt::Display) -> Qwen4Error {
    Qwen4Error(e.to_string())
}

/// Where the n-gram table's rows are read from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngramPlacement {
    /// The whole table in device memory; on CUDA rows are gathered and
    /// dequantized by a kernel. The HIP build has no room for it beside
    /// the rest of the weights on the card it targets, and reads the table
    /// from host memory instead, as [`Self::Host`].
    Device,
    /// The whole table copied into host memory; rows are dequantized on the
    /// host and uploaded, `heads * row_dim` floats a position. On CUDA the
    /// copy is page-locked, because an ordinary copy is the kernel's to
    /// swap out, and it does: loading 35 GB through a 31 GB host left 1 GiB
    /// of an unlocked table in swap, and the first prompt to hash into it
    /// prefilled at a quarter of the speed of the second.
    Host,
    /// Rows read through the file's memory mapping, and so from the page
    /// cache or the disk.
    Mapped,
}
