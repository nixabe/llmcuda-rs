//! `qwen4exp` (Qwen4-35B-A3B): one model, a forward a backend.
//!
//! The two forwards have one API — [`Qwen4Model`], [`Qwen4Pass`],
//! [`Qwen4State`] — and differ in what their layers launch:
//!
//! - `cuda/` (feature `qwen`) reaches its projections, attention and
//!   experts through the engine's blocks ([`crate::models::qwen35moe::block`]), tuned for
//!   Turing.
//! - `hip/` (feature `qwen4-hip`, on in `llmcuda-engine-hip`) reads every
//!   weight in the file's own block layout through `llmcuda_hip`'s `gq`
//!   products, sized for one 16 GiB card.
//!
//! Neither runs the other's kernels: each backend lacks the other's kernel
//! sets, and the two serve different quants. Exactly one is built; the
//! `cuda` one if both features are on.
//!
//! What does not depend on the forward is here, written against that API:
//! the serving runtime (`serve.rs`), a sequence's host checkpoint
//! ([`Qwen4Checkpoint`]), its MTP state and the draft window's copy of it
//! (`mtp.rs`), the checks its images pass (`images.rs`), and the vision
//! tower (`tower.rs`). The forwards give these
//! the few fields they read `pub(super)`.

mod checkpoint;
mod images;
mod mtp;
pub(crate) mod serve;
pub(super) mod spec;
mod tower;

#[cfg(feature = "qwen")]
mod cuda;
#[cfg(feature = "qwen")]
pub use cuda::*;

#[cfg(all(feature = "qwen4-hip", not(feature = "qwen")))]
mod hip;
#[cfg(all(feature = "qwen4-hip", not(feature = "qwen")))]
pub use hip::*;

pub use checkpoint::Qwen4Checkpoint;

/// Something went wrong loading or running Qwen4.
#[derive(Debug)]
pub struct Qwen4Error(pub String);

impl std::fmt::Display for Qwen4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Qwen4Error {}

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
