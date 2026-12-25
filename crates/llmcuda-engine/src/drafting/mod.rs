//! Drafting tokens for a target model to verify.

#[cfg(feature = "cuda")]
pub mod dflash;
pub(crate) mod dflash2;
mod drafter;
#[cfg(feature = "cuda")]
pub mod length;
#[cfg(feature = "cuda")]
pub mod speculative;

pub(crate) use drafter::{DraftTally, Drafter, rows_kept};
pub use drafter::{Kept, Wanted};
