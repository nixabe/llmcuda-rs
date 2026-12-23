//! Drafting tokens for a target model to verify.

#[cfg(feature = "cuda")]
pub mod dflash;
pub(crate) mod dflash2;
#[cfg(feature = "cuda")]
pub mod speculative;
