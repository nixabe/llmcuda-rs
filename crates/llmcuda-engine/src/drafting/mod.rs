//! Drafting tokens for a target model to verify.

#[cfg(feature = "cuda")]
pub mod dflash;
#[cfg(feature = "cuda")]
pub mod speculative;
