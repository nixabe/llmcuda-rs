//! Harness-side adapters for calls returned by the inference server, and the
//! server's command line for programs that launch it.
pub mod agent;
#[cfg(feature = "cli")]
pub mod cli;
pub mod sandbox;
#[cfg(feature = "cli")]
pub mod size;
