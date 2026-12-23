//! The `inkling2_loop` forward pass (Inkling 2 Mini) on one device.
//!
//! [`InklingModel`] holds the weights, [`InklingState`] one sequence's
//! attention caches and short-convolution carries, and [`InklingPass`] the
//! scratch for a fixed number of rows. A pass runs *segments*: runs of
//! consecutive positions, each of one sequence. A prefill chunk is one
//! segment of many rows; a batched decode step is one row from each of
//! several sequences. Everything a row does with weights runs over all rows
//! at once; only what reads or writes a sequence's own state (the
//! convolutions, the cache append, attention) runs per segment.
//!
//! The arithmetic follows `llmcuda_kernels::inkling`, which is held to a
//! llama.cpp capture; `tests/inkling_forward.rs` holds this module to the
//! same capture.
//! Contractions run on the fp16 tensor cores ([`HgemmKernels`]): activations
//! are rounded to binary16 and weights to the binary16 of their stored value
//! (exact for NVFP4 and for bf16 in range), with fp32 accumulation. The
//! router's logits alone stay fp32 end to end, as llama.cpp keeps them.

mod decode;
pub mod dspark;
mod error;
mod layer;
mod loader;
mod memory;
mod model;
mod pass;
mod profile;
mod run;
pub(crate) mod serve;
mod snapshot;
mod state;
pub mod vision;
mod weights;

pub use decode::InklingDecode;
pub use error::InklingRunError;
use error::{Res, bad};
use loader::Loader;
pub use memory::Arena;
use memory::{Buf, Carve, family};
pub use model::InklingModel;
pub use pass::{GivenRows, InklingPass, Segment};
use profile::Profile;
pub use state::InklingState;
use state::SlotState;
use weights::{Dense, ExpertStack, Experts, Matrix};

use super::device;
