//! `nemochonk` on CUDA: the weights, a sequence's caches and states, and
//! the passes that advance it.
//!
//! **Passes.** A pass is consecutive positions of one sequence, a piece of
//! its prompt or a token and what is drafted after it (`verify`), or the next
//! token of each of a few sequences (`together`). One of at most
//! [`GEMV_MAX_ROWS`](llmcuda_cuda::kernels::nemo::GEMV_MAX_ROWS) rows
//! contracts on GEMVs over the activations' 22-bit planes, whose result for
//! a row does not depend on the rows beside it; a wider one on the
//! tensor-core GEMM with both operands in binary16 (`weights`). The
//! layers are one code for both.
//!
//! **Sequences.** Attention layers keep every position's key and value in
//! binary16 or q8_0 and its index key in binary16, 10 or 6.25 KiB a
//! position together; recurrent layers keep a fixed state (`state`).
//!
//! **Experts.** The routed experts run a (token, expert) pair at a time at
//! every width (`experts`).
//!
//! **Cards.** Everything named so far is one card's: all of the model's
//! layers, or some of them where several cards have one model (`cards`).
//!
//! **Host.** The embedding table stays in host memory: a pass reads a few
//! megabytes of it, and it is as large as 150,000 positions of the caches.
//! An image's rows, which take the place of embeddings, are there too.

mod cards;
mod dims;
mod embed;
mod ends;
mod experts;
mod halves;
mod joint;
mod kept;
mod layer;
pub(super) mod lent;
mod load;
mod mixer;
mod model;
mod mtp;
mod parts;
mod pass;
mod plan;
mod scratch;
mod sequence;
pub mod serve;
mod share;
mod state;
mod step;
mod sums;
mod together;
mod verify;
pub mod vision;
mod weights;

pub use cards::{HostRow, NemoCards};
pub(super) use joint::Joints;
pub use load::{Place, Upload};
pub use model::NemoModel;
pub use mtp::NemoMtp;
pub(super) use pass::Given;
pub use pass::{Chosen, NemoPass, Tap};
pub use sequence::{NemoSave, NemoSequence};
pub(super) use state::UNREAD_ROWS;
pub use state::{NemoCheckpoint, NemoState};

use super::{NemoError, Res, err};

impl From<cudarc::driver::DriverError> for NemoError {
    fn from(e: cudarc::driver::DriverError) -> Self {
        err(e)
    }
}

impl From<llmcuda_cuda::CommError> for NemoError {
    fn from(e: llmcuda_cuda::CommError) -> Self {
        err(e)
    }
}

impl From<llmcuda_cuda::kernels::inkling::InklingError> for NemoError {
    fn from(e: llmcuda_cuda::kernels::inkling::InklingError) -> Self {
        err(e)
    }
}
