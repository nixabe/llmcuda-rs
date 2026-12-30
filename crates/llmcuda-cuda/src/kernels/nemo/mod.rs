//! Launchers for the `nemochonk` kernels (NemoChonk Nano 95B A7B).
//!
//! At prefill width the model's contractions run on [`super::hgemm`]; what
//! is here is the decode-width products over the formats
//! [`super::muse`]'s GEMV does not read, and everything between the
//! contractions. The CPU references are `llmcuda_kernels::nemochonk`,
//! `llmcuda_kernels::norm` and `llmcuda_kernels::quant`; each method names
//! what it computes. Shapes are row-major `[rows][width]` unless said
//! otherwise.
//!
//! CUDA only: nothing here goes through `crate::dev`'s other backends.

mod attention;
mod deep;
mod delta;
mod draft;
mod each;
mod few;
mod kernels;
mod last;
mod plain;
mod products;
mod rows;
mod stack;
mod step;
mod wired;

pub use attention::{Attend, CacheRow, HEAD_DIM, INDEX_DIM, INDEX_HEADS, KeyValue, Q_HEADS};
pub use delta::{
    DELTA_KEY, DELTA_RECORD, DELTA_STEPS, DELTA_VALUE, DeltaCarried, DeltaGate, DeltaInputs,
    DeltaKept, DeltaRates, DeltaRun, DeltaWeights,
};
pub use draft::{SURE_PART, SurePart, surest};
pub use each::RowAt;
pub use few::HalfWalk;
pub use kernels::NemoKernels;
pub use last::{LastProduct, Made};
pub use plain::PLAIN_ROWS;
pub use products::{GEMV_MAX_ROWS, NemoWeight};
pub use rows::{BlockOutput, MAX_ROW, StreamRead, StreamWrite};
pub use stack::{STACK_BLOCK, STACK_RUNS, StackRun, StackWeight, TAKEN_RUNS, TakenRun, WiredRun};
pub use step::{Between, WiredOutput};
