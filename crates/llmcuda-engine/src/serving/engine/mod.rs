//! The engine: three workers, one router, one shared prefix tree.
//!
//! This is the type that makes three GPUs one engine rather than three
//! independent servers. The whole of that difference lives here and in
//! [`crate::serving::router`] — below this layer, workers are entirely independent and
//! never touch each other's device memory.

mod error;
mod fleet;
mod place;
mod status;
mod step;
#[cfg(test)]
mod tests;

pub use error::{EngineExecutionError, PlacementError, StepFailure};
pub use fleet::{Engine, WorkerPlan};
pub use place::Placement;
pub use status::WorkerStatus;
