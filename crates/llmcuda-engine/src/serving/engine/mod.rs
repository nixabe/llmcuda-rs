//! The engine: three workers, one router, one shared prefix tree.
//!
//! This is the type that makes three GPUs one engine rather than three
//! independent servers. The whole of that difference lives here and in
//! [`crate::serving::router`] — below this layer, workers are entirely independent and
//! never touch each other's device memory.

mod error;
mod fleet;
mod place;
mod step;
#[cfg(test)]
mod tests;

#[cfg(test)]
use crate::cache::prefix::SequenceChain;
#[cfg(test)]
use crate::serving::router::RouterConfig;
#[cfg(test)]
use crate::serving::worker::{DeviceId, WorkerId};
pub use error::{EngineExecutionError, PlacementError};
pub use fleet::{Engine, WorkerPlan};
#[cfg(test)]
use llmcuda_cache::config::CacheConfig;
#[cfg(test)]
use llmcuda_sched::config::SchedulerConfig;
#[cfg(test)]
use llmcuda_sched::error::AdmissionError;
#[cfg(test)]
use llmcuda_sched::request::{NewRequest, RequestId};
pub use place::Placement;
