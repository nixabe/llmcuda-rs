//! A single worker: one GPU, one cache pool, one scheduler. For a model split
//! over several GPUs it is those, with still one of the others.
//!
//! Workers are symmetric. Each has a complete copy of the model, so any
//! request can be served by any worker and the answer is identical. What
//! differs between them is only cost — what they already have cached and how
//! loaded they are — which is what [`crate::serving::router`] scores.
//!
//! Workers never touch each other's device memory. Between them there is no
//! P2P, no NCCL, and nothing crosses PCIe on the decode path. What makes them one engine is the shared
//! prefix tree above them, not any device-level coupling.
//!
//! A worker is initially host-only so routing and admission tests need no GPU.
//! [`Worker::bind_device`] installs the CUDA half: context, stream, resident
//! weights, fixed serving shapes and per-request sequence states.

mod admission;
#[cfg(test)]
mod ahead_tests;
mod config;
mod error;
mod host;
mod images;
#[cfg(test)]
mod images_tests;
mod step;
#[cfg(test)]
mod tests;

pub use config::{DeviceId, Devices, ServingConfig, Speculation, WorkerId};
pub use error::WorkerExecutionError;
pub use host::Worker;
pub(crate) use images::RecentRows;
#[cfg(test)]
use llmcuda_cache::config::CacheConfig;
#[cfg(test)]
use llmcuda_model::ModelConfig;
#[cfg(test)]
use llmcuda_sched::config::SchedulerConfig;
#[cfg(test)]
use llmcuda_sched::request::{NewRequest, RequestId};
