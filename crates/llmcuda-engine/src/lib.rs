//! The llmcuda-rs engine: three workers, one router, one shared prefix cache.
//!
//! Three GPUs each hold a complete copy of the model, so any request can be
//! served by any worker and the answer is identical. Workers never touch each
//! other's device memory — no P2P, no NCCL, nothing crosses PCIe on the decode
//! path. A model that can be split may instead be one copy over the several
//! cards of a worker ([`serving::worker::Devices`]), which do.
//!
//! What makes them one engine rather than three servers lives entirely in this
//! crate: one admission path ([`Engine::place`]), one scoring function
//! ([`serving::router`]), and one prefix radix tree shared across all three
//! ([`Engine::prefix_tree`]). That last one is the project's only unqualified
//! architectural claim — see `docs/ARCHITECTURE.md`.
//!
//! Workers retain a host-only construction path so scheduling and routing stay
//! testable without CUDA. [`Worker::bind_device`] adds the serving runtime and
//! [`Worker::step_device`] executes scheduler batches on that worker's card.
//!
//! ## Device backends
//!
//! Which accelerators the crate can reach is chosen at build time, one
//! feature a backend: `cuda` (on by default) and `hip`. They are independent
//! and may both be on; [`backends`] reports what a build holds and what each
//! backend sees on the host. Which of them a worker is on is its
//! [`DeviceId`]'s to say, so one engine may have workers on both.
//!
//! What serves a model on a backend is in the model's folder, in a module
//! named after the backend, which names that backend's crate directly. A
//! source both run is compiled as a child of both modules: see `device`.
//! With neither feature this crate is [`backends`] and the modules that
//! never touch a device: [`image`] and [`sampling`].
//!
//! ## Where things are
//!
//! - [`models`]: a folder a model, and the registry of them.
//! - [`serving`]: the engine, the router, the workers and their device
//!   threads. It knows no model by name.
//! - [`cache`]: what is kept of sequences so that a later one need not
//!   compute it again.
//! - [`drafting`] and [`sampling`]: proposing tokens, and choosing them.

// A source that both backends run is a module of each: see `device`.
#![allow(clippy::duplicate_mod)]

pub mod backends;
#[cfg(feature = "device")]
pub mod cache;
#[cfg(feature = "device")]
pub(crate) mod device;
#[cfg(feature = "device")]
pub mod drafting;
pub mod image;
#[cfg(feature = "device")]
pub mod models;
pub mod sampling;
#[cfg(feature = "device")]
pub mod serving;
// Device time by stage of the HIP forwards, which mark it.
#[cfg(feature = "hip")]
mod stage_profile;

#[cfg(feature = "device")]
pub use cache::snapshots::{
    ResumeHold, SNAPSHOT_STATES_PER_SEQUENCE, SequenceSnapshot, SnapshotArenaSize, SnapshotSlots,
    StateError, snapshot_bytes_per_interval, snapshot_bytes_per_state,
};
#[cfg(feature = "cuda")]
pub use models::qwen35moe::state::SequenceState;
#[cfg(feature = "cuda")]
pub use models::qwen35moe::weights::{DeviceWeights, LoadError, LoadReport, TensorPlacement};
pub use sampling::{Sampler, SamplingParams};
#[cfg(feature = "device")]
pub use serving::board::Totals;
#[cfg(feature = "device")]
pub use serving::decision::DecisionSpans;
#[cfg(feature = "device")]
pub use serving::engine::{
    Engine, EngineExecutionError, Placement, PlacementError, StepFailure, WorkerPlan, WorkerStatus,
};
#[cfg(feature = "device")]
pub use serving::router::{Candidate, Resume, RoutingError};
#[cfg(feature = "device")]
pub use serving::runtime::{
    DEFAULT_SNAPSHOT_SLOTS_PER_WORKER, DeviceStep, RuntimeConfig, RuntimeError,
};
#[cfg(feature = "device")]
pub use serving::worker::{
    DeviceId, Devices, ServingConfig, Speculation, Worker, WorkerExecutionError, WorkerId,
};
