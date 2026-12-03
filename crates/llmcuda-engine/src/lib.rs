//! The llmcuda-rs engine: three workers, one router, one shared prefix cache.
//!
//! Three GPUs each hold a complete copy of the model, so any request can be
//! served by any worker and the answer is identical. Workers never touch each
//! other's device memory — no P2P, no NCCL, nothing crosses PCIe on the decode
//! path.
//!
//! What makes them one engine rather than three servers lives entirely in this
//! crate: one admission path ([`Engine::place`]), one scoring function
//! ([`router`]), and one prefix radix tree shared across all three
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
//! backend sees on the host.
//!
//! The engine proper — workers, forward pass, device state — is written
//! against the CUDA backend by name and is therefore the `cuda` feature.
//! Without it this crate is [`backends`] and the modules that never touch a
//! device: [`decision`], [`image`] and [`sampling`].

pub mod backends;
#[cfg(feature = "cuda")]
pub mod block;
pub mod decision;
#[cfg(feature = "cuda")]
pub mod dflash;
#[cfg(feature = "cuda")]
pub mod engine;
#[cfg(feature = "cuda")]
pub mod forward;
pub mod image;
#[cfg(feature = "cuda")]
pub mod inkling;
#[cfg(feature = "cuda")]
pub(crate) mod prefix;
#[cfg(feature = "cuda")]
pub mod router;
#[cfg(feature = "cuda")]
pub mod runtime;
pub mod sampling;
#[cfg(feature = "cuda")]
pub mod speculative;
#[cfg(feature = "cuda")]
pub mod state;
#[cfg(feature = "cuda")]
pub(crate) mod viewslice;
#[cfg(feature = "cuda")]
pub mod vision;
#[cfg(feature = "cuda")]
pub mod weights;
#[cfg(feature = "cuda")]
pub mod worker;

pub use decision::DecisionSpans;
#[cfg(feature = "cuda")]
pub use engine::{Engine, EngineExecutionError, Placement, PlacementError};
#[cfg(feature = "cuda")]
pub use router::{Routed, RouterConfig, RoutingError, WorkerLoad, route};
#[cfg(feature = "cuda")]
pub use runtime::{
    DEFAULT_SNAPSHOT_SLOTS_PER_WORKER, DeviceRuntime, DeviceStep, RuntimeConfig, RuntimeError,
};
pub use sampling::{Sampler, SamplingParams};
#[cfg(feature = "cuda")]
pub use state::{
    ResumeHold, SNAPSHOT_STATES_PER_SEQUENCE, SequenceSnapshot, SequenceState, SnapshotArenaSize,
    SnapshotSlots, StateError, snapshot_bytes_per_interval, snapshot_bytes_per_state,
};
#[cfg(feature = "cuda")]
pub use weights::{DeviceWeights, LoadError, LoadReport, TensorPlacement};
#[cfg(feature = "cuda")]
pub use worker::{ServingConfig, Speculation, Worker, WorkerExecutionError, WorkerId};
