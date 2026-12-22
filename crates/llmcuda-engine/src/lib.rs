//! The llmcuda-rs engine: three workers, one router, one shared prefix cache.
//!
//! Three GPUs each hold a complete copy of the model, so any request can be
//! served by any worker and the answer is identical. Workers never touch each
//! other's device memory — no P2P, no NCCL, nothing crosses PCIe on the decode
//! path.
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
//! backend sees on the host.
//!
//! The engine proper — workers, forward pass, device state — is written
//! against the CUDA backend by name and is therefore the `cuda` feature.
//! Without it this crate is [`backends`] and the modules that never touch a
//! device: [`image`] and [`sampling`].
//!
//! ## What `cuda` is made of
//!
//! `cuda` is four features, and the source is gated on those rather than on
//! `cuda` itself:
//!
//! - `cuda-deps` links the crates the device-backed engine is written
//!   against. It gates no source.
//! - `device` is what needs a backend under the names `llmcuda_cuda` and
//!   `cudarc` and, of its kernel sets, only `inkling2_loop`'s:
//!   [`models::inkling2_loop`], and the orchestration around a device
//!   runtime.
//! - `qwen` is everything that needs more kernel sets than that:
//!   [`models::qwen35moe`] and the models on its runtime, the CUDA forwards
//!   of `qwen4exp` and `muse-glimmer`, and the drafters. Without it
//!   [`models::find`] refuses the models it leaves out.
//! - `inkling-vision` is `inkling2_loop`'s image input,
//!   [`models::inkling2_loop::vision`]. Without it a build has that module's
//!   types and no tower: loading one is an error.
//!
//! ## Where things are
//!
//! - [`models`]: a folder a model, and the registry of them.
//! - [`serving`]: the engine, the router, the workers and their device
//!   threads. It knows no model by name.
//! - [`cache`]: what is kept of sequences so that a later one need not
//!   compute it again.
//! - [`drafting`] and [`sampling`]: proposing tokens, and choosing them.

// The device-backed source names its backend twice: the backend crate, and
// the driver wrapper whose handle types it holds. A build that links another
// backend under the first name (`llmcuda-engine-hip`) takes the second from
// it too.
#[cfg(all(feature = "device", not(feature = "cuda-deps")))]
extern crate llmcuda_cuda as cudarc;

pub mod backends;
#[cfg(feature = "device")]
pub mod cache;
#[cfg(feature = "device")]
pub mod drafting;
pub mod image;
#[cfg(feature = "device")]
pub mod models;
// Device time by stage of the HIP forwards, which mark it.
pub mod sampling;
#[cfg(feature = "device")]
pub mod serving;
#[cfg(all(
    any(feature = "muse-hip", feature = "qwen4-hip"),
    not(feature = "qwen")
))]
mod stage_profile;
#[cfg(feature = "device")]
pub(crate) mod viewslice;

#[cfg(feature = "device")]
pub use cache::snapshots::{
    ResumeHold, SNAPSHOT_STATES_PER_SEQUENCE, SequenceSnapshot, SnapshotArenaSize, SnapshotSlots,
    StateError, snapshot_bytes_per_interval, snapshot_bytes_per_state,
};
#[cfg(feature = "qwen")]
pub use models::qwen35moe::state::SequenceState;
#[cfg(feature = "qwen")]
pub use models::qwen35moe::weights::{DeviceWeights, LoadError, LoadReport, TensorPlacement};
pub use sampling::{Sampler, SamplingParams};
#[cfg(feature = "device")]
pub use serving::decision::DecisionSpans;
#[cfg(feature = "device")]
pub use serving::engine::{Engine, EngineExecutionError, Placement, PlacementError};
#[cfg(feature = "device")]
pub use serving::router::{Routed, RouterConfig, RoutingError, WorkerLoad, route};
#[cfg(feature = "device")]
pub use serving::runtime::{
    DEFAULT_SNAPSHOT_SLOTS_PER_WORKER, DeviceStep, RuntimeConfig, RuntimeError,
};
#[cfg(feature = "device")]
pub use serving::worker::{ServingConfig, Speculation, Worker, WorkerExecutionError, WorkerId};
