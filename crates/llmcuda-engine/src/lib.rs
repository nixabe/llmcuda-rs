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
//!
//! ## What `cuda` is made of
//!
//! `cuda` is four features, and the source is gated on those rather than on
//! `cuda` itself:
//!
//! - `cuda-deps` links the crates the device-backed engine is written
//!   against. It gates no source.
//! - `device` is what needs a backend under the names `llmcuda_cuda` and
//!   `cudarc` and, of its kernel sets, only `inkling2_loop`'s: [`inkling`],
//!   and the orchestration around a device runtime — [`engine`], [`router`],
//!   [`worker`], the command handle in [`runtime`] and the snapshot arena in
//!   [`state`].
//! - `qwen` is everything that needs more kernel sets than that: [`forward`],
//!   [`block`], [`dflash`], [`speculative`], [`weights`], [`vision`], and the
//!   Qwen-family halves of [`runtime`] and [`state`]. Without it
//!   `serving::DeviceRuntimeHandle::spawn` refuses any model but
//!   `inkling2_loop`.
//! - `inkling-vision` is `inkling2_loop`'s image input, [`inkling::vision`].
//!   Without it a build has that module's types and no tower: loading one is
//!   an error. Its tower runs on the vision kernel set and reports through
//!   [`vision`]'s error type, so it brings [`vision`] with it.

// The device-backed source names its backend twice: the backend crate, and
// the driver wrapper whose handle types it holds. A build that links another
// backend under the first name (`llmcuda-engine-hip`) takes the second from
// it too.
#[cfg(all(feature = "device", not(feature = "cuda-deps")))]
extern crate llmcuda_cuda as cudarc;

pub mod backends;
#[cfg(feature = "qwen")]
pub mod block;
#[cfg(feature = "device")]
pub(crate) mod cache;
pub mod decision;
#[cfg(feature = "qwen")]
pub mod dflash;
#[cfg(feature = "device")]
pub mod engine;
#[cfg(feature = "qwen")]
pub mod forward;
pub mod image;
#[cfg(feature = "device")]
pub mod inkling;
#[cfg(feature = "device")]
pub mod models;
#[cfg(feature = "device")]
pub(crate) mod prefix;
// Device time by stage of the HIP forwards, which mark it.
#[cfg(all(
    any(feature = "muse-hip", feature = "qwen4-hip"),
    not(feature = "qwen")
))]
mod stage_profile;
// `muse-glimmer`: the CUDA forward with `qwen`, the HIP one with `muse-hip`.
#[cfg(any(feature = "qwen", feature = "muse-hip"))]
pub mod muse;
// `qwen4exp`: the CUDA forward with `qwen`, the HIP one with `qwen4-hip`.
#[cfg(any(feature = "qwen", feature = "qwen4-hip"))]
pub mod qwen4;
#[cfg(feature = "device")]
pub mod router;
#[cfg(feature = "device")]
pub mod runtime;
pub mod sampling;
#[cfg(feature = "device")]
pub(crate) mod serving;
#[cfg(feature = "qwen")]
pub mod speculative;
#[cfg(feature = "device")]
pub mod state;
#[cfg(feature = "device")]
pub(crate) mod viewslice;
#[cfg(any(feature = "qwen", feature = "inkling-vision", feature = "qwen4-hip"))]
pub mod vision;
#[cfg(feature = "qwen")]
pub mod weights;
#[cfg(feature = "device")]
pub mod worker;

pub use decision::DecisionSpans;
#[cfg(feature = "device")]
pub use engine::{Engine, EngineExecutionError, Placement, PlacementError};
#[cfg(feature = "device")]
pub use router::{Routed, RouterConfig, RoutingError, WorkerLoad, route};
#[cfg(feature = "device")]
pub use runtime::{DEFAULT_SNAPSHOT_SLOTS_PER_WORKER, DeviceStep, RuntimeConfig, RuntimeError};
pub use sampling::{Sampler, SamplingParams};
#[cfg(feature = "qwen")]
pub use state::SequenceState;
#[cfg(feature = "device")]
pub use state::{
    ResumeHold, SNAPSHOT_STATES_PER_SEQUENCE, SequenceSnapshot, SnapshotArenaSize, SnapshotSlots,
    StateError, snapshot_bytes_per_interval, snapshot_bytes_per_state,
};
#[cfg(feature = "qwen")]
pub use weights::{DeviceWeights, LoadError, LoadReport, TensorPlacement};
#[cfg(feature = "device")]
pub use worker::{ServingConfig, Speculation, Worker, WorkerExecutionError, WorkerId};
