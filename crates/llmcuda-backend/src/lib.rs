//! The device backend contract.
//!
//! Everything the engine asks of an accelerator, stated without naming the
//! driver that answers: open a device, order work on a stream, own device
//! memory, load and launch kernels, time a span, capture a stream into a
//! replayable graph, and call a library GEMM. `llmcuda-cuda` implements it
//! over the CUDA driver; nothing in this crate links a driver or knows one
//! exists.
//!
//! ## Shape
//!
//! [`Backend`] is the required core — device, stream, allocation, kernel
//! launch and events. Two things a backend may not have are separate traits
//! over it, so their absence is a missing `impl` rather than a runtime
//! refusal:
//!
//! - [`GraphCapture`] — record a stream and replay it.
//! - [`Gemm`] — a vendor library matrix multiply.
//!
//! [`Collective`] is apart from both: what one device of several that share
//! a model asks of the others. A backend without it serves a model whole on
//! each device.
//!
//! Every handle is an associated type, and every operation an associated
//! function taking the handles it needs. Code written against the contract is
//! generic over `B: Backend` and monomorphized: no trait object and no
//! indirect call sits on a launch path, and a backend is free to make its
//! handles the types it already has.
//!
//! ## What the contract fixes
//!
//! - **Ordering is by submission.** Work on one stream runs in the order it
//!   was submitted. A backend adds no ordering of its own between streams;
//!   two streams touching one buffer are the caller's to order. Graph capture
//!   depends on this — a backend that inserted its own waits would record
//!   them.
//! - **Kernel source is one dialect.** [`Backend::compile`] takes device C++
//!   (`extern "C" __global__` entry points); what it compiles *to* is the
//!   backend's own [`Backend::Image`]. An image built ahead of time is in the
//!   backend's native format, named by [`Backend::PRECOMPILED_FORMAT`], and is
//!   not portable between backends.
//! - **Device memory is addressed by [`DeviceAddress`]**, a plain number with
//!   byte arithmetic, because kernels and GEMMs are routinely handed the
//!   middle of an allocation.
//! - **A launch allocates nothing the contract asks for.** Argument lists
//!   borrow their values; a GEMM's workspace is taken when its plan is made.
//!
//! ## Checking an implementation
//!
//! [`conformance`] is the contract as executable checks, generic over the
//! backend. An implementation runs them on its own hardware; passing them is
//! what "implements the contract" means.

mod collective;
pub mod conformance;
mod host;
mod traits;
mod types;

pub use collective::Collective;
pub use host::HostContents;
pub use traits::{Backend, Gemm, GraphCapture, KernelLaunch, PushArg};
pub use types::{
    CaptureScope, DType, DeviceAddress, DeviceDescription, Element, EventKind, GemmOperand,
    GemmSpec, GemmSpecError, LaunchDims, MemoryInfo, Scalar, ScalarRef,
};
