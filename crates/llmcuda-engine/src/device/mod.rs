//! The device a source that both backends run is written against.
//!
//! Some of the engine's source is one text for CUDA and HIP: the
//! `inkling2_loop` forward, the serving runtimes of `muse-glimmer` and
//! `qwen4exp`, a vision tower. It is compiled once for each backend in the
//! build, as a child of two modules named after them:
//!
//! ```text
//! #[cfg(feature = "cuda")]
//! #[path = "."]
//! pub mod cuda {
//!     use crate::device::cuda as device;
//!     mod forward;
//! }
//! ```
//!
//! and takes what differs from its parent: a `Device`, the backend; a
//! `Buffer`, a `Stream`, a `Context`, its handles; `kernels`, its kernel
//! sets. A source for one backend alone names that backend's crate instead.

pub(crate) mod room;

/// What CUDA answers to these names.
#[cfg(feature = "cuda")]
#[path = "."]
pub(crate) mod cuda {
    pub(crate) use cudarc::driver::{
        CudaContext as Context, CudaSlice as Buffer, CudaStream as Stream,
        DriverError as DeviceError,
    };
    pub(crate) use llmcuda_cuda::{Cuda as Device, kernels, memory_info};
    pub(crate) const BACKEND: llmcuda_model::DeviceBackend = llmcuda_model::DeviceBackend::Cuda;

    pub(crate) mod beside;
    pub(crate) mod divided;
    pub(crate) mod library;
    pub(crate) mod viewslice;
}

/// What HIP answers to them.
#[cfg(feature = "hip")]
#[path = "."]
pub(crate) mod hip {
    pub(crate) use llmcuda_hip::{
        Hip as Device, HipBuffer as Buffer, HipDevice as Context, HipError as DeviceError,
        HipStream as Stream, kernels, memory_info,
    };
    pub(crate) const BACKEND: llmcuda_model::DeviceBackend = llmcuda_model::DeviceBackend::Hip;

    pub(crate) mod viewslice;
}
