//! The device a source that both backends run is written against.
//!
//! Some of the engine's source is one text for CUDA and HIP: the
//! `inkling2_loop` forward, the serving runtimes of `muse-glimmer` and
//! `qwen4exp`, the snapshot arena. It names its backend and its handle types
//! by what they are — a [`Device`], a [`Buffer`], a [`Stream`] — and takes
//! them from here. A source for one backend alone names that backend's
//! crate instead.

pub(crate) mod viewslice;

pub(crate) use cudarc::driver::{
    CudaContext as Context, CudaSlice as Buffer, CudaStream as Stream, DriverError as DeviceError,
};
pub(crate) use llmcuda_cuda::{Cuda as Device, kernels, memory_info};
