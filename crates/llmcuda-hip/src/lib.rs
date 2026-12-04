//! HIP device access for the llmcuda-rs engine: AMD GPUs.
//!
//! This crate is `llmcuda-backend`'s contract answered by AMD's HIP runtime
//! — [`Hip`] — and the kernel sets that have been brought up on it
//! ([`kernels`]). Like `llmcuda-cuda` it holds no model knowledge.
//!
//! It does not hold every kernel set `llmcuda-cuda` does. A launcher is
//! shared between the two crates as source — this crate compiles
//! `llmcuda-cuda`'s launcher files against its own types ([`dev`]) — and
//! what each backend supplies is the code a launcher loads: here, C++
//! renderings of the engine's Rust device kernels, and kernels written for
//! the wave matrix multiply where the CUDA ones are written for tensor
//! cores. Which sets are present is [`kernels`]' to say.
//!
//! ## What it needs at run time
//!
//! Two libraries, both found when first used and neither needed to build:
//! the HIP runtime (`amdhip64`) and the code object manager (`amd_comgr`).
//! The Radeon display driver installs both, so a machine with an AMD card
//! and its driver needs nothing else — no HIP SDK. `LLMCUDA_HIP_LIBRARY` and
//! `LLMCUDA_COMGR_LIBRARY` name a library explicitly; an SDK's `HIP_PATH` is
//! searched before the system.
//!
//! ## Kernels
//!
//! [`Backend::compile`](llmcuda_backend::Backend::compile) takes the same
//! device C++ the CUDA backend does and compiles it for the device's own
//! architecture through comgr — see [`comgr`] for why not `hiprtc`. The
//! spellings a kernel writes (`__global__`, `blockIdx`, `__syncthreads`, the
//! wave shuffles) come from [`comgr::RUNTIME_HEADER`], which carries what
//! has been run on a device and is not the whole of what CUDA accepts:
//! inline PTX and tensor-core intrinsics have no meaning here, and a kernel
//! that uses them is not portable by recompiling. Kernels are compiled with
//! implicit multiply-add fusion off, as the engine's Rust kernels are.
//!
//! ## What is not here
//!
//! No [`Gemm`](llmcuda_backend::Gemm): the vendor BLAS does not ship with
//! the driver. The contract makes that a missing `impl`.
//!
//! ## Testing without a GPU
//!
//! Everything degrades to a reported skip when the runtime cannot be
//! loaded. A skip is not a pass: a green run on a machine with no AMD
//! driver says nothing about this crate's device work.

pub mod backend;
pub mod comgr;
pub mod dev;
pub mod device;
pub mod kernels;
mod slab;
mod sys;

pub use backend::{
    Hip, HipBuffer, HipDevice, HipError, HipEvent, HipGraph, HipHostBuffer, HipImage, HipKernel,
    HipLaunch, HipModule, HipStream,
};
pub use device::{
    DeviceInfo, GateFailure, check_gate, probe_all, runtime_available, runtime_unavailable_reason,
};

// The engine's kernel-level tests are written against the CUDA crate's
// paths. They are run against this backend by naming this crate
// `llmcuda_cuda` and `cudarc` in a test (`extern crate ... as`), which needs
// those paths to exist here: the backend marker at the root and the handle
// types under `driver`. Nothing else should use them.
#[doc(hidden)]
pub use backend::HipHostBuffer as CudaHostBuffer;
#[doc(hidden)]
pub use dev as driver;
#[doc(hidden)]
pub use dev::Cuda;

/// Free and total device memory in bytes, as the runtime reports them.
///
/// Under the CUDA crate's name and signature: the engine sizes its caches
/// from what is free after the weights are resident.
pub fn memory_info(device: &std::sync::Arc<HipDevice>) -> Result<(u64, u64), HipError> {
    use llmcuda_backend::Backend;
    let info = Hip::memory_info(device)?;
    Ok((info.free, info.total))
}

/// The HIP runtime's version as the one number it reports, if it loaded.
pub fn runtime_version_number() -> Option<u32> {
    sys::hip_version_number()
}

/// [`runtime_version_number`] as `(major, minor, patch)` by HIP's own
/// formula. Only the major is certain: a six-digit build number for a patch
/// reads as a larger minor.
pub fn runtime_version() -> Option<(u32, u32, u32)> {
    sys::hip_version()
}

/// comgr's version, if it loaded.
pub fn compiler_version() -> Option<(usize, usize)> {
    sys::comgr_version()
}
