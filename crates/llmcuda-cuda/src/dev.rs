//! The device types the kernel launchers are written against.
//!
//! A launcher file under [`crate::kernels`] imports its backend and its
//! handle types from here and from nowhere else. In this crate they are the
//! CUDA backend and the driver wrapper's own types, under their own names,
//! so nothing about a launcher changed when it started importing them from
//! here.
//!
//! The indirection exists for `llmcuda-hip`, which compiles some of the same
//! launcher files against a `dev` module of its own, where the same names
//! are aliases for the HIP backend's types. One launcher source, two
//! instantiations: the argument lists, grids and shape checks cannot drift
//! between the backends because there is one copy of them. What differs is
//! the kernel a launcher loads, which each crate supplies — see
//! [`source`] and `kernels::load_rust_kernels`.

pub use crate::backend::Cuda;
pub use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DriverError,
};

/// The kernel source a launcher compiles: on this backend, the CUDA C++ the
/// launcher carries beside it. `set` names the kernel set for a backend
/// that has to supply a source of its own.
#[inline(always)]
pub fn source(_set: &'static str, cuda: &'static str) -> &'static str {
    cuda
}

/// An entry point of a module compiled from [`source`]: on this backend,
/// [`Backend::kernel`] and nothing more, since the source a launcher
/// carries has every entry the launcher names.
///
/// A launcher asks through here, rather than the backend, when its kernel
/// set is one another backend may have only part of: there an entry the
/// source lacks loads as a handle whose launch fails, so the launcher can
/// be built for the paths that backend does have.
#[inline(always)]
pub fn kernel(
    module: &std::sync::Arc<CudaModule>,
    entry: &str,
) -> Result<CudaFunction, DriverError> {
    <Cuda as llmcuda_backend::Backend>::kernel(module, entry)
}
