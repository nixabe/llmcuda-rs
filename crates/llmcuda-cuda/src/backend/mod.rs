//! [`llmcuda_backend`]'s contract, answered by the CUDA driver.
//!
//! [`Cuda`]'s handles are the types the rest of this crate already uses — a
//! buffer is a [`CudaSlice`](cudarc::driver::CudaSlice), a stream an `Arc<CudaStream>`, a kernel a
//! [`CudaFunction`](cudarc::driver::CudaFunction) — so code written against the contract and code written
//! against the driver wrapper can hold the same objects, and moving a call
//! site from one to the other changes no type it stores.
//!
//! Launches go through the wrapper's own builder rather than around it, so a
//! context that still has the wrapper's event tracking on is ordered exactly
//! as it was. [`Backend::open`](llmcuda_backend::Backend::open) turns that tracking off, which is the
//! contract's ordering rule and what graph capture needs; a context made
//! elsewhere keeps whatever its maker chose.

mod driver;
mod gemm;
mod graph;
mod launch;

pub use driver::{Cuda, CudaHostBuffer};
pub use gemm::{CudaGemmError, CudaGemmLibrary, CudaGemmPlan};
pub use launch::CudaLaunch;
