//! What the sources here run on, of CUDA: the names they take from
//! `super::on`.
#![allow(unused_imports, dead_code)]

pub use cudarc::driver::{CudaContext as Context, CudaSlice as Buffer, CudaStream as Stream};
pub use llmcuda_cuda::{Cuda as Device, DeviceInfo, kernels};
pub use llmcuda_engine::DeviceId;
pub use llmcuda_engine::models::inkling2_loop::cuda as inkling2_loop;
pub use llmcuda_engine::models::muse_glimmer::cuda as muse_glimmer;
pub use llmcuda_engine::models::qwen35moe::vision::cuda as qwen_vision;

pub const DEVICE: DeviceId = DeviceId::cuda(0);

pub fn driver_available() -> bool {
    llmcuda_cuda::device::driver_available()
}
