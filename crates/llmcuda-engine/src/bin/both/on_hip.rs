//! What the sources here run on, of HIP: the names they take from
//! `super::on`.
#![allow(unused_imports, dead_code)]

pub use llmcuda_engine::DeviceId;
pub use llmcuda_engine::models::inkling2_loop::hip as inkling2_loop;
pub use llmcuda_engine::models::muse_glimmer::hip as muse_glimmer;
pub use llmcuda_engine::models::qwen35moe::vision::hip as qwen_vision;
pub use llmcuda_hip::{
    DeviceInfo, Hip as Device, HipBuffer as Buffer, HipDevice as Context, HipStream as Stream,
    kernels,
};

pub const DEVICE: DeviceId = DeviceId::hip(0);

pub fn driver_available() -> bool {
    llmcuda_hip::runtime_available()
}
