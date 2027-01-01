//! Muse-Glimmer prefill and decode throughput, on the first backend of the build whose driver is
//! on the host. `both/bench_muse.rs` has the bench and its usage.
#![allow(clippy::duplicate_mod)]

use llmcuda_model::DeviceBackend;

#[cfg(feature = "cuda")]
#[path = "both"]
mod cuda {
    pub mod bench_muse;
    mod muse_pick;
    #[path = "on_cuda.rs"]
    mod on;
    mod tool_call;
}

#[cfg(feature = "hip")]
#[path = "both"]
mod hip {
    pub mod bench_muse;
    mod muse_pick;
    pub mod muse_stages;
    #[path = "on_hip.rs"]
    mod on;
    mod tool_call;
}

fn main() {
    match llmcuda_engine::backends::preferred() {
        #[cfg(feature = "cuda")]
        DeviceBackend::Cuda => cuda::bench_muse::main(None),
        #[cfg(feature = "hip")]
        DeviceBackend::Hip => hip::bench_muse::main(Some(hip::muse_stages::profile)),
        #[allow(unreachable_patterns)]
        _ => unreachable!("the preferred backend is in the build"),
    }
}
