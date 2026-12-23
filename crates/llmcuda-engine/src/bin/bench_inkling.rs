//! Inkling 2 Mini prefill and decode throughput, on the first backend of the build whose driver is
//! on the host. `both/bench_inkling.rs` has the bench and its usage.
#![allow(clippy::duplicate_mod)]

use llmcuda_model::DeviceBackend;

#[cfg(feature = "cuda")]
#[path = "both"]
mod cuda {
    pub mod bench_inkling;
    #[path = "on_cuda.rs"]
    mod on;
}

#[cfg(feature = "hip")]
#[path = "both"]
mod hip {
    pub mod bench_inkling;
    #[path = "on_hip.rs"]
    mod on;
}

fn main() {
    match llmcuda_engine::backends::preferred() {
        #[cfg(feature = "cuda")]
        DeviceBackend::Cuda => cuda::bench_inkling::main(),
        #[cfg(feature = "hip")]
        DeviceBackend::Hip => hip::bench_inkling::main(),
        #[allow(unreachable_patterns)]
        _ => unreachable!("the preferred backend is in the build"),
    }
}
