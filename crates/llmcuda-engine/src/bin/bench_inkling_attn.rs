//! Inkling 2 Mini's decode attention alone, on the first backend of the build whose driver is
//! on the host. `both/bench_inkling_attn.rs` has the bench and its usage.
#![allow(clippy::duplicate_mod)]

use llmcuda_model::DeviceBackend;

#[cfg(feature = "cuda")]
#[path = "both"]
mod cuda {
    pub mod bench_inkling_attn;
    #[path = "on_cuda.rs"]
    mod on;
}

#[cfg(feature = "hip")]
#[path = "both"]
mod hip {
    pub mod bench_inkling_attn;
    #[path = "on_hip.rs"]
    mod on;
}

fn main() {
    match llmcuda_engine::backends::preferred() {
        #[cfg(feature = "cuda")]
        DeviceBackend::Cuda => cuda::bench_inkling_attn::main(),
        #[cfg(feature = "hip")]
        DeviceBackend::Hip => hip::bench_inkling_attn::main(),
        #[allow(unreachable_patterns)]
        _ => unreachable!("the preferred backend is in the build"),
    }
}
