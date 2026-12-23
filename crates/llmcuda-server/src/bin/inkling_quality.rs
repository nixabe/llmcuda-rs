//! What a smaller `inkling2_loop` file or a quantized cache costs, on the
//! first backend of the build whose driver is on the host.
//! `both/inkling_quality.rs` has the tool and its usage.
#![allow(clippy::duplicate_mod)]

use llmcuda_model::DeviceBackend;

#[path = "../tokenizer.rs"]
#[allow(dead_code)]
mod tokenizer;

#[cfg(feature = "cuda")]
#[path = "both"]
mod cuda {
    pub mod inkling_quality;
    mod on {
        pub use llmcuda_cuda::Cuda as Device;
        pub use llmcuda_engine::models::inkling2_loop::cuda as inkling2_loop;
    }
}

#[cfg(feature = "hip")]
#[path = "both"]
mod hip {
    pub mod inkling_quality;
    mod on {
        pub use llmcuda_engine::models::inkling2_loop::hip as inkling2_loop;
        pub use llmcuda_hip::Hip as Device;
    }
}

fn main() {
    match llmcuda_engine::backends::preferred() {
        #[cfg(feature = "cuda")]
        DeviceBackend::Cuda => cuda::inkling_quality::main(),
        #[cfg(feature = "hip")]
        DeviceBackend::Hip => hip::inkling_quality::main(),
        #[allow(unreachable_patterns)]
        _ => unreachable!("the preferred backend is in the build"),
    }
}
