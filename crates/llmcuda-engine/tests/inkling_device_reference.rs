//! The `inkling2_loop` forward against its CPU reference, on each backend of the build: `both/inkling_device_reference.rs` has the tests, and says
//! what they need. `cargo test --test inkling_device_reference hip::` runs one backend's.
#![allow(clippy::duplicate_mod)]

#[allow(dead_code)]
mod inkling_common;

#[cfg(feature = "cuda")]
#[path = "both"]
mod cuda {
    mod inkling_device_reference;
    #[path = "on_cuda.rs"]
    mod on;
}

#[cfg(feature = "hip")]
#[path = "both"]
mod hip {
    mod inkling_device_reference;
    #[path = "on_hip.rs"]
    mod on;
}
