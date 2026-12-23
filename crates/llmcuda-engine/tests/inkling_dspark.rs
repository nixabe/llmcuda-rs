//! The DSpark drafter, on each backend of the build: `both/inkling_dspark.rs` has the tests, and says
//! what they need. `cargo test --test inkling_dspark hip::` runs one backend's.
#![allow(clippy::duplicate_mod)]

#[allow(dead_code)]
mod inkling_common;

#[cfg(feature = "cuda")]
#[path = "both"]
mod cuda {
    mod inkling_dspark;
    #[path = "on_cuda.rs"]
    mod on;
}

#[cfg(feature = "hip")]
#[path = "both"]
mod hip {
    mod inkling_dspark;
    #[path = "on_hip.rs"]
    mod on;
}
