//! The `inkling2v` tower against its CPU reference, on each backend of the build: `both/inkling_vision.rs` has the tests, and says
//! what they need. `cargo test --test inkling_vision hip::` runs one backend's.
#![allow(clippy::duplicate_mod)]

#[cfg(feature = "cuda")]
#[path = "both"]
mod cuda {
    mod inkling_vision;
    #[path = "on_cuda.rs"]
    mod on;
}

#[cfg(feature = "hip")]
#[path = "both"]
mod hip {
    mod inkling_vision;
    #[path = "on_hip.rs"]
    mod on;
}
