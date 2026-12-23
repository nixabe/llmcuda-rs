//! The Qwen vision tower against its CPU reference, on each backend of the build: `both/vision_differential.rs` has the tests, and says
//! what they need. `cargo test --test vision_differential hip::` runs one backend's.
#![allow(clippy::duplicate_mod)]

#[cfg(feature = "cuda")]
#[path = "both"]
mod cuda {
    #[path = "on_cuda.rs"]
    mod on;
    mod vision_differential;
}

#[cfg(feature = "hip")]
#[path = "both"]
mod hip {
    #[path = "on_hip.rs"]
    mod on;
    mod vision_differential;
}
