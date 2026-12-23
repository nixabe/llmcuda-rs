//! The `inkling2_loop` forward against a llama.cpp capture and itself, on each backend of the build: `both/inkling_forward.rs` has the tests, and says
//! what they need. `cargo test --test inkling_forward hip::` runs one backend's.
#![allow(clippy::duplicate_mod)]

#[allow(dead_code)]
mod inkling_common;

#[cfg(feature = "cuda")]
#[path = "both"]
mod cuda {
    mod inkling_forward;
    #[path = "on_cuda.rs"]
    mod on;
}

#[cfg(feature = "hip")]
#[path = "both"]
mod hip {
    mod inkling_forward;
    #[path = "on_hip.rs"]
    mod on;
}
