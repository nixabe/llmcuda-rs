//! `inkling2_loop` through the serving path, on each backend of the build: `both/inkling_serve.rs` has the tests, and says
//! what they need. `cargo test --test inkling_serve hip::` runs one backend's.
#![allow(clippy::duplicate_mod)]

#[allow(dead_code)]
mod inkling_common;

#[cfg(feature = "cuda")]
#[path = "both"]
mod cuda {
    mod inkling_serve;
    #[path = "on_cuda.rs"]
    mod on;
}

#[cfg(feature = "hip")]
#[path = "both"]
mod hip {
    mod inkling_serve;
    #[path = "on_hip.rs"]
    mod on;
}
