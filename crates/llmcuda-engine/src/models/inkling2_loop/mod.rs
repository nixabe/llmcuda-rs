//! `inkling2_loop` (Inkling 2 Mini): one source, `forward/`, built for each
//! backend.
//!
//! Its kernels are one set as well, whose launchers both backend crates
//! compile. What it does differently on one of them it asks of
//! `device::BACKEND`.

pub(super) mod input;
pub(super) mod spec;

#[cfg(feature = "cuda")]
#[path = "."]
pub mod cuda {
    use crate::device::cuda as device;
    use crate::models::qwen35moe::vision::cuda as qwen_vision;
    mod forward;
    pub use forward::*;
}

#[cfg(feature = "hip")]
#[path = "."]
pub mod hip {
    use crate::device::hip as device;
    use crate::models::qwen35moe::vision::hip as qwen_vision;
    mod forward;
    pub use forward::*;
}
