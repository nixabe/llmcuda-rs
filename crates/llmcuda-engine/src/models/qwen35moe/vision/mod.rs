//! The Qwen3.6 family's vision tower (`qwen3vl_merger`), which `qwen4exp`
//! uses too: one source, `tower.rs`, built for each backend. Its blocks,
//! `blocks.rs`, are Hy4.1-flash's tower's too.

#[cfg(feature = "cuda")]
#[path = "."]
pub mod cuda {
    use crate::device::cuda as device;
    mod blocks;
    mod tower;
    pub use blocks::*;
    pub use tower::*;
}

#[cfg(feature = "hip")]
#[path = "."]
pub mod hip {
    use crate::device::hip as device;
    mod blocks;
    mod tower;
    pub use blocks::*;
    pub use tower::*;
}
