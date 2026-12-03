//! Kernel sets on HIP.
//!
//! Each launcher module here is `llmcuda-cuda`'s file of the same name,
//! compiled against this crate's [`crate::dev`]. What this crate adds is
//! the kernels those launchers load:
//!
//! - [`load_rust_kernels`] answers for the engine's Rust device kernels,
//!   which the CUDA backend launches from precompiled PTX. Here they are
//!   the C++ renderings under `ported/`, compiled for the device at load.
//! - [`source_for`] answers for a launcher's own CUDA C++ source with this
//!   backend's.
//!
//! Only the sets the engine has been brought up on here are present.

use std::sync::Arc;

use llmcuda_backend::Backend;

use crate::backend::{Hip, HipDevice, HipError, HipModule};

#[path = "../../../llmcuda-cuda/src/kernels/layer_ops.rs"]
pub mod layer_ops;

/// The Rust source the ported kernels render, carried for the tests that
/// check a launch contract against a kernel's source — the same text the
/// CUDA backend carries beside its PTX.
pub const RUST_KERNELS_SRC: &str = concat!(
    include_str!("../../../../device-kernels/src/common.rs"),
    include_str!("../../../../device-kernels/src/layer_ops.rs"),
);

/// The text of one function of [`RUST_KERNELS_SRC`], from its `fn` line to
/// its closing brace.
///
/// # Panics
/// If the source has no function of that name.
pub fn rust_kernel_source(name: &str) -> &'static str {
    let src = RUST_KERNELS_SRC;
    let at = src
        .find(&format!("fn {name}("))
        .unwrap_or_else(|| panic!("the Rust kernel source has no `{name}`"));
    let start = src[..at].rfind('\n').map_or(0, |i| i + 1);
    // A checkout may have either line ending.
    let end = at
        + src[at..]
            .find("\n}\n")
            .or_else(|| src[at..].find("\n}\r\n"))
            .expect("the function ends");
    &src[start..end]
}

/// The ported kernels, one translation unit: the shared prelude, then one
/// file a family.
const PORTED_SRC: &str = concat!(
    include_str!("ported/prelude.h"),
    include_str!("ported/layer_ops.h"),
);

/// Lanes of a warp the ported kernels are written for.
const WARP: u32 = 32;

/// The ported kernels compiled for and loaded on `ctx`'s device.
///
/// The name is the CUDA backend's, where the same call loads the embedded
/// PTX; the shared launchers call it by that name.
pub fn load_rust_kernels(ctx: &Arc<HipDevice>) -> Result<Arc<HipModule>, HipError> {
    let warp = Hip::describe(ctx)?.warp_size;
    if warp != WARP {
        return Err(HipError::Kernels(format!(
            "the kernels are written for {WARP} lanes a wavefront and this device has {warp}"
        )));
    }
    let image = Hip::compile(ctx, PORTED_SRC, "ported_kernels").map_err(HipError::Kernels)?;
    Hip::load(ctx, &image)
}

/// This backend's source for a kernel set a shared launcher compiles.
pub fn source_for(_set: &str) -> Option<&'static str> {
    None
}
