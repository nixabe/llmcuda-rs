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
//!   backend's, under `native/`. The CUDA sources are built on tensor-core
//!   `mma` and inline PTX; these meet the same contracts — entry names,
//!   argument lists, grids — on the wave matrix multiply (`native/wmma.h`).
//!
//! Only the sets the engine has been brought up on here are present: what
//! `inkling2_loop` runs on. That is [`layer_ops`], the fp16 GEMM ([`hgemm`],
//! without its vendor-library path), [`inkling`], the expert router
//! ([`k2_route`]) and the Q8_0 split ([`q8_repack`]). Of the Qwen kernel
//! sets, the Gated DeltaNet's are here — the decode step ([`gdn`]), the
//! prefill scan and its chunked reference ([`gdn_chunked`], whose CUDA
//! source is plain dialect, [`PORTABLE_SETS`]) — and so are `qwen4exp`'s own
//! operations ([`qwen4`]). The MoE dispatch and the int8 GEMMs are not.
//!
//! The vision tower's set ([`vision`]) is: its elementwise and row kernels
//! are ported like the rest, and its three binary16 GEMMs, which the CUDA
//! backend hands to cuBLASLt, are a kernel of this backend's own
//! (`native/vision_gemm.h`).
//!
//! The `inkling2_loop` drafter adds two more. [`dspark`] is its glue, whose
//! CUDA source is plain dialect and compiles here unchanged
//! ([`PORTABLE_SETS`]). [`attention`] is the generic attention launcher, of
//! which this backend has the decode half only — rotary, the cache append
//! and flash decoding, which is every call the drafter makes. Its prefill
//! entry points load as handles whose launch fails (`dev::kernel`).
//!
//! `qwen4exp`'s DFlash2 drafter adds [`dflash2`], its glue, portable the
//! same way; its products are [`gq`]'s and its attention that decode half.
//!
//! One set is this backend's alone: [`gq`], products over weights in any
//! ggml block format as the file stores them, with llama.cpp's integer
//! vector dots, and the routed-expert and gated-attention kernels around
//! them. It is what `qwen4exp` runs on here.

use std::sync::Arc;

use llmcuda_backend::Backend;

use crate::backend::{Hip, HipDevice, HipError, HipModule};

// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/attention/mod.rs"]
pub mod attention;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/dflash2.rs"]
pub mod dflash2;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/dspark.rs"]
pub mod dspark;
pub mod gq;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/gdn.rs"]
pub mod gdn;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/gdn_chunked/mod.rs"]
pub mod gdn_chunked;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/hgemm/mod.rs"]
pub mod hgemm;
mod hgemm_library;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/inkling/mod.rs"]
pub mod inkling;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/k2_route.rs"]
pub mod k2_route;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/layer_ops/mod.rs"]
pub mod layer_ops;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/q8_repack.rs"]
pub mod q8_repack;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/qwen4/mod.rs"]
pub mod qwen4;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/vision.rs"]
pub mod vision;
// Its documentation links to neighbours it has in the CUDA crate.
#[allow(rustdoc::broken_intra_doc_links)]
#[path = "../../../llmcuda-cuda/src/kernels/vision_attention.rs"]
pub mod vision_attention;
mod vision_gemm;

/// The Rust source the ported kernels render, carried for the tests that
/// check a launch contract against a kernel's source — the same text the
/// CUDA backend carries beside its PTX.
pub const RUST_KERNELS_SRC: &str = concat!(
    include_str!("../../../../device-kernels/src/common.rs"),
    include_str!("../../../../device-kernels/src/layer_ops.rs"),
    include_str!("../../../../device-kernels/src/attention.rs"),
    include_str!("../../../../device-kernels/src/gemm.rs"),
    include_str!("../../../../device-kernels/src/inkling.rs"),
    include_str!("../../../../device-kernels/src/inkling_decode.rs"),
    include_str!("../../../../device-kernels/src/k2.rs"),
    include_str!("../../../../device-kernels/src/vision.rs"),
    include_str!("../../../../device-kernels/src/gdn.rs"),
    include_str!("../../../../device-kernels/src/qwen4.rs"),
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
    include_str!("ported/attention.h"),
    include_str!("ported/gemm.h"),
    include_str!("ported/inkling.h"),
    include_str!("ported/inkling_decode.h"),
    include_str!("ported/inkling_decode_attn.h"),
    include_str!("ported/inkling_decode_ffn.h"),
    include_str!("ported/k2_dispatch.h"),
    include_str!("ported/vision.h"),
    include_str!("ported/gdn.h"),
    include_str!("ported/qwen4.h"),
);

/// Lanes of a warp the ported kernels are written for.
const WARP: u32 = crate::device::WAVE_LANES;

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

/// The fp16 GEMM on the wave matrix multiply.
const HGEMM_SRC: &str = concat!(
    include_str!("native/wmma.h"),
    include_str!("native/iq2s_grid.h"),
    include_str!("native/weights.h"),
    include_str!("native/hgemm.h"),
);

/// inkling2_loop attention on the wave matrix multiply.
const INKLING_ATTENTION_SRC: &str = concat!(
    include_str!("native/wmma.h"),
    include_str!("native/inkling_attention.h"),
);

/// The decode-shaped fp16 GEMM on the wave matrix multiply.
const DECODE_GEMM_SRC: &str = concat!(
    include_str!("native/wmma.h"),
    include_str!("native/iq2s_grid.h"),
    include_str!("native/weights.h"),
    include_str!("native/decode_gemm.h"),
);

/// The vision tower's binary16 GEMMs on the wave matrix multiply, which
/// [`vision_gemm`] launches where the CUDA backend calls its vendor library.
const VISION_GEMM_SRC: &str = concat!(
    include_str!("native/wmma.h"),
    include_str!("native/vision_gemm.h"),
);

/// The decode half of the generic attention set: flash decoding with a
/// wave a split.
const ATTENTION_SRC: &str = include_str!("native/attention.h");

/// Kernel sets whose CUDA source is written in the shared dialect alone —
/// no inline PTX, no tensor-core instruction — and is compiled here as the
/// launcher carries it.
pub const PORTABLE_SETS: &[&str] = &["dflash2", "dspark", "gdn chunked"];

/// What a launcher compiles when this backend has no kernels for its set.
pub const NO_SOURCE: &str =
    "#error \"the HIP backend has no kernels for this kernel set: it is not ported\"\n";

/// This backend's source for a kernel set a shared launcher compiles: the
/// kernels under `native/`, written for this backend to the contract of the
/// CUDA C++ they stand in for.
pub fn source_for(set: &str) -> Option<&'static str> {
    match set {
        "hgemm" => Some(HGEMM_SRC),
        "attention" => Some(ATTENTION_SRC),
        "inkling attention" => Some(INKLING_ATTENTION_SRC),
        "inkling decode gemm" => Some(DECODE_GEMM_SRC),
        _ => None,
    }
}
