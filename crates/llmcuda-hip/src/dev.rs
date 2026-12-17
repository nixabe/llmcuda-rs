//! The device types the shared kernel launchers are written against, on
//! this backend.
//!
//! The launchers under [`crate::kernels`] are not this crate's source. They
//! are `llmcuda-cuda`'s launcher files, compiled a second time here: each
//! imports its backend and its handle types from `crate::dev`, and in this
//! crate `crate::dev` is this module, where the names those files use are
//! aliases for the HIP backend's types. So a launcher's argument list, its
//! grid and its shape checks are one piece of source that both backends
//! run, and what a launcher *loads* is each backend's own: see [`source`]
//! and [`crate::kernels::load_rust_kernels`].
//!
//! The names say `Cuda` because the launchers were written for that backend
//! first and renaming every use in them is a change this crate cannot test
//! on CUDA hardware. Read them as "the device backend" and "its slice".

pub use crate::backend::Hip as Cuda;

/// The device handle a launcher takes behind an `Arc`.
pub type CudaContext = crate::backend::HipDevice;
pub type CudaStream = crate::backend::HipStream;
pub type CudaSlice<T> = crate::backend::HipBuffer<T>;
pub type CudaFunction = crate::backend::HipKernel;
pub type CudaModule = crate::backend::HipModule;
pub type CudaEvent = crate::backend::HipEvent;
pub type DriverError = crate::backend::HipError;

/// The kernel source a launcher compiles. Most launchers carry CUDA C++
/// built on inline PTX and tensor-core instructions, which mean nothing
/// here, so for those `cuda` is ignored and this backend's own source for
/// `set` is returned. A set whose CUDA source is nothing but the shared
/// dialect ([`crate::kernels::PORTABLE_SETS`]) compiles here as it is.
///
/// For a set this backend has no kernels for, what is returned is a source
/// that does not compile and says why. A launcher this crate compiles for
/// its types but cannot serve then fails where it would have failed on a
/// compiler error, with the reason in the compiler's text, and no launcher
/// needs to know that a backend may lack it.
pub fn source(set: &'static str, cuda: &'static str) -> &'static str {
    if crate::kernels::PORTABLE_SETS.contains(&set) {
        return cuda;
    }
    crate::kernels::source_for(set).unwrap_or(crate::kernels::NO_SOURCE)
}

/// An entry point of a module compiled from [`source`], for a launcher
/// whose kernel set this backend may have only part of.
///
/// An entry the module has is the backend's own handle for it. One it
/// lacks is [`HipKernel::unported`](crate::backend::HipKernel::unported):
/// the launcher is built, the paths this backend has kernels for run, and
/// a launch of anything else fails with the entry's name instead of
/// computing nothing.
pub fn kernel(
    module: &std::sync::Arc<CudaModule>,
    entry: &str,
) -> Result<CudaFunction, DriverError> {
    match <Cuda as llmcuda_backend::Backend>::kernel(module, entry) {
        Err(DriverError::NoEntryPoint { .. }) => Ok(CudaFunction::unported(module, entry)),
        other => other,
    }
}

/// Waves a block of the decode GEMM splits a contraction of `k` elements
/// over (`kernels::inkling::DecodeGemm`): two, whatever `k`.
///
/// The kernel here issues the loads of several chunks before it contracts
/// the first, so a wave is not bound by the latency of a chunk's loads the
/// way the CUDA kernel's warp is, and what is left to trade is a block's
/// fixed work against the waves in flight. Measured in the model on a
/// Radeon RX 9070 (Inkling-2-Mini-LV-IQ2_S, `bench_inkling 2048 64 1`,
/// three interleaved rounds, milliseconds a step): 13.22 at two waves,
/// 13.33 at four, 13.52 at six, 13.59 at the CUDA rule's eight and four,
/// 13.67 at three, 14.23 at one.
#[inline(always)]
pub fn decode_gemm_warps(_k: u32) -> u32 {
    2
}

/// Whether this backend's grouped GEMM entry points take the slot table of
/// `kernels::hgemm::HgemmKernels::gemm_grouped_packed` as two more
/// arguments. Here they do: a wave whose 64 slots are all empty returns
/// before it unpacks a weight (`native/hgemm.h`).
pub const GROUPED_GEMM_TAKES_SLOTS: bool = true;

/// Whether the fp16 GEMMs here contract Q8_0 in records
/// (`kernels::hgemm::HalfWeight::Q8Records`): they do, and a dense matrix
/// held that way is read a tile of sixteen rows in one run of memory
/// (`native/weights.h`).
pub const Q8_RECORDS: bool = true;

/// Whether the fp16 GEMMs here contract raw GGUF K-quants (`Q6_K`, `Q5_K`,
/// `Q4_K`): not here (`gq` owns K-quant contractions on HIP).
pub const K_QUANTS: bool = false;

/// Token slots a tile of a grouped GEMM may hold on this backend
/// (`kernels::hgemm::HgemmKernels::gemm_grouped_packed`): the CUDA block's
/// 128, as eight waves, or 32 as four (`native/hgemm.h`).
pub const GROUPED_TILES: &[usize] = &[32, 128];

/// Whether a grouped GEMM over tiles of `tile` slots takes the block of
/// 256 weight rows (`kernels::hgemm::HgemmKernels::grouped_wide`), for a
/// stack in IQ2_S or in another format: IQ2_S does at 32-slot tiles.
///
/// A 32-slot tile's wave is two token tiles by the block's rows over four,
/// so the narrow block loads a tile's activations once for two weight
/// operands and the wide one once for four. Prefill on a Radeon RX 9070
/// (Inkling-2-Mini-LV-IQ2_S, `bench_inkling 8192 4 1`, the gate and up
/// stage of three passes, narrow then wide): 4.81 s and 3.92 at passes of
/// 256 rows, 3.92 and 3.17 at 512, 3.35 and 2.74 at 1,024. The down
/// projections, Q2_0 and NVFP4 over half the contraction, are level or
/// slower wide (1.98 s and 1.99 for Q2_0, 1.98 and 2.03 for NVFP4), and a
/// 128-slot tile's waves, four token tiles each, gain nothing for IQ2_S
/// (2.86 s and 2.88 at 2,048) and lose for the others.
#[inline(always)]
pub fn grouped_wide(iq2s: bool, tile: usize) -> bool {
    iq2s && tile == 32
}

/// Threads of a grouped GEMM block whose tiles hold `tile` slots.
#[inline(always)]
pub fn grouped_block_threads(tile: usize) -> u32 {
    if tile == 32 { 128 } else { 256 }
}

/// Slots a tile of a dispatch of `pairs` (token, expert) pairs over
/// `experts` experts holds (`kernels::inkling::InkDispatch`): 32 up to 128
/// pairs an expert, the GEMM block's 128 past that.
///
/// A dispatch pads each expert's run to a whole tile, so a pass of 256 rows
/// of eight, sixteen pairs an expert, is 2,048 pairs in 18,432 slots of
/// 128-slot tiles and in 6,144 of 32-slot ones; the expert scratch is by
/// the slot, and so is the grouped GEMM's work. Prefill on a Radeon RX 9070
/// (Inkling-2-Mini-LV-IQ2_S, `bench_inkling 4096 8 1`, tok/s, 128-slot
/// tiles then 32): 742 and 912 at passes of 128 rows, 1,112 and 1,281 at
/// 256, 1,466 and 1,541 at 512, 1,785 and 1,795 at 1,024.
///
/// At 2,048 rows, 128 pairs an expert, the padding is nearly level and what
/// decides is the gate and up product, which at 32 slots takes the 256-row
/// block ([`grouped_wide`]): `bench_inkling 16384 4 1`, three interleaved
/// pairs, 1,822–1,864 tok/s at 128 slots and 1,860–1,871 at 32. At 4,096
/// rows the two are level (1,866–1,883 and 1,862–1,892, two pairs), and
/// the wide tile stays.
#[inline(always)]
pub fn dispatch_tile(pairs: usize, experts: usize) -> usize {
    if pairs <= 128 * experts { 32 } else { 128 }
}
