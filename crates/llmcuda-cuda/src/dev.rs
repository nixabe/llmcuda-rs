//! The device types the kernel launchers are written against.
//!
//! A launcher file under [`crate::kernels`] imports its backend and its
//! handle types from here and from nowhere else. In this crate they are the
//! CUDA backend and the driver wrapper's own types, under their own names,
//! so nothing about a launcher changed when it started importing them from
//! here.
//!
//! The indirection exists for `llmcuda-hip`, which compiles some of the same
//! launcher files against a `dev` module of its own, where the same names
//! are aliases for the HIP backend's types. One launcher source, two
//! instantiations: the argument lists, grids and shape checks cannot drift
//! between the backends because there is one copy of them. What differs is
//! the kernel a launcher loads, which each crate supplies — see
//! [`source`] and `kernels::load_rust_kernels`.

pub use crate::backend::Cuda;
pub use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DriverError,
};

/// The kernel source a launcher compiles: on this backend, the CUDA C++ the
/// launcher carries beside it. `set` names the kernel set for a backend
/// that has to supply a source of its own.
#[inline(always)]
pub fn source(_set: &'static str, cuda: &'static str) -> &'static str {
    cuda
}

/// An entry point of a module compiled from [`source`]: on this backend,
/// [`Backend::kernel`](llmcuda_backend::Backend::kernel) and nothing more,
/// since the source a launcher carries has every entry the launcher names.
///
/// A launcher asks through here, rather than the backend, when its kernel
/// set is one another backend may have only part of: there an entry the
/// source lacks loads as a handle whose launch fails, so the launcher can
/// be built for the paths that backend does have.
#[inline(always)]
pub fn kernel(
    module: &std::sync::Arc<CudaModule>,
    entry: &str,
) -> Result<CudaFunction, DriverError> {
    <Cuda as llmcuda_backend::Backend>::kernel(module, entry)
}

/// Warps a block of the decode GEMM splits a contraction of `k` elements
/// over (`kernels::inkling::DecodeGemm`).
///
/// About four and a half 64-element chunks a warp: fewer and the block's
/// fixed work (its barrier, the partial sums) shows, more and a warp is
/// bound by the latency of its own loads. Measured on the down projection,
/// K 1,152: 308 GB/s at eight warps, 339 at four, 292 at two; K 2,304 is
/// best at eight (bench_inkling_dg).
#[inline(always)]
pub fn decode_gemm_warps(k: u32) -> u32 {
    ((k / 64 * 2 + 4) / 9).clamp(1, 8)
}

/// Whether this backend's grouped GEMM entry points take the slot table of
/// `kernels::hgemm::HgemmKernels::gemm_grouped_packed` as two more
/// arguments. Not here: the CUDA kernels contract every slot of an owned
/// tile, and are launched with the arguments they always had.
pub const GROUPED_GEMM_TAKES_SLOTS: bool = false;

/// Whether the fp16 GEMMs here contract Q8_0 in records
/// (`kernels::hgemm::HalfWeight::Q8Records`): they do not. This backend's
/// GEMMs stage their operands through shared memory a row at a time, and
/// read split Q8_0 row-major.
pub const Q8_RECORDS: bool = false;

/// Whether the fp16 GEMMs here contract raw GGUF K-quants (`Q6_K`, `Q5_K`,
/// `Q4_K`): they do, staging each 32-element slice to fp16 in shared memory.
pub const K_QUANTS: bool = true;

/// Token slots a tile of a grouped GEMM may hold on this backend
/// (`kernels::hgemm::HgemmKernels::gemm_grouped_packed`): the block's 128
/// and nothing else.
pub const GROUPED_TILES: &[usize] = &[128];

/// Threads of a grouped GEMM block whose tiles hold `tile` slots.
/// Whether a grouped GEMM over tiles of `tile` slots takes the block of
/// 256 weight rows (`kernels::hgemm::HgemmKernels::grouped_wide`): never
/// here. The engine's expert stacks run the 128-row block, two an SM.
#[inline(always)]
pub fn grouped_wide(_iq2s: bool, _tile: usize) -> bool {
    false
}

#[inline(always)]
pub fn grouped_block_threads(_tile: usize) -> u32 {
    256
}

/// Slots a tile of a dispatch of `pairs` (token, expert) pairs over
/// `experts` experts holds (`kernels::inkling::InkDispatch`): on this
/// backend, always the GEMM block's.
#[inline(always)]
pub fn dispatch_tile(_pairs: usize, _experts: usize) -> usize {
    128
}
