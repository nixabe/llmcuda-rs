//! LM head GEMV: hidden 2048 -> vocab 248,320, dequantizing Q8_0 inline.
//!
//! The last op of a forward pass, and the single most bandwidth-expensive
//! tensor in the model: 248,320 x 2048 at Q8_0 is **540 MB read per decoded
//! token**, about 19% of the step's whole weight traffic for one matrix. The
//! floor is 540,344,320 B / 672 GB/s = **804 us per weight pass**.
//!
//! Arithmetic intensity is 1.88 FLOP/byte against a 24 FLOP/byte ridge point,
//! so this is bandwidth-bound by an order of magnitude and nothing about the
//! arithmetic is worth tuning. Everything below is about not *wasting*
//! bandwidth.
//!
//! # Three design choices, each measured
//!
//! **No split-K.** Split-K manufactures parallelism when the output dimension
//! cannot fill the machine. Here one warp per vocabulary row is 248,320 warps
//! against 2,304 resident — a 107x surplus
//! ([`LmHeadGeometry::occupancy_surplus`], asserted in this module's tests so
//! the justification fails loudly if the vocabulary ever shrinks). Splitting K
//! would add a launch, a `vocab * K` partial buffer and a split-dependent
//! summation order for no occupancy gain.
//!
//! **Global memory is read only through 16-byte `uint4` loads at 32-byte
//! aligned addresses**, into a per-warp shared staging buffer; the 34-byte
//! granular unpack then runs against shared memory, where alignment is free. A
//! Q8_0 block is 34 bytes, so a warp reading its 32 contiguous quants is never
//! sector-aligned and nearly every request straddles two sectors. `STAGE_BLOCKS`
//! is 16 blocks = 544 bytes, a multiple of 32, which is what makes every
//! staged segment start on a sector boundary. Worth 1.35x.
//!
//! **Four consecutive elements per lane, eight lanes per block, four blocks
//! per warp iteration.** With one element per lane, every weight element cost
//! a separate scalar load of a separate activation — 4 bytes of activation
//! against 1.06 bytes of weight, and the kernel was memory-pipe bound rather
//! than DRAM bound. The tile makes the activation read one `float4` per lane
//! and loads the block's fp16 delta once per four elements. Worth another
//! 1.29x, and lands the kernel within a few percent of a weight-only ablation.
//!
//! # Two tile axes, and what each buys
//!
//! - **Batch tile `BT`** — one warp holds `BT` accumulators and multiplies
//!   each dequantized weight into all of them, so a prefill chunk costs one
//!   540 MB pass rather than `BT`. Sub-linear by construction: past `BT = 1`
//!   the activation loads scale with the tile and the weight read does not, so
//!   eight tokens are ~2.4-2.9x one token, not 8x. Per-token cost is still
//!   improving at 8, which is why [`MAX_BATCH_TILE`] is 8.
//! - **Row tile `RT`** — one warp takes `RT` adjacent vocabulary rows so the
//!   activation `float4` loads sit outside the row loop and feed every row's
//!   FMAs from the same registers. Per-row arithmetic and its order are
//!   untouched, so the tiled kernels are **bit-identical** to the untiled one
//!   and gated as such. `vocab % RT == 0` is required so no partially-live
//!   warp group exists.
//!
//! # Why the result is not bit-identical to the CPU reference
//!
//! The dequantized weights are — multiplication only. The 2,048-term dot
//! product is not: `llmcuda_kernels::gemv::gemv` sums sequentially, each lane
//! here sums 64 terms in four-element groups and the 32 lane totals combine in
//! a shuffle tree. The kernel also lets nvcc contract `acc += w * x` into an
//! FMA, which rounds once where the reference rounds twice; there is no
//! exactness left to protect here, so denying the contraction would cost
//! throughput for nothing. The gate is a measured tolerance plus **argmax
//! agreement**, which is the property that reaches the user.
//!
//! The Q8_0 prologue, the operand order `(float)q * d`, and the `load_half_le`
//! inline-PTX widening are shared verbatim with [`super::moe`] and
//! [`super::dequant`] — NVRTC has no include path, so `<cuda_fp16.h>` is
//! unreachable.

mod error;
mod format;
mod kernels;
#[cfg(test)]
mod tests;

pub use error::LmHeadError;
#[cfg(test)]
use format::BLOCK_Q8_0_BYTES;
pub use format::{HeadFormat, HeadTensor, LmHeadGeometry};
pub use kernels::{ARGMAX_BLOCKS, LmHeadKernels, MAX_BATCH_TILE};
#[cfg(test)]
use kernels::{
    LM_HEAD_SRC, Q6_K_STAGE_BYTES, Q6_K_STAGE_ELEMENTS, SM_COUNT, STAGE_BLOCKS, WARPS_PER_BLOCK,
    WARPS_PER_SM, batch_tile,
};
