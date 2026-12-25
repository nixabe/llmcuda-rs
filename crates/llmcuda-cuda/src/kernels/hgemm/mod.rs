//! Weight-only GEMM on Turing's fp16 tensor cores, for prefill-width
//! projections whose weights are Q8_0 or bf16.
//!
//! `out[m][n] (+)= alpha * sum_k half(x[m][k]) * half(w[n][k])`, fp32
//! accumulate, where `half(w)` is the correctly rounded fp16 of the stored
//! weight: `q * d` for the split-int8 Q8_0 layout `MmaKernels::repack_q8_0_half`
//! produces (`wq` `[N][K]` int8, `ws` `[N][K/32]` fp16 bits), or the bf16 value
//! times a per-tensor power of two for a bf16 tensor, undone by `alpha`.
//!
//! # Why not the integer tensor cores
//!
//! `mma_q8_0_proj_split` feeds `m8n8k16` int8 MMAs, but Q8_0 carries a scale
//! per 32 weights and the activation carries one per 32 values, so every 8x8
//! accumulator is converted to float and rescaled after every two
//! instructions. Measured at the 27B's prefill shapes it reaches ~44 TOP/s;
//! cuBLASLt's fp16 GEMM over the same shapes sustains 62-83 TFLOP/s on the
//! same card (`bench_hgemm`). Dequantizing the *weights* to fp16 once per staged
//! tile moves the scale out of the contraction: each staged weight is reused
//! by every token in the block's tile, and the `m16n8k8` fp16 MMA accumulates
//! a whole K in fp32 with no epilogue until the end. It is also the more
//! accurate path — activations are rounded to fp16 (11-bit significand)
//! instead of quantized to int8 against a block absmax.
//!
//! A bf16 tensor has no tensor-core path on Turing at all; converting its
//! values to fp16 is exact once they are scaled into fp16's normal range, and
//! a power-of-two scale chosen from the tensor's own max-abs
//! ([`bf16_half_exponent`]) does that for all but a few subnormal-tiny values
//! of the shipped files.
//!
//! # Tiling
//!
//! 128 tokens by `4 * WN` weight rows per block, eight warps as 2 (tokens) x 4
//! (rows), 64 x `WN` per warp; `WN` is 64 for wide outputs and 32 where a
//! 256-row tile would leave the card's SMs idle. K advances 32 at a time
//! through two shared stages, XOR-swizzled rather than padded, with the next
//! stage prefetched into registers while the current one is consumed — Turing
//! has no `cp.async` — so a k-step costs one barrier. Blocks walk the output
//! in column groups of four so neighbours share weight tiles in L2, and a
//! grid that would leave the card's last wave mostly idle splits the
//! contraction across `blockIdx.z` into fp32 partials summed in a fixed order
//! ([`HgemmKernels::plan`]).

mod error;
mod grouped;
mod kernels;
mod low_bit;
#[cfg(test)]
mod tile_major_tests;
mod tiles;
mod weight;

pub use error::HgemmError;
// For the launchers beside this one that the HIP crate does not compile.
#[allow(unused_imports)]
pub(super) use error::need;
pub use grouped::GROUPED_TILES;
pub use kernels::{HgemmKernels, HgemmPlan, K_QUANTS};
pub use low_bit::{CODEBOOK_WORDS, LowBit};
pub use tiles::{
    HGEMM_BK, HGEMM_BM, IQ2S_BLOCK_BYTES, IQ4_XS_BYTES, Q2_0_BLOCK_BYTES, Q8_RECORD_ROWS,
    Q8_RECORDS, iq2s_tile_major, iq4xs_sequential, nv4_tile_major, nv4_tiles_fit, q2_0_tile_major,
    q8_records,
};
pub use weight::{HalfWeight, bf16_half_exponent};
