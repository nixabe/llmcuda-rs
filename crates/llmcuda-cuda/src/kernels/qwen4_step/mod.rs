//! `qwen4exp`'s narrow pass — a decode step, a batch of them, a prompt's
//! last rows — where it differs from the wide one: the stream mixer in two
//! launches, and the indexer's rotation across threads.
//!
//! [`super::qwen4`] has the operations one at a time, which is what a
//! differential test wants and what a wide pass can afford. A decode step
//! runs 81 mixers, and at one row each of them was seven launches whose
//! arithmetic the device finished faster than the host could issue them:
//! measured on the shipped file, the mixers were 4.2 ms of a 15.6 ms step's
//! kernel time and 570 of its 1,450 launches.
//!
//! - [`Qwen4StepKernels::mix_down`]: the bottleneck and the injection
//!   weights of every row, scaled, with the bottleneck's SiLU. One block per
//!   four output rows, its eight warps each taking an eighth of the 8,192
//!   inputs — the projection it replaces gave a row group one warp, which
//!   walked all of them serially.
//! - [`Qwen4StepKernels::mix_up`]: the gate projection, its sigmoid and the
//!   mean over streams, a warp per output channel over that channel's row of
//!   every stream. (A thread per channel, walking its rows alone, measured
//!   41 us a launch against this form's and the two launches it replaced.)
//! - [`Qwen4StepKernels::index_pool`] and
//!   [`Qwen4StepKernels::index_query`]: [`super::qwen4`]'s, with the rotary
//!   pairs — a double-precision power, sine and cosine each — split across a
//!   block's threads instead of walked by one.
//!
//! Both mixer kernels read a Q8_0 matrix in the split layout
//! ([`super::mma::MmaKernels::repack_q8_0_half`]): the quants contiguous,
//! one fp16 scale a 32-element block. A block's products are summed and the
//! scale applied to the sum, in fp32 throughout; the int8 reach the float
//! pipe through the mantissa of `2^23` rather than a conversion, which on
//! Turing issues at a quarter of the multiply-add rate.
//!
//! CUDA C++, compiled at load.

mod batch;
mod select;
mod settled;
mod step;
#[cfg(test)]
mod tests;

pub use batch::{BATCH_SLOTS, ReadGeometry};
pub use select::Qwen4SelectKernels;
#[cfg(test)]
use step::{DOWN_ROWS_BF16, DOWN_ROWS_Q8, DOWN_WARPS, MIX_TOKENS, STEP_SRC, UP_STREAMS};
pub use step::{INDEX_POOL_MAX_POSITIONS, Qwen4StepKernels, SplitMatrix};
