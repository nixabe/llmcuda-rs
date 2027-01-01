//! The routed experts on the integer tensor cores, for the formats a
//! community quantization stores them in: Q4_K, Q5_K, IQ4_XS, and Q6_K where
//! it sits beside one of those.
//!
//! [`super::moe`]'s tensor-core kernels read Q6_K gate and up stacks and a
//! Q8_0 down stack, which is what the two files the engine was tuned on
//! ship. A `Q4_K_M` file stores none of its routed stacks that way, so every
//! width of it ran the fp32 `*_community` kernels. These are the same
//! contraction — a dispatch block's slots against one expert's rows, int8
//! activations, `mma.m8n8k16` — over weights decoded to int8 **as they are
//! staged** rather than in the inner loop, which is what lets one loop body
//! serve four formats.
//!
//! # One representation for four formats
//!
//! Every format here is `weight = d * mult * q - dmin * m` over a 32-element
//! sub-block (16 for Q6_K), with `q` a small integer:
//!
//! | Format | `q` | `mult` | `m` |
//! | --- | --- | --- | --- |
//! | Q4_K | 4 bits, 0..15 | 6-bit scale | 6-bit minimum |
//! | Q5_K | 5 bits, 0..31 | 6-bit scale | 6-bit minimum |
//! | IQ4_XS | `kvalues_iq4nl[4 bits]`, -127..113 | `ls - 32` | none |
//! | Q6_K | 6 bits less 32 | int8 scale per 16 | none |
//!
//! A warp stages the eight weight rows it contracts: lane `l` decodes the
//! 32 elements of row `l & 7`, sub-block `l >> 3`, to int8, and writes the
//! row's record — `d`, `dmin`, eight `mult` and four `m` — beside them. The
//! products of a sub-block accumulate in int32, are multiplied by `mult`
//! there, and convert to float once per 32 elements.
//!
//! # The minimum
//!
//! `- dmin * m` is a constant over a sub-block, so its contribution to a dot
//! product is `- dmin * m * sum(x)` over that sub-block. The activations are
//! int8 with one scale per 32, so `sum(x)` is that scale times an integer
//! sum: one float per token and sub-block, computed once a layer
//! (`MoeKqKernels::block_sums`, or by the gate/up kernel as it quantizes
//! its own output) and staged beside the activation scales. The inner loop
//! pays one multiply-add per accumulator and sub-block for it.
//!
//! # The narrow pass
//!
//! A pass narrower than `MIN_TOKENS` has kernels of its own here too, for
//! Q4_K, Q5_K and IQ4_XS — Q6_K gate and up have [`super::moe`]'s. They are
//! integer dot products, four weights an instruction, against activations
//! quantized to 22 bits a block of 32 (`narrow_int.cuh`, which has why 22):
//! a layer's gate, up and down take 0.120 ms at three sequences and 0.057
//! at one on the shipped `qwen4exp` file. Their fp32 predecessors
//! (`kq_ffn_gemv_*`, `kq_down_gemv_*`) took 0.186 and 0.076; they remain as
//! the Q6_K down projection's kernel, as what `LLMCUDA_KQ_FP32` selects for
//! a comparison, and for buffers allocated without the integer scratch.
//!
//! # What it costs in accuracy
//!
//! The narrow integer kernels round an activation at 2^-21 of its block's
//! largest and sum exactly; against the scalar reference their error is the
//! fp32 kernels' own (`moe_quant_formats_differential`, at the same
//! bounds). The wide ones cost exactly what
//! [`super::moe`]'s tensor-core path costs: the activations are
//! rounded to int8 per 32-element block. The weights are exact — the int8
//! staged is the format's own integer — so the differential test holds these
//! kernels to the fp32 reference at the bound the activation rounding sets,
//! which is the bound the Q6_K path is held to.

mod format;
mod gemv;
mod kernels;
#[cfg(test)]
mod tests;

pub use format::KqFormat;
pub(crate) use format::{KqActivations, KqDispatch, KqShape};
pub(crate) use gemv::FLAT_BLOCKS;
#[cfg(test)]
pub(crate) use gemv::SLOT_TILES;
pub(crate) use kernels::{FP16_PRIMS_SRC, INT_PRIMS_SRC, MIN_TOKENS, MoeKqKernels};
#[cfg(test)]
use kernels::{down_shared_bytes, ffn_shared_bytes};
