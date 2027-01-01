//! Block-quantized dequantization, ported byte-for-byte from llama.cpp's
//! scalar reference implementation, plus a simple (non-optimal) quantizer
//! for each format used only to build round-trip differential tests.
//!
//! **Dequantization** is the operation that matters for correctness here:
//! this engine reads GGUF weights already quantized by someone else's
//! (optimal, search-based) quantizer, so the CPU reference only needs to
//! unpack their bit layout correctly. Those unpacking formulas are
//! transcribed directly from:
//! - Q8_0: `ggml/src/ggml-quants.c::dequantize_row_q8_0` (line 553-567) and
//!   `::quantize_row_q8_0_ref` (line 276-299) in `llama.cpp`.
//! - Q6_K: `ggml/src/ggml-quants.c::dequantize_row_q6_K` (line 1939-1968)
//!   in `llama.cpp`; block layout from `ggml/src/ggml-common.h` (search
//!   `block_q6_K`, `block_q8_0`).
//! - Q4_0: `ggml/src/ggml-quants.c::dequantize_row_q4_0`.
//! - Q4_K: `ggml/src/ggml-quants.c::dequantize_row_q4_K`, and the packed
//!   sub-scale reader `get_scale_min_k4` next to it.
//! - Q5_K: `ggml/src/ggml-quants.c::dequantize_row_q5_K`, same sub-scale
//!   reader plus a separate high-bit plane.
//!
//! ## Why these formats are here when no shipped file uses them
//!
//! `docs/MODEL.md` records that the two target files use exactly four types
//! between them — F32, Q8_0, Q6_K, BF16. Q4_K and Q5_K are what the ordinary
//! community quant of either architecture is built from (`Q4_K_M` is a
//! *mixture* of Q4_K, Q5_K and Q6_K, not uniform Q4_K), and Q4_0 is the
//! legacy 32-element form. A device kernel for any of them is only as
//! trustworthy as the scalar reference it is checked against, so the
//! reference lands first and separately.
//!
//! **Quantization** here is a simple, correct-by-construction encoder built
//! only so a synthetic vector can be round-tripped through
//! quantize-then-dequantize and checked against an error bound. It is
//! *not* a port of llama.cpp's actual quantizer, which searches for a
//! least-squares-optimal scale per block (`quantize_row_q6_K_impl`); ours
//! picks the scale directly from the block's max magnitude. That is fine
//! for testing the dequantization bit-unpacking (the thing this engine
//! actually depends on) but would give worse compression than the real
//! quantizer if used to produce a GGUF file.

mod iq4;
mod k_quants;
mod linear;
mod low_bit;
#[cfg(test)]
mod low_bit_tests;
mod nvfp4;
mod quantize_k;
#[cfg(test)]
mod row_tests;
mod rows;
#[cfg(test)]
mod tests;

#[cfg(test)]
use half::f16;
pub use iq4::{
    BLOCK_IQ4_NL_BYTES, BLOCK_IQ4_XS_BYTES, IQ4NL_VALUES, QK4_NL, append_row_iq4_nl,
    dequantize_row_iq4_nl, dequantize_row_iq4_xs, half_row_iq4_xs, iq4_codes, iq4_xs_scales,
    quantize_iq4_xs,
};
pub(crate) use k_quants::get_scale_min_k4;
pub use k_quants::{
    BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, BlockQ4K, BlockQ5K, BlockQ6K,
    K_SCALE_SIZE, QK_K, dequantize_q4_k, dequantize_q5_k, dequantize_q6_k, half_row_q4_k,
    q4_k_minima,
};
#[cfg(test)]
use k_quants::{fma_f16, q6_k_group_positions, set_scale_min_k4};
pub use linear::{
    BLOCK_Q4_0_BYTES, BLOCK_Q8_0_BYTES, BlockQ4_0, BlockQ8_0, QK4_0, QK8_0, dequantize_q4_0,
    dequantize_q8_0, quantize_q4_0, quantize_q8_0,
};
pub use low_bit::{
    BLOCK_IQ1_M_BYTES, BLOCK_IQ1_S_BYTES, BLOCK_IQ2_S_BYTES, BLOCK_IQ2_XS_BYTES,
    BLOCK_IQ2_XXS_BYTES, BLOCK_IQ3_S_BYTES, BLOCK_IQ3_XXS_BYTES, BLOCK_Q2_0_BYTES,
    BLOCK_Q2_K_BYTES, BLOCK_Q3_K_BYTES, BLOCK_Q4_1_BYTES, BLOCK_Q5_0_BYTES, BLOCK_Q5_1_BYTES,
    IQ1S_DELTA, QK2_0, dequantize_row_iq1_m, dequantize_row_iq1_s, dequantize_row_iq2_s,
    dequantize_row_iq2_xs, dequantize_row_iq2_xxs, dequantize_row_iq3_s, dequantize_row_iq3_xxs,
    dequantize_row_q2_0, dequantize_row_q2_k, dequantize_row_q3_k, dequantize_row_q4_1,
    dequantize_row_q5_0, dequantize_row_q5_1, half_row_iq2_s, iq2_s_codes, q3_k_scales,
};
pub use nvfp4::{
    BLOCK_MXFP4_BYTES, BLOCK_NVFP4_BYTES, NVFP4_VALUES, QK_MXFP4, QK_NVFP4, QK_NVFP4_SUB,
    dequantize_row_mxfp4, dequantize_row_nvfp4, mxfp4_scale, nvfp4_scale,
};
pub use quantize_k::{quantize_q4_k, quantize_q5_k, quantize_q6_k};
pub use rows::{
    BlockSizeError, dequantize_row_bf16, dequantize_row_f16, dequantize_row_q4_0,
    dequantize_row_q4_k, dequantize_row_q5_k, dequantize_row_q6_k, dequantize_row_q8_0,
    dequantize_tensor, requantize_q8_0,
};
