//! A tensor's bytes, of any format, as rows of fp32.

use half::f16;

use super::iq4::{dequantize_row_iq4_nl, dequantize_row_iq4_xs};
use super::k_quants::{
    BLOCK_Q4_K_BYTES, BLOCK_Q5_K_BYTES, BLOCK_Q6_K_BYTES, BlockQ4K, BlockQ5K, BlockQ6K, QK_K,
    dequantize_q4_k, dequantize_q5_k, dequantize_q6_k,
};
use super::linear::{
    BLOCK_Q4_0_BYTES, BLOCK_Q8_0_BYTES, BlockQ4_0, BlockQ8_0, QK4_0, QK8_0, dequantize_q4_0,
    dequantize_q8_0, quantize_q8_0,
};
use super::low_bit::{
    dequantize_row_iq1_m, dequantize_row_iq1_s, dequantize_row_iq2_s, dequantize_row_iq2_xs,
    dequantize_row_iq2_xxs, dequantize_row_iq3_s, dequantize_row_iq3_xxs, dequantize_row_q2_0,
    dequantize_row_q2_k, dequantize_row_q3_k, dequantize_row_q4_1, dequantize_row_q5_0,
    dequantize_row_q5_1,
};
use super::nvfp4::{dequantize_row_mxfp4, dequantize_row_nvfp4};

/// A block's bytes were the wrong length for its format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSizeError {
    /// Format name, for the message.
    pub format: &'static str,
    /// Bytes the format requires.
    pub expected: usize,
    /// Bytes supplied.
    pub found: usize,
}

impl core::fmt::Display for BlockSizeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} needs {} bytes per block, got {}",
            self.format, self.expected, self.found
        )
    }
}

impl std::error::Error for BlockSizeError {}

/// Dequantize a whole Q8_0 row.
///
/// `bytes` must be a whole number of blocks; the returned length is
/// `bytes.len() / BLOCK_Q8_0_BYTES * QK8_0`.
pub fn dequantize_row_q8_0(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    if !bytes.len().is_multiple_of(BLOCK_Q8_0_BYTES) {
        return Err(BlockSizeError {
            format: "q8_0 row",
            expected: BLOCK_Q8_0_BYTES,
            found: bytes.len() % BLOCK_Q8_0_BYTES,
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_Q8_0_BYTES * QK8_0);
    for chunk in bytes.as_chunks::<BLOCK_Q8_0_BYTES>().0 {
        out.extend_from_slice(&dequantize_q8_0(&BlockQ8_0::from_bytes(chunk)?));
    }
    Ok(out)
}

/// Dequantize a whole Q6_K row.
pub fn dequantize_row_q6_k(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    if !bytes.len().is_multiple_of(BLOCK_Q6_K_BYTES) {
        return Err(BlockSizeError {
            format: "q6_K row",
            expected: BLOCK_Q6_K_BYTES,
            found: bytes.len() % BLOCK_Q6_K_BYTES,
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_Q6_K_BYTES * QK_K);
    for chunk in bytes.as_chunks::<BLOCK_Q6_K_BYTES>().0 {
        out.extend_from_slice(&dequantize_q6_k(&BlockQ6K::from_bytes(chunk)?));
    }
    Ok(out)
}

/// Dequantize a whole Q4_0 row.
pub fn dequantize_row_q4_0(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    if !bytes.len().is_multiple_of(BLOCK_Q4_0_BYTES) {
        return Err(BlockSizeError {
            format: "q4_0 row",
            expected: BLOCK_Q4_0_BYTES,
            found: bytes.len() % BLOCK_Q4_0_BYTES,
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_Q4_0_BYTES * QK4_0);
    for chunk in bytes.as_chunks::<BLOCK_Q4_0_BYTES>().0 {
        out.extend_from_slice(&dequantize_q4_0(&BlockQ4_0::from_bytes(chunk)?));
    }
    Ok(out)
}

/// Dequantize a whole Q4_K row.
pub fn dequantize_row_q4_k(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    if !bytes.len().is_multiple_of(BLOCK_Q4_K_BYTES) {
        return Err(BlockSizeError {
            format: "q4_K row",
            expected: BLOCK_Q4_K_BYTES,
            found: bytes.len() % BLOCK_Q4_K_BYTES,
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_Q4_K_BYTES * QK_K);
    for chunk in bytes.as_chunks::<BLOCK_Q4_K_BYTES>().0 {
        out.extend_from_slice(&dequantize_q4_k(&BlockQ4K::from_bytes(chunk)?));
    }
    Ok(out)
}

/// Dequantize a whole Q5_K row.
pub fn dequantize_row_q5_k(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    if !bytes.len().is_multiple_of(BLOCK_Q5_K_BYTES) {
        return Err(BlockSizeError {
            format: "q5_K row",
            expected: BLOCK_Q5_K_BYTES,
            found: bytes.len() % BLOCK_Q5_K_BYTES,
        });
    }
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_Q5_K_BYTES * QK_K);
    for chunk in bytes.as_chunks::<BLOCK_Q5_K_BYTES>().0 {
        out.extend_from_slice(&dequantize_q5_k(&BlockQ5K::from_bytes(chunk)?));
    }
    Ok(out)
}

/// Widen an fp16 row to fp32.
pub fn dequantize_row_f16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16::from_le_bytes(*c).to_f32())
        .collect()
}

/// Widen a bf16 row to fp32.
///
/// bf16 is fp32 with the low 16 mantissa bits removed, so widening is a
/// shift — not the fp16 conversion, which has a different exponent width.
/// Getting these two confused produces values wrong by large powers of two,
/// which is exactly the kind of error that still looks like a plausible
/// weight distribution.
pub fn dequantize_row_bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
        .collect()
}

pub(super) fn whole_blocks(
    bytes: &[u8],
    block: usize,
    format: &'static str,
) -> Result<(), BlockSizeError> {
    if bytes.len().is_multiple_of(block) {
        Ok(())
    } else {
        Err(BlockSizeError {
            format,
            expected: block,
            found: bytes.len() % block,
        })
    }
}

// ---- the remaining community formats ---------------------------------------
//
// Each is ported from the `dequantize_row_*` of the same name in llama.cpp's
// `ggml/src/ggml-quants.c` and computes what it computes, in fp32, element
// for element. They are the references the device readers of unsloth's
// low-bit Qwen4 quants and its swappable n-gram tables are held to.

pub(super) fn half_at(bytes: &[u8], at: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[at], bytes[at + 1]])).to_f32()
}

/// Rows of the generic block shape: `bytes` in `block`-byte blocks, each
/// expanded by `f` into `elems` values.
pub(super) fn rows_of<const B: usize>(
    bytes: &[u8],
    elems: usize,
    format: &'static str,
    mut f: impl FnMut(&[u8; B], &mut [f32]),
) -> Result<Vec<f32>, BlockSizeError> {
    whole_blocks(bytes, B, format)?;
    let blocks = bytes.as_chunks::<B>().0;
    let mut out = vec![0.0f32; blocks.len() * elems];
    for (block, y) in blocks.iter().zip(out.chunks_mut(elems)) {
        f(block, y);
    }
    Ok(out)
}

/// Dequantize a whole tensor of any format this crate has a reference for,
/// in the file's element order.
pub fn dequantize_tensor(
    ty: llmcuda_gguf::GgmlType,
    bytes: &[u8],
) -> Result<Vec<f32>, BlockSizeError> {
    use llmcuda_gguf::GgmlType;
    match ty {
        GgmlType::F32 => {
            whole_blocks(bytes, 4, "f32 row")?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
        GgmlType::F16 => Ok(dequantize_row_f16(bytes)),
        GgmlType::Bf16 => Ok(dequantize_row_bf16(bytes)),
        GgmlType::Q8_0 => dequantize_row_q8_0(bytes),
        GgmlType::Q4_0 => dequantize_row_q4_0(bytes),
        GgmlType::Q4K => dequantize_row_q4_k(bytes),
        GgmlType::Q5K => dequantize_row_q5_k(bytes),
        GgmlType::Q6K => dequantize_row_q6_k(bytes),
        GgmlType::Mxfp4 => dequantize_row_mxfp4(bytes),
        GgmlType::Nvfp4 => dequantize_row_nvfp4(bytes),
        GgmlType::Iq2S => dequantize_row_iq2_s(bytes),
        GgmlType::Q2_0 => dequantize_row_q2_0(bytes),
        GgmlType::Iq4Nl => dequantize_row_iq4_nl(bytes),
        GgmlType::Iq4Xs => dequantize_row_iq4_xs(bytes),
        GgmlType::Q4_1 => dequantize_row_q4_1(bytes),
        GgmlType::Q5_0 => dequantize_row_q5_0(bytes),
        GgmlType::Q5_1 => dequantize_row_q5_1(bytes),
        GgmlType::Q2K => dequantize_row_q2_k(bytes),
        GgmlType::Q3K => dequantize_row_q3_k(bytes),
        GgmlType::Iq2Xxs => dequantize_row_iq2_xxs(bytes),
        GgmlType::Iq2Xs => dequantize_row_iq2_xs(bytes),
        GgmlType::Iq3Xxs => dequantize_row_iq3_xxs(bytes),
        GgmlType::Iq3S => dequantize_row_iq3_s(bytes),
        GgmlType::Iq1S => dequantize_row_iq1_s(bytes),
        GgmlType::Iq1M => dequantize_row_iq1_m(bytes),
    }
}

/// A tensor of any format [`dequantize_tensor`] reads, encoded again as
/// Q8_0 in the file's layout: 34 bytes a block of 32 values.
///
/// This is a requantization, and so a change to the weights: each value
/// moves by at most half a Q8_0 step, which is `1 / 254` of its block's
/// largest magnitude. For a 5-bit K-quant, whose sub-block of 32 has 32
/// levels across its range, that is about a sixteenth of one of its own
/// steps. It is for a tensor whose exact values the caller has decided it
/// can give up to reach the kernels that read Q8_0 — not for one a reference
/// is compared against.
pub fn requantize_q8_0(
    ty: llmcuda_gguf::GgmlType,
    bytes: &[u8],
) -> Result<Vec<u8>, BlockSizeError> {
    let values = dequantize_tensor(ty, bytes)?;
    if !values.len().is_multiple_of(QK8_0) {
        return Err(BlockSizeError {
            format: "q8_0 requantization",
            expected: QK8_0,
            found: values.len() % QK8_0,
        });
    }
    let mut out = Vec::with_capacity(values.len() / QK8_0 * BLOCK_Q8_0_BYTES);
    for block in values.as_chunks::<QK8_0>().0 {
        let q = quantize_q8_0(block);
        out.extend_from_slice(&q.d.to_le_bytes());
        out.extend(q.qs.iter().map(|&v| v as u8));
    }
    Ok(out)
}
