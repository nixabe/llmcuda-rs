//! IQ4_NL and IQ4_XS.

use half::f16;

use super::k_quants::QK_K;
use super::rows::{BlockSizeError, whole_blocks};

/// The sixteen values a 4-bit IQ4 index selects, shared by IQ4_NL and
/// IQ4_XS: a fixed non-linear grid, denser near zero.
///
/// Ported from `kvalues_iq4nl` in llama.cpp's `ggml/src/ggml-common.h`.
pub const IQ4NL_VALUES: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Elements in one IQ4_NL block.
pub const QK4_NL: usize = 32;

/// Bytes in one IQ4_NL block: the fp16 scale, then 16 bytes of indices.
pub const BLOCK_IQ4_NL_BYTES: usize = 2 + QK4_NL / 2;

/// Bytes in one IQ4_XS superblock: the fp16 scale, 16 bits of sub-block
/// scale high bits, four bytes of their low nibbles, 128 bytes of indices.
pub const BLOCK_IQ4_XS_BYTES: usize = 2 + 2 + QK_K / 64 + QK_K / 2;

/// The 32 table values one IQ4 sub-block's 16 index bytes select: byte `j`
/// holds element `j` in its low nibble and element `j + 16` in its high one.
pub fn iq4_codes(qs: &[u8; QK4_NL / 2]) -> [i8; QK4_NL] {
    let mut codes = [0i8; QK4_NL];
    for (j, &q) in qs.iter().enumerate() {
        codes[j] = IQ4NL_VALUES[usize::from(q & 0xF)];
        codes[j + QK4_NL / 2] = IQ4NL_VALUES[usize::from(q >> 4)];
    }
    codes
}

/// Dequantize a whole IQ4_NL row.
///
/// Ported from `dequantize_row_iq4_nl` in llama.cpp's
/// `ggml/src/ggml-quants.c`: every element is the block's fp16 scale times
/// its table value, in fp32.
pub fn dequantize_row_iq4_nl(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_IQ4_NL_BYTES * QK4_NL);
    append_row_iq4_nl(bytes, &mut out)?;
    Ok(out)
}

/// [`dequantize_row_iq4_nl`] onto the end of `out`, which allocates nothing
/// while `out` has room.
pub fn append_row_iq4_nl(bytes: &[u8], out: &mut Vec<f32>) -> Result<(), BlockSizeError> {
    whole_blocks(bytes, BLOCK_IQ4_NL_BYTES, "iq4_nl row")?;
    for block in bytes.as_chunks::<BLOCK_IQ4_NL_BYTES>().0 {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        let codes = iq4_codes(block[2..].try_into().expect("16 index bytes"));
        out.extend(codes.iter().map(|&c| d * f32::from(c)));
    }
    Ok(())
}

/// The eight sub-block scales of one IQ4_XS superblock, `d * (ls - 32)` with
/// `ls` the 6-bit multiplier: its low four bits are a nibble of `scales_l`,
/// its high two a pair of bits of `scales_h`.
///
/// Ported from `dequantize_row_iq4_xs` in llama.cpp's
/// `ggml/src/ggml-quants.c`.
pub fn iq4_xs_scales(block: &[u8; BLOCK_IQ4_XS_BYTES]) -> [f32; QK_K / 32] {
    let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let scales_h = u16::from_le_bytes([block[2], block[3]]);
    let scales_l = &block[4..4 + QK_K / 64];
    core::array::from_fn(|ib| {
        let low = (scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF;
        let high = ((scales_h >> (2 * ib)) & 3) as u8;
        d * f32::from(i16::from(low | high << 4) - 32)
    })
}

/// Quantizes 256 values into an IQ4_XS superblock.
///
/// Not a port of llama.cpp's search-based `quantize_row_iq4_nl_impl`: the
/// superblock scale puts the largest sub-block at the top multiplier, each
/// sub-block takes the multiplier nearest its own range, and each element the
/// nearest table value. It exists so tests can build well-formed blocks that
/// exercise every field; a file's blocks come from llama.cpp.
pub fn quantize_iq4_xs(x: &[f32; QK_K]) -> [u8; BLOCK_IQ4_XS_BYTES] {
    let mut block = [0u8; BLOCK_IQ4_XS_BYTES];
    let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    // The table spans -127..113; 120 keeps both signs inside it.
    let d = f16::from_f32(amax / (31.0 * 120.0));
    block[..2].copy_from_slice(&d.to_bits().to_le_bytes());
    let d = d.to_f32();
    let mut scales_h = 0u16;
    for ib in 0..QK_K / 32 {
        let sub = &x[ib * 32..][..32];
        let sub_max = sub.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let step = if d > 0.0 {
            (sub_max / (d * 120.0)).round().clamp(1.0, 31.0)
        } else {
            1.0
        };
        let ls = 32 + step as u8;
        block[4 + ib / 2] |= (ls & 0xF) << (4 * (ib % 2));
        scales_h |= u16::from(ls >> 4) << (2 * ib);
        let dl = d * step;
        for (j, &v) in sub.iter().enumerate() {
            let target = if dl > 0.0 { v / dl } else { 0.0 };
            let index = (0..16u8)
                .min_by(|&a, &b| {
                    let da = (f32::from(IQ4NL_VALUES[usize::from(a)]) - target).abs();
                    let db = (f32::from(IQ4NL_VALUES[usize::from(b)]) - target).abs();
                    da.total_cmp(&db)
                })
                .expect("sixteen candidates");
            block[8 + ib * 16 + j % 16] |= index << (4 * (j / 16));
        }
    }
    block[2..4].copy_from_slice(&scales_h.to_le_bytes());
    block
}

/// Dequantize a whole IQ4_XS row, in fp32 as llama.cpp does.
pub fn dequantize_row_iq4_xs(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    whole_blocks(bytes, BLOCK_IQ4_XS_BYTES, "iq4_xs row")?;
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_IQ4_XS_BYTES * QK_K);
    for block in bytes.as_chunks::<BLOCK_IQ4_XS_BYTES>().0 {
        let scales = iq4_xs_scales(block);
        let qs = &block[4 + QK_K / 64..];
        for (ib, &dl) in scales.iter().enumerate() {
            let codes = iq4_codes(qs[ib * 16..][..16].try_into().expect("16 index bytes"));
            out.extend(codes.iter().map(|&c| dl * f32::from(c)));
        }
    }
    Ok(out)
}

/// A whole IQ4_XS row as the binary16 values the tensor-core GEMMs stage:
/// each sub-block's `d * (ls - 32)`, exact in fp32, rounded to binary16,
/// and its product with the table value rounded again — the two roundings
/// the kernels perform, as for IQ2_S ([`half_row_iq2_s`](super::low_bit::half_row_iq2_s)).
pub fn half_row_iq4_xs(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    whole_blocks(bytes, BLOCK_IQ4_XS_BYTES, "iq4_xs row")?;
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_IQ4_XS_BYTES * QK_K);
    for block in bytes.as_chunks::<BLOCK_IQ4_XS_BYTES>().0 {
        let scales = iq4_xs_scales(block);
        let qs = &block[4 + QK_K / 64..];
        for (ib, &dl) in scales.iter().enumerate() {
            let step = f16::from_f32(dl).to_f32();
            let codes = iq4_codes(qs[ib * 16..][..16].try_into().expect("16 index bytes"));
            out.extend(
                codes
                    .iter()
                    .map(|&c| f16::from_f32(f32::from(c) * step).to_f32()),
            );
        }
    }
    Ok(out)
}
