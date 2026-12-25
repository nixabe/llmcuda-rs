//! The formats of 4-bit E2M1 values: NVFP4 and MXFP4.

use super::rows::BlockSizeError;

/// Elements in one NVFP4 block.
pub const QK_NVFP4: usize = 64;

/// Elements under one NVFP4 sub-block scale.
pub const QK_NVFP4_SUB: usize = 16;

/// Bytes in one NVFP4 block: four scale bytes, then 32 bytes of nibbles.
pub const BLOCK_NVFP4_BYTES: usize = QK_NVFP4 / QK_NVFP4_SUB + QK_NVFP4 / 2;

/// E2M1 values, doubled, indexed by their four bits (sign in bit 3).
///
/// Ported from `kvalues_fp4` in llama.cpp's `ggml/src/ggml-common.h`.
pub const NVFP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Decode an unsigned E4M3 sub-block scale, already halved so that it
/// multiplies the doubled values of [`NVFP4_VALUES`].
///
/// Ported from `ggml_ue4m3_to_fp32` in llama.cpp's `ggml/src/ggml-impl.h`,
/// including its treatment of `0x7F` as zero.
pub fn nvfp4_scale(byte: u8) -> f32 {
    if byte == 0 || byte == 0x7F {
        return 0.0;
    }
    let exp = i32::from((byte >> 3) & 0xF);
    let man = f32::from(byte & 0x7);
    let raw = if exp == 0 {
        man * 2f32.powi(-9)
    } else {
        (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    };
    raw * 0.5
}

/// Dequantize a whole NVFP4 row.
///
/// Each 16-element sub-block stores its low nibbles first: byte `j` of a
/// sub-block holds element `j` in its low nibble and element `j + 8` in its
/// high one. Ported from `dequantize_row_nvfp4` in llama.cpp's
/// `ggml/src/ggml-quants.c`.
pub fn dequantize_row_nvfp4(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    if !bytes.len().is_multiple_of(BLOCK_NVFP4_BYTES) {
        return Err(BlockSizeError {
            format: "nvfp4 row",
            expected: BLOCK_NVFP4_BYTES,
            found: bytes.len() % BLOCK_NVFP4_BYTES,
        });
    }
    let mut out = vec![0.0f32; bytes.len() / BLOCK_NVFP4_BYTES * QK_NVFP4];
    for (block, y) in bytes
        .as_chunks::<BLOCK_NVFP4_BYTES>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<QK_NVFP4>().0)
    {
        for sub in 0..QK_NVFP4 / QK_NVFP4_SUB {
            let d = nvfp4_scale(block[sub]);
            for j in 0..QK_NVFP4_SUB / 2 {
                let q = block[4 + sub * (QK_NVFP4_SUB / 2) + j];
                y[sub * QK_NVFP4_SUB + j] = f32::from(NVFP4_VALUES[usize::from(q & 0xF)]) * d;
                y[sub * QK_NVFP4_SUB + j + QK_NVFP4_SUB / 2] =
                    f32::from(NVFP4_VALUES[usize::from(q >> 4)]) * d;
            }
        }
    }
    Ok(out)
}

/// Elements in one MXFP4 block.
pub const QK_MXFP4: usize = 32;

/// Bytes in one MXFP4 block: the scale byte, then 16 bytes of nibbles.
pub const BLOCK_MXFP4_BYTES: usize = 1 + QK_MXFP4 / 2;

/// Decode an E8M0 block scale, `2^(byte - 127)`, already halved so that it
/// multiplies the doubled values of [`NVFP4_VALUES`].
///
/// Ported from `ggml_e8m0_to_fp32_half` in llama.cpp's
/// `ggml/src/ggml-impl.h`, which reads 255 as a number too.
pub fn mxfp4_scale(byte: u8) -> f32 {
    let bits = match u32::from(byte) {
        e @ (0 | 1) => 0x0020_0000 << e,
        e => (e - 1) << 23,
    };
    f32::from_bits(bits)
}

/// Dequantize a whole MXFP4 row.
///
/// Byte `j` of a block's sixteen holds element `j` in its low nibble and
/// element `j + 16` in its high one. Ported from `dequantize_row_mxfp4` in
/// llama.cpp's `ggml/src/ggml-quants.c`.
pub fn dequantize_row_mxfp4(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    let (blocks, rest) = bytes.as_chunks::<BLOCK_MXFP4_BYTES>();
    if !rest.is_empty() {
        return Err(BlockSizeError {
            format: "mxfp4 row",
            expected: BLOCK_MXFP4_BYTES,
            found: rest.len(),
        });
    }
    let mut out = Vec::with_capacity(blocks.len() * QK_MXFP4);
    for [scale, values @ ..] in blocks {
        let d = mxfp4_scale(*scale);
        let value = |q: u8| f32::from(NVFP4_VALUES[usize::from(q)]) * d;
        out.extend(values.iter().map(|q| value(q & 15)));
        out.extend(values.iter().map(|q| value(q >> 4)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_mxfp4_block_is_its_values_times_a_power_of_two() {
        // 2^(129 - 127) = 4 over the values 0, 0.5, 1, 1.5, 2, 3, 4, 6.
        let mut block = [0u8; BLOCK_MXFP4_BYTES];
        block[0] = 129;
        for (j, b) in block[1..].iter_mut().enumerate() {
            *b = j as u8 | (15 - j as u8) << 4;
        }
        let out = dequantize_row_mxfp4(&block).unwrap();
        let values = [0.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0];
        for (i, v) in values.into_iter().enumerate() {
            assert_eq!((out[i], out[i + 8]), (v, -v));
            assert_eq!((out[31 - i], out[23 - i]), (v, -v));
        }
        assert_eq!(mxfp4_scale(127), 0.5);
        assert_eq!(f64::from(mxfp4_scale(0)), 2f64.powi(-128));
        assert_eq!(f64::from(mxfp4_scale(1)), 2f64.powi(-127));
        assert_eq!(f64::from(mxfp4_scale(2)), 2f64.powi(-126));
        assert!(dequantize_row_mxfp4(&block[1..]).is_err());
    }
}
