use super::*;

#[test]
fn iq2_s_reads_index_high_bits_signs_and_nibble_scales() {
    let mut block = [0u8; BLOCK_IQ2_S_BYTES];
    block[..2].copy_from_slice(&f16::from_f32(2.0).to_bits().to_le_bytes());
    // Group 5 (sub-block 1, l = 1): index 0x2A7, signs on elements 0 and 6.
    block[2 + 5] = 0xA7;
    block[2 + 32 + 5] = 0b0100_0001;
    block[2 + 64 + 1] = 0b10 << 2;
    // Sub-block 1: low nibble 3 for elements 32..48, high 9 for 48..64.
    block[2 + 64 + 8 + 1] = 0x93;
    let row = dequantize_row_iq2_s(&block).unwrap();
    let grid = crate::iq2s_grid::IQ2S_GRID[0x2A7].to_le_bytes();
    let step = 2.0 * (0.5 + 3.0) * 0.25;
    for j in 0..8 {
        let sign = if j == 0 || j == 6 { -1.0 } else { 1.0 };
        assert_eq!(row[40 + j], sign * step * f32::from(grid[j]), "element {j}");
    }
    // Untouched groups read codebook entry 0 at their own scale.
    assert_eq!(row[0], 2.0 * 0.5 * 0.25 * 8.0);
    assert_eq!(row[48], 2.0 * 9.5 * 0.25 * 8.0);
    assert!(dequantize_row_iq2_s(&block[1..]).is_err());
}

#[test]
fn iq2_s_staged_values_are_binary16_within_an_ulp_of_the_row() {
    let mut block = [0u8; BLOCK_IQ2_S_BYTES];
    for (i, b) in block.iter_mut().enumerate() {
        *b = (i * 37 + 11) as u8;
    }
    block[..2].copy_from_slice(&f16::from_f32(0.0123).to_bits().to_le_bytes());
    let exact = dequantize_row_iq2_s(&block).unwrap();
    let staged = half_row_iq2_s(&block).unwrap();
    for (e, s) in exact.iter().zip(&staged) {
        assert_eq!(f16::from_f32(*s).to_f32(), *s);
        assert!((e - s).abs() <= e.abs() * 2f32.powi(-10), "{e} against {s}");
    }
}

#[test]
fn q2_0_codes_are_minus_one_to_two_low_bits_first() {
    let mut block = [0u8; BLOCK_Q2_0_BYTES];
    block[..2].copy_from_slice(&f16::from_f32(-0.75).to_bits().to_le_bytes());
    block[2] = 0b11_10_01_00;
    block[2 + 15] = 0b00_00_00_11;
    let row = dequantize_row_q2_0(&block).unwrap();
    assert_eq!(row[..4], [0.75, 0.0, -0.75, -1.5]);
    assert_eq!(row[60], -1.5);
    assert_eq!(row[4], 0.75);
    assert!(dequantize_row_q2_0(&block[..17]).is_err());
}
