//! The formats of a file's lowest bits: Q2 and Q3, and the IQ grids.

use half::f16;

use super::k_quants::QK_K;
use super::linear::QK4_0;
use super::rows::{BlockSizeError, half_at, rows_of, whole_blocks};

/// Bytes in one IQ2_S superblock: the scale, 32 index bytes, 32 sign
/// bytes, 8 bytes of index high bits and 8 of sub-block scales.
pub const BLOCK_IQ2_S_BYTES: usize = 2 + QK_K / 4 + QK_K / 16;

/// One IQ2_S superblock as the integer codes and scales it stores: the
/// signed codebook magnitudes (±8, ±25, ±43) and, per sixteen elements,
/// `d * (2 * ls + 1) / 8` with `ls` the 4-bit sub-block scale. An element is
/// the product of the two.
///
/// Ported from `dequantize_row_iq2_s` in llama.cpp's
/// `ggml/src/ggml-quants.c`, whose `d * (0.5 + ls) * 0.25` is the same
/// scale: group `l` of a 32-element sub-block indexes the codebook with its
/// byte of `qs` and bits `2l, 2l + 1` of the sub-block's `qh` byte, takes
/// its signs from the byte 32 further on, and groups 0–1 read the low
/// nibble of the scale byte, 2–3 the high one.
pub fn iq2_s_codes(block: &[u8; BLOCK_IQ2_S_BYTES]) -> ([i8; QK_K], [f32; QK_K / 16]) {
    let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let (qs, signs) = block[2..2 + QK_K / 4].split_at(QK_K / 8);
    let qh = &block[2 + QK_K / 4..][..QK_K / 32];
    let scales = &block[2 + QK_K / 4 + QK_K / 32..];
    let mut codes = [0i8; QK_K];
    let mut steps = [0.0f32; QK_K / 16];
    for ib32 in 0..QK_K / 32 {
        for half in 0..2 {
            let ls = (scales[ib32] >> (4 * half)) & 0xF;
            steps[ib32 * 2 + half] = d * f32::from(2 * ls + 1) * 0.125;
        }
        for l in 0..4 {
            let group = ib32 * 4 + l;
            let index = usize::from(qs[group]) | (usize::from(qh[ib32] >> (2 * l)) & 3) << 8;
            let grid = crate::iq2s_grid::IQ2S_GRID[index].to_le_bytes();
            for j in 0..8 {
                let magnitude = grid[j] as i8;
                codes[group * 8 + j] = if signs[group] >> j & 1 == 1 {
                    -magnitude
                } else {
                    magnitude
                };
            }
        }
    }
    (codes, steps)
}

/// Dequantize a whole IQ2_S row, in fp32 as llama.cpp does.
pub fn dequantize_row_iq2_s(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    whole_blocks(bytes, BLOCK_IQ2_S_BYTES, "iq2_s row")?;
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_IQ2_S_BYTES * QK_K);
    for block in bytes.as_chunks::<BLOCK_IQ2_S_BYTES>().0 {
        let (codes, steps) = iq2_s_codes(block);
        out.extend(
            codes
                .iter()
                .enumerate()
                .map(|(i, &c)| f32::from(c) * steps[i / 16]),
        );
    }
    Ok(out)
}

/// A whole IQ2_S row as the binary16 values the tensor-core GEMMs stage:
/// each sub-block scale is rounded to binary16 first and the product with
/// the code rounded again, the two roundings the kernels perform.
pub fn half_row_iq2_s(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    whole_blocks(bytes, BLOCK_IQ2_S_BYTES, "iq2_s row")?;
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_IQ2_S_BYTES * QK_K);
    for block in bytes.as_chunks::<BLOCK_IQ2_S_BYTES>().0 {
        let (codes, steps) = iq2_s_codes(block);
        out.extend(codes.iter().enumerate().map(|(i, &c)| {
            let step = f16::from_f32(steps[i / 16]).to_f32();
            f16::from_f32(f32::from(c) * step).to_f32()
        }));
    }
    Ok(out)
}

/// Elements in one Q2_0 block.
pub const QK2_0: usize = 64;

/// Bytes in one Q2_0 block: the scale, then two bits an element.
pub const BLOCK_Q2_0_BYTES: usize = 2 + QK2_0 / 4;

/// Dequantize a whole Q2_0 row: element `j` is bits `2 (j % 4)` of byte
/// `j / 4`, and codes 0 to 3 are -1, 0, 1 and 2 times the block's scale.
/// Every value is a binary16 (a doubling at most), so this is also what
/// the GEMMs stage.
///
/// Ported from `dequantize_row_q2_0` in llama.cpp's
/// `ggml/src/ggml-quants.c`.
pub fn dequantize_row_q2_0(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    whole_blocks(bytes, BLOCK_Q2_0_BYTES, "q2_0 row")?;
    let mut out = Vec::with_capacity(bytes.len() / BLOCK_Q2_0_BYTES * QK2_0);
    for block in bytes.as_chunks::<BLOCK_Q2_0_BYTES>().0 {
        let d = f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
        out.extend((0..QK2_0).map(|j| {
            let q = (block[2 + j / 4] >> (2 * (j % 4))) & 3;
            (f32::from(q) - 1.0) * d
        }));
    }
    Ok(out)
}

/// Bytes in one Q4_1 block: scale, minimum, 16 bytes of nibbles.
pub const BLOCK_Q4_1_BYTES: usize = 4 + QK4_0 / 2;

/// Bytes in one Q5_0 block: scale, 32 high bits, 16 bytes of nibbles.
pub const BLOCK_Q5_0_BYTES: usize = 2 + 4 + QK4_0 / 2;

/// Bytes in one Q5_1 block: scale, minimum, 32 high bits, 16 bytes of nibbles.
pub const BLOCK_Q5_1_BYTES: usize = 4 + 4 + QK4_0 / 2;

/// Bytes in one Q2_K superblock.
pub const BLOCK_Q2_K_BYTES: usize = QK_K / 16 + QK_K / 4 + 4;

/// Bytes in one Q3_K superblock.
pub const BLOCK_Q3_K_BYTES: usize = QK_K / 8 + QK_K / 4 + 12 + 2;

/// Bytes in one IQ2_XXS superblock.
pub const BLOCK_IQ2_XXS_BYTES: usize = 2 + QK_K / 4;

/// Bytes in one IQ2_XS superblock.
pub const BLOCK_IQ2_XS_BYTES: usize = 2 + QK_K / 4 + QK_K / 32;

/// Bytes in one IQ3_XXS superblock.
pub const BLOCK_IQ3_XXS_BYTES: usize = 2 + 3 * (QK_K / 8);

/// Bytes in one IQ3_S superblock: scale, 64 index bytes, 8 index high-bit
/// bytes, 32 sign bytes, 4 scale bytes.
pub const BLOCK_IQ3_S_BYTES: usize = 2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + QK_K / 64;

/// Bytes in one IQ1_S superblock.
pub const BLOCK_IQ1_S_BYTES: usize = 2 + QK_K / 8 + QK_K / 16;

/// Bytes in one IQ1_M superblock.
pub const BLOCK_IQ1_M_BYTES: usize = QK_K / 8 + QK_K / 16 + QK_K / 32;

/// IQ1_S and IQ1_M add or subtract this from every grid value.
pub const IQ1S_DELTA: f32 = 0.125;

/// Dequantize a whole Q4_1 row: `q * d + m`.
pub fn dequantize_row_q4_1(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    rows_of::<BLOCK_Q4_1_BYTES>(bytes, 32, "q4_1 row", |b, y| {
        let (d, m) = (half_at(b, 0), half_at(b, 2));
        for j in 0..16 {
            y[j] = f32::from(b[4 + j] & 0xF) * d + m;
            y[j + 16] = f32::from(b[4 + j] >> 4) * d + m;
        }
    })
}

/// Dequantize a whole Q5_0 row: `(q - 16) * d`, the fifth bit of element
/// `j` in bit `j` of the block's 32-bit `qh`.
pub fn dequantize_row_q5_0(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    rows_of::<BLOCK_Q5_0_BYTES>(bytes, 32, "q5_0 row", |b, y| {
        let d = half_at(b, 0);
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        for j in 0..16 {
            let h0 = ((qh >> j) << 4) as u8 & 0x10;
            let h1 = (qh >> (j + 12)) as u8 & 0x10;
            y[j] = f32::from(i16::from((b[6 + j] & 0xF) | h0) - 16) * d;
            y[j + 16] = f32::from(i16::from((b[6 + j] >> 4) | h1) - 16) * d;
        }
    })
}

/// Dequantize a whole Q5_1 row: `q * d + m`, the fifth bit as Q5_0's.
pub fn dequantize_row_q5_1(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    rows_of::<BLOCK_Q5_1_BYTES>(bytes, 32, "q5_1 row", |b, y| {
        let (d, m) = (half_at(b, 0), half_at(b, 2));
        let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        for j in 0..16 {
            let h0 = ((qh >> j) << 4) as u8 & 0x10;
            let h1 = (qh >> (j + 12)) as u8 & 0x10;
            y[j] = f32::from((b[8 + j] & 0xF) | h0) * d + m;
            y[j + 16] = f32::from((b[8 + j] >> 4) | h1) * d + m;
        }
    })
}

/// Dequantize a whole Q2_K row. Layout: 16 scale bytes (low nibble scale,
/// high nibble minimum), 64 bytes of 2-bit codes, `d`, `dmin`.
pub fn dequantize_row_q2_k(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    rows_of::<BLOCK_Q2_K_BYTES>(bytes, QK_K, "q2_K row", |b, y| {
        let (scales, rest) = b.split_at(QK_K / 16);
        let q_all = &rest[..QK_K / 4];
        let d = half_at(b, QK_K / 16 + QK_K / 4);
        let min = half_at(b, QK_K / 16 + QK_K / 4 + 2);
        let mut out = 0;
        let mut is = 0;
        for n in 0..2 {
            let q = &q_all[n * 32..];
            for j in 0..4 {
                let shift = 2 * j;
                for half in 0..2 {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * f32::from(sc & 0xF);
                    let ml = min * f32::from(sc >> 4);
                    for l in 0..16 {
                        y[out] = dl * f32::from((q[l + 16 * half] >> shift) & 3) - ml;
                        out += 1;
                    }
                }
            }
        }
    })
}

/// Dequantize a whole Q3_K row. Layout: 32 bytes of high-bit mask, 64 of
/// 2-bit codes, 12 of packed 6-bit scales, `d`.
pub fn dequantize_row_q3_k(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    rows_of::<BLOCK_Q3_K_BYTES>(bytes, QK_K, "q3_K row", |b, y| {
        let hm = &b[..QK_K / 8];
        let q_all = &b[QK_K / 8..][..QK_K / 4];
        let raw = &b[QK_K / 8 + QK_K / 4..][..12];
        let d_all = half_at(b, QK_K / 8 + QK_K / 4 + 12);
        let scales = q3_k_scales(raw.try_into().expect("12 scale bytes"));
        let mut out = 0;
        let mut is = 0;
        let mut m = 1u8;
        for n in 0..2 {
            let q = &q_all[n * 32..];
            for j in 0..4 {
                let shift = 2 * j;
                for half in 0..2 {
                    let dl = d_all * f32::from(scales[is] - 32);
                    is += 1;
                    for l in 0..16 {
                        let i = l + 16 * half;
                        let low = i8::try_from((q[i] >> shift) & 3).expect("two bits");
                        let sub = if hm[i] & m != 0 { 0 } else { 4 };
                        y[out] = dl * f32::from(low - sub);
                        out += 1;
                    }
                }
                m <<= 1;
            }
        }
    })
}

/// Q3_K's sixteen 6-bit sub-block scales, unpacked as llama.cpp's
/// `kmask1`/`kmask2` shuffle does: still biased by 32.
pub fn q3_k_scales(raw: &[u8; 12]) -> [i8; 16] {
    let word =
        |i: usize| u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
    let (kmask1, kmask2) = (0x0303_0303u32, 0x0f0f_0f0fu32);
    let (a0, a1, tmp) = (word(0), word(1), word(2));
    let aux = [
        (a0 & kmask2) | ((tmp & kmask1) << 4),
        (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4),
        ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
        ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4),
    ];
    core::array::from_fn(|i| aux[i / 4].to_le_bytes()[i % 4] as i8)
}

/// Eight grid magnitudes with the signs of `signs` applied, times `db`.
fn signed8(grid: [u8; 8], signs: u8, db: f32, y: &mut [f32]) {
    for j in 0..8 {
        let v = db * f32::from(grid[j]);
        y[j] = if signs >> j & 1 == 1 { -v } else { v };
    }
}

/// Dequantize a whole IQ2_XXS row.
pub fn dequantize_row_iq2_xxs(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    use crate::iq_grids::{IQ2XXS_GRID, KSIGNS_IQ2XS};
    rows_of::<BLOCK_IQ2_XXS_BYTES>(bytes, QK_K, "iq2_xxs row", |b, y| {
        let d = half_at(b, 0);
        for ib32 in 0..QK_K / 32 {
            let q = &b[2 + 8 * ib32..][..8];
            let aux1 = u32::from_le_bytes([q[4], q[5], q[6], q[7]]);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            for l in 0..4 {
                let grid = IQ2XXS_GRID[usize::from(q[l])].to_le_bytes();
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                signed8(grid, signs, db, &mut y[ib32 * 32 + l * 8..]);
            }
        }
    })
}

/// Dequantize a whole IQ2_XS row.
pub fn dequantize_row_iq2_xs(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    use crate::iq_grids::{IQ2XS_GRID, KSIGNS_IQ2XS};
    rows_of::<BLOCK_IQ2_XS_BYTES>(bytes, QK_K, "iq2_xs row", |b, y| {
        let d = half_at(b, 0);
        let scales = &b[2 + QK_K / 4..];
        for ib32 in 0..QK_K / 32 {
            let db = [
                d * (0.5 + f32::from(scales[ib32] & 0xF)) * 0.25,
                d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25,
            ];
            for l in 0..4 {
                let at = 2 + 2 * (4 * ib32 + l);
                let q = u16::from_le_bytes([b[at], b[at + 1]]);
                let grid = IQ2XS_GRID[usize::from(q & 511)].to_le_bytes();
                let signs = KSIGNS_IQ2XS[usize::from(q >> 9)];
                signed8(grid, signs, db[l / 2], &mut y[ib32 * 32 + l * 8..]);
            }
        }
    })
}

/// Dequantize a whole IQ3_XXS row.
pub fn dequantize_row_iq3_xxs(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    use crate::iq_grids::{IQ3XXS_GRID, KSIGNS_IQ2XS};
    rows_of::<BLOCK_IQ3_XXS_BYTES>(bytes, QK_K, "iq3_xxs row", |b, y| {
        let d = half_at(b, 0);
        let qs_all = &b[2..2 + QK_K / 4];
        let scales_and_signs = &b[2 + QK_K / 4..];
        for ib32 in 0..QK_K / 32 {
            let s = &scales_and_signs[4 * ib32..];
            let aux = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            let qs = &qs_all[8 * ib32..];
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[usize::from(qs[2 * l])].to_le_bytes();
                let g2 = IQ3XXS_GRID[usize::from(qs[2 * l + 1])].to_le_bytes();
                let grid = [g1[0], g1[1], g1[2], g1[3], g2[0], g2[1], g2[2], g2[3]];
                signed8(grid, signs, db, &mut y[ib32 * 32 + l * 8..]);
            }
        }
    })
}

/// Dequantize a whole IQ3_S row.
pub fn dequantize_row_iq3_s(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    use crate::iq_grids::IQ3S_GRID;
    rows_of::<BLOCK_IQ3_S_BYTES>(bytes, QK_K, "iq3_s row", |b, y| {
        let d = half_at(b, 0);
        let qs_all = &b[2..][..QK_K / 4];
        let qh = &b[2 + QK_K / 4..][..QK_K / 32];
        let signs_all = &b[2 + QK_K / 4 + QK_K / 32..][..QK_K / 8];
        let scales = &b[2 + QK_K / 4 + QK_K / 32 + QK_K / 8..];
        for ib32 in 0..QK_K / 32 {
            let ls = (scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0xF;
            let db = d * f32::from(1 + 2 * ls);
            let qs = &qs_all[8 * ib32..];
            let h = u16::from(qh[ib32]);
            let signs = &signs_all[4 * ib32..];
            for l in 0..4 {
                let i1 = u16::from(qs[2 * l]) | ((h << (8 - 2 * l)) & 256);
                let i2 = u16::from(qs[2 * l + 1]) | ((h << (7 - 2 * l)) & 256);
                let g1 = IQ3S_GRID[usize::from(i1)].to_le_bytes();
                let g2 = IQ3S_GRID[usize::from(i2)].to_le_bytes();
                let grid = [g1[0], g1[1], g1[2], g1[3], g2[0], g2[1], g2[2], g2[3]];
                signed8(grid, signs[l], db, &mut y[ib32 * 32 + l * 8..]);
            }
        }
    })
}

/// Dequantize a whole IQ1_S row.
pub fn dequantize_row_iq1_s(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    use crate::iq_grids::IQ1S_GRID;
    rows_of::<BLOCK_IQ1_S_BYTES>(bytes, QK_K, "iq1_s row", |b, y| {
        let d = half_at(b, 0);
        let qs_all = &b[2..][..QK_K / 8];
        let qh_at = 2 + QK_K / 8;
        for ib in 0..QK_K / 32 {
            let qh = u16::from_le_bytes([b[qh_at + 2 * ib], b[qh_at + 2 * ib + 1]]);
            let dl = d * f32::from(2 * ((qh >> 12) & 7) + 1);
            let delta = if qh & 0x8000 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for l in 0..4 {
                let index =
                    usize::from(qs_all[4 * ib + l]) | (usize::from((qh >> (3 * l)) & 7) << 8);
                let grid = IQ1S_GRID[index].to_le_bytes();
                for j in 0..8 {
                    y[ib * 32 + l * 8 + j] = dl * (f32::from(grid[j] as i8) + delta);
                }
            }
        }
    })
}

/// Dequantize a whole IQ1_M row. Its superblock scale is the top nibble of
/// each of its four 16-bit scale words.
pub fn dequantize_row_iq1_m(bytes: &[u8]) -> Result<Vec<f32>, BlockSizeError> {
    use crate::iq_grids::IQ1S_GRID;
    rows_of::<BLOCK_IQ1_M_BYTES>(bytes, QK_K, "iq1_m row", |b, y| {
        let qs_all = &b[..QK_K / 8];
        let qh_all = &b[QK_K / 8..][..QK_K / 16];
        let sc_at = QK_K / 8 + QK_K / 16;
        let sc: [u16; 4] =
            core::array::from_fn(|i| u16::from_le_bytes([b[sc_at + 2 * i], b[sc_at + 2 * i + 1]]));
        let bits =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let d = f16::from_bits(bits).to_f32();
        for ib in 0..QK_K / 32 {
            let dl1 = d * f32::from(2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1);
            let dl2 = d * f32::from(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
            let qs = &qs_all[4 * ib..];
            let qh = &qh_all[2 * ib..];
            let idx = [
                u16::from(qs[0]) | ((u16::from(qh[0]) << 8) & 0x700),
                u16::from(qs[1]) | ((u16::from(qh[0]) << 4) & 0x700),
                u16::from(qs[2]) | ((u16::from(qh[1]) << 8) & 0x700),
                u16::from(qs[3]) | ((u16::from(qh[1]) << 4) & 0x700),
            ];
            let delta = [
                if qh[0] & 0x08 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh[0] & 0x80 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh[1] & 0x08 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh[1] & 0x80 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
            ];
            for l in 0..4 {
                let dl = if l < 2 { dl1 } else { dl2 };
                let grid = IQ1S_GRID[usize::from(idx[l])].to_le_bytes();
                for j in 0..8 {
                    y[ib * 32 + l * 8 + j] = dl * (f32::from(grid[j] as i8) + delta[l]);
                }
            }
        }
    })
}
