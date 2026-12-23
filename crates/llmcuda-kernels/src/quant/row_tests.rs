use super::*;

/// A Q5_K tensor encoded again as Q8_0 moves no value by more than half
/// a Q8_0 step of its block, and a Q8_0 one comes back as it was.
#[test]
fn requantizing_to_q8_0_keeps_values_within_half_a_step() {
    use llmcuda_gguf::GgmlType;
    let x: [f32; QK_K] = std::array::from_fn(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013);
    let q5 = quantize_q5_k(&x).to_bytes();
    let want = dequantize_row_q5_k(&q5).unwrap();
    let q8 = requantize_q8_0(GgmlType::Q5K, &q5).unwrap();
    assert_eq!(q8.len(), QK_K / QK8_0 * BLOCK_Q8_0_BYTES);
    let got = dequantize_row_q8_0(&q8).unwrap();
    for (block, (got, want)) in got
        .as_chunks::<QK8_0>()
        .0
        .iter()
        .zip(want.as_chunks::<QK8_0>().0)
        .enumerate()
    {
        let amax = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        // Half a step, and the step's own rounding to fp16.
        let bound = amax / 254.0 * 1.01;
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= bound, "block {block}: {g} against {w}");
        }
    }
    assert_eq!(requantize_q8_0(GgmlType::Q8_0, &q8).unwrap(), q8);
    assert!(requantize_q8_0(GgmlType::F32, &[0u8; 4 * 31]).is_err());
}

#[test]
fn nvfp4_decodes_scales_and_nibble_order() {
    assert_eq!(BLOCK_NVFP4_BYTES, 36);
    // exp 7, mantissa 0 is 1.0 before the halving; exp 0 is subnormal.
    assert_eq!(nvfp4_scale(7 << 3), 0.5);
    assert_eq!(nvfp4_scale((8 << 3) | 4), 1.5);
    assert_eq!(nvfp4_scale(1), 2f32.powi(-10));
    assert_eq!(nvfp4_scale(0), 0.0);
    assert_eq!(nvfp4_scale(0x7F), 0.0);

    let mut block = [0u8; BLOCK_NVFP4_BYTES];
    block[0] = 7 << 3; // sub-block 0: 0.5
    block[1] = 8 << 3; // sub-block 1: 1.0
    block[4] = 0xF7; // element 0 = +12, element 8 = -12
    block[4 + 8 + 3] = 0x92; // sub-block 1: element 3 = +2, element 11 = -1
    let y = dequantize_row_nvfp4(&block).unwrap();
    assert_eq!(y[0], 6.0);
    assert_eq!(y[8], -6.0);
    assert_eq!(y[16 + 3], 2.0);
    assert_eq!(y[16 + 11], -1.0);
    assert_eq!(y.iter().filter(|v| **v != 0.0).count(), 4);
    assert!(dequantize_row_nvfp4(&block[..35]).is_err());
}

/// The packed 6-bit sub-scale codec, over every value both branches of
/// `get_scale_min_k4` can produce.
///
/// This is the highest-risk transcription in the file. The `j >= 4`
/// branch borrows two high bits from a *different* byte than the one it
/// takes the low nibble from, and getting it wrong scales a quarter of
/// every Q4_K/Q5_K tensor by a wrong factor while leaving the result
/// finite and plausible. Exhaustive over the 6-bit range rather than
/// sampled, because the failure is in specific bit positions.
#[test]
fn packed_sub_scales_round_trip_over_the_whole_six_bit_range() {
    for base in 0..64u8 {
        let mut scales = [0u8; 8];
        let mut mins = [0u8; 8];
        for j in 0..8 {
            // Distinct per slot, so a codec that mixed two slots up
            // cannot pass by symmetry.
            scales[j] = (base + j as u8) & 63;
            mins[j] = (base + 8 + j as u8) & 63;
        }
        let packed = set_scale_min_k4(&scales, &mins);
        for j in 0..8 {
            let (sc, m) = get_scale_min_k4(j, &packed);
            assert_eq!(sc, scales[j], "scale {j} at base {base}");
            assert_eq!(m, mins[j], "min {j} at base {base}");
        }
    }
}

/// The nibble and bit-plane scatter both k-quants use, checked by
/// building a superblock with known codes and reading back *where* they
/// land.
///
/// A code placed in the wrong nibble, or a `qh` bit written to the wrong
/// pass, permutes the row while keeping every magnitude in range — the
/// class of bug that survives an eyeball check of generated text. This
/// pins position directly rather than through a round trip: with `d = 1`,
/// every sub-scale 1 and every sub-min 0, a code *is* its own output, so
/// any disagreement is a layout error and not quantization error.
#[test]
fn k_quant_codes_land_at_the_positions_the_dequant_reads() {
    let scales = set_scale_min_k4(&[1; 8], &[0; 8]);

    // Byte `32g + l` carries element `64g + l` in its low nibble and
    // element `64g + 32 + l` in its high nibble.
    let mut qs = [0u8; QK_K / 2];
    for g in 0..4 {
        for l in 0..32 {
            qs[g * 32 + l] = ((g + 1) as u8) | ((((l % 15) + 1) as u8) << 4);
        }
    }

    let y = dequantize_q4_k(&BlockQ4K {
        d: f16::from_f32(1.0),
        dmin: f16::from_f32(0.0),
        scales,
        qs,
    });
    for g in 0..4 {
        for l in 0..32 {
            assert_eq!(
                y[g * 64 + l],
                (g + 1) as f32,
                "q4_K low nibble of byte {} belongs at {}",
                g * 32 + l,
                g * 64 + l,
            );
            assert_eq!(
                y[g * 64 + 32 + l],
                ((l % 15) + 1) as f32,
                "q4_K high nibble of byte {} belongs at {}",
                g * 32 + l,
                g * 64 + 32 + l,
            );
        }
    }

    // Q5_K reuses one 32-byte `qh` plane across all four passes; the bit
    // that moves is `2g + sub`, not the byte. Set exactly one bit and
    // check exactly one element gains 16.
    for g in 0..4 {
        for sub in 0..2 {
            let mut qh = [0u8; QK_K / 8];
            qh[7] = 1 << (2 * g + sub);
            let y = dequantize_q5_k(&BlockQ5K {
                d: f16::from_f32(1.0),
                dmin: f16::from_f32(0.0),
                scales,
                qh,
                qs: [0u8; QK_K / 2],
            });
            let want = g * 64 + sub * 32 + 7;
            for (i, &v) in y.iter().enumerate() {
                let expect = if i == want { 16.0 } else { 0.0 };
                assert_eq!(
                    v,
                    expect,
                    "q5_K high bit {} of qh[7] belongs at {want}, not {i}",
                    2 * g + sub,
                );
            }
        }
    }
}

/// Q4_0's two nibbles are elements `j` and `j + 16`, not `2j` and
/// `2j + 1`. Same reasoning as the k-quant position test.
#[test]
fn q4_0_nibbles_are_sixteen_apart_not_adjacent() {
    let mut qs = [0u8; QK4_0 / 2];
    // Low nibble 8 (code 0), high nibble 9 (code +1) in byte 0 only.
    qs[0] = 8 | (9 << 4);
    for q in qs.iter_mut().skip(1) {
        *q = 8 | (8 << 4);
    }
    let y = dequantize_q4_0(&BlockQ4_0 {
        d: f16::from_f32(1.0),
        qs,
    });
    assert_eq!(y[0], 0.0);
    assert_eq!(y[16], 1.0, "the high nibble of byte 0 is element 16");
    assert_eq!(y[1], 0.0, "element 1 is the low nibble of byte 1");
}

#[test]
fn q4_0_round_trips_through_bytes() {
    let mut x = [0.0f32; QK4_0];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (i as f32 - 16.0) * 0.25;
    }
    let block = quantize_q4_0(&x);
    let bytes = block.to_bytes();
    assert_eq!(bytes.len(), BLOCK_Q4_0_BYTES);

    let parsed = BlockQ4_0::from_bytes(&bytes).expect("parses");
    assert_eq!(parsed.d.to_bits(), block.d.to_bits());
    assert_eq!(parsed.qs, block.qs);
    assert_eq!(dequantize_q4_0(&parsed), dequantize_q4_0(&block));

    // A whole row through the same path, to pin the block stride.
    let row = dequantize_row_q4_0(&bytes).expect("row parses");
    assert_eq!(row.len(), QK4_0);
}

#[test]
fn q4_k_round_trips_through_bytes() {
    let mut x = [0.0f32; QK_K];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i % 37) as f32 - 18.0) * 0.05;
    }
    let block = quantize_q4_k(&x);
    let bytes = block.to_bytes();
    assert_eq!(bytes.len(), BLOCK_Q4_K_BYTES);

    let parsed = BlockQ4K::from_bytes(&bytes).expect("parses");
    assert_eq!(parsed.d.to_bits(), block.d.to_bits());
    assert_eq!(parsed.dmin.to_bits(), block.dmin.to_bits());
    assert_eq!(parsed.scales, block.scales);
    assert_eq!(parsed.qs, block.qs);
    assert_eq!(dequantize_q4_k(&parsed), dequantize_q4_k(&block));
    assert_eq!(dequantize_row_q4_k(&bytes).expect("row").len(), QK_K);
}

#[test]
fn q5_k_round_trips_through_bytes() {
    let mut x = [0.0f32; QK_K];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i % 53) as f32 - 26.0) * 0.03;
    }
    let block = quantize_q5_k(&x);
    let bytes = block.to_bytes();
    assert_eq!(bytes.len(), BLOCK_Q5_K_BYTES);

    let parsed = BlockQ5K::from_bytes(&bytes).expect("parses");
    assert_eq!(parsed.d.to_bits(), block.d.to_bits());
    assert_eq!(parsed.dmin.to_bits(), block.dmin.to_bits());
    assert_eq!(parsed.scales, block.scales);
    assert_eq!(parsed.qh, block.qh, "the high-bit plane must survive");
    assert_eq!(parsed.qs, block.qs);
    assert_eq!(dequantize_q5_k(&parsed), dequantize_q5_k(&block));
    assert_eq!(dequantize_row_q5_k(&bytes).expect("row").len(), QK_K);
}

/// Each format's round trip must be accurate to roughly its own step
/// size, and — the part that actually distinguishes them — Q5_K must beat
/// Q4_K on the same input.
///
/// An encoder that silently ignored Q5_K's fifth bit would still pass a
/// loose absolute bound; it cannot pass the comparison.
///
/// Q6_K is deliberately *not* in the comparison. It is a symmetric format
/// with no min, so which of it and Q5_K wins depends on how centred the
/// data is — on an all-positive block Q6_K throws away half its range and
/// loses badly. That is a property of the formats, not a bug, and
/// asserting an order between them would encode a claim that is only true
/// for some inputs.
#[test]
fn the_fifth_bit_of_q5_k_buys_accuracy_over_q4_k() {
    let mut x = [0.0f32; QK_K];
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    for v in x.iter_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        // Weight-like: centred on zero, order 1.
        *v = (seed >> 40) as f32 / 8_388_608.0 - 1.0;
    }
    let err = |y: [f32; QK_K]| {
        x.iter()
            .zip(y.iter())
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()))
    };
    let e4 = err(dequantize_q4_k(&quantize_q4_k(&x)));
    let e5 = err(dequantize_q5_k(&quantize_q5_k(&x)));

    let span = x.iter().fold(f32::NEG_INFINITY, |m, v| m.max(*v))
        - x.iter().fold(f32::INFINITY, |m, v| m.min(*v));
    // 15 codes over a 32-element group, so a group's step is at most
    // span/15; allow a factor of two for the 6-bit scale quantization.
    assert!(e4 < span / 7.0, "q4_K max error {e4} against span {span}");
    assert!(e5 < e4, "q5_K ({e5}) must beat q4_K ({e4})");
}

#[test]
fn q8_0_round_trips_through_bytes() {
    let mut x = [0.0f32; QK8_0];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (i as f32 - 16.0) * 0.25;
    }
    let block = quantize_q8_0(&x);

    let mut bytes = Vec::new();
    bytes.extend_from_slice(&block.d.to_le_bytes());
    bytes.extend(block.qs.iter().map(|&q| q as u8));

    // `to_bytes` must agree with the hand-built serialization above,
    // which is the layout `from_bytes` and every kernel already read.
    assert_eq!(block.to_bytes().as_slice(), bytes.as_slice());

    let parsed = BlockQ8_0::from_bytes(&bytes).expect("parses");
    assert_eq!(parsed.d.to_bits(), block.d.to_bits());
    assert_eq!(parsed.qs, block.qs);
    assert_eq!(dequantize_q8_0(&parsed), dequantize_q8_0(&block));
}

#[test]
fn q6_k_round_trips_through_bytes() {
    let mut x = [0.0f32; QK_K];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i % 61) as f32 - 30.0) * 0.1;
    }
    let block = quantize_q6_k(&x);

    let mut bytes = Vec::new();
    bytes.extend_from_slice(&block.ql);
    bytes.extend_from_slice(&block.qh);
    bytes.extend(block.scales.iter().map(|&s| s as u8));
    bytes.extend_from_slice(&block.d.to_le_bytes());
    assert_eq!(bytes.len(), BLOCK_Q6_K_BYTES);
    assert_eq!(block.to_bytes().as_slice(), bytes.as_slice());

    let parsed = BlockQ6K::from_bytes(&bytes).expect("parses");
    assert_eq!(dequantize_q6_k(&parsed), dequantize_q6_k(&block));
}

#[test]
fn negative_scales_survive_the_byte_round_trip() {
    // `scales` and `qs` are int8 on disk but arrive as u8. Reading them
    // unsigned would flip the sign of roughly half of every tensor while
    // leaving the magnitudes plausible.
    let bytes = [0xFFu8; BLOCK_Q8_0_BYTES];
    let block = BlockQ8_0::from_bytes(&bytes).expect("parses");
    assert!(block.qs.iter().all(|&q| q == -1), "int8 read as unsigned");
}

#[test]
fn bf16_widening_is_a_shift_not_an_fp16_conversion() {
    // 1.0f32 is 0x3F800000; its bf16 form is the top half, 0x3F80.
    let one = dequantize_row_bf16(&0x3F80u16.to_le_bytes());
    assert_eq!(one, vec![1.0f32]);
    // The same bit pattern read as fp16 is 1.875, which is what a
    // confused implementation would return.
    let as_f16 = dequantize_row_f16(&0x3F80u16.to_le_bytes());
    assert!((as_f16[0] - 1.875).abs() < 1e-6, "{:?}", as_f16);
}

#[test]
fn a_row_that_is_not_a_whole_number_of_blocks_is_rejected() {
    assert!(dequantize_row_q6_k(&[0u8; BLOCK_Q6_K_BYTES + 1]).is_err());
    assert!(dequantize_row_q8_0(&[0u8; 33]).is_err());
}

#[test]
fn iq4_nl_reads_low_nibbles_first_and_scales_by_the_block() {
    let mut block = [0u8; BLOCK_IQ4_NL_BYTES];
    block[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
    // Byte 3: index 0 for element 3, index 15 for element 19.
    block[2 + 3] = 0xF0;
    let row = dequantize_row_iq4_nl(&block).unwrap();
    assert_eq!(row[3], 0.5 * -127.0);
    assert_eq!(row[19], 0.5 * 113.0);
    assert_eq!(row[0], 0.5 * -127.0);
    assert!(dequantize_row_iq4_nl(&block[1..]).is_err());
}

#[test]
fn iq4_xs_assembles_six_bit_sub_block_scales() {
    let mut block = [0u8; BLOCK_IQ4_XS_BYTES];
    block[..2].copy_from_slice(&f16::from_f32(0.25).to_bits().to_le_bytes());
    // Sub-block 5: low nibble 0x9 (high nibble of scales_l[2]), high bits
    // 0b10 (bits 10..12 of scales_h): ls = 0x29 = 41, so d * 9.
    block[4 + 2] = 0x90;
    block[2..4].copy_from_slice(&(0b10u16 << 10).to_le_bytes());
    // Element 5 * 32 + 20 lives in the high nibble of that sub-block's byte 4.
    block[8 + 5 * 16 + 4] = 0x8F;
    let row = dequantize_row_iq4_xs(&block).unwrap();
    assert_eq!(row[5 * 32 + 4], 0.25 * 9.0 * 113.0);
    assert_eq!(row[5 * 32 + 20], 0.25 * 9.0 * 1.0);
    // Untouched sub-blocks have ls = 0: d * -32, index 0.
    assert_eq!(row[0], 0.25 * -32.0 * -127.0);
    assert!(dequantize_row_iq4_xs(&block[1..]).is_err());
}

#[test]
fn iq4_xs_round_trips_within_its_table_spacing() {
    let mut rng = crate::rng::Xorshift64Star::new(0x1A45E);
    let mut x = [0.0f32; QK_K];
    // Sub-blocks of different ranges, so the multipliers differ.
    for (i, v) in rng.vec_f32(QK_K, -1.0, 1.0).into_iter().enumerate() {
        x[i] = v * 0.01 * (1 + i / 32) as f32;
    }
    let block = quantize_iq4_xs(&x);
    let back = dequantize_row_iq4_xs(&block).unwrap();
    let scales = iq4_xs_scales(&block);
    assert!(scales.windows(2).any(|w| w[0] != w[1]));
    for (i, (a, b)) in x.iter().zip(&back).enumerate() {
        // Adjacent table values are at most 24 apart.
        assert!((a - b).abs() <= 13.0 * scales[i / 32].abs(), "element {i}");
    }
}

#[test]
fn iq4_xs_staged_values_are_binary16_within_two_roundings_of_the_row() {
    let mut block = [0u8; BLOCK_IQ4_XS_BYTES];
    for (i, b) in block.iter_mut().enumerate() {
        *b = (i * 53 + 7) as u8;
    }
    // A scale whose multiples are not all binary16: the step rounds.
    block[..2].copy_from_slice(&f16::from_f32(0.000_917).to_bits().to_le_bytes());
    let staged = half_row_iq4_xs(&block).unwrap();
    let exact = dequantize_row_iq4_xs(&block).unwrap();
    for (i, (s, e)) in staged.iter().zip(&exact).enumerate() {
        assert_eq!(
            f16::from_f32(*s).to_f32(),
            *s,
            "element {i} is not binary16"
        );
        // Two roundings of at most half an ulp each, relative 2^-11.
        assert!(
            (s - e).abs() <= e.abs() * 2.0f32.powi(-10),
            "element {i}: {s} {e}"
        );
    }
    assert!(staged.iter().zip(&exact).any(|(s, e)| s != e));
    assert!(half_row_iq4_xs(&block[1..]).is_err());
}
