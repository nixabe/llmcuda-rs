use super::*;
use crate::compare::compare;
use crate::rng::Xorshift64Star;

/// `fma_f16` is the binary16 nearest the exact `q * d1 + m1`, ties to
/// even, over random binary16 operands of every binade (subnormals,
/// sums that carry into the next binade, addends far apart): against the
/// nearest of the three neighbours of a twice-rounded guess.
#[test]
fn the_staged_q4_k_fma_rounds_once() {
    let mut rng = Xorshift64Star::new(0x4b16);
    let mut checked = 0;
    while checked < 200_000 {
        let d1 = f16::from_bits((rng.next_u64() & 0x7bff) as u16);
        let m1 = f16::from_bits((rng.next_u64() & 0xfbff) as u16);
        let q = (rng.next_u64() & 15) as u8;
        let exact = f64::from(q) * f64::from(d1.to_f32()) + f64::from(m1.to_f32());
        if exact.abs() >= 65504.0 {
            continue;
        }
        let guess = f16::from_f32(exact as f32).to_bits() as i32;
        let best = (guess - 1..=guess + 1)
            .filter(|&b| (0..=0xffff).contains(&b))
            .map(|b| f16::from_bits(b as u16))
            .filter(|h| h.is_finite() && (h.to_f32() >= 0.0) == (exact >= 0.0))
            .min_by(|a, b| {
                let da = (f64::from(a.to_f32()) - exact).abs();
                let db = (f64::from(b.to_f32()) - exact).abs();
                da.total_cmp(&db)
                    .then((a.to_bits() & 1).cmp(&(b.to_bits() & 1)))
            })
            .unwrap();
        let got = fma_f16(q, d1, m1);
        assert_eq!(
            got.to_f32(),
            best.to_f32(),
            "{q} * {d1} + {m1} = {exact}: {got} against {best}"
        );
        checked += 1;
    }
}

#[test]
fn q8_0_round_trip_stays_within_the_formats_quantization_step() {
    let mut rng = Xorshift64Star::new(1);
    let mut x = [0.0f32; QK8_0];
    for v in &mut x {
        *v = rng.next_f32_range(-4.0, 4.0);
    }

    let block = quantize_q8_0(&x);
    let y = dequantize_q8_0(&block);

    // Max error per element is bounded by half a quantization step:
    // delta = amax/127, so worst case error <= delta/2.
    let amax = x.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let step = amax / 127.0;
    let result = compare(&y, &x);
    assert!(
        result.max_abs_error <= step / 2.0 + 1e-5,
        "q8_0 round-trip error {} exceeds half a quantization step {}",
        result.max_abs_error,
        step / 2.0
    );
}

#[test]
fn q8_0_of_zero_vector_round_trips_to_zero() {
    let x = [0.0f32; QK8_0];
    let block = quantize_q8_0(&x);
    let y = dequantize_q8_0(&block);
    assert_eq!(y, [0.0f32; QK8_0]);
}

#[test]
fn q8_0_saturating_value_maps_to_the_extreme_code() {
    let mut x = [0.0f32; QK8_0];
    x[0] = 10.0;
    x[1] = -10.0;
    let block = quantize_q8_0(&x);
    assert_eq!(block.qs[0], 127);
    assert_eq!(block.qs[1], -127);
}

#[test]
fn q6_k_round_trip_stays_within_the_formats_quantization_step() {
    let mut rng = Xorshift64Star::new(2);
    let mut x = [0.0f32; QK_K];
    for v in &mut x {
        *v = rng.next_f32_range(-4.0, 4.0);
    }

    let block = quantize_q6_k(&x);
    let y = dequantize_q6_k(&block);

    let result = compare(&y, &x);
    // Coarser format (6-bit codes with an int8 group scale on top of
    // an fp16 super-scale, and a non-optimal encoder): a looser but
    // still tight bound.
    assert!(
        result.max_abs_error < 0.35,
        "q6_k round-trip error too large: {result}"
    );
    assert!(
        result.cosine_similarity > 0.999,
        "q6_k round-trip: {result}"
    );
}

#[test]
fn q6_k_of_zero_vector_round_trips_to_zero() {
    let x = [0.0f32; QK_K];
    let block = quantize_q6_k(&x);
    let y = dequantize_q6_k(&block);
    assert_eq!(y, [0.0f32; QK_K]);
}

#[test]
fn q6_k_group_positions_partition_the_superblock_without_overlap() {
    // Every one of the 256 flat positions must be covered by exactly
    // one (half, lane, is) group of 16 — otherwise the quantizer and
    // dequantizer are not addressing the same elements.
    let mut seen = [0u32; QK_K];
    for half in 0..2 {
        for lane in 0..4 {
            for is in 0..2 {
                let (_, positions) = q6_k_group_positions(half, lane, is);
                for pos in positions {
                    seen[pos] += 1;
                }
            }
        }
    }
    assert!(
        seen.iter().all(|&count| count == 1),
        "every position must be covered exactly once"
    );
}

#[test]
fn q6_k_large_magnitude_input_round_trips_without_overflow() {
    let mut rng = Xorshift64Star::new(3);
    let mut x = [0.0f32; QK_K];
    for v in &mut x {
        *v = rng.next_f32_range(-100.0, 100.0);
    }
    let block = quantize_q6_k(&x);
    let y = dequantize_q6_k(&block);
    assert!(y.iter().all(|v| v.is_finite()));
    let result = compare(&y, &x);
    assert!(
        result.cosine_similarity > 0.99,
        "q6_k large-magnitude round-trip: {result}"
    );
}

#[test]
fn dequantize_q6_k_matches_a_hand_built_superblock() {
    // Construct a block where every code is 0 (raw=32, i.e. ql nibble
    // = 0, qh bits = 10) at scale 1, super-scale d=2.0. Every output
    // element should equal 0 (code 0 * anything = 0), so instead pick
    // code = 1 (raw = 33 = 0b100001, low4=1, high2=2) with scale=1 and
    // d=2.0 to get a nonzero, hand-checkable value: 2.0*1*1 = 2.0.
    let mut block = BlockQ6K {
        ql: [0u8; QK_K / 2],
        qh: [0u8; QK_K / 4],
        scales: [1i8; QK_K / 16],
        d: f16::from_f32(2.0),
    };
    // raw = 33 = 0b10_0001 -> low4 = 0b0001 = 1, high2 = 0b10 = 2.
    // Place this at half=0, lane=0 (q1, offset 0), l=0: low4 goes into
    // ql[0] bits [0:4), high2 goes into qh[0] bits [0:2) (shift = 0).
    block.ql[0] = 1;
    block.qh[0] = 2;

    let y = dequantize_q6_k(&block);
    // code = raw - 32 = 33 - 32 = 1; value = d * scale * code = 2*1*1.
    assert!((y[0] - 2.0).abs() < 1e-4, "y[0] = {}", y[0]);
}
