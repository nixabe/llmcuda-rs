use super::*;
use crate::rng::Xorshift64Star;

#[test]
fn the_planes_hold_each_activation_to_its_block_s_step() {
    let mut rng = Xorshift64Star::new(0x22);
    let mut x = rng.vec_f32(256, -3.0, 3.0);
    x[..32].fill(0.0);
    x[40] = -1e4;
    let p = quantize22(&x);
    for (i, &v) in x.iter().enumerate() {
        let back = p.d[i / 32] * p.value(i) as f32;
        assert!(
            (back - v).abs() <= p.d[i / 32] * 0.5 + v.abs() * 1e-6,
            "{i}: {v} {back}"
        );
    }
    assert!(p.d[0] == 0.0 && p.sum[0] == 0.0);
    assert_eq!(p.value(40), -2_097_151);
}

#[test]
fn the_planes_product_is_the_dequantized_product_to_rounding() {
    let mut rng = Xorshift64Star::new(0x23);
    let (rows, n, k) = (3, 5, 512);
    let mut w = Vec::new();
    for _ in 0..n * k / 256 {
        let v: [f32; 256] = std::array::from_fn(|_| rng.next_f32_range(-0.5, 0.5));
        w.extend_from_slice(&crate::quant::quantize_q4_k(&v).to_bytes());
    }
    let wf = crate::quant::dequantize_row_q4_k(&w).expect("whole blocks");
    let x = rng.vec_f32(rows * k, -2.0, 2.0);
    let got = q4k_planes_product(&w, &quantize22(&x), rows, n, k);
    let want = matmul(&x, &wf, rows, n, k);
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-4 * w.abs().max(1.0), "{g} {w}");
    }
}

#[test]
fn the_iq4_xs_planes_product_is_the_dequantized_product_to_rounding() {
    let mut rng = Xorshift64Star::new(0x24);
    let (rows, n, k) = (3, 5, 512);
    let mut w = Vec::new();
    for _ in 0..n * k / 256 {
        let v: [f32; 256] = std::array::from_fn(|_| rng.next_f32_range(-0.5, 0.5));
        w.extend_from_slice(&crate::quant::quantize_iq4_xs(&v));
    }
    // Row 0's second sub-block all at the table's end, against a block
    // of activations all at the planes' full scale: a dot product of
    // 32 * -127 * (2^21 - 1), which no 32-bit integer holds.
    w[8 + 16..8 + 32].fill(0);
    let wf = crate::quant::dequantize_row_iq4_xs(&w).expect("whole blocks");
    let mut x = rng.vec_f32(rows * k, -2.0, 2.0);
    x[32..64].fill(3.0);
    let got = iq4xs_planes_product(&w, &quantize22(&x), rows, n, k);
    let want = matmul(&x, &wf, rows, n, k);
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-4 * w.abs().max(1.0), "{g} {w}");
    }
}

#[test]
fn rope_norm_rotates_adjacent_pairs_and_keeps_norms() {
    let mut rng = Xorshift64Star::new(7);
    let head = rng.vec_f32(128, -1.0, 1.0);
    let mut rotated = head.clone();
    rope_norm(&mut rotated, 1234, 500_000.0);
    for pair in 0..64 {
        let before = head[2 * pair].hypot(head[2 * pair + 1]);
        let after = rotated[2 * pair].hypot(rotated[2 * pair + 1]);
        assert!((before - after).abs() < 1e-5);
    }
    // Pair 0 turns by the position itself.
    let (s, c) = (1234f64).sin_cos();
    let expect = head[0] * c as f32 - head[1] * s as f32;
    assert!((rotated[0] - expect).abs() < 1e-5);
    // Position zero is the identity.
    let mut same = head.clone();
    rope_norm(&mut same, 0, 500_000.0);
    assert_eq!(same, head);
}

/// What a sliding layer must reproduce: the rotation between two
/// positions depends on their distance only, deep in a sequence too.
#[test]
fn rotated_scores_depend_on_distance_alone() {
    let mut rng = Xorshift64Star::new(11);
    let q = rng.vec_f32(128, -1.0, 1.0);
    let k = rng.vec_f32(128, -1.0, 1.0);
    let score = |pq: usize, pk: usize| {
        let (mut a, mut b) = (q.clone(), k.clone());
        rope_norm(&mut a, pq, 500_000.0);
        rope_norm(&mut b, pk, 500_000.0);
        a.iter().zip(&b).map(|(x, y)| x * y).sum::<f32>()
    };
    let near = score(1000, 900);
    let deep = score(600_100, 600_000);
    assert!((near - deep).abs() < 1e-4, "{near} vs {deep}");
}

#[test]
fn a_window_reads_its_last_positions_only() {
    let mut rng = Xorshift64Star::new(3);
    let (heads, kv, d) = (4, 2, 8);
    let positions = 10;
    let k = rng.vec_f32(positions * kv * d, -1.0, 1.0);
    let v = rng.vec_f32(positions * kv * d, -1.0, 1.0);
    let q = rng.vec_f32(heads * d, -1.0, 1.0);
    // Row at position 9, window 3: positions 7, 8, 9 only. Zero the
    // others' values and the answer must not move.
    let full = attention(&q, &k, &v, 9, 1, heads, kv, d, Some(3), 0.5);
    let mut v2 = v.clone();
    v2[..7 * kv * d].fill(0.0);
    let masked = attention(&q, &k, &v2, 9, 1, heads, kv, d, Some(3), 0.5);
    assert_eq!(full, masked);
    // And with no window it does.
    let wide = attention(&q, &k, &v2, 9, 1, heads, kv, d, None, 0.5);
    assert_ne!(wide, attention(&q, &k, &v, 9, 1, heads, kv, d, None, 0.5));
}

#[test]
fn the_cap_bounds_the_logits() {
    let mut x = vec![-1e4, -10.0, 0.0, 10.0, 1e4];
    cap_logits(&mut x, 0.5, 20.0);
    assert!(x.iter().all(|v| v.abs() <= 20.0));
    assert_eq!(x[2], 0.0);
    assert!((x[3] - 20.0 * (0.25f32).tanh()).abs() < 1e-5);
}
