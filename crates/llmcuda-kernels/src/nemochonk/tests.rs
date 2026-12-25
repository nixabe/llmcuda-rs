use super::*;
use crate::gdn::recurrent_forward;
use crate::rng::Xorshift64Star;

fn close(a: &[f32], b: &[f32], tolerance: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!((x - y).abs() <= tolerance, "{i}: {x} against {y}");
    }
}

fn random(rng: &mut Xorshift64Star, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.next_f32_range(-1.0, 1.0)).collect()
}

#[test]
fn streams_are_read_by_weight_and_written_from_what_they_were() {
    let mut s = vec![1.0, 2.0, 10.0, 20.0, 100.0, 200.0];
    assert_eq!(stream_read(&s, &[1.0, 0.5, -0.1]), [-4.0, -8.0]);
    // Row s of the mix belongs to stream s: the first takes the second's
    // old value, the second the first's.
    let mix = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0];
    stream_write(&mut s, &mix, &[1.0, 0.0, -1.0], &[0.5, 0.25]);
    assert_eq!(s, [10.5, 20.25, 1.0, 2.0, 199.5, 399.75]);
}

#[test]
fn the_activation_is_a_square_that_saturates_at_the_limit_squared() {
    assert_eq!(activation(-3.0, 16.0), 0.0);
    // Near zero it is the plain square.
    assert!((activation(0.1, 16.0) - 0.01).abs() < 1e-6);
    // At the limit it is far from it: (16 tanh 1)^2.
    assert!((activation(16.0, 16.0) - 148.485).abs() < 1e-2);
    assert!((activation(1e4, 16.0) - 256.0).abs() < 1e-3);
}

#[test]
fn a_layer_norm_removes_the_mean_first() {
    let y = layer_norm(&[1.0, 3.0], &[2.0, 2.0], &[0.5, 0.5], 0.0);
    assert_eq!(y, [-1.5, 2.5]);
}

#[test]
fn the_bias_picks_experts_and_does_not_weigh_them() {
    let logits = [0.0, 2.0, 1.0, -1.0];
    // The bias lifts the last above all but the second.
    let r = route(&logits, &[0.0, 0.0, 0.0, 0.55], 2, 3.0, false);
    assert_eq!(r.experts, [1, 3]);
    let (a, b) = (crate::norm::sigmoid(2.0), crate::norm::sigmoid(-1.0));
    close(&r.weights, &[3.0 * a / (a + b), 3.0 * b / (a + b)], 1e-6);
    // Among the logits the same bias is too small to matter.
    let r = route(&logits, &[0.0, 0.0, 0.0, 0.55], 2, 3.0, true);
    assert_eq!(r.experts, [1, 2]);
    // Ties go to the lower index.
    assert_eq!(route(&[1.0; 4], &[0.0; 4], 2, 1.0, false).experts, [0, 1]);
}

/// With one step a token, and as many values as keys, it is the Qwen
/// models' delta rule.
#[test]
fn one_step_is_the_gated_delta_rule() {
    let (d, t) = (8, 5);
    let mut rng = Xorshift64Star::new(7);
    let rows =
        |rng: &mut Xorshift64Star| -> Vec<Vec<f32>> { (0..t).map(|_| random(rng, d)).collect() };
    let (q, k, v) = (rows(&mut rng), rows(&mut rng), rows(&mut rng));
    let decay: Vec<f32> = (0..t).map(|i| -0.1 * i as f32).collect();
    let beta: Vec<f32> = (0..t).map(|i| 0.2 + 0.1 * i as f32).collect();
    let (expected, last) = recurrent_forward(d, &q, &k, &v, &decay, &beta, None);
    let mut state = vec![0.0; d * d];
    for p in 0..t {
        let x = DeltaInput {
            q: &q[p],
            k: &k[p],
            v: &v[p],
            beta: &beta[p..=p],
            log_decay: decay[p],
        };
        close(&delta_product(&mut state, x, 1e-6), &expected[p], 1e-6);
    }
    close(&state, &last, 1e-6);
}

/// The steps of a token are tokens of the one-step rule that neither decay
/// nor are read, which is how llama.cpp computes them.
#[test]
fn steps_are_tokens_that_do_not_decay_and_are_not_read() {
    let (d, r) = (8, 3);
    let mut rng = Xorshift64Star::new(11);
    let q = random(&mut rng, d);
    let (k, v) = (random(&mut rng, r * d), random(&mut rng, r * d));
    let start = random(&mut rng, d * d);
    let beta = [0.9, 0.5, 0.3];
    let split = |x: &[f32]| -> Vec<Vec<f32>> { x.chunks(d).map(<[f32]>::to_vec).collect() };
    let (expected, last) = recurrent_forward(
        d,
        &[vec![0.0; d], vec![0.0; d], q.clone()],
        &split(&k),
        &split(&v),
        &[-0.25, 0.0, 0.0],
        &beta,
        Some(&start),
    );
    let mut state = start;
    let x = DeltaInput {
        q: &q,
        k: &k,
        v: &v,
        beta: &beta,
        log_decay: -0.25,
    };
    close(&delta_product(&mut state, x, 1e-6), &expected[2], 1e-6);
    close(&state, &last, 1e-6);
}

/// A key written at rate one reads its value back, whatever was there.
#[test]
fn a_full_rate_step_stores_its_value() {
    let (kd, vd) = (6, 3);
    let mut rng = Xorshift64Star::new(3);
    let mut state = random(&mut rng, kd * vd);
    let k = random(&mut rng, 2 * kd);
    let v = random(&mut rng, 2 * vd);
    let x = DeltaInput {
        q: &k[kd..],
        k: &k,
        v: &v,
        beta: &[0.7, 1.0],
        log_decay: -0.5,
    };
    let expected: Vec<f32> = v[vd..].iter().map(|v| v / (kd as f32).sqrt()).collect();
    close(&delta_product(&mut state, x, 0.0), &expected, 1e-5);
}

#[test]
fn a_head_that_disagrees_with_a_key_scores_nothing() {
    // Heads (1, 0) and (0, -1) against the key (2, 3).
    let q = [1.0, 0.0, 0.0, -1.0];
    assert_eq!(indexer_score(&q, &[2.0, 3.0], &[0.5, 100.0]), 1.0);
    // A weight may be negative; it is not rectified.
    assert_eq!(indexer_score(&q, &[2.0, -3.0], &[0.5, -1.0]), -2.0);
}

#[test]
fn past_the_budget_the_best_positions_are_read_in_order() {
    assert_eq!(sparse_selection(&[3.0, 1.0, 2.0], 3), [0, 1, 2]);
    assert_eq!(sparse_selection(&[3.0, 1.0, 2.0, 4.0], 2), [0, 3]);
    // A query's own position is not kept for it.
    assert_eq!(sparse_selection(&[3.0, 1.0, 2.0, 0.0], 2), [0, 2]);
    assert_eq!(sparse_selection(&[1.0; 5], 3), [0, 1, 2]);
}
