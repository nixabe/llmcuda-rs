use super::*;
use crate::compare::{Tolerance, assert_matches};

#[test]
fn l2_normalize_produces_unit_norm_for_nonzero_input() {
    let x = [3.0f32, 4.0];
    let n = l2_normalize(&x, 0.0);
    let norm: f32 = n.iter().map(|v| v * v).sum();
    assert!((norm - 1.0).abs() < 1e-5);
}

#[test]
fn the_l2_epsilon_is_added_under_the_root_and_shrinks_a_small_vector() {
    // The reference norm is `x * rsqrt(sum + eps)`, so a vector is
    // scaled to `sqrt(sum / (sum + eps))` rather than to one: short by
    // eps/(2*sum), which is 2.148e-4 at the smallest sum of squares
    // measured on the real model's q_conv/k_conv (2.327e-3). The form
    // that floors the norm instead leaves such a vector at exactly one.
    let small = [0.02f32, -0.03, 0.015, 0.0250];
    let sum_sq: f32 = small.iter().map(|v| v * v).sum();
    assert!(sum_sq < 3e-3, "sum of squares {sum_sq:e}");

    let n = l2_normalize(&small, 1e-6);
    let norm: f32 = n.iter().map(|v| v * v).sum::<f32>().sqrt();
    let expected = (sum_sq / (sum_sq + 1e-6)).sqrt();
    assert!(
        (norm - expected).abs() < 1e-6,
        "|n| = {norm}, the additive form gives {expected}",
    );
    let shrinkage = 1.0 - norm;
    assert!(
        shrinkage > 1e-4,
        "the epsilon must bind on this input, or the form reverted to a floor: {shrinkage:e}",
    );
    let predicted = 1e-6 / (2.0 * sum_sq);
    assert!((shrinkage - predicted).abs() < 0.05 * predicted);
}

#[test]
fn l2_normalize_of_zero_vector_does_not_produce_nan() {
    let x = [0.0f32, 0.0, 0.0];
    let n = l2_normalize(&x, 1e-6);
    assert!(n.iter().all(|v| v.is_finite()));
}

#[test]
fn zero_decay_and_zero_beta_leaves_state_and_output_at_zero() {
    let head_dim = 4;
    let mut state = zero_state(head_dim);
    let q = vec![1.0f32; head_dim];
    let k = vec![1.0f32; head_dim];
    let v = vec![5.0f32; head_dim];
    // decay = exp(-inf) would be zero, but use a large negative decay
    // that still evaluates to ~0 in f32, and beta = 0 so no update
    // happens either.
    let out = recurrent_step(&mut state, head_dim, &q, &k, &v, -1e6, 0.0);
    assert!(out.iter().all(|&x| x == 0.0));
    assert!(state.iter().all(|&x| x == 0.0));
}

#[test]
fn full_decay_full_beta_makes_state_equal_the_outer_product_of_k_and_v() {
    // decay = exp(0) = 1 (no decay), beta = 1 (full update), starting
    // from a zero state: S[vi,k] should become v[vi]*k[k] exactly,
    // since the "predicted" term is zero when the state starts at zero.
    let head_dim = 3;
    let mut state = zero_state(head_dim);
    let k = l2_normalize(&[1.0, 2.0, 3.0], 1e-6);
    let v = vec![10.0f32, -5.0, 2.0];
    let q = vec![0.0f32; head_dim]; // unused for this check
    let _out = recurrent_step(&mut state, head_dim, &q, &k, &v, 0.0, 1.0);

    let mut expected = vec![0.0f32; head_dim * head_dim];
    for vi in 0..head_dim {
        for kk in 0..head_dim {
            expected[vi * head_dim + kk] = v[vi] * k[kk];
        }
    }
    assert_matches(&state, &expected, &Tolerance::tight_fp32());
}

#[test]
fn recurrent_forward_matches_a_hand_unrolled_two_step_sequence() {
    let head_dim = 2;
    let q = vec![vec![1.0f32, 0.0], vec![0.0f32, 1.0]];
    let k = vec![vec![1.0f32, 0.0], vec![0.0f32, 1.0]];
    let v = vec![vec![2.0f32, 0.0], vec![0.0f32, 3.0]];
    let log_decay = vec![0.0f32, 0.0];
    let beta = vec![1.0f32, 1.0];

    let (outputs, final_state) = recurrent_forward(head_dim, &q, &k, &v, &log_decay, &beta, None);

    // Manually unroll using the same primitives to build an
    // independent expectation via a different call path (single-shot
    // vs. step-by-step with pre-normalized inputs supplied directly).
    let mut state = zero_state(head_dim);
    let scale = output_scale(head_dim);
    let mut expected_outputs = Vec::new();
    for t in 0..2 {
        let qn = l2_normalize(&q[t], 1e-6);
        let kn = l2_normalize(&k[t], 1e-6);
        let qs: Vec<f32> = qn.iter().map(|&x| x * scale).collect();
        expected_outputs.push(recurrent_step(
            &mut state, head_dim, &qs, &kn, &v[t], 0.0, 1.0,
        ));
    }

    for (o, e) in outputs.iter().zip(expected_outputs.iter()) {
        assert_matches(o, e, &Tolerance::tight_fp32());
    }
    assert_matches(&final_state, &state, &Tolerance::tight_fp32());
}
