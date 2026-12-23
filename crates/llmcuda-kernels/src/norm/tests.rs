use super::*;
use crate::compare::{Tolerance, assert_matches};
use crate::rng::Xorshift64Star;

#[test]
fn rms_norm_of_unit_weight_matches_hand_computed_value() {
    // x = [3, 4], mean(x^2) = (9+16)/2 = 12.5, rms = sqrt(12.5) ~ 3.5355
    let x = [3.0f32, 4.0];
    let w = [1.0f32, 1.0];
    let out = rms_norm(&x, &w, 0.0);
    let expected = [3.0 / 12.5f32.sqrt(), 4.0 / 12.5f32.sqrt()];
    assert_matches(&out, &expected, &Tolerance::tight_fp32());
}

#[test]
fn rms_norm_scales_output_norm_to_sqrt_n_when_weight_is_one() {
    let mut rng = Xorshift64Star::new(11);
    let n = 128;
    let x = rng.vec_f32(n, -3.0, 3.0);
    let w = vec![1.0f32; n];
    let out = rms_norm(&x, &w, 1e-6);
    let out_rms = (out.iter().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
    assert!(
        (out_rms - 1.0).abs() < 1e-3,
        "normalized RMS should be ~1, got {out_rms}"
    );
}

#[test]
fn rms_norm_respects_per_channel_weight() {
    let x = [1.0f32, 1.0];
    let w = [2.0f32, 0.5];
    let out = rms_norm(&x, &w, 0.0);
    // mean(x^2) = 1, inv_rms = 1
    assert_matches(&out, &[2.0, 0.5], &Tolerance::tight_fp32());
}

#[test]
fn eps_prevents_division_by_zero_on_an_all_zero_input() {
    let x = [0.0f32, 0.0, 0.0];
    let w = [1.0f32, 1.0, 1.0];
    let out = rms_norm(&x, &w, 1e-6);
    for v in out {
        assert!(v.is_finite());
        assert_eq!(v, 0.0);
    }
}

#[test]
fn silu_of_zero_is_zero_and_silu_is_monotonic_for_large_x() {
    assert_eq!(silu(0.0), 0.0);
    // silu(x) -> x for large positive x (sigmoid -> 1).
    assert!((silu(10.0) - 10.0).abs() < 1e-3);
    // silu(x) -> 0 for large negative x.
    assert!(silu(-10.0).abs() < 1e-3);
}

#[test]
fn swiglu_gate_of_zero_silences_the_up_projection() {
    let gate = [0.0f32, 0.0];
    let up = [5.0f32, -5.0];
    let out = swiglu(&gate, &up);
    assert_matches(&out, &[0.0, 0.0], &Tolerance::tight_fp32());
}

#[test]
fn swiglu_matches_naive_per_element_definition() {
    let mut rng = Xorshift64Star::new(21);
    let gate = rng.vec_f32(64, -2.0, 2.0);
    let up = rng.vec_f32(64, -2.0, 2.0);
    let out = swiglu(&gate, &up);
    let naive: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    assert_matches(&out, &naive, &Tolerance::tight_fp32());
}

#[test]
fn sigmoid_of_zero_is_one_half_and_it_saturates_symmetrically() {
    assert_eq!(sigmoid(0.0), 0.5);
    assert!((sigmoid(20.0) - 1.0).abs() < 1e-6);
    assert!(sigmoid(-20.0).abs() < 1e-6);
    // 1 - sigmoid(x) == sigmoid(-x), to within fp32 rounding.
    for x in [-8.0f32, -1.5, 0.25, 3.0, 11.0] {
        assert!((1.0 - sigmoid(x) - sigmoid(-x)).abs() < 1e-6, "at {x}");
    }
}

#[test]
fn sigmoid_is_the_reciprocal_form_and_not_silu_divided_by_x() {
    // The two spellings are algebraically equal and round differently.
    // This asserts which one this crate is, because the device kernel is
    // gated against ggml's `sigmoid`, not against `silu(x)/x`.
    for x in [-3.0f32, -0.5, 0.7, 4.25] {
        assert_eq!(sigmoid(x), 1.0 / (1.0 + (-x).exp()));
    }
}

#[test]
fn softplus_matches_log1p_exp_below_the_threshold() {
    // Away from the branch, softplus is just log(1 + e^x).
    for x in [-10.0f32, -1.0, 0.0, 1.0, 19.0] {
        assert_eq!(softplus(x), (1.0 + x.exp()).ln());
    }
    // log(1 + e^0) = log 2.
    assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-7);
}

#[test]
fn softplus_passes_large_arguments_through_instead_of_overflowing() {
    // The reason ggml's threshold exists: e^100 is not representable in
    // fp32, so the unguarded formula returns inf where the answer is 100.
    assert!(
        100.0f32.exp().is_infinite(),
        "the premise of the passthrough no longer holds",
    );
    assert!(!(1.0 + 100.0f32.exp()).ln().is_finite());
    assert_eq!(softplus(100.0), 100.0);
    assert_eq!(softplus(1000.0), 1000.0);
    // And the branch itself is invisible: at the threshold the difference
    // between the two formulas is ~2.06e-9, a thousandth of an ulp of 20.
    let jump = (1.0f32 + 20.0f32.exp()).ln() - 20.0f32;
    assert!(jump < 1e-6, "the passthrough is discontinuous: {jump:e}");
}

#[test]
fn softplus_is_monotonic_and_never_negative() {
    let mut rng = Xorshift64Star::new(41);
    let mut xs = rng.vec_f32(256, -40.0, 40.0);
    xs.sort_by(f32::total_cmp);
    let mut prev = f32::NEG_INFINITY;
    for x in xs {
        let y = softplus(x);
        assert!(y >= 0.0, "softplus({x}) = {y} is negative");
        assert!(y >= prev, "softplus is not monotonic at {x}");
        prev = y;
    }
}

#[test]
fn sigmoid_gate_of_a_zero_gate_halves_the_input() {
    let x = [4.0f32, -6.0];
    let gate = [0.0f32, 0.0];
    assert_matches(&sigmoid_gate(&x, &gate), &[2.0, -3.0], &Tolerance::exact());
}

#[test]
fn sigmoid_gate_saturates_to_the_input_and_to_zero() {
    let x = [1.0f32, 1.0];
    let out = sigmoid_gate(&x, &[30.0, -30.0]);
    assert!((out[0] - 1.0).abs() < 1e-6, "an open gate must pass x");
    assert!(out[1].abs() < 1e-6, "a closed gate must silence x");
}

#[test]
fn sigmoid_gate_matches_the_naive_per_element_definition() {
    let mut rng = Xorshift64Star::new(51);
    let x = rng.vec_f32(64, -3.0, 3.0);
    let gate = rng.vec_f32(64, -12.0, 12.0);
    let naive: Vec<f32> = x
        .iter()
        .zip(gate.iter())
        .map(|(&v, &g)| v * (1.0 / (1.0 + (-g).exp())))
        .collect();
    assert_matches(&sigmoid_gate(&x, &gate), &naive, &Tolerance::exact());
}

#[test]
fn sigmoid_gate_is_not_swiglu() {
    // silu(g)*u = g*sigmoid(g)*u, which is the extra factor of g that
    // separates the MoE expert MLP's activation from the attention output
    // gate. Confusing the two is the kind of bug a tolerance would pass
    // wherever g happens to sit near 1.
    let x = [2.0f32];
    let gate = [3.0f32];
    let gated = sigmoid_gate(&x, &gate);
    let swi = swiglu(&gate, &x);
    assert!(
        (gated[0] - swi[0]).abs() > 1.0,
        "sigmoid_gate {:?} and swiglu {:?} must not coincide",
        gated,
        swi,
    );
}

#[test]
fn residual_add_matches_elementwise_sum() {
    let a = [1.0f32, -2.0, 3.5];
    let b = [0.5f32, 2.0, -3.5];
    let out = residual_add(&a, &b);
    assert_matches(&out, &[1.5, 0.0, 0.0], &Tolerance::tight_fp32());
}
