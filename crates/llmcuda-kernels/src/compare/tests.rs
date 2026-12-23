use super::*;

#[test]
fn identical_tensors_compare_perfectly() {
    let v = [1.0f32, 2.0, -3.0, 0.5];
    let result = compare(&v, &v);
    assert_eq!(result.max_abs_error, 0.0);
    assert_eq!(result.max_rel_error, 0.0);
    assert!((result.cosine_similarity - 1.0).abs() < 1e-6);
    assert_eq!(result.non_finite_count, 0);
}

#[test]
fn cosine_alone_hides_a_magnitude_error_but_max_abs_catches_it() {
    let reference = [1.0f32, 2.0, 3.0, 4.0];
    let candidate: Vec<f32> = reference.iter().map(|x| x * 0.5).collect();
    let result = compare(&candidate, &reference);
    assert!(
        result.cosine_similarity > 0.999,
        "same direction should score high on cosine"
    );
    assert!(
        result.max_abs_error > 1.0,
        "but the magnitude is badly wrong: {result}"
    );
}

#[test]
fn max_abs_alone_hides_a_direction_error_but_cosine_catches_it() {
    let reference = [1.0f32, 0.0, 0.0];
    let candidate = [0.0f32, 1.0, 0.0];
    let result = compare(&candidate, &reference);
    assert!(result.max_abs_error <= 1.0);
    assert!(
        result.cosine_similarity < 0.5,
        "orthogonal vectors must score low on cosine: {result}"
    );
}

#[test]
fn worst_element_is_identified_by_index() {
    let reference = [0.0f32, 0.0, 0.42, 0.0];
    let candidate = [0.0f32, 0.0, 0.31, 0.0];
    let result = compare(&candidate, &reference);
    assert_eq!(result.max_abs_error_index, 2);
    let (c, r) = result.worst_abs_pair(&candidate, &reference).unwrap();
    assert!((c - 0.31).abs() < 1e-6);
    assert!((r - 0.42).abs() < 1e-6);
}

#[test]
fn nan_in_candidate_is_counted_and_excluded_from_error_stats() {
    let reference = [1.0f32, 2.0, 3.0];
    let candidate = [1.0f32, f32::NAN, 3.0];
    let result = compare(&candidate, &reference);
    assert_eq!(result.non_finite_count, 1);
    // The finite elements still compare exactly.
    assert_eq!(result.max_abs_error, 0.0);
}

#[test]
fn tolerance_check_reports_the_first_violated_bound() {
    let result = compare(&[1.5f32], &[1.0f32]);
    let tol = Tolerance {
        max_abs_error: 1.0,
        max_rel_error: 0.1,
        min_cosine_similarity: 0.9,
        allow_non_finite: false,
    };
    let outcome = check(&result, &tol);
    match outcome {
        ToleranceCheck::Fail { reason, .. } => assert!(reason.contains("max_rel_error")),
        ToleranceCheck::Pass => panic!("expected a tolerance failure"),
    }
}

#[test]
fn non_finite_fails_unless_explicitly_allowed() {
    let result = compare(&[f32::NAN], &[1.0f32]);
    let strict = Tolerance {
        allow_non_finite: false,
        ..Tolerance::tight_fp32()
    };
    assert!(!check(&result, &strict).is_pass());

    let lenient = Tolerance {
        allow_non_finite: true,
        ..Tolerance::tight_fp32()
    };
    assert!(check(&result, &lenient).is_pass());
}

#[test]
#[should_panic(expected = "differential comparison failed")]
fn assert_matches_panics_with_an_actionable_message() {
    assert_matches(&[10.0], &[0.0], &Tolerance::exact());
}

#[test]
fn assert_matches_passes_within_tolerance() {
    assert_matches(&[1.0000001], &[1.0], &Tolerance::tight_fp32());
}

#[test]
#[should_panic]
fn compare_panics_on_length_mismatch() {
    compare(&[1.0, 2.0], &[1.0]);
}

#[test]
fn two_zero_vectors_are_perfectly_similar_by_convention() {
    let result = compare(&[0.0f32, 0.0], &[0.0f32, 0.0]);
    assert_eq!(result.cosine_similarity, 1.0);
}
