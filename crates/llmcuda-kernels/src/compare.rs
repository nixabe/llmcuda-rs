//! Differential-testing harness: compare a candidate tensor against a
//! reference tensor and report *why* they differ, not just *whether*.
//!
//! Cosine similarity alone hides magnitude errors (a tensor scaled by 0.5 in
//! every element is "perfectly similar" by cosine and badly wrong). Max-abs
//! error alone hides direction errors on small-magnitude tensors. Reporting
//! both, plus max-relative error and a NaN/Inf count, plus the *location* of
//! the worst element, is what makes a failing test actionable instead of a
//! bare "assertion failed".

use core::fmt;

/// Per-tensor comparison metrics between a candidate and a reference.
#[derive(Debug, Clone, PartialEq)]
pub struct ComparisonResult {
    /// Largest `|candidate - reference|` over all elements.
    pub max_abs_error: f32,
    /// Flat index of the element with the largest absolute error.
    pub max_abs_error_index: usize,
    /// Largest `|candidate - reference| / max(|reference|, eps)` over all
    /// elements. `eps` guards near-zero reference values from producing a
    /// meaningless blown-up ratio.
    pub max_rel_error: f32,
    /// Flat index of the element with the largest relative error.
    pub max_rel_error_index: usize,
    /// Cosine similarity between the two tensors treated as flat vectors.
    /// `1.0` means identical direction, independent of magnitude.
    pub cosine_similarity: f32,
    /// Count of NaN or Inf elements in the candidate tensor.
    pub non_finite_count: usize,
    /// Number of elements compared.
    pub len: usize,
}

impl ComparisonResult {
    /// The reference value at the worst-absolute-error element, for
    /// building an actionable message. Returns `None` if `reference` is
    /// shorter than the recorded index (should not happen if the caller
    /// passed the same slices used to build this result).
    pub fn worst_abs_pair(&self, candidate: &[f32], reference: &[f32]) -> Option<(f32, f32)> {
        let i = self.max_abs_error_index;
        Some((*candidate.get(i)?, *reference.get(i)?))
    }
}

impl fmt::Display for ComparisonResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "cosine={:.6} max_abs={:.6e} @[{}] max_rel={:.6e} @[{}] non_finite={}/{}",
            self.cosine_similarity,
            self.max_abs_error,
            self.max_abs_error_index,
            self.max_rel_error,
            self.max_rel_error_index,
            self.non_finite_count,
            self.len,
        )
    }
}

/// Computes [`ComparisonResult`] for two equal-length flat tensors.
///
/// # Panics
/// If `candidate.len() != reference.len()`, or either is empty — comparing
/// zero elements is a test-construction bug, not a "pass".
pub fn compare(candidate: &[f32], reference: &[f32]) -> ComparisonResult {
    assert_eq!(
        candidate.len(),
        reference.len(),
        "compare() requires equal-length tensors"
    );
    assert!(
        !candidate.is_empty(),
        "compare() requires non-empty tensors"
    );

    const REL_EPS: f32 = 1e-6;

    let mut max_abs_error = 0.0f32;
    let mut max_abs_error_index = 0usize;
    let mut max_rel_error = 0.0f32;
    let mut max_rel_error_index = 0usize;
    let mut non_finite_count = 0usize;

    let mut dot = 0.0f64;
    let mut norm_c = 0.0f64;
    let mut norm_r = 0.0f64;

    for (i, (&c, &r)) in candidate.iter().zip(reference.iter()).enumerate() {
        if !c.is_finite() {
            non_finite_count += 1;
            continue;
        }

        let abs_err = (c - r).abs();
        if abs_err > max_abs_error {
            max_abs_error = abs_err;
            max_abs_error_index = i;
        }

        let rel_err = abs_err / r.abs().max(REL_EPS);
        if rel_err > max_rel_error {
            max_rel_error = rel_err;
            max_rel_error_index = i;
        }

        dot += f64::from(c) * f64::from(r);
        norm_c += f64::from(c) * f64::from(c);
        norm_r += f64::from(r) * f64::from(r);
    }

    let denom = norm_c.sqrt() * norm_r.sqrt();
    let cosine_similarity = if denom > 0.0 {
        (dot / denom) as f32
    } else {
        // Both vectors are exactly zero (or the candidate is all non-finite):
        // direction is undefined. Report 1.0 only when both are truly zero.
        if norm_c == 0.0 && norm_r == 0.0 {
            1.0
        } else {
            0.0
        }
    };

    ComparisonResult {
        max_abs_error,
        max_abs_error_index,
        max_rel_error,
        max_rel_error_index,
        cosine_similarity,
        non_finite_count,
        len: candidate.len(),
    }
}

/// A named error-tolerance preset with a documented rationale.
///
/// Every threshold here is a claim about what "close enough" means for a
/// specific numeric situation, not a universal constant — a threshold
/// copied into the wrong context (e.g. using [`Self::exact`] to check a
/// GPU fp16 kernel) is a silent way to make a broken kernel look correct.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerance {
    pub max_abs_error: f32,
    pub max_rel_error: f32,
    pub min_cosine_similarity: f32,
    pub allow_non_finite: bool,
}

impl Tolerance {
    /// Two fp32 scalar implementations of the *same* formula, differing
    /// only in operation order (e.g. a naive loop vs. a chunked
    /// reformulation). fp32 summation is not associative, so exact equality
    /// is the wrong bar; this tolerance is tight enough to catch a real
    /// formulation bug while absorbing float reassociation noise.
    pub const fn tight_fp32() -> Self {
        Self {
            max_abs_error: 1e-3,
            max_rel_error: 1e-3,
            min_cosine_similarity: 1.0 - 1e-5,
            allow_non_finite: false,
        }
    }

    /// The project's stated gate for Gated DeltaNet recurrent-vs-chunked
    /// equivalence: cosine within `1e-3` over long sequences. See
    /// milestone 01 in `docs/MILESTONES.md`. Kept separate from
    /// [`Self::tight_fp32`] so the two call sites can diverge later without
    /// one silently loosening the other.
    pub const fn gdn_chunk_vs_recurrent() -> Self {
        Self {
            max_abs_error: 5e-2,
            max_rel_error: 5e-2,
            min_cosine_similarity: 1.0 - 1e-3,
            allow_non_finite: false,
        }
    }

    /// A future GPU (fp16/bf16 accumulation) kernel checked against an fp32
    /// CPU reference. Loose enough to absorb reduced-precision arithmetic;
    /// still tight enough to catch a wrong kernel outright. No differential
    /// test gates on it today — the fp32-accumulating device kernels carry
    /// tighter bounds of their own — but it is declared here so the
    /// threshold is decided once, in one place, before anyone is tempted to
    /// invent a number under deadline pressure.
    pub const fn reduced_precision_gpu() -> Self {
        Self {
            max_abs_error: 5e-2,
            max_rel_error: 5e-2,
            min_cosine_similarity: 1.0 - 1e-3,
            allow_non_finite: false,
        }
    }

    /// Bit-for-bit: used for operations with no floating-point rounding
    /// freedom, e.g. the untouched tail of a partial-rotary embedding, which
    /// must pass through unmodified rather than merely "close".
    pub const fn exact() -> Self {
        Self {
            max_abs_error: 0.0,
            max_rel_error: 0.0,
            min_cosine_similarity: 1.0,
            allow_non_finite: false,
        }
    }
}

/// The outcome of checking a [`ComparisonResult`] against a [`Tolerance`].
#[derive(Debug, Clone, PartialEq)]
pub enum ToleranceCheck {
    Pass,
    Fail {
        reason: String,
        result: ComparisonResult,
    },
}

impl ToleranceCheck {
    pub fn is_pass(&self) -> bool {
        matches!(self, Self::Pass)
    }
}

/// Checks `result` against `tolerance`, returning a description of the
/// first violated bound rather than a bare boolean.
pub fn check(result: &ComparisonResult, tolerance: &Tolerance) -> ToleranceCheck {
    if !tolerance.allow_non_finite && result.non_finite_count > 0 {
        return ToleranceCheck::Fail {
            reason: format!(
                "{} of {} elements are NaN/Inf",
                result.non_finite_count, result.len
            ),
            result: result.clone(),
        };
    }
    if result.max_abs_error > tolerance.max_abs_error {
        return ToleranceCheck::Fail {
            reason: format!(
                "max_abs_error {:.6e} exceeds tolerance {:.6e} at index {}",
                result.max_abs_error, tolerance.max_abs_error, result.max_abs_error_index
            ),
            result: result.clone(),
        };
    }
    if result.max_rel_error > tolerance.max_rel_error {
        return ToleranceCheck::Fail {
            reason: format!(
                "max_rel_error {:.6e} exceeds tolerance {:.6e} at index {}",
                result.max_rel_error, tolerance.max_rel_error, result.max_rel_error_index
            ),
            result: result.clone(),
        };
    }
    if result.cosine_similarity < tolerance.min_cosine_similarity {
        return ToleranceCheck::Fail {
            reason: format!(
                "cosine_similarity {:.6} below minimum {:.6}",
                result.cosine_similarity, tolerance.min_cosine_similarity
            ),
            result: result.clone(),
        };
    }
    ToleranceCheck::Pass
}

/// Runs a reference implementation and a candidate implementation on the
/// same input, compares them, and panics with an actionable message if they
/// disagree beyond `tolerance`. This is the API the GPU differential tests
/// call: `assert_matches(candidate_fn(x), reference_fn(x), &tolerance)`.
pub fn assert_matches(candidate: &[f32], reference: &[f32], tolerance: &Tolerance) {
    let result = compare(candidate, reference);
    if let ToleranceCheck::Fail { reason, result } = check(&result, tolerance) {
        let worst = result.worst_abs_pair(candidate, reference);
        panic!(
            "differential comparison failed: {reason}\n  full metrics: {result}\n  worst element: {worst:?} (candidate, reference)"
        );
    }
}

#[cfg(test)]
mod tests;
