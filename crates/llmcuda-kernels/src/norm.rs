//! RMSNorm, SwiGLU, sigmoid gating, softplus, and residual-add reference
//! kernels.
//!
//! These are the simple building blocks around the attention/GDN/MoE cores;
//! they still need CPU references because every fused GPU kernel that folds
//! them in (e.g. RMSNorm + quantize, or SwiGLU inside the MoE expert MLP)
//! gets validated against a plain, obviously-correct version of the same
//! math.
//!
//! ## Why [`silu`] and [`sigmoid`] spell the same sigmoid two different ways
//!
//! [`silu`] is `x / (1 + exp(-x))` — one division — and [`sigmoid`] is
//! `1 / (1 + exp(-x))`, so `silu(x)` is *not* `x * sigmoid(x)` bit for bit:
//! the second form rounds the reciprocal and then the product where the first
//! rounds once. That is not an oversight to be tidied away. Each matches the
//! ggml op whose output the corresponding device kernel is checked against
//! (`ggml_silu` and `ggml_sigmoid` respectively), and rewriting either in
//! terms of the other would move every measured differential by an ulp for no
//! gain.

/// Root-mean-square layer normalization.
///
/// `y_i = x_i / sqrt(mean(x^2) + eps) * weight_i`
///
/// This is the standard formulation used throughout LLaMA-family and Qwen
/// models (no mean-subtraction, unlike LayerNorm). `weight` must have the
/// same length as `x`.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(
        x.len(),
        weight.len(),
        "rms_norm: weight must match x length"
    );
    assert!(!x.is_empty(), "rms_norm: x must be non-empty");

    let mean_sq: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();

    x.iter()
        .zip(weight.iter())
        .map(|(&xi, &wi)| xi * inv_rms * wi)
        .collect()
}

/// SiLU (swish) activation: `x * sigmoid(x)`.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Logistic sigmoid: `1 / (1 + exp(-x))`.
///
/// Spelled as the reciprocal rather than `0.5 * (1 + tanh(x/2))` or
/// `silu(x) / x`, because that is `ggml_sigmoid`'s own formula — `op_sigmoid`
/// in `ggml/src/ggml-cuda/unary.cu` and in `ggml/src/ggml-cpu/unary-ops.cpp`.
/// The three forms are algebraically equal and round differently, and this is
/// the one whose output the Gated Attention output gate and the MoE shared
/// expert's gate are compared against.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Softplus: `log(1 + exp(x))`, with a passthrough above `x = 20`.
///
/// `(x > 20) ? x : log(1 + exp(x))` is ggml's formulation verbatim. The same
/// expression appears three times in llama.cpp — `op_softplus` in
/// `ggml/src/ggml-cuda/unary.cu` (the CUDA path), `op_softplus` in
/// `ggml/src/ggml-cpu/unary-ops.cpp`, and `ggml_compute_softplus_f32` in
/// `ggml/src/ggml-impl.h`, which `ggml_compute_forward_ssm_scan_f32` calls.
///
/// **The threshold is a correctness guard, not an optimization.** `exp(x)`
/// overflows fp32 above `x ≈ 88.7`, so a branch-free softplus returns `inf`
/// where the true value is `x`, and in the GDN alpha gate that `inf` becomes
/// a non-finite log-decay that poisons the whole recurrence. Where the branch
/// is *taken* it is also invisible: `log(1 + e^20) - 20` is about `2.06e-9`,
/// roughly a thousandth of an fp32 ulp at that magnitude.
///
/// (ggml's SYCL backend uses the numerically better
/// `max(x, 0) + log1p(exp(-|x|))` — `op_softplus` in
/// `ggml/src/ggml-sycl/element_wise.cpp` — but that is not the form the CUDA
/// and CPU paths take, and Qwen3.6's `a_softplus` tensor comes off the CUDA
/// one. Matching the oracle beats improving on it.)
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// SwiGLU gated feed-forward activation.
///
/// `out_i = silu(gate_i) * up_i`
///
/// This is the elementwise gate applied between the gate/up projections and
/// the down projection in every expert MLP (see `MoeConfig` in
/// `llmcuda-model`). `gate` and `up` must be the same length.
pub fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(
        gate.len(),
        up.len(),
        "swiglu: gate and up must be equal length"
    );
    gate.iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu(g) * u)
        .collect()
}

/// Sigmoid gating: `out_i = sigmoid(gate_i) * x_i`.
///
/// Qwen3.6 has two of these and they differ only in the *shape* of `gate`,
/// which is the caller's problem, not this function's:
///
/// - the Gated Attention output gate is elementwise over `[tokens][q_dim]`
///   (`attn_gate` in `src/models/qwen35moe.cpp`);
/// - the MoE shared expert's gate is one scalar per token — `ffn_gate_inp_shexp`
///   is a single `[hidden]` row, so its projection collapses to a scalar —
///   broadcast over the whole hidden dimension (`build_layer_ffn`).
///
/// A broadcast gate is checked by expanding it and calling this, so there is
/// one oracle rather than two that could drift apart.
///
/// `gate` and `x` must be the same length.
pub fn sigmoid_gate(x: &[f32], gate: &[f32]) -> Vec<f32> {
    assert_eq!(
        x.len(),
        gate.len(),
        "sigmoid_gate: x and gate must be equal length"
    );
    x.iter()
        .zip(gate.iter())
        .map(|(&v, &g)| v * sigmoid(g))
        .collect()
}

/// Elementwise residual addition: `out_i = a_i + b_i`.
///
/// Trivial, but every transformer block does this at least twice per layer
/// (post-mixer, post-MLP), and a fused GPU kernel that folds the add into
/// something else still needs this as its oracle.
pub fn residual_add(a: &[f32], b: &[f32]) -> Vec<f32> {
    assert_eq!(
        a.len(),
        b.len(),
        "residual_add: operands must be equal length"
    );
    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

#[cfg(test)]
mod tests;
