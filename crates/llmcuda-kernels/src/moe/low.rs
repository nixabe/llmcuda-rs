//! Routed experts as their caller routes them: ids and weights in, each
//! token's weighted sum out, under either activation the low-bit expert
//! kernels have (`llmcuda-cuda`'s `moe_low`).
//!
//! The dot products sum in fp64. A weight of the formats these experts come
//! in is exact in fp32, so this is the value the kernels round, not another
//! rounding of it: an fp32 sum over 4,096 terms is itself further from it
//! than the integer kernels are.

use super::gemm::ExpertWeights;
use crate::norm::silu;

/// What an expert does between its projections.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExpertActivation {
    /// `silu(min(gate, limit)) * clamp(up, -limit, limit)`, nothing clamped
    /// at a limit of 0. Transcribed from `ggml_compute_forward_swiglu_clamp_f32`
    /// (llama.cpp, `ggml/src/ggml-cpu/ops.cpp`).
    SwigluClamp {
        /// The bound.
        limit: f32,
    },
    /// `relu(up)^2`; the expert has no gate.
    ReluSquared,
    /// `relu(limit * tanh(up / limit))^2`; no gate either.
    TanhReluSquared {
        /// The bound, positive.
        limit: f32,
    },
}

impl ExpertActivation {
    /// One element. `gate` is ignored where there is none.
    pub fn apply(self, gate: f32, up: f32) -> f32 {
        match self {
            Self::SwigluClamp { limit } if limit > 0.0 => {
                silu(gate.min(limit)) * up.clamp(-limit, limit)
            }
            Self::SwigluClamp { .. } => silu(gate) * up,
            Self::ReluSquared => {
                let u = up.max(0.0);
                u * u
            }
            Self::TanhReluSquared { limit } => crate::nemochonk::activation(up, limit),
        }
    }
}

/// `[out_dim][in_dim]` times `x`.
fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len())
        .map(|row| {
            row.iter()
                .zip(x)
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum::<f64>() as f32
        })
        .collect()
}

/// One expert on one input. The widths are the matrices' own: `up` and
/// `gate` have a row an intermediate, `down` a row an output.
pub fn routed_expert(expert: &ExpertWeights, activation: ExpertActivation, x: &[f32]) -> Vec<f32> {
    let up = matvec(&expert.up, x);
    let inter: Vec<f32> = match activation {
        ExpertActivation::SwigluClamp { .. } => matvec(&expert.gate, x)
            .iter()
            .zip(&up)
            .map(|(&g, &u)| activation.apply(g, u))
            .collect(),
        ExpertActivation::ReluSquared | ExpertActivation::TanhReluSquared { .. } => {
            up.iter().map(|&u| activation.apply(0.0, u)).collect()
        }
    };
    matvec(&expert.down, &inter)
}

/// One token's `sum over k of weights[k] * expert ids[k] of x`, in the order
/// the router gave them. A negative id adds nothing.
pub fn routed_token(
    experts: &[ExpertWeights],
    activation: ExpertActivation,
    output: usize,
    x: &[f32],
    ids: &[i32],
    weights: &[f32],
) -> Vec<f32> {
    let mut acc = vec![0.0f32; output];
    for (&id, &weight) in ids.iter().zip(weights) {
        let Ok(id) = usize::try_from(id) else {
            continue;
        };
        for (a, v) in acc
            .iter_mut()
            .zip(routed_expert(&experts[id], activation, x))
        {
            *a += weight * v;
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clamp_bounds_the_gate_above_and_the_up_on_both_sides() {
        let act = ExpertActivation::SwigluClamp { limit: 10.0 };
        let at_limit = silu(10.0);
        assert_eq!(act.apply(50.0, 20.0), at_limit * 10.0);
        assert_eq!(act.apply(50.0, -20.0), at_limit * -10.0);
        // The gate has no lower bound: silu takes it to nothing by itself.
        assert_eq!(act.apply(-12.0, 3.0), silu(-12.0) * 3.0);
        assert_eq!(act.apply(1.5, -2.0), silu(1.5) * -2.0);
        let open = ExpertActivation::SwigluClamp { limit: 0.0 };
        assert_eq!(open.apply(50.0, 20.0), silu(50.0) * 20.0);
    }

    #[test]
    fn a_token_sums_its_experts_by_weight_and_skips_a_missing_one() {
        // Experts of width one: `down * relu(up x)^2`.
        let expert = |up: f32, down: f32| ExpertWeights {
            gate: Vec::new(),
            up: vec![up],
            down: vec![down],
        };
        let experts = [expert(1.0, 2.0), expert(3.0, 1.0), expert(-1.0, 7.0)];
        let out = routed_token(
            &experts,
            ExpertActivation::ReluSquared,
            1,
            &[2.0],
            &[1, 0, 2, -1, 1],
            &[0.5, 1.0, 1.0, 9.0, 0.25],
        );
        // 0.5 * 36 + 8 + 0 + 0.25 * 36
        assert_eq!(out, [35.0]);
    }
}
