//! Routing, and the clamped SwiGLU the routed experts run
//! (`build_latent_moe` and what it calls: `build_moe_ffn`,
//! `ggml_swiglu_clamp`).

use crate::norm::{sigmoid, silu};

/// ggml's floor under the sum of a position's routing weights.
const SUM_FLOOR: f32 = 6.103_515_6e-5;

/// One position's experts and their weights, best first.
///
/// The experts are picked by the sigmoid of their score plus a bias, and
/// weighted by the sigmoid alone, normalized over those picked and scaled.
/// Equal scores go to the lower index.
pub fn route(logits: &[f32], bias: &[f32], top_k: usize, scale: f32) -> (Vec<u32>, Vec<f32>) {
    let probability: Vec<f32> = logits.iter().map(|&x| sigmoid(x)).collect();
    let key = |i: usize| probability[i] + bias[i];
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
    order.truncate(top_k);
    let sum: f32 = order.iter().map(|&i| probability[i]).sum();
    let sum = sum.max(SUM_FLOOR);
    let weights = order.iter().map(|&i| probability[i] / sum * scale);
    (order.iter().map(|&i| i as u32).collect(), weights.collect())
}

/// SwiGLU with its gate bounded above and its other factor on both sides;
/// no bound for a `limit` of zero.
pub fn swiglu_clamp(gate: f32, up: f32, limit: f32) -> f32 {
    if limit > 0.0 {
        silu(gate.min(limit)) * up.clamp(-limit, limit)
    } else {
        silu(gate) * up
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bias_picks_and_does_not_weigh() {
        let (ids, weights) = route(&[0.0, 0.0, 5.0, 0.0], &[0.0, 1.0, 0.0, 0.0], 2, 4.0);
        // Expert 1 is first for its bias alone; expert 2 weighs more.
        assert_eq!(ids, [1, 2]);
        let (a, b) = (0.5, sigmoid(5.0));
        assert_eq!(weights, [a / (a + b) * 4.0, b / (a + b) * 4.0]);
    }

    #[test]
    fn equal_scores_go_to_the_lower_index() {
        let (ids, _) = route(&[1.0; 6], &[0.0; 6], 3, 1.0);
        assert_eq!(ids, [0, 1, 2]);
    }

    #[test]
    fn a_clamp_bounds_the_gate_above_only() {
        assert_eq!(swiglu_clamp(50.0, 50.0, 10.0), silu(10.0) * 10.0);
        assert_eq!(swiglu_clamp(-50.0, -50.0, 10.0), silu(-50.0) * -10.0);
        assert_eq!(swiglu_clamp(50.0, 50.0, 0.0), silu(50.0) * 50.0);
    }
}
