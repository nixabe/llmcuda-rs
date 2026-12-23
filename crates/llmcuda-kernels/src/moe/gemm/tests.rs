use super::*;
use crate::compare::compare;
use crate::moe::dispatch::moe_align_block_size;
use crate::moe::router::{RoutingDecision, route_batch};
use crate::rng::Xorshift64Star;

fn random_expert(rng: &mut Xorshift64Star, hidden: usize, intermediate: usize) -> ExpertWeights {
    ExpertWeights {
        gate: rng.vec_f32(intermediate * hidden, -0.3, 0.3),
        up: rng.vec_f32(intermediate * hidden, -0.3, 0.3),
        down: rng.vec_f32(hidden * intermediate, -0.3, 0.3),
    }
}

fn flatten(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

/// The correctness statement for the whole fused MoE path: dispatch +
/// grouped GEMM must reproduce the naive per-token loop exactly (up to
/// floating-point reassociation), on a realistically-shaped batch.
#[test]
fn grouped_dispatch_path_matches_the_naive_per_token_loop() {
    let mut rng = Xorshift64Star::new(2025);
    let num_tokens = 23;
    let num_experts = 16;
    let top_k = 4;
    let hidden = 12;
    let intermediate = 20;
    let block_size = 8;

    let experts: Vec<ExpertWeights> = (0..num_experts)
        .map(|_| random_expert(&mut rng, hidden, intermediate))
        .collect();
    let hidden_states: Vec<Vec<f32>> = (0..num_tokens)
        .map(|_| rng.vec_f32(hidden, -1.0, 1.0))
        .collect();
    let router_logits: Vec<Vec<f32>> = (0..num_tokens)
        .map(|_| rng.vec_f32(num_experts, -3.0, 3.0))
        .collect();

    let routing = route_batch(&router_logits, top_k);
    let topk_ids: Vec<Vec<u32>> = routing.iter().map(|d| d.expert_ids.clone()).collect();
    let flat_weights: Vec<f32> = routing.iter().flat_map(|d| d.weights.clone()).collect();

    let dispatch = moe_align_block_size(&topk_ids, block_size, num_experts);

    let grouped = grouped_forward(
        &hidden_states,
        &dispatch,
        &flat_weights,
        top_k,
        &experts,
        hidden,
        intermediate,
    );
    let naive = naive_forward(&hidden_states, &routing, &experts, hidden, intermediate);

    let result = compare(&flatten(&grouped), &flatten(&naive));
    assert!(
        result.max_abs_error < 1e-3 && result.cosine_similarity > 1.0 - 1e-5,
        "grouped dispatch path diverged from the naive per-token loop: {result}"
    );
}

#[test]
fn a_single_expert_used_by_every_token_reduces_to_a_shared_expert() {
    let mut rng = Xorshift64Star::new(2026);
    let hidden = 6;
    let intermediate = 10;
    let num_tokens = 5;
    let num_experts = 3;
    let top_k = 1;
    let experts: Vec<ExpertWeights> = (0..num_experts)
        .map(|_| random_expert(&mut rng, hidden, intermediate))
        .collect();
    let hidden_states: Vec<Vec<f32>> = (0..num_tokens)
        .map(|_| rng.vec_f32(hidden, -1.0, 1.0))
        .collect();
    // Route every token to expert 0 with full weight.
    let topk_ids: Vec<Vec<u32>> = (0..num_tokens).map(|_| vec![0u32]).collect();
    let flat_weights = vec![1.0f32; num_tokens];
    let routing: Vec<RoutingDecision> = (0..num_tokens)
        .map(|_| RoutingDecision {
            expert_ids: vec![0],
            weights: vec![1.0],
        })
        .collect();

    let dispatch = moe_align_block_size(&topk_ids, 4, num_experts);
    let grouped = grouped_forward(
        &hidden_states,
        &dispatch,
        &flat_weights,
        top_k,
        &experts,
        hidden,
        intermediate,
    );
    let naive = naive_forward(&hidden_states, &routing, &experts, hidden, intermediate);

    for (t, x) in hidden_states.iter().enumerate() {
        let direct = expert_mlp(&experts[0], x, hidden, intermediate);
        let g = compare(&grouped[t], &direct);
        assert!(g.max_abs_error < 1e-4, "token {t}: {g}");
        let n = compare(&naive[t], &direct);
        assert!(n.max_abs_error < 1e-4, "token {t}: {n}");
    }
}

#[test]
fn zero_routing_weight_contributes_nothing() {
    let hidden = 4;
    let intermediate = 6;
    let expert = ExpertWeights {
        gate: vec![1.0; intermediate * hidden],
        up: vec![1.0; intermediate * hidden],
        down: vec![1.0; hidden * intermediate],
    };
    let x = vec![1.0f32; hidden];
    let full = expert_mlp(&expert, &x, hidden, intermediate);
    assert!(
        full.iter().any(|&v| v != 0.0),
        "sanity: expert output should be nonzero"
    );

    let hidden_states = vec![x];
    let routing = vec![RoutingDecision {
        expert_ids: vec![0],
        weights: vec![0.0],
    }];
    let naive = naive_forward(&hidden_states, &routing, &[expert], hidden, intermediate);
    assert!(naive[0].iter().all(|&v| v == 0.0));
}
