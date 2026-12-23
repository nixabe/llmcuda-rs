use super::*;
use crate::compare::{Tolerance, assert_matches};
use crate::rng::Xorshift64Star;

fn random_seq(rng: &mut Xorshift64Star, seq_len: usize, head_dim: usize) -> Vec<Vec<f32>> {
    (0..seq_len)
        .map(|_| rng.vec_f32(head_dim, -1.0, 1.0))
        .collect()
}

fn flatten(v: &[Vec<f32>]) -> Vec<f32> {
    v.iter().flatten().copied().collect()
}

#[test]
fn naive_and_streaming_forms_agree_on_random_input() {
    let mut rng = Xorshift64Star::new(123);
    let seq_len = 37;
    let head_dim = llmcuda_model::ModelConfig::qwen3_6_35b_a3b()
        .attention
        .head_dim as usize;
    let q = random_seq(&mut rng, seq_len, head_dim);
    let k = random_seq(&mut rng, seq_len, head_dim);
    let v = random_seq(&mut rng, seq_len, head_dim);

    let naive = causal_attention_naive(&q, &k, &v);
    let streaming = causal_attention_streaming(&q, &k, &v);

    // Both forms are provably the same softmax computed in a different
    // summation order; max-abs error is at the fp32 machine-epsilon
    // floor. Relative error is not a meaningful metric on its own
    // near-zero output components (a convex combination of many
    // random values can land arbitrarily close to zero, where any
    // nonzero rounding difference reads as a huge ratio) — so this
    // checks max-abs and cosine directly instead of relying on
    // `Tolerance`'s relative-error bound.
    let result = crate::compare::compare(&flatten(&streaming), &flatten(&naive));
    assert!(
        result.max_abs_error < 1e-4 && result.cosine_similarity > 1.0 - 1e-6,
        "naive vs streaming attention diverged beyond fp32 rounding: {result}"
    );
}

#[test]
fn single_token_sequence_attends_only_to_itself() {
    let q = vec![vec![1.0f32, 0.0]];
    let k = vec![vec![1.0f32, 0.0]];
    let v = vec![vec![5.0f32, -5.0]];
    let out = causal_attention_naive(&q, &k, &v);
    assert_matches(&out[0], &v[0], &Tolerance::tight_fp32());
}

#[test]
fn causal_mask_prevents_attending_to_future_tokens() {
    // Query at t=0 must reproduce v[0] exactly regardless of what comes
    // after it in the sequence (nothing else is in its causal window).
    let mut rng = Xorshift64Star::new(9);
    let head_dim = 16;
    let q = random_seq(&mut rng, 5, head_dim);
    let k = random_seq(&mut rng, 5, head_dim);
    let v = random_seq(&mut rng, 5, head_dim);
    let out = causal_attention_naive(&q, &k, &v);
    assert_matches(&out[0], &v[0], &Tolerance::tight_fp32());
}

#[test]
fn attention_output_is_a_convex_combination_of_values() {
    // Softmax weights are non-negative and sum to one, so every output
    // dimension must lie within [min(v), max(v)] over the causal window.
    let mut rng = Xorshift64Star::new(44);
    let head_dim = 8;
    let seq_len = 6;
    let q = random_seq(&mut rng, seq_len, head_dim);
    let k = random_seq(&mut rng, seq_len, head_dim);
    let v = random_seq(&mut rng, seq_len, head_dim);
    let out = causal_attention_naive(&q, &k, &v);

    for t in 0..seq_len {
        for d in 0..head_dim {
            let window: Vec<f32> = v[..=t].iter().map(|row| row[d]).collect();
            let lo = window.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = window.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            assert!(
                out[t][d] >= lo - 1e-4 && out[t][d] <= hi + 1e-4,
                "output[{t}][{d}]={} outside convex hull [{lo}, {hi}]",
                out[t][d]
            );
        }
    }
}

#[test]
fn gqa_16_to_2_maps_eight_query_heads_per_kv_head() {
    let attn = llmcuda_model::ModelConfig::qwen3_6_35b_a3b().attention;
    assert_eq!(attn.gqa_ratio(), 8);
    assert_eq!(kv_head_for_query_head(0, attn.q_heads, attn.kv_heads), 0);
    assert_eq!(kv_head_for_query_head(7, attn.q_heads, attn.kv_heads), 0);
    assert_eq!(kv_head_for_query_head(8, attn.q_heads, attn.kv_heads), 1);
    assert_eq!(kv_head_for_query_head(15, attn.q_heads, attn.kv_heads), 1);
}
