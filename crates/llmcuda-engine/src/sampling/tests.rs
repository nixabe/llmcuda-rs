use super::*;

/// The partition `top_k_into` replaced, kept as its reference.
fn top_k_by_partition(logits: &[f32], k: usize) -> Vec<(f32, u32)> {
    let mut all: Vec<(f32, u32)> = logits
        .iter()
        .enumerate()
        .map(|(index, &logit)| (finite_or_floor(logit), index as u32))
        .collect();
    all.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
    all.truncate(k);
    all
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Xoshiro256pp::new(seed);
    (0..n)
        .map(|_| (rng.next_f64() * 40.0 - 20.0) as f32)
        .collect()
}

#[test]
fn the_heap_keeps_the_same_tokens_the_partition_did() {
    // Every `k` leaves the three floored entries out, so the survivors
    // are distinct finite values and the two selections must agree.
    for (seed, k) in [(1, 1), (2, 2), (3, 20), (4, 64), (5, 999), (6, 4000)] {
        let mut logits = noise(4096, seed);
        // Values a real row can carry and none may ever be chosen for.
        logits[7] = f32::NAN;
        logits[4000] = f32::INFINITY;
        logits[9] = f32::NEG_INFINITY;
        let mut got = Vec::new();
        top_k_into(&logits, k, &mut got);
        let mut want = top_k_by_partition(&logits, k);
        got.sort_unstable_by_key(|&(_, token)| token);
        want.sort_unstable_by_key(|&(_, token)| token);
        assert_eq!(got, want, "k = {k}");
    }
}

#[test]
fn non_finite_logits_among_the_first_k_are_floored_not_kept() {
    let mut logits = noise(64, 9);
    logits[0] = f32::NAN;
    logits[1] = f32::INFINITY;
    let mut got = Vec::new();
    top_k_into(&logits, 4, &mut got);
    assert!(
        got.iter()
            .all(|&(logit, token)| logit.is_finite() && token > 1)
    );
}

fn sampler(temperature: f32, top_k: u32, top_p: f32, seed: u64) -> Sampler {
    Sampler::new(SamplingParams {
        temperature,
        top_k,
        top_p,
        min_p: 0.0,
        seed,
    })
}

fn draw_many(sampler: &mut Sampler, logits: &[f32], n: usize) -> Vec<i32> {
    let mut scratch = Vec::new();
    (0..n)
        .map(|_| sampler.sample(logits, &mut scratch))
        .collect()
}

#[test]
fn zero_temperature_and_top_k_one_are_greedy() {
    assert!(SamplingParams::GREEDY.is_greedy());
    assert!(
        SamplingParams {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            min_p: 0.0,
            seed: 7,
        }
        .is_greedy()
    );
    assert!(
        !SamplingParams {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            seed: 7,
        }
        .is_greedy()
    );
}

#[test]
fn equal_seeds_draw_equal_sequences_and_different_seeds_diverge() {
    let logits: Vec<f32> = (0..512).map(|i| ((i * 37) % 101) as f32 * 0.05).collect();
    let a = draw_many(&mut sampler(1.0, 0, 1.0, 42), &logits, 64);
    let b = draw_many(&mut sampler(1.0, 0, 1.0, 42), &logits, 64);
    let c = draw_many(&mut sampler(1.0, 0, 1.0, 43), &logits, 64);
    assert_eq!(a, b, "the same seed must replay the same tokens");
    assert_ne!(
        a, c,
        "different seeds drawing identically is vanishingly unlikely"
    );
}

#[test]
fn near_zero_temperature_concentrates_on_the_argmax() {
    let logits = [1.0f32, 3.0, 2.0, -1.0];
    let drawn = draw_many(&mut sampler(1e-4, 0, 1.0, 5), &logits, 100);
    assert!(drawn.iter().all(|&token| token == 1));
}

#[test]
fn top_k_bounds_the_support() {
    let logits: Vec<f32> = (0..100).map(|i| i as f32 * 0.1).collect();
    // The three largest logits are indices 97, 98, 99.
    let drawn = draw_many(&mut sampler(2.0, 3, 1.0, 11), &logits, 500);
    assert!(drawn.iter().all(|&token| token >= 97));
    assert!(
        drawn.iter().any(|&token| token != 99),
        "high temperature over three candidates should not collapse to one"
    );
}

#[test]
fn top_p_drops_the_tail() {
    // Probabilities 0.5, 0.3, 0.2 at temperature 1: a 0.7 nucleus keeps
    // exactly the first two (0.5 alone misses, 0.5 + 0.3 crosses).
    let logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln()];
    let drawn = draw_many(&mut sampler(1.0, 0, 0.7, 3), &logits, 500);
    assert!(drawn.iter().all(|&token| token == 0 || token == 1));
    assert!(drawn.contains(&0) && drawn.contains(&1));
}

#[test]
fn min_p_drops_tokens_far_below_the_most_likely_one() {
    // Probabilities 0.5, 0.3, 0.2 at temperature 1: a 0.5 relative cut
    // keeps tokens at or above 0.25 = 0.5 * 0.5 — the first two.
    let logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln()];
    let mut sampler = Sampler::new(SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.5,
        seed: 29,
    });
    let drawn = draw_many(&mut sampler, &logits, 500);
    assert!(drawn.iter().all(|&token| token == 0 || token == 1));
    assert!(drawn.contains(&0) && drawn.contains(&1));
}

#[test]
fn min_p_zero_is_a_no_op() {
    let logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln()];
    let with = Sampler::new(SamplingParams {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        seed: 37,
    });
    let drawn_with = draw_many(&mut with.clone(), &logits, 500);
    let drawn_without = draw_many(&mut sampler(1.0, 0, 1.0, 37), &logits, 500);
    assert_eq!(drawn_with, drawn_without);
    assert!(
        drawn_with.contains(&2),
        "the tail token must stay reachable"
    );
}

#[test]
fn a_tiny_top_p_is_argmax() {
    let logits = [0.1f32, 0.9, 0.3];
    let drawn = draw_many(&mut sampler(1.5, 0, 1e-6, 9), &logits, 100);
    assert!(drawn.iter().all(|&token| token == 1));
}

#[test]
fn top_p_escalates_past_the_first_ladder_rung_when_the_head_is_flat() {
    // 4,096 equal logits: a 0.5 nucleus needs 2,048 candidates, which is
    // past the 128 and 1,024 rungs. Every index must stay reachable
    // within the kept half, and none outside it is checkable — but the
    // draw must not panic and must stay in range, which is what breaks if
    // the escalation truncates at a rung that has not reached the mass.
    let logits = vec![0.0f32; 4096];
    let drawn = draw_many(&mut sampler(1.0, 0, 0.5, 17), &logits, 200);
    assert!(drawn.iter().all(|&token| (0..4096).contains(&token)));
    let distinct: std::collections::HashSet<_> = drawn.iter().collect();
    assert!(
        distinct.len() > 50,
        "a flat distribution should not collapse"
    );
}

#[test]
fn observed_frequencies_track_the_distribution() {
    // Two tokens at 3:1 odds. 10,000 draws put the observed frequency
    // within ±0.03 of 0.75 with overwhelming probability (sigma ~0.004).
    let logits = [0.75f32.ln(), 0.25f32.ln()];
    let drawn = draw_many(&mut sampler(1.0, 0, 1.0, 23), &logits, 10_000);
    let zeros = drawn.iter().filter(|&&token| token == 0).count() as f64;
    let frequency = zeros / drawn.len() as f64;
    assert!(
        (frequency - 0.75).abs() < 0.03,
        "observed {frequency}, expected 0.75 ± 0.03"
    );
}

#[test]
fn truncation_precedes_temperature_like_llama_cpp() {
    // Known distribution: top-p .7 keeps .5 and .3; min-p .5 also
    // keeps those two. Temperature-first would keep only .5 when cold,
    // and all three when hot. Inspect support, independently of the RNG.
    let logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln()];
    for temperature in [0.2, 1.0, 2.0] {
        for (top_p, min_p) in [(0.7, 0.0), (1.0, 0.5), (0.7, 0.5)] {
            let mut sampler = Sampler::new(SamplingParams {
                temperature,
                top_k: 0,
                top_p,
                min_p,
                seed: 42,
            });
            let mut scratch = Vec::new();
            sampler.sample(&logits, &mut scratch);
            let mut ids: Vec<_> = scratch.iter().map(|&(_, id)| id).collect();
            ids.sort_unstable();
            assert_eq!(
                ids,
                [0, 1],
                "temperature={temperature}, top_p={top_p}, min_p={min_p}"
            );
        }
    }
}

#[test]
fn temperature_flattens_the_distribution() {
    let logits = [2.0f32, 0.0];
    let cold = draw_many(&mut sampler(0.5, 0, 1.0, 31), &logits, 4_000);
    let hot = draw_many(&mut sampler(2.0, 0, 1.0, 31), &logits, 4_000);
    let ones = |drawn: &[i32]| drawn.iter().filter(|&&token| token == 1).count();
    assert!(
        ones(&hot) > ones(&cold) + 200,
        "temperature 2 must reach the minority token far more often than 0.5"
    );
}

#[test]
fn non_finite_logits_are_excluded_not_propagated() {
    let logits = [f32::NAN, 5.0, f32::NEG_INFINITY, f32::INFINITY];
    let drawn = draw_many(&mut sampler(1.0, 0, 1.0, 13), &logits, 100);
    assert!(drawn.iter().all(|&token| token == 1));
    // All non-finite answers index 0, matching the device argmax's
    // all-NaN behavior.
    let all_bad = [f32::NAN, f32::NAN];
    assert_eq!(
        draw_many(&mut sampler(1.0, 0, 1.0, 13), &all_bad, 1),
        vec![0]
    );
}
