use super::*;

fn load(id: u32, matched: u32, queued: u32, kv: f64) -> WorkerLoad {
    WorkerLoad {
        id: WorkerId(id),
        matched_tokens: matched,
        queued_tokens: queued,
        kv_utilization: kv,
        resident_sequences: 0,
        can_admit: true,
    }
}

/// A worker already serving `resident` sequences.
fn busy(id: u32, matched: u32, resident: u32) -> WorkerLoad {
    WorkerLoad {
        resident_sequences: resident,
        ..load(id, matched, 0, 0.0)
    }
}

const BUDGET: u32 = 4096;

#[test]
fn an_empty_fleet_is_distinguishable_from_a_saturated_one() {
    // The caller must be able to tell "misconfigured" from "busy": one is
    // a failure, the other means queue and retry.
    assert_eq!(
        route(&RouterConfig::balanced(), &[], 100, BUDGET),
        Err(RoutingError::NoWorkers)
    );

    let full = [WorkerLoad {
        can_admit: false,
        ..load(0, 0, 0, 0.9)
    }];
    assert_eq!(
        route(&RouterConfig::balanced(), &full, 100, BUDGET),
        Err(RoutingError::AllWorkersSaturated)
    );
}

#[test]
fn cache_affinity_wins_when_load_is_equal() {
    let loads = [
        load(0, 0, 0, 0.1),
        load(1, 8000, 0, 0.1),
        load(2, 0, 0, 0.1),
    ];
    let r = route(&RouterConfig::balanced(), &loads, 10_000, BUDGET).unwrap();
    assert_eq!(r.worker, WorkerId(1));
    assert_eq!(r.matched_tokens, 8000);
}

#[test]
fn a_saturated_worker_loses_despite_holding_the_prefix() {
    // This is the behaviour the load terms exist for. Without them a
    // popular prefix pins all traffic to one card while two sit idle.
    let loads = [
        // Holds the whole prefix, but is deeply backed up and nearly full.
        load(0, 10_000, 40 * BUDGET, 0.98),
        // Holds nothing, but is idle.
        load(1, 0, 0, 0.05),
    ];
    let r = route(&RouterConfig::balanced(), &loads, 10_000, BUDGET).unwrap();
    assert_eq!(
        r.worker,
        WorkerId(1),
        "cache affinity must not override extreme load"
    );
}

#[test]
fn a_worker_that_cannot_admit_is_never_chosen() {
    let loads = [
        WorkerLoad {
            can_admit: false,
            ..load(0, 10_000, 0, 0.0)
        },
        load(1, 0, 0, 0.9),
    ];
    let r = route(&RouterConfig::balanced(), &loads, 10_000, BUDGET).unwrap();
    assert_eq!(
        r.worker,
        WorkerId(1),
        "admission is a hard constraint, not a preference"
    );
}

#[test]
fn three_agents_sharing_a_prompt_land_on_three_cards() {
    // The regression this term exists for. Three sibling agents share a
    // system prompt, so whichever worker warms it first holds a near
    // perfect prefix for the other two. Before `resident_sequences` they
    // all routed to that one card and two sat idle.
    let cfg = RouterConfig::balanced();
    let mut resident = [0u32; 3];
    let mut chosen = Vec::new();
    for _ in 0..3 {
        let loads: Vec<WorkerLoad> = (0..3)
            .map(|i| {
                // Worker 0 holds the whole shared prefix; the others hold
                // nothing at all.
                let matched = if i == 0 { 9_500 } else { 0 };
                busy(i, matched, resident[i as usize])
            })
            .collect();
        let r = route(&cfg, &loads, 10_000, BUDGET).unwrap();
        resident[r.worker.0 as usize] += 1;
        chosen.push(r.worker);
    }
    assert_eq!(
        chosen,
        vec![WorkerId(0), WorkerId(1), WorkerId(2)],
        "each agent must take an idle card, not pile onto the warm one"
    );
    assert_eq!(resident, [1, 1, 1], "one sequence per worker");
}

#[test]
fn a_decoding_sequence_repels_as_much_as_a_waiting_one() {
    // Queue pressure charges a waiting request a whole token budget and a
    // resident decoding one a single token, so on its own it is blind to
    // a card that is busy generating. Residency must not be.
    let cfg = RouterConfig::balanced();
    let decoding = busy(0, 0, 1).score(&cfg, 10_000, BUDGET);
    let waiting = WorkerLoad {
        queued_tokens: BUDGET,
        ..busy(1, 0, 1)
    }
    .score(&cfg, 10_000, BUDGET);
    let idle = busy(2, 0, 0).score(&cfg, 10_000, BUDGET);
    assert!(
        idle > decoding,
        "an idle worker must outrank a decoding one"
    );
    assert!(idle > waiting);
}

#[test]
fn cache_affinity_still_breaks_ties_between_equally_loaded_workers() {
    // Balancing must not cost the prefix sharing the engine exists for.
    // With load equal, the warm worker still wins.
    let cfg = RouterConfig::balanced();
    let loads = [busy(0, 0, 2), busy(1, 9_500, 2), busy(2, 0, 2)];
    let r = route(&cfg, &loads, 10_000, BUDGET).unwrap();
    assert_eq!(r.worker, WorkerId(1));
    assert_eq!(r.matched_tokens, 9_500);
}

#[test]
fn one_extra_sequence_outweighs_any_cache_and_kv_advantage() {
    // The dominance relationship `balanced()` is built on, checked at the
    // adversarial extreme rather than assumed: perfect prefix and an empty
    // pool on the busier worker, nothing and a full pool on the idler one.
    let cfg = RouterConfig::balanced();
    assert!(cfg.balances_before_it_prefers_cache());
    let warm = WorkerLoad {
        kv_utilization: 0.0,
        ..busy(0, 10_000, 1)
    };
    let idle = WorkerLoad {
        kv_utilization: 1.0,
        ..busy(1, 0, 0)
    };
    let r = route(&cfg, &[warm, idle], 10_000, BUDGET).unwrap();
    assert_eq!(r.worker, WorkerId(1));
}

#[test]
fn weights_that_do_not_dominate_are_reported_as_such() {
    // The invariant is a property of the weights, not of the router, and a
    // hand-tuned config is free to prefer cache over balance. It must say
    // so rather than silently claiming to balance.
    let cache_first = RouterConfig {
        residency_weight: 0.1,
        ..RouterConfig::balanced()
    };
    assert!(!cache_first.balances_before_it_prefers_cache());
    let r = route(
        &cache_first,
        &[busy(0, 9_500, 1), busy(1, 0, 0)],
        10_000,
        BUDGET,
    )
    .unwrap();
    assert_eq!(r.worker, WorkerId(0), "these weights keep the warm card");
}

#[test]
fn prefix_credit_is_relative_to_prompt_length() {
    // 1,000 matched tokens is nearly everything for a short prompt and
    // almost nothing for a long one. The score must reflect that, or
    // routing skews by request size rather than by cache value.
    let w = load(0, 1000, 0, 0.0);
    let cfg = RouterConfig::balanced();
    let short = w.score(&cfg, 1_200, BUDGET);
    let long = w.score(&cfg, 100_000, BUDGET);
    assert!(
        short > long,
        "same match, shorter prompt: {short} should exceed {long}"
    );
}

#[test]
fn a_match_longer_than_the_prompt_does_not_score_above_a_full_match() {
    // Guards against a stale or over-long match inflating the score past
    // the natural ceiling of 1.0 * prefix_weight.
    let cfg = RouterConfig::balanced();
    let exact = load(0, 1000, 0, 0.0).score(&cfg, 1000, BUDGET);
    let over = load(1, 5000, 0, 0.0).score(&cfg, 1000, BUDGET);
    assert!((exact - over).abs() < 1e-12);
}

#[test]
fn ties_break_deterministically_toward_the_lower_worker_id() {
    let loads = [
        load(0, 500, 0, 0.2),
        load(1, 500, 0, 0.2),
        load(2, 500, 0, 0.2),
    ];
    for _ in 0..8 {
        let r = route(&RouterConfig::balanced(), &loads, 1000, BUDGET).unwrap();
        assert_eq!(r.worker, WorkerId(0));
    }
}

#[test]
fn queue_pressure_grows_without_saturating() {
    // A badly backed-up worker should keep getting worse, not plateau.
    let cfg = RouterConfig::balanced();
    let a = load(0, 0, 10 * BUDGET, 0.0).score(&cfg, 1000, BUDGET);
    let b = load(0, 0, 100 * BUDGET, 0.0).score(&cfg, 1000, BUDGET);
    assert!(b < a);
}

#[test]
fn zero_length_prompts_and_budgets_do_not_produce_nan() {
    let cfg = RouterConfig::balanced();
    let s = load(0, 0, 0, 0.5).score(&cfg, 0, 0);
    assert!(s.is_finite(), "score must stay finite for degenerate input");
}
