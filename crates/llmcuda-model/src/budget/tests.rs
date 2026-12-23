use super::*;

fn cfg() -> ModelConfig {
    ModelConfig::qwen3_6_35b_a3b()
}

/// Relative error helper for reference-figure comparisons. All
/// tolerances in this module are stated as a percentage in the assert
/// message, not just a bare epsilon.
fn relative_error(actual: f64, reference: f64) -> f64 {
    (actual - reference).abs() / reference
}

// -- VRAM segmentation --------------------------------------------

/// Reference configuration: aggregate context 393,216, 3 slots, f16 KV.
fn reference_vram(weights_bytes: u64) -> VramBudget {
    vram_budget(&cfg(), 393_216, 3, weights_bytes)
}

#[test]
fn kv_pool_matches_the_derived_reference_exactly() {
    // 20,480 B/token * 393,216 tokens = 8,053,063,680 B = exactly 7.5 GiB.
    // This is an exact closed-form result, not an estimate, so it is
    // asserted exactly rather than within a tolerance.
    let b = reference_vram(0);
    assert_eq!(b.kv_pool_bytes, (75 * GIB) / 10);
}

#[test]
fn gdn_state_matches_the_rounded_reference_within_3_percent() {
    // 30 GDN layers * 2 MiB/layer * 3 slots = 188,743,680 B ~= 0.176
    // GiB, rounded to 0.18 GiB in the reference budget.
    let b = reference_vram(0);
    let gib = b.gdn_state_bytes as f64 / GIB as f64;
    assert!(
        relative_error(gib, 0.18) < 0.03,
        "GDN state {gib:.4} GiB should be within 3% of the rounded 0.18 GiB reference"
    );
}

#[test]
fn total_vram_is_within_a_few_percent_of_the_text_path_reference() {
    // Historical reference budget: ~41.3 GiB including a ~1.5 GiB
    // vision allocation. This function budgets only the text path.
    const WEIGHTS_BYTES: u64 = (296 * GIB) / 10; // historical 29.6 GiB input
    const REFERENCE_TOTAL_EXCLUDING_VISION_GIB: f64 = 41.3 - 1.5;

    let b = reference_vram(WEIGHTS_BYTES);
    let total_gib = b.total_bytes() as f64 / GIB as f64;
    assert!(
        relative_error(total_gib, REFERENCE_TOTAL_EXCLUDING_VISION_GIB) < 0.03,
        "total {total_gib:.3} GiB should be within 3% of {REFERENCE_TOTAL_EXCLUDING_VISION_GIB:.3} GiB \
             (the historical ~41.3 GiB budget minus its ~1.5 GiB vision segment)"
    );

    let headroom_gib = b.headroom_bytes((475 * GIB) / 10) as f64 / GIB as f64;
    assert!(
        headroom_gib > 0.0,
        "reference configuration must fit in usable VRAM"
    );
}

#[test]
fn headroom_goes_negative_when_the_configuration_does_not_fit() {
    let b = reference_vram(45 * GIB); // deliberately oversized weights
    assert!(b.headroom_bytes(47 * GIB) < 0);
}

// -- Bandwidth ------------------------------------------------------

const RTX_8000_BANDWIDTH_BYTES_PER_SEC: f64 = 672e9;

#[test]
fn lm_head_bytes_match_the_reference_within_1_percent() {
    let bw = decode_bandwidth(
        &cfg(),
        131_072, // 128K — context is irrelevant to weight_bytes, held fixed here
        2,
        WeightBytesPerParam::observed_in_target_file(),
        RTX_8000_BANDWIDTH_BYTES_PER_SEC,
    );
    let lm_head_mb = cfg().lm_head_params() as f64 * WeightBytesPerParam::Q8_0 / 1e6;
    assert!(
        relative_error(lm_head_mb, 540.0) < 0.01,
        "LM head {lm_head_mb:.1} MB should be within 1% of the 540 MB reference"
    );
    let _ = bw; // exercised for its side effect of not panicking
}

#[test]
fn active_expert_bytes_match_the_reference_within_1_percent() {
    let expert_mb = cfg().active_ffn_params() as f64 * WeightBytesPerParam::Q6_K / 1e6;
    assert!(
        relative_error(expert_mb, 929.0) < 0.01,
        "active expert traffic {expert_mb:.1} MB should be within 1% of the 929 MB reference"
    );
}

#[test]
fn lm_head_exceeds_half_of_active_expert_moe_traffic() {
    let c = cfg();
    let lm_head_bytes = c.lm_head_params() as f64 * WeightBytesPerParam::Q8_0;
    let expert_bytes = c.active_ffn_params() as f64 * WeightBytesPerParam::Q6_K;
    assert!(
        lm_head_bytes > expert_bytes / 2.0,
        "LM head ({lm_head_bytes:.0} B) should exceed half of active-expert \
             traffic ({expert_bytes:.0} B) — a single untied vocab matrix costing \
             more than half of all forty MoE layers combined"
    );
}

#[test]
fn kv_reads_grow_past_weight_reads_somewhere_in_the_hundred_k_token_region() {
    // The reference geometry and observed weight formats put the
    // crossover near 139K tokens. Check its scale without treating
    // this approximate traffic model as an exact performance prediction.
    let c = cfg();
    let weight_bytes = (c.active_ffn_params() as f64 * WeightBytesPerParam::Q6_K
        + c.lm_head_params() as f64 * WeightBytesPerParam::Q8_0
        + c.projection_params() as f64 * WeightBytesPerParam::Q8_0)
        .round() as u64;
    let crossover = kv_bound_crossover_tokens(&c, 2, weight_bytes);
    assert!(
        (50_000..200_000).contains(&crossover),
        "KV/weight crossover at {crossover} tokens should land in the \
             tens-of-hundred-K region"
    );
}

#[test]
fn weight_bytes_are_constant_across_context_but_kv_bytes_scale_linearly() {
    let c = cfg();
    let bpp = WeightBytesPerParam::observed_in_target_file();
    let at_4k = decode_bandwidth(&c, 4096, 2, bpp, RTX_8000_BANDWIDTH_BYTES_PER_SEC);
    let at_256k = decode_bandwidth(&c, 262_144, 2, bpp, RTX_8000_BANDWIDTH_BYTES_PER_SEC);
    assert_eq!(at_4k.weight_bytes, at_256k.weight_bytes);
    assert_eq!(at_256k.kv_bytes, at_4k.kv_bytes * 64); // 262144 / 4096 = 64
    assert!(at_256k.roofline_tokens_per_sec < at_4k.roofline_tokens_per_sec);
}
