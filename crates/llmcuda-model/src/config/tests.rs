use super::*;

fn cfg() -> ModelConfig {
    ModelConfig::qwen3_6_35b_a3b()
}

#[test]
fn layer_pattern_is_three_gdn_then_one_attention() {
    let c = cfg();
    let kinds: Vec<_> = (0..8).map(|i| c.layer_kind(i)).collect();
    assert_eq!(
        kinds,
        [
            LayerKind::GatedDeltaNet,
            LayerKind::GatedDeltaNet,
            LayerKind::GatedDeltaNet,
            LayerKind::GatedAttention,
            LayerKind::GatedDeltaNet,
            LayerKind::GatedDeltaNet,
            LayerKind::GatedDeltaNet,
            LayerKind::GatedAttention,
        ]
    );
}

#[test]
fn layer_counts_match_published_architecture() {
    let c = cfg();
    assert_eq!(c.num_attention_layers(), 10);
    assert_eq!(c.num_gdn_layers(), 30);
    assert_eq!(
        c.num_attention_layers() + c.num_gdn_layers(),
        c.num_layers,
        "every layer must be classified exactly once"
    );
}

#[test]
fn counting_layer_kinds_directly_agrees_with_the_closed_form() {
    let c = cfg();
    let attn = (0..c.num_layers)
        .filter(|&i| c.layer_kind(i).is_positional())
        .count() as u32;
    assert_eq!(attn, c.num_attention_layers());
}

#[test]
fn kv_per_token_is_20480_bytes_at_f16() {
    // 10 layers x 2 KV heads x 256 head dim x 2 (K and V) x 2 bytes.
    assert_eq!(cfg().kv_bytes_per_token(2), 20_480);
}

#[test]
fn typed_kv_bytes_match_binary16_by_default_and_shrink_per_half() {
    let k2 = ModelConfig::k2_horizon_36b_a4b();
    // 48 layers x 8 KV heads x 128 x 2 halves x 2 bytes = 192 KiB.
    assert_eq!(k2.kv_cache_bytes_per_token(), k2.kv_bytes_per_token(2));
    assert_eq!(k2.kv_cache_bytes_per_token(), 196_608);
    // A 1024-element Q8_0 row is 1024 codes and 32 binary16 scales.
    assert_eq!(KvCacheType::Q8_0.row_bytes(1024), 1088);
    let k_only = ModelConfig {
        kv_cache: KvCacheTypes {
            k: KvCacheType::Q8_0,
            v: KvCacheType::F16,
        },
        ..k2.clone()
    };
    assert_eq!(k_only.kv_cache_bytes_per_token(), 48 * (1088 + 2048));
    let both = ModelConfig {
        kv_cache: KvCacheTypes {
            k: KvCacheType::Q8_0,
            v: KvCacheType::Q8_0,
        },
        ..k2
    };
    assert_eq!(both.kv_cache_bytes_per_token() * 32, 196_608 * 17);
    assert!(both.kv_cache.is_quantized() && !KvCacheTypes::F16.is_quantized());
}

#[test]
fn gdn_state_is_about_60_mib_per_sequence() {
    let c = cfg();
    // 32 heads x 128 x 128 x fp32 = 2 MiB per layer.
    assert_eq!(c.gdn.state_bytes_per_layer(), 2 * 1024 * 1024);
    let mib = c.gdn_state_bytes_per_sequence() / (1024 * 1024);
    assert_eq!(mib, 60);
}

#[test]
fn total_params_match_the_published_35b_figure() {
    let total = cfg().total_params();
    // Published as 35B; the structural decomposition gives ~34.2B. A
    // transcription error in any field moves this well outside the band.
    assert!(
        (33_500_000_000..=35_500_000_000).contains(&total),
        "total params {total} outside expected band; a config field is likely wrong"
    );
}

#[test]
fn expert_weights_dominate_the_parameter_count() {
    let c = cfg();
    let share = c.total_ffn_params() as f64 / c.total_params() as f64;
    assert!(share > 0.9, "experts should be >90% of params, got {share}");
}

fn dense() -> ModelConfig {
    ModelConfig::qwen3_8_27b()
}

#[test]
fn the_dense_config_matches_the_published_27b_figure() {
    let total = dense().total_params();
    assert!(
        (26_000_000_000..=28_000_000_000).contains(&total),
        "total params {total} outside expected band; a config field is likely wrong"
    );
}

#[test]
fn the_dense_model_reads_its_whole_ffn_per_token() {
    let d = dense();
    assert_eq!(d.total_ffn_params(), d.active_ffn_params());
    // And the MoE model, emphatically, does not: 9 units of 257.
    let m = cfg();
    assert!(m.active_ffn_params() * 25 < m.total_ffn_params());
}

#[test]
fn the_smaller_file_reads_far_more_ffn_weight_per_token() {
    // The dense model's whole cost story, and the reason a decode
    // expectation transplanted from the MoE model reads wrong: 27B dense
    // touches 17.1B of FFN weight per token where 35B-A3B touches 1.13B.
    // The file is *smaller*; the per-token weight traffic is 15x larger.
    let ratio = dense().active_ffn_params() as f64 / cfg().active_ffn_params() as f64;
    assert!((14.0..16.0).contains(&ratio), "ratio {ratio}");
}

#[test]
fn the_dense_model_holds_more_kv_and_more_recurrent_state_per_slot() {
    // 16 attention layers x 4 KV heads against 10 x 2, and 48 GDN layers
    // of 48 heads against 30 of 32. Both terms grow: 3.2x the KV per
    // token and 2.4x the recurrent state per slot, which is what makes
    // the smaller model the more expensive one to serve at depth.
    let d = dense();
    assert_eq!(d.num_attention_layers(), 16);
    assert_eq!(d.num_gdn_layers(), 48);
    assert_eq!(d.kv_bytes_per_token(2), 65_536);
    assert_eq!(d.gdn_state_bytes_per_sequence() / (1024 * 1024), 144);
}

#[test]
fn active_params_are_roughly_three_billion() {
    let c = cfg();
    let active = c.active_params_per_token();
    assert!(
        (2_000_000_000..=3_500_000_000).contains(&active),
        "active params {active} should be near the advertised 3B"
    );
}

#[test]
fn naive_dispatch_would_launch_1080_gemvs_per_token() {
    let c = cfg();
    assert_eq!(
        c.moe()
            .expect("the MoE model has a routed block")
            .naive_gemvs_per_token(c.num_layers),
        1080
    );
}

#[test]
fn attention_is_16_to_2_grouped_query() {
    let c = cfg();
    assert_eq!(c.attention.gqa_ratio(), 8);
    // Partial rotary: only a quarter of each head is rotated.
    assert!((c.attention.rope_fraction() - 0.25).abs() < 1e-12);
}
