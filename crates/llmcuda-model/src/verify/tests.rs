use super::*;
use crate::config::{DenseFfnConfig, FfnConfig, MoeConfig};

#[test]
fn every_shipped_config_is_self_consistent() {
    for build in ModelConfig::KNOWN {
        let c = build();
        assert_eq!(check_config(&c), Ok(()), "{}", c.name);
    }
}

#[test]
fn the_dense_layout_is_48_gdn_layers_and_16_attention_layers() {
    let c = ModelConfig::qwen3_8_27b();
    let layout = layer_layout(&c);
    assert_eq!(layout.len(), 64);
    assert_eq!(
        layout
            .iter()
            .filter(|k| **k == LayerKind::GatedAttention)
            .count(),
        16
    );
}

#[test]
fn layout_has_one_entry_per_layer() {
    let c = ModelConfig::qwen3_6_35b_a3b();
    let layout = layer_layout(&c);
    assert_eq!(layout.len(), c.num_layers as usize);
    assert_eq!(
        layout
            .iter()
            .filter(|k| **k == LayerKind::GatedAttention)
            .count(),
        10
    );
}

#[test]
fn a_zeroed_field_is_rejected() {
    let mut c = ModelConfig::qwen3_6_35b_a3b();
    c.ffn = FfnConfig::Moe(MoeConfig {
        num_experts: 0,
        ..c.moe().unwrap()
    });
    assert_eq!(
        check_config(&c),
        Err(ConfigError::Zero("moe.num_experts")),
        "a zeroed field must not slip through into budget arithmetic"
    );
}

#[test]
fn a_zeroed_dense_width_is_rejected() {
    let mut c = ModelConfig::qwen3_8_27b();
    c.ffn = FfnConfig::Dense(DenseFfnConfig { intermediate: 0 });
    assert_eq!(check_config(&c), Err(ConfigError::Zero("ffn.intermediate")));
}

#[test]
fn a_truncated_layer_pattern_is_rejected() {
    let mut c = ModelConfig::qwen3_6_35b_a3b();
    c.num_layers = 41;
    assert!(matches!(
        check_config(&c),
        Err(ConfigError::LayerCountNotWholePeriods { .. })
    ));
}

#[test]
fn an_unreachable_attention_offset_is_rejected() {
    let mut c = ModelConfig::qwen3_6_35b_a3b();
    c.attention_offset = 4;
    assert!(matches!(
        check_config(&c),
        Err(ConfigError::AttentionOffsetOutOfRange { .. })
    ));
}

#[test]
fn non_divisible_gqa_grouping_is_rejected() {
    let mut c = ModelConfig::qwen3_6_35b_a3b();
    c.attention.kv_heads = 3;
    assert!(matches!(
        check_config(&c),
        Err(ConfigError::GqaNotDivisible { .. })
    ));
}

#[test]
fn a_mistyped_hidden_size_shows_up_as_an_implausible_param_count() {
    // This is the check's real purpose: catching a transcription error in
    // a field that is individually plausible.
    let mut c = ModelConfig::qwen3_6_35b_a3b();
    c.hidden_size = 4096;
    assert!(matches!(
        check_config(&c),
        Err(ConfigError::ParamCountImplausible { .. })
    ));
}
